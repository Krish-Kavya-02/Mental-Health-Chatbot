"""Numerical core for the Digital Therapeutic Twin.

This module contains risk-neutral state estimation and strategy learning only.
It deliberately has no safety policy, clinical interpretation, persistence, or
network dependency.  Callers may bypass it and continue with the ordinary
conversation path.

The latent state is a small, bounded vector.  The default model uses four
coordinates (valence, arousal, stress, and energy), each on ``[-1, 1]``::

    x_t = clip(A x_(t-1) + B u_t + b + w_t, lower, upper)
    y_t = H x_t + c + v_t

where ``w`` and ``v`` are zero-mean Gaussian process and observation noise.
``AugmentedKalmanFilter`` applies the usual linear Kalman equations and then
projects the posterior mean onto the model's bounds.  Covariances are kept
symmetric positive definite (up to the configured eigenvalue floor), using
Joseph-form covariance updates and jittered linear solves rather than matrix
inversion.

``UncertaintyAwareStrategyLearner`` gives every existing strategy id a
Normal--Normal reward posterior.  A posterior draw per strategy provides a
simple uncertainty-aware value sample for exploration.  Both components have
deterministic, JSON-compatible snapshots including NumPy generator state.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .strategies import STRATEGY_IDS


Array = np.ndarray


def _jsonable(value: Any) -> Any:
    """Convert NumPy scalar/container values into deterministic JSON values."""

    if isinstance(value, np.ndarray):
        return [_jsonable(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _canonical_json(value: Any) -> str:
    return json.dumps(_jsonable(value), sort_keys=True, separators=(",", ":"))


def _as_vector(value: Sequence[float], size: int, name: str) -> Array:
    result = np.asarray(value, dtype=float)
    if result.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},), got {result.shape}")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values")
    return result.copy()


def _as_matrix(value: Sequence[Sequence[float]], shape: Tuple[int, int], name: str) -> Array:
    result = np.asarray(value, dtype=float)
    if result.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {result.shape}")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values")
    return result.copy()


def _stabilize_covariance(covariance: Array, floor: float) -> Array:
    """Return a symmetric covariance with eigenvalues no smaller than floor."""

    symmetric = (np.asarray(covariance, dtype=float) + np.asarray(covariance, dtype=float).T) / 2.0
    if not np.all(np.isfinite(symmetric)):
        raise ValueError("covariance must contain only finite values")
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    clipped = np.maximum(eigenvalues, float(floor))
    stabilized = (eigenvectors * clipped) @ eigenvectors.T
    return (stabilized + stabilized.T) / 2.0


@dataclass
class LatentStateSpaceModel:
    """Bounded low-dimensional linear-Gaussian mental-state model.

    Parameters may be supplied to make the model useful for experiments.  If
    omitted, a conservative four-dimensional model is constructed.  Values in
    ``transition_offset`` and observations in ``observation_offset`` are
    ordinary numeric offsets; no meaning beyond the state-space equations is
    imposed here.
    """

    state_names: Tuple[str, ...] = ("valence", "arousal", "stress", "energy")
    transition_matrix: Optional[Sequence[Sequence[float]]] = None
    process_covariance: Optional[Sequence[Sequence[float]]] = None
    observation_matrix: Optional[Sequence[Sequence[float]]] = None
    observation_covariance: Optional[Sequence[Sequence[float]]] = None
    lower_bounds: Optional[Sequence[float]] = None
    upper_bounds: Optional[Sequence[float]] = None
    transition_offset: Optional[Sequence[float]] = None
    observation_offset: Optional[Sequence[float]] = None
    control_matrix: Optional[Sequence[Sequence[float]]] = None

    def __post_init__(self) -> None:
        self.state_names = tuple(str(name) for name in self.state_names)
        if not self.state_names:
            raise ValueError("state_names must not be empty")
        n = len(self.state_names)
        default_transition = np.array(
            [
                [0.82, 0.05, -0.04, 0.03],
                [0.04, 0.78, 0.08, -0.03],
                [-0.03, 0.06, 0.84, -0.04],
                [0.05, -0.03, -0.05, 0.80],
            ],
            dtype=float,
        )
        if n != 4 and self.transition_matrix is None:
            default_transition = np.eye(n, dtype=float) * 0.82
        self.transition_matrix = _as_matrix(
            self.transition_matrix if self.transition_matrix is not None else default_transition,
            (n, n),
            "transition_matrix",
        )

        default_process = np.eye(n, dtype=float) * 0.025
        self.process_covariance = _as_matrix(
            self.process_covariance if self.process_covariance is not None else default_process,
            (n, n),
            "process_covariance",
        )
        self.process_covariance = _stabilize_covariance(self.process_covariance, 1e-12)

        if self.observation_matrix is None:
            default_observation = np.eye(n, dtype=float)
        else:
            default_observation = np.asarray(self.observation_matrix, dtype=float)
        if default_observation.ndim != 2 or default_observation.shape[1] != n:
            raise ValueError("observation_matrix must have one column per state")
        observation_dim = int(default_observation.shape[0])
        self.observation_matrix = _as_matrix(
            default_observation, (observation_dim, n), "observation_matrix"
        )
        default_observation_covariance = np.eye(observation_dim, dtype=float) * 0.08
        self.observation_covariance = _as_matrix(
            self.observation_covariance
            if self.observation_covariance is not None
            else default_observation_covariance,
            (observation_dim, observation_dim),
            "observation_covariance",
        )
        self.observation_covariance = _stabilize_covariance(self.observation_covariance, 1e-12)

        self.lower_bounds = _as_vector(
            self.lower_bounds if self.lower_bounds is not None else [-1.0] * n,
            n,
            "lower_bounds",
        )
        self.upper_bounds = _as_vector(
            self.upper_bounds if self.upper_bounds is not None else [1.0] * n,
            n,
            "upper_bounds",
        )
        if np.any(self.lower_bounds >= self.upper_bounds):
            raise ValueError("every lower bound must be smaller than its upper bound")
        self.transition_offset = _as_vector(
            self.transition_offset if self.transition_offset is not None else [0.0] * n,
            n,
            "transition_offset",
        )
        self.observation_offset = _as_vector(
            self.observation_offset
            if self.observation_offset is not None
            else [0.0] * observation_dim,
            observation_dim,
            "observation_offset",
        )
        if self.control_matrix is not None:
            control = np.asarray(self.control_matrix, dtype=float)
            if control.ndim != 2 or control.shape[0] != n:
                raise ValueError("control_matrix must have one row per state")
            if not np.all(np.isfinite(control)):
                raise ValueError("control_matrix must contain only finite values")
            self.control_matrix = control.copy()

    @property
    def state_dim(self) -> int:
        return len(self.state_names)

    @property
    def observation_dim(self) -> int:
        return int(np.asarray(self.observation_matrix).shape[0])

    @property
    def state_bounds(self) -> Tuple[Array, Array]:
        return self.lower_bounds.copy(), self.upper_bounds.copy()

    def snapshot(self) -> Dict[str, Any]:
        return {
            "version": 1,
            "state_names": list(self.state_names),
            "transition_matrix": _jsonable(self.transition_matrix),
            "process_covariance": _jsonable(self.process_covariance),
            "observation_matrix": _jsonable(self.observation_matrix),
            "observation_covariance": _jsonable(self.observation_covariance),
            "lower_bounds": _jsonable(self.lower_bounds),
            "upper_bounds": _jsonable(self.upper_bounds),
            "transition_offset": _jsonable(self.transition_offset),
            "observation_offset": _jsonable(self.observation_offset),
            "control_matrix": _jsonable(self.control_matrix) if self.control_matrix is not None else None,
        }

    def to_json(self) -> str:
        return _canonical_json(self.snapshot())

    @classmethod
    def from_json(cls, value: str) -> "LatentStateSpaceModel":
        return cls.from_snapshot(json.loads(value))

    @classmethod
    def from_snapshot(cls, snapshot: Mapping[str, Any]) -> "LatentStateSpaceModel":
        result = cls(
            state_names=tuple(snapshot["state_names"]),
            transition_matrix=snapshot["transition_matrix"],
            process_covariance=snapshot["process_covariance"],
            observation_matrix=snapshot["observation_matrix"],
            observation_covariance=snapshot["observation_covariance"],
            lower_bounds=snapshot["lower_bounds"],
            upper_bounds=snapshot["upper_bounds"],
            transition_offset=snapshot["transition_offset"],
            observation_offset=snapshot["observation_offset"],
            control_matrix=snapshot.get("control_matrix"),
        )
        # Preserve serialized floating-point values exactly after validation;
        # a second eigendecomposition could otherwise change low-order bits.
        for name in (
            "transition_matrix",
            "process_covariance",
            "observation_matrix",
            "observation_covariance",
            "lower_bounds",
            "upper_bounds",
            "transition_offset",
            "observation_offset",
        ):
            setattr(result, name, np.asarray(snapshot[name], dtype=float).copy())
        if snapshot.get("control_matrix") is not None:
            result.control_matrix = np.asarray(snapshot["control_matrix"], dtype=float).copy()
        return result


class AugmentedKalmanFilter:
    """Kalman filter with bounded state estimates and stable covariance math."""

    def __init__(
        self,
        model: Optional[LatentStateSpaceModel] = None,
        initial_mean: Optional[Sequence[float]] = None,
        initial_covariance: Optional[Sequence[Sequence[float]]] = None,
        *,
        covariance_floor: float = 1e-10,
        jitter: float = 1e-9,
    ) -> None:
        self.model = model or LatentStateSpaceModel()
        self.covariance_floor = float(covariance_floor)
        self.jitter = float(jitter)
        if self.covariance_floor <= 0.0 or self.jitter < 0.0:
            raise ValueError("covariance_floor must be positive and jitter cannot be negative")
        self._mean = np.clip(
            _as_vector(
                initial_mean if initial_mean is not None else np.zeros(self.model.state_dim),
                self.model.state_dim,
                "initial_mean",
            ),
            self.model.lower_bounds,
            self.model.upper_bounds,
        )
        default_covariance = np.eye(self.model.state_dim, dtype=float) * 0.20
        self._covariance = _stabilize_covariance(
            _as_matrix(
                initial_covariance if initial_covariance is not None else default_covariance,
                (self.model.state_dim, self.model.state_dim),
                "initial_covariance",
            ),
            self.covariance_floor,
        )
        self.step_count = 0

    @property
    def posterior_mean(self) -> Array:
        return self._mean.copy()

    @property
    def posterior_covariance(self) -> Array:
        return self._covariance.copy()

    @property
    def process_covariance(self) -> Array:
        """Process-noise covariance used by the prediction step."""

        return np.asarray(self.model.process_covariance).copy()

    @property
    def observation_covariance(self) -> Array:
        """Observation-noise covariance used by the update step."""

        return np.asarray(self.model.observation_covariance).copy()

    @property
    def mean(self) -> Array:
        """Short alias for :attr:`posterior_mean`."""

        return self.posterior_mean

    @property
    def covariance(self) -> Array:
        """Short alias for :attr:`posterior_covariance`."""

        return self.posterior_covariance

    @property
    def uncertainty_bounds(self) -> Tuple[Array, Array]:
        std = np.sqrt(np.maximum(np.diag(self._covariance), 0.0))
        lower = np.maximum(self.model.lower_bounds, self._mean - 1.96 * std)
        upper = np.minimum(self.model.upper_bounds, self._mean + 1.96 * std)
        return lower, upper

    def _control_term(self, control: Optional[Sequence[float]]) -> Array:
        if control is None:
            return np.zeros(self.model.state_dim)
        if self.model.control_matrix is None:
            raise ValueError("control supplied but model has no control_matrix")
        vector = np.asarray(control, dtype=float)
        expected = self.model.control_matrix.shape[1]
        if vector.shape != (expected,):
            raise ValueError(f"control must have shape ({expected},), got {vector.shape}")
        return self.model.control_matrix @ vector

    def predict(self, control: Optional[Sequence[float]] = None) -> Tuple[Array, Array]:
        """Advance one time step and return ``(prior_mean, prior_covariance)``."""

        transition = np.asarray(self.model.transition_matrix)
        self._mean = np.clip(
            transition @ self._mean
            + np.asarray(self.model.transition_offset)
            + self._control_term(control),
            self.model.lower_bounds,
            self.model.upper_bounds,
        )
        self._covariance = _stabilize_covariance(
            transition @ self._covariance @ transition.T + np.asarray(self.model.process_covariance),
            self.covariance_floor,
        )
        self.step_count += 1
        return self.posterior_mean, self.posterior_covariance

    def update(self, observation: Sequence[float]) -> Tuple[Array, Array]:
        """Assimilate one observation and return ``(posterior_mean, covariance)``."""

        measurement = _as_vector(observation, self.model.observation_dim, "observation")
        h = np.asarray(self.model.observation_matrix)
        r = np.asarray(self.model.observation_covariance)
        innovation = measurement - (h @ self._mean + np.asarray(self.model.observation_offset))
        innovation_covariance = _stabilize_covariance(
            h @ self._covariance @ h.T + r,
            self.covariance_floor,
        )
        if self.jitter:
            innovation_covariance = innovation_covariance + np.eye(self.model.observation_dim) * self.jitter
        # Solve S K^T = H P instead of explicitly forming S^-1.
        gain = np.linalg.solve(innovation_covariance, h @ self._covariance).T
        self._mean = np.clip(
            self._mean + gain @ innovation,
            self.model.lower_bounds,
            self.model.upper_bounds,
        )
        identity = np.eye(self.model.state_dim)
        residual = identity - gain @ h
        # Joseph form remains PSD in finite precision even for ill-conditioned data.
        self._covariance = _stabilize_covariance(
            residual @ self._covariance @ residual.T + gain @ r @ gain.T,
            self.covariance_floor,
        )
        return self.posterior_mean, self.posterior_covariance

    def snapshot(self) -> Dict[str, Any]:
        return {
            "version": 1,
            "model": self.model.snapshot(),
            "mean": _jsonable(self._mean),
            "covariance": _jsonable(self._covariance),
            "covariance_floor": self.covariance_floor,
            "jitter": self.jitter,
            "step_count": self.step_count,
        }

    state_snapshot = snapshot

    def to_json(self) -> str:
        return _canonical_json(self.snapshot())

    @classmethod
    def from_json(cls, value: str) -> "AugmentedKalmanFilter":
        return cls.from_snapshot(json.loads(value))

    @classmethod
    def from_snapshot(cls, snapshot: Mapping[str, Any]) -> "AugmentedKalmanFilter":
        result = cls(
            model=LatentStateSpaceModel.from_snapshot(snapshot["model"]),
            initial_mean=snapshot["mean"],
            initial_covariance=snapshot["covariance"],
            covariance_floor=float(snapshot.get("covariance_floor", 1e-10)),
            jitter=float(snapshot.get("jitter", 1e-9)),
        )
        result._mean = np.asarray(snapshot["mean"], dtype=float).copy()
        result._covariance = np.asarray(snapshot["covariance"], dtype=float).copy()
        result.step_count = int(snapshot.get("step_count", 0))
        return result

    def restore(self, snapshot: Mapping[str, Any]) -> None:
        restored = self.from_snapshot(snapshot)
        self.model = restored.model
        self.covariance_floor = restored.covariance_floor
        self.jitter = restored.jitter
        self._mean = restored._mean
        self._covariance = restored._covariance
        self.step_count = restored.step_count


@dataclass
class NormalRewardPosterior:
    """Conjugate Normal posterior for a strategy's scalar reward."""

    strategy: str
    mean: float = 0.0
    variance: float = 1.0
    observations: int = 0
    reward_sum: float = 0.0

    @property
    def standard_deviation(self) -> float:
        return float(np.sqrt(max(self.variance, 0.0)))

    @property
    def std(self) -> float:
        return self.standard_deviation

    @property
    def n(self) -> int:
        return self.observations

    @property
    def mean_reward(self) -> float:
        return float(self.mean)

    @property
    def uncertainty(self) -> float:
        return self.standard_deviation

    def update(self, reward: float, observation_variance: float) -> "NormalRewardPosterior":
        if not np.isfinite(reward):
            raise ValueError("reward must be finite")
        if observation_variance <= 0.0 or not np.isfinite(observation_variance):
            raise ValueError("observation_variance must be positive and finite")
        prior_precision = 1.0 / max(self.variance, 1e-15)
        observation_precision = 1.0 / observation_variance
        posterior_precision = prior_precision + observation_precision
        self.mean = float(
            (prior_precision * self.mean + observation_precision * float(reward))
            / posterior_precision
        )
        self.variance = float(1.0 / posterior_precision)
        self.observations += 1
        self.reward_sum += float(reward)
        return self

    def snapshot(self) -> Dict[str, Any]:
        return {
            "strategy": self.strategy,
            "mean": float(self.mean),
            "variance": float(self.variance),
            "observations": int(self.observations),
            "reward_sum": float(self.reward_sum),
        }


class UncertaintyAwareStrategyLearner:
    """Normal-posterior value learner over the repository's strategy ids."""

    def __init__(
        self,
        strategies: Optional[Sequence[str]] = None,
        *,
        prior_mean: float = 0.0,
        prior_variance: float = 1.0,
        observation_variance: float = 0.25,
        rng: Optional[np.random.Generator] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.strategies = list(STRATEGY_IDS if strategies is None else strategies)
        if not self.strategies:
            raise ValueError("at least one strategy is required")
        if len(set(self.strategies)) != len(self.strategies):
            raise ValueError("strategies must be unique")
        if (
            not np.isfinite(prior_mean)
            or not np.isfinite(prior_variance)
            or not np.isfinite(observation_variance)
            or prior_variance <= 0.0
            or observation_variance <= 0.0
        ):
            raise ValueError("prior_mean must be finite; variances must be positive and finite")
        self.prior_mean = float(prior_mean)
        self.prior_variance = float(prior_variance)
        self.observation_variance = float(observation_variance)
        self.rng = rng if rng is not None else np.random.default_rng(seed)
        self.posteriors: Dict[str, NormalRewardPosterior] = {
            sid: NormalRewardPosterior(sid, self.prior_mean, self.prior_variance)
            for sid in self.strategies
        }

    @property
    def arms(self) -> Dict[str, NormalRewardPosterior]:
        """Alias matching the terminology of the existing strategy learner."""

        return self.posteriors

    def posterior(self, strategy: str) -> NormalRewardPosterior:
        if strategy not in self.posteriors:
            raise KeyError(f"Unknown strategy: {strategy}")
        return self.posteriors[strategy]

    def update(self, strategy: str, reward: float) -> NormalRewardPosterior:
        return self.posterior(strategy).update(reward, self.observation_variance)

    def sample_values(self) -> Dict[str, float]:
        return {
            sid: float(self.rng.normal(posterior.mean, posterior.standard_deviation))
            for sid, posterior in self.posteriors.items()
        }

    def sample_value(self, strategy: str) -> float:
        posterior = self.posterior(strategy)
        return float(self.rng.normal(posterior.mean, posterior.standard_deviation))

    def sample_strategy(self, prefer: Optional[str] = None) -> Tuple[str, float]:
        """Sample one value per strategy and return ``(strategy, sampled_value)``."""

        values = self.sample_values()
        if prefer is not None and prefer in values:
            values[prefer] += 0.08
        best = max(self.strategies, key=lambda sid: values[sid])
        return best, float(values[best])

    def select_strategy(self, prefer: Optional[str] = None) -> str:
        return self.sample_strategy(prefer=prefer)[0]

    select = select_strategy

    def snapshot(self) -> Dict[str, Any]:
        return {
            "version": 1,
            "strategies": list(self.strategies),
            "prior_mean": self.prior_mean,
            "prior_variance": self.prior_variance,
            "observation_variance": self.observation_variance,
            "posteriors": [self.posteriors[sid].snapshot() for sid in self.strategies],
            "rng_state": _jsonable(copy.deepcopy(self.rng.bit_generator.state)),
        }

    state_snapshot = snapshot

    def to_json(self) -> str:
        return _canonical_json(self.snapshot())

    @classmethod
    def from_json(cls, value: str) -> "UncertaintyAwareStrategyLearner":
        return cls.from_snapshot(json.loads(value))

    @classmethod
    def from_snapshot(cls, snapshot: Mapping[str, Any]) -> "UncertaintyAwareStrategyLearner":
        rng_state = copy.deepcopy(snapshot["rng_state"])
        bit_generator_type = getattr(np.random, str(rng_state.get("bit_generator", "PCG64")), None)
        if bit_generator_type is None:
            raise ValueError("snapshot contains an unsupported NumPy bit generator")
        generator = np.random.Generator(bit_generator_type())
        generator.bit_generator.state = rng_state
        result = cls(
            strategies=snapshot["strategies"],
            prior_mean=float(snapshot["prior_mean"]),
            prior_variance=float(snapshot["prior_variance"]),
            observation_variance=float(snapshot["observation_variance"]),
            rng=generator,
        )
        for row in snapshot.get("posteriors", []):
            sid = str(row["strategy"])
            if sid in result.posteriors:
                result.posteriors[sid] = NormalRewardPosterior(
                    strategy=sid,
                    mean=float(row["mean"]),
                    variance=float(row["variance"]),
                    observations=int(row.get("observations", 0)),
                    reward_sum=float(row.get("reward_sum", 0.0)),
                )
        return result

    def restore(self, snapshot: Mapping[str, Any]) -> None:
        restored = self.from_snapshot(snapshot)
        self.__dict__.update(restored.__dict__)


class DigitalTherapeuticTwinCore:
    """Small composition of the estimator and uncertainty-aware learner."""

    def __init__(
        self,
        state_filter: Optional[AugmentedKalmanFilter] = None,
        strategy_learner: Optional[UncertaintyAwareStrategyLearner] = None,
    ) -> None:
        self.state_filter = state_filter or AugmentedKalmanFilter()
        self.strategy_learner = strategy_learner or UncertaintyAwareStrategyLearner()

    def predict(self, control: Optional[Sequence[float]] = None) -> Tuple[Array, Array]:
        return self.state_filter.predict(control=control)

    def update(self, observation: Sequence[float]) -> Tuple[Array, Array]:
        return self.state_filter.update(observation)

    def select_strategy(self, prefer: Optional[str] = None) -> Tuple[str, float]:
        return self.strategy_learner.sample_strategy(prefer=prefer)

    def record_reward(self, strategy: str, reward: float) -> NormalRewardPosterior:
        return self.strategy_learner.update(strategy, reward)

    def snapshot(self) -> Dict[str, Any]:
        return {
            "version": 1,
            "state_filter": self.state_filter.snapshot(),
            "strategy_learner": self.strategy_learner.snapshot(),
        }

    state_snapshot = snapshot

    def to_json(self) -> str:
        return _canonical_json(self.snapshot())

    @classmethod
    def from_json(cls, value: str) -> "DigitalTherapeuticTwinCore":
        return cls.from_snapshot(json.loads(value))

    @classmethod
    def from_snapshot(cls, snapshot: Mapping[str, Any]) -> "DigitalTherapeuticTwinCore":
        return cls(
            state_filter=AugmentedKalmanFilter.from_snapshot(snapshot["state_filter"]),
            strategy_learner=UncertaintyAwareStrategyLearner.from_snapshot(
                snapshot["strategy_learner"]
            ),
        )


# Short aliases keep the numerical building blocks convenient to embed while
# retaining the descriptive public names above.
BoundedLatentStateModel = LatentStateSpaceModel
StrategyLearner = UncertaintyAwareStrategyLearner
TwinCore = DigitalTherapeuticTwinCore


__all__ = [
    "AugmentedKalmanFilter",
    "BoundedLatentStateModel",
    "DigitalTherapeuticTwinCore",
    "LatentStateSpaceModel",
    "NormalRewardPosterior",
    "StrategyLearner",
    "TwinCore",
    "UncertaintyAwareStrategyLearner",
]
