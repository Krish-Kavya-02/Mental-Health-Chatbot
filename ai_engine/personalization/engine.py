"""Adaptive Intervention Engine — Digital Therapeutic Twin.

Orchestrates: crisis bypass, mood estimate, Thompson Sampling strategy
selection, and SQLite persistence. Designed so a failure here never
blocks the existing RAG chatbot.
"""

from __future__ import annotations

import os
import json
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from . import mood as mood_mod
from .safety import SAFETY_REPLY, SAFETY_WHY, is_crisis_message
from .store import DEFAULT_USER_ID, PersonalizationStore
from .strategies import (
    DEFAULT_STRATEGY,
    STRATEGIES,
    STRATEGY_IDS,
    instruction_for,
    label_for,
    why_for,
)
from .thompson import ThompsonBandit, reward_from_delta
from .twin_backend import TwinBackend, TwinTurnContext

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DB_PATH = os.path.join(BASE_DIR, "data", "personalization.db")

DISCLAIMER = (
    "These numbers are **associations**, not clinical conclusions. "
    "They describe how estimated mood signals in *your* follow-up messages "
    "have lined up with MindMate's response styles. They are not proof that "
    "a strategy works, not a diagnosis, and not a substitute for professional care."
)


@dataclass
class StrategyDecision:
    strategy: Optional[str]
    instruction: str
    is_crisis: bool
    bypassed: bool
    reason: str
    explanation: str
    mood_before: Optional[float] = None
    label: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_meta(self) -> Dict[str, Any]:
        return {
            "strategy": self.strategy,
            "strategy_label": self.label or (label_for(self.strategy) if self.strategy else "Default"),
            "explanation": self.explanation,
            "reason": self.reason,
            "is_crisis": self.is_crisis,
            "bypassed": self.bypassed,
            "mood_before": self.mood_before,
        }

    @classmethod
    def fallback(cls, reason: str = "Personalization unavailable") -> "StrategyDecision":
        return cls(
            strategy=None,
            instruction="",
            is_crisis=False,
            bypassed=True,
            reason=reason,
            explanation=(
                "MindMate used its default supportive style because "
                "personalization was unavailable for this turn."
            ),
            label="Default",
        )


@dataclass
class PanelData:
    user_id: str
    total_scored: int
    arms: Dict[str, Dict[str, Any]]
    disclaimer: str = DISCLAIMER
    positive_associations: Dict[str, str] = field(default_factory=dict)
    twin: Dict[str, Any] = field(default_factory=dict)


class AdaptiveInterventionEngine:
    """Per-user adaptive strategy selector with SQLite memory."""

    def __init__(
        self,
        db_path: str = DEFAULT_DB_PATH,
        user_id: str = DEFAULT_USER_ID,
        rng=None,
        store: Optional[PersonalizationStore] = None,
        *,
        enable_twin: bool = True,
        async_updates: bool = False,
    ) -> None:
        self.user_id = user_id or DEFAULT_USER_ID
        self.store = store or PersonalizationStore(db_path)
        self.bandit = ThompsonBandit(rng=rng)
        self.enable_twin = bool(enable_twin)
        self.async_updates = bool(async_updates)
        self.twin = TwinBackend() if self.enable_twin else None
        self._twin_lock = threading.RLock()
        self._update_executor = ThreadPoolExecutor(max_workers=1) if self.async_updates else None
        self._update_futures: List[Future] = []
        self._last_twin_context: Optional[TwinTurnContext] = None
        self._reload_bandit()
        self._restore_twin()

    def _restore_twin(self) -> None:
        if self.twin is None:
            return
        try:
            for event in reversed(self.store.load_twin_events(self.user_id, limit=200)):
                payload = event.get("payload") or {}
                snapshot = payload.get("snapshot") if isinstance(payload, dict) else None
                if snapshot:
                    self.twin = TwinBackend.from_snapshot(snapshot)
                    return
        except Exception:
            return

    def _reload_bandit(self) -> None:
        rows = self.store.load_stats(self.user_id)
        self.bandit.load(rows)

    def begin_turn(
        self,
        user_message: str,
        retrieval_hint: Optional[str] = None,
        life_context: Optional[Dict[str, Any]] = None,
    ) -> StrategyDecision:
        """Close the previous pending turn (if any) and pick a strategy.

        Crisis / self-harm messages skip the bandit entirely.
        On any internal error, return a fallback decision so RAG still runs.
        """
        try:
            return self._begin_turn(user_message, retrieval_hint=retrieval_hint, life_context=life_context)
        except Exception as exc:  # pragma: no cover - defensive
            return StrategyDecision.fallback(reason=f"Personalization error: {exc}")

    def _begin_twin_context(
        self,
        user_message: str,
        retrieval_hint: Optional[str],
        life_context: Optional[Dict[str, Any]] = None,
    ) -> Optional[TwinTurnContext]:
        if self.twin is None:
            return None
        try:
            with self._twin_lock:
                context = self.twin.begin_turn(
                    user_message,
                    retrieval_hint=retrieval_hint,
                    life_context=life_context,
                )
                self._last_twin_context = context
                return context
        except Exception:
            # The legacy Thompson path remains authoritative if the Twin fails.
            return None

    def _twin_update_sync(self, strategy: str, before: Any, after: Any) -> None:
        if self.twin is None:
            return
        try:
            with self._twin_lock:
                reward = self.twin.observe_outcome(strategy, before, after)
                self.store.record_twin_event(
                    self.user_id,
                    "outcome",
                    {
                        "strategy": strategy,
                        "reward": reward,
                        "snapshot": self.twin.snapshot(),
                    },
                )
        except Exception:
            return

    def _submit_twin_update(self, strategy: str, before: Any, after: Any) -> None:
        if self._update_executor is None:
            self._twin_update_sync(strategy, before, after)
            return
        future = self._update_executor.submit(self._twin_update_sync, strategy, before, after)
        self._update_futures.append(future)

    def flush_twin_updates(self) -> None:
        """Wait for queued local updates; useful for tests and deterministic replay."""
        futures, self._update_futures = self._update_futures, []
        for future in futures:
            try:
                future.result()
            except Exception:
                continue

    def close(self) -> None:
        self.flush_twin_updates()
        if self._update_executor is not None:
            self._update_executor.shutdown(wait=True)
            self._update_executor = None

    def twin_events(self, limit: int = 200) -> List[Dict[str, Any]]:
        try:
            self.flush_twin_updates()
            return self.store.load_twin_events(self.user_id, limit=limit)
        except Exception:
            return []

    def twin_snapshot(self) -> Dict[str, Any]:
        if self.twin is None:
            return {}
        try:
            with self._twin_lock:
                return self.twin.snapshot()
        except Exception:
            return {}

    def invalidate_life_context(self) -> None:
        try:
            if self.twin is not None:
                with self._twin_lock:
                    self.twin.invalidate_life_context()
                    self.store.record_twin_event(self.user_id, "life_context_invalidated", {"reason": "memory_changed", "snapshot": self.twin.snapshot()})
        except Exception:
            return

    def validate_response(self, response_text: str, decision: Optional[StrategyDecision]) -> Dict[str, Any]:
        """Validate style fidelity without weakening the separate safety path."""

        if self.twin is None:
            return {}
        try:
            strategy = None if decision is None or decision.is_crisis else decision.strategy
            return self.twin.validate_response(
                response_text,
                strategy,
                crisis=bool(decision and decision.is_crisis),
            ).as_dict()
        except Exception:
            return {}

    def _begin_turn(
        self,
        user_message: str,
        retrieval_hint: Optional[str] = None,
        life_context: Optional[Dict[str, Any]] = None,
    ) -> StrategyDecision:
        self._reload_bandit()
        crisis = is_crisis_message(user_message)
        followup_mood = mood_mod.estimate_mood(user_message)
        twin_context = self._begin_twin_context(user_message, retrieval_hint, life_context)

        pending = self.store.get_pending(self.user_id)
        if pending:
            try:
                # Do not credit/penalize a strategy for a subsequent crisis message.
                strategy = str(pending.get("strategy") or "")
                if (not crisis) and strategy in self.bandit.arms:
                    before = float(pending["mood_before"])
                    delta = mood_mod.mood_delta(before, followup_mood)
                    arm = self.bandit.update(strategy, delta)
                    self.store.save_arm(
                        self.user_id,
                        strategy,
                        arm.alpha,
                        arm.beta,
                        arm.n,
                        arm.n_positive,
                        arm.sum_delta,
                    )
                    self.store.record_interaction(
                        user_id=self.user_id,
                        strategy=strategy,
                        mood_before=before,
                        mood_after=followup_mood,
                        mood_delta=delta,
                        reward=reward_from_delta(delta),
                        was_crisis=False,
                    )
                    raw_before = pending.get("twin_payload")
                    try:
                        before_payload: Any = json.loads(raw_before) if raw_before else None
                    except (TypeError, ValueError):
                        before_payload = None
                    if before_payload is None:
                        before_payload = {
                            "mood": before,
                            "stress": max(0.0, min(1.0, 0.5 - 0.45 * before)),
                            "engagement": 0.5,
                            "crisis": False,
                        }
                    after_payload: Any = (
                        twin_context.perception.as_dict()
                        if twin_context is not None
                        else {
                            "mood": followup_mood,
                            "stress": max(0.0, min(1.0, 0.5 - 0.45 * followup_mood)),
                            "engagement": 0.5,
                            "crisis": crisis,
                        }
                    )
                    self._submit_twin_update(strategy, before_payload, after_payload)
            finally:
                # Always drop the pending row so a bad strategy cannot wedge the engine.
                self.store.clear_pending(self.user_id)

        if crisis:
            self.store.record_interaction(
                user_id=self.user_id,
                strategy="safety",
                mood_before=followup_mood,
                mood_after=None,
                mood_delta=None,
                reward=None,
                was_crisis=True,
            )
            return StrategyDecision(
                strategy=None,
                instruction="",
                is_crisis=True,
                bypassed=True,
                reason="safety_override",
                explanation=SAFETY_WHY,
                mood_before=followup_mood,
                label="Safety override",
                extra={
                    "safety_reply": SAFETY_REPLY,
                    "twin": twin_context.as_dict() if twin_context else {},
                },
            )

        hint = retrieval_hint if retrieval_hint in STRATEGY_IDS else None
        if twin_context is not None and twin_context.preferred_strategy in STRATEGY_IDS:
            hint = twin_context.preferred_strategy
        strategy = self.bandit.select(prefer=hint)
        if strategy not in STRATEGY_IDS:
            strategy = DEFAULT_STRATEGY
        return StrategyDecision(
            strategy=strategy,
            instruction=instruction_for(strategy),
            is_crisis=False,
            bypassed=False,
            reason="thompson_sampling",
            explanation=why_for(strategy),
            mood_before=followup_mood,
            label=label_for(strategy),
            extra={"twin": twin_context.as_dict() if twin_context else {}},
        )

    def complete_turn(self, decision: StrategyDecision) -> None:
        """Remember the delivered strategy so the next user message can score it."""
        try:
            if decision is None or decision.bypassed or not decision.strategy:
                return
            if decision.mood_before is None:
                return
            twin_meta = (decision.extra or {}).get("twin") or {}
            self.store.set_pending(
                self.user_id,
                decision.strategy,
                float(decision.mood_before),
                twin_payload=json.dumps(
                    twin_meta.get("perception") or {
                        "mood": float(decision.mood_before),
                        "stress": max(0.0, min(1.0, 0.5 - 0.45 * float(decision.mood_before))),
                        "engagement": 0.5,
                        "crisis": False,
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ),
                twin_snapshot=json.dumps(self.twin_snapshot(), sort_keys=True, separators=(",", ":")),
            )
            self.store.record_twin_event(
                self.user_id,
                "decision",
                {
                    "strategy": decision.strategy,
                    "mood_before": decision.mood_before,
                    "meta": decision.to_meta(),
                    "twin": twin_meta,
                    "snapshot": self.twin_snapshot(),
                },
            )
        except Exception:
            # Persistence failure must not break the chatbot.
            return

    def abandon_pending(self) -> None:
        """Drop an in-flight turn without scoring it (e.g. new conversation)."""
        try:
            self.store.clear_pending(self.user_id)
        except Exception:
            return

    def apply_feedback(self, strategy: Optional[str], helpful: bool) -> None:
        """Explicit thumbs-up / thumbs-down for a delivered strategy."""
        try:
            if not strategy:
                return
            self._reload_bandit()
            if strategy not in self.bandit.arms:
                return
            delta = 0.3 if helpful else -0.2
            arm = self.bandit.update(strategy, delta)
            self.store.save_arm(
                self.user_id,
                strategy,
                arm.alpha,
                arm.beta,
                arm.n,
                arm.n_positive,
                arm.sum_delta,
            )
        except Exception:
            return

    def log_user_mood(self, text: str, strategy: Optional[str] = None) -> float:
        """Persist a per-message mood estimate so the graph survives refresh."""
        score = mood_mod.estimate_mood(text)
        try:
            self.store.record_mood_sample(
                self.user_id,
                score,
                snippet=str(text or ""),
                strategy=strategy,
            )
        except Exception:
            pass
        return float(score)

    def mood_history(self, limit: int = 24) -> List[Dict[str, Any]]:
        """Chronological mood points for charts. Falls back to scored turns."""
        try:
            samples = self.store.load_mood_samples(self.user_id, limit=limit)
        except Exception:
            samples = []
        if samples:
            return samples
        try:
            events = self.store.load_interactions(self.user_id, limit=limit)
        except Exception:
            return []
        points: List[Dict[str, Any]] = []
        for event in events:
            if event.get("mood_before") is not None:
                points.append(
                    {
                        "score": float(event["mood_before"]),
                        "snippet": "",
                        "strategy": event.get("strategy"),
                        "created_at": event.get("created_at"),
                    }
                )
            if event.get("mood_after") is not None:
                points.append(
                    {
                        "score": float(event["mood_after"]),
                        "snippet": "",
                        "strategy": event.get("strategy"),
                        "created_at": event.get("created_at"),
                    }
                )
        return points[-max(1, int(limit)):]

    def journey_events(self, limit: int = 16) -> List[Dict[str, Any]]:
        try:
            return self.store.load_interactions(self.user_id, limit=limit)
        except Exception:
            return []

    def reset(self) -> None:
        self.flush_twin_updates()
        self.store.reset_user(self.user_id)
        self.bandit = ThompsonBandit(rng=self.bandit.rng)
        if self.enable_twin:
            self.twin = TwinBackend()
            self._last_twin_context = None
        self._reload_bandit()

    def get_panel_data(self) -> PanelData:
        try:
            self._reload_bandit()
            arms = {sid: arm.as_dict() for sid, arm in self.bandit.snapshot().items()}
            for sid, payload in arms.items():
                payload["label"] = label_for(sid)
                payload["short"] = STRATEGIES.get(sid, {}).get("short", "")
            positive: Dict[str, str] = {}
            for sid, payload in arms.items():
                n = int(payload.get("n") or 0)
                mean_delta = float(payload.get("mean_delta") or 0.0)
                if n >= 2 and mean_delta > 0:
                    conf = float(payload.get("confidence") or 0.0)
                    if conf < 0.35:
                        strength = "early signal"
                    else:
                        strength = "more consistent association"
                    positive[sid] = (
                        f"{label_for(sid)}: follow-up mood estimates were higher "
                        f"on average (mean Δ {mean_delta:+.2f}, {strength}). "
                        "This is an association, not a clinical conclusion."
                    )
            return PanelData(
                user_id=self.user_id,
                total_scored=self.store.interaction_count(self.user_id),
                arms=arms,
                disclaimer=DISCLAIMER,
                positive_associations=positive,
                twin=self._panel_twin_data(),
            )
        except Exception:
            return PanelData(
                user_id=self.user_id,
                total_scored=0,
                arms={},
                disclaimer=DISCLAIMER,
                positive_associations={},
                twin={},
            )

    def _panel_twin_data(self) -> Dict[str, Any]:
        if self.twin is None:
            return {}
        try:
            snapshot = self.twin_snapshot()
            state = snapshot.get("core", {}).get("state_filter", {})
            planner = snapshot.get("planner", {})
            mean = state.get("mean") or []
            covariance = state.get("covariance") or []
            diagonal = [
                float(covariance[index][index])
                for index in range(min(len(mean), len(covariance)))
                if index < len(covariance[index])
            ]
            uncertainty = [float(np.sqrt(max(value, 0.0))) for value in diagonal]
            return {
                "state_names": ["valence", "arousal", "stress", "energy"],
                "state_mean": [float(value) for value in mean],
                "uncertainty": uncertainty,
                "strategy_effectiveness": planner.get("posteriors") or {},
                "events": self.twin_events(limit=8),
                "last_context": (
                    self.twin.last_context.as_dict() if self.twin.last_context is not None else None
                ),
                "last_validation": (
                    self.twin.last_validation.as_dict() if self.twin.last_validation is not None else None
                ),
            }
        except Exception:
            return {}

    @property
    def safety_reply(self) -> str:
        return SAFETY_REPLY
