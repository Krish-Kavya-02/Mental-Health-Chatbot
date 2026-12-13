"""Local, uncertainty-aware perception for the Digital Therapeutic Twin.

The default implementation is deliberately small and auditable.  It uses the
existing mood and crisis heuristics rather than downloading a model at import
time.  ``MiniLMPerceptionTrainer`` is an optional escape hatch for experiments
with a *local* transformers checkpoint and a local JSON/JSONL/CSV data file.
"""

from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .mood import estimate_mood
from .safety import is_crisis_message
from .strategies import STRATEGY_IDS


_TOKENS = re.compile(r"[a-z0-9']+")

_EMOTION_WORDS: Mapping[str, Tuple[str, ...]] = {
    "sadness": ("sad", "unhappy", "miserable", "depressed", "empty", "lonely", "crying"),
    "anxiety": ("anxious", "anxiety", "worried", "worry", "panic", "scared", "afraid", "nervous"),
    "anger": ("angry", "furious", "frustrated", "irritable", "hate", "mad"),
    "fear": ("fear", "terrified", "dread", "unsafe", "threatened"),
    "joy": ("happy", "glad", "great", "joy", "excited", "relieved", "hopeful"),
    "calm": ("calm", "peaceful", "safe", "relaxed", "okay", "fine"),
}

_STRATEGY_CUES: Mapping[str, Tuple[str, ...]] = {
    "validation": ("understand", "makes sense", "valid", "heard", "with you", "normal", "not alone"),
    "reframing": ("another way", "perspective", "might mean", "could be", "reframe", "however"),
    "grounding": ("breath", "breathe", "feet", "floor", "see", "notice", "present", "ground"),
    "psychoeducation": ("stress", "nervous system", "emotion", "often", "generally", "information", "response"),
}


def _sigmoid(value: float) -> float:
    value = max(-40.0, min(40.0, float(value)))
    return 1.0 / (1.0 + math.exp(-value))


def _softmax(logits: Sequence[float], temperature: float = 1.0) -> np.ndarray:
    values = np.asarray(logits, dtype=float) / max(float(temperature), 1e-6)
    values -= np.max(values)
    probabilities = np.exp(values)
    return probabilities / np.sum(probabilities)


class TemperatureScaler:
    """Temperature scaling for multiclass logits.

    Fitting is a tiny grid search over positive temperatures, which keeps this
    utility dependency-free and deterministic.  It does not alter class order.
    """

    def __init__(self, temperature: float = 1.0) -> None:
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be positive and finite")
        self.temperature = float(temperature)

    def transform_logits(self, logits: Sequence[Sequence[float]]) -> np.ndarray:
        values = np.asarray(logits, dtype=float)
        if values.ndim == 1:
            values = values.reshape(1, -1)
        if values.ndim != 2 or values.shape[1] == 0 or not np.all(np.isfinite(values)):
            raise ValueError("logits must be a finite 1-D or 2-D array")
        scaled = values / self.temperature
        scaled -= np.max(scaled, axis=1, keepdims=True)
        probabilities = np.exp(scaled)
        return probabilities / np.sum(probabilities, axis=1, keepdims=True)

    def transform(self, logits: Sequence[Sequence[float]]) -> np.ndarray:
        return self.transform_logits(logits)

    predict_proba = transform_logits

    def fit(self, logits: Sequence[Sequence[float]], labels: Sequence[int]) -> "TemperatureScaler":
        values = np.asarray(logits, dtype=float)
        targets = np.asarray(labels, dtype=int)
        if values.ndim != 2 or len(targets) != len(values) or len(values) == 0:
            raise ValueError("logits must be a non-empty 2-D array matching labels")
        if np.any(targets < 0) or np.any(targets >= values.shape[1]):
            raise ValueError("labels must index columns in logits")
        candidates = np.geomspace(0.05, 10.0, 161)
        losses = []
        for temperature in candidates:
            probabilities = _softmax_rows(values, float(temperature))
            losses.append(-float(np.mean(np.log(np.maximum(probabilities[np.arange(len(targets)), targets], 1e-12)))))
        self.temperature = float(candidates[int(np.argmin(losses))])
        return self


def _softmax_rows(values: np.ndarray, temperature: float) -> np.ndarray:
    scaled = values / max(float(temperature), 1e-6)
    scaled -= np.max(scaled, axis=1, keepdims=True)
    result = np.exp(scaled)
    return result / np.sum(result, axis=1, keepdims=True)


@dataclass(frozen=True)
class StrategyFidelity:
    """A transparent classification of how closely text follows a strategy."""

    strategy_id: str
    score: float
    label: str
    evidence: Tuple[str, ...] = ()


def classify_strategy_fidelity(text: str, strategy_id: Optional[str] = None) -> StrategyFidelity:
    """Classify response text against the existing strategy IDs.

    If ``strategy_id`` is supplied, its fidelity is scored.  Otherwise the
    highest-scoring strategy is returned.  The result is a style classification,
    never a clinical or safety judgment.
    """

    requested = strategy_id
    if requested is not None and requested not in STRATEGY_IDS:
        raise ValueError(f"unknown strategy: {requested}")
    blob = str(text or "").lower()
    scores: Dict[str, float] = {}
    evidence: Dict[str, Tuple[str, ...]] = {}
    for sid in STRATEGY_IDS:
        hits = tuple(cue for cue in _STRATEGY_CUES[sid] if cue in blob)
        # A short response with no cue should not be overconfident.
        scores[sid] = min(1.0, len(hits) / 3.0)
        evidence[sid] = hits
    chosen = requested or max(STRATEGY_IDS, key=lambda sid: (scores[sid], -STRATEGY_IDS.index(sid)))
    score = scores[chosen]
    label = "high" if score >= 0.67 else "moderate" if score >= 0.34 else "low"
    return StrategyFidelity(chosen, round(float(score), 4), label, evidence[chosen])


@dataclass(frozen=True)
class PerceptionObservation:
    """Observation emitted by the local perception interface."""

    emotion: str
    stress: float
    mood: float
    engagement: float
    uncertainty: Mapping[str, float]
    emotion_probabilities: Mapping[str, float] = field(default_factory=dict)
    crisis: bool = False
    strategy_fidelity: Optional[StrategyFidelity] = None
    text: str = ""

    def __post_init__(self) -> None:
        for name in ("stress", "engagement"):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if not -1.0 <= float(self.mood) <= 1.0:
            raise ValueError("mood must be in [-1, 1]")
        for value in self.uncertainty.values():
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError("uncertainty values must be in [0, 1]")

    @property
    def mood_uncertainty(self) -> float:
        return float(self.uncertainty.get("mood", 1.0))

    @property
    def emotion_probs(self) -> Mapping[str, float]:
        return self.emotion_probabilities

    @property
    def uncertainty_score(self) -> float:
        values = [float(value) for value in self.uncertainty.values()]
        return float(np.mean(values)) if values else 1.0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "emotion": self.emotion,
            "stress": float(self.stress),
            "mood": float(self.mood),
            "engagement": float(self.engagement),
            "uncertainty": dict(self.uncertainty),
            "emotion_probabilities": dict(self.emotion_probabilities),
            "crisis": bool(self.crisis),
            "strategy_fidelity": self.strategy_fidelity.__dict__ if self.strategy_fidelity else None,
            "text": self.text,
        }

    to_dict = as_dict


class DeterministicPerception:
    """Default local perception implementation."""

    def __init__(self, calibrator: Optional[TemperatureScaler] = None) -> None:
        self.calibrator = calibrator or TemperatureScaler()

    def observe(
        self,
        text: str,
        *,
        response_text: Optional[str] = None,
        expected_strategy: Optional[str] = None,
    ) -> PerceptionObservation:
        blob = str(text or "").strip()
        tokens = _TOKENS.findall(blob.lower())
        crisis = is_crisis_message(blob)
        mood = estimate_mood(blob)
        stress = 0.5 - 0.45 * mood
        stress = min(1.0, max(0.0, stress))
        engagement = min(1.0, max(0.0, 0.25 + min(len(tokens), 40) / 40.0 * 0.55))
        if any(word in tokens for word in ("help", "talk", "please", "tell", "want")):
            engagement = min(1.0, engagement + 0.15)
        if crisis:
            stress, mood, engagement = 1.0, -0.95, max(engagement, 0.7)

        raw_scores = {emotion: 0.15 for emotion in _EMOTION_WORDS}
        for emotion, words in _EMOTION_WORDS.items():
            raw_scores[emotion] += sum(token in words for token in tokens)
        if mood < -0.35:
            raw_scores["sadness"] += 0.8
        if stress > 0.7:
            raw_scores["anxiety"] += 0.6
        if mood > 0.35:
            raw_scores["joy"] += 0.8
        probabilities = _softmax(list(raw_scores.values()), self.calibrator.temperature)
        emotion_names = list(raw_scores)
        emotion_probabilities = {name: round(float(probabilities[i]), 6) for i, name in enumerate(emotion_names)}
        emotion = max(emotion_names, key=lambda name: emotion_probabilities[name])
        max_probability = max(emotion_probabilities.values())
        uncertainty = {
            "emotion": round(1.0 - max_probability, 6),
            "stress": round(min(1.0, 0.7 if not tokens else 0.25 + 0.45 / max(1.0, len(tokens) ** 0.5)), 6),
            "mood": round(min(1.0, 0.65 if not tokens else 0.2 + 0.35 / max(1.0, len(tokens) ** 0.5)), 6),
            "engagement": round(min(1.0, 0.7 if not tokens else 0.3 / max(1.0, len(tokens) ** 0.5)), 6),
        }
        fidelity = classify_strategy_fidelity(response_text, expected_strategy) if response_text is not None else None
        return PerceptionObservation(
            emotion=emotion,
            stress=round(float(stress), 6),
            mood=round(float(mood), 6),
            engagement=round(float(engagement), 6),
            uncertainty=uncertainty,
            emotion_probabilities=emotion_probabilities,
            crisis=crisis,
            strategy_fidelity=fidelity,
            text=blob,
        )

    def calibrate(self, logits: Sequence[Sequence[float]], labels: Sequence[int]) -> "DeterministicPerception":
        """Fit the local temperature scaler on caller-supplied held-out logits."""
        self.calibrator.fit(logits, labels)
        return self

    classify_strategy_fidelity = staticmethod(classify_strategy_fidelity)

    predict = observe
    perceive = observe


PerceptionModel = DeterministicPerception
TwinPerception = DeterministicPerception
PerceptionEngine = DeterministicPerception
Observation = PerceptionObservation


class MiniLMPerceptionTrainer:
    """Optional local MiniLM fine-tuning helper.

    Dependencies are imported only by :meth:`train`, and both checkpoint and
    data paths must exist locally.  Dataset rows use ``text`` and either
    ``label`` or ``emotion`` fields.  This prevents an accidental network
    download in normal runtime or tests.
    """

    def __init__(self, model_path: str, data_path: str, output_dir: str) -> None:
        self.model_path = Path(model_path)
        self.data_path = Path(data_path)
        self.output_dir = Path(output_dir)
        if not self.model_path.exists() or not self.data_path.exists():
            raise FileNotFoundError("model_path and data_path must point to local files/directories")

    def _rows(self) -> List[Dict[str, Any]]:
        suffix = self.data_path.suffix.lower()
        if suffix == ".jsonl":
            return [json.loads(line) for line in self.data_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if suffix == ".json":
            value = json.loads(self.data_path.read_text(encoding="utf-8"))
            return value if isinstance(value, list) else value.get("data", [])
        if suffix == ".csv":
            with self.data_path.open(newline="", encoding="utf-8") as handle:
                return list(csv.DictReader(handle))
        raise ValueError("data_path must be .json, .jsonl, or .csv")

    def train(self, *, epochs: int = 1, batch_size: int = 8, max_length: int = 128) -> Any:
        if epochs < 1 or batch_size < 1:
            raise ValueError("epochs and batch_size must be positive")
        try:
            from transformers import (  # type: ignore
                AutoModelForSequenceClassification,
                AutoTokenizer,
                DataCollatorWithPadding,
                Trainer,
                TrainingArguments,
            )
            import torch  # noqa: F401  # type: ignore
            from datasets import Dataset  # type: ignore
        except ImportError as exc:  # pragma: no cover - optional path
            raise RuntimeError("local MiniLM training requires transformers, torch, and datasets") from exc
        rows = self._rows()
        if not rows:
            raise ValueError("training data is empty")
        labels = sorted({str(row.get("label", row.get("emotion", "neutral"))) for row in rows})
        label_to_id = {label: index for index, label in enumerate(labels)}
        records = [{"text": str(row.get("text", "")), "labels": label_to_id[str(row.get("label", row.get("emotion", "neutral")))]} for row in rows]
        dataset = Dataset.from_list(records)
        tokenizer = AutoTokenizer.from_pretrained(str(self.model_path), local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            str(self.model_path), num_labels=len(labels), local_files_only=True
        )
        dataset = dataset.map(lambda row: tokenizer(row["text"], truncation=True, max_length=max_length), batched=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        args = TrainingArguments(
            output_dir=str(self.output_dir), num_train_epochs=epochs,
            per_device_train_batch_size=batch_size, save_strategy="no",
            report_to=[], seed=0, learning_rate=2e-5,
        )
        trainer = Trainer(model=model, args=args, train_dataset=dataset, tokenizer=tokenizer, data_collator=DataCollatorWithPadding(tokenizer))
        trainer.train()
        trainer.save_model(str(self.output_dir))
        tokenizer.save_pretrained(str(self.output_dir))
        return {"model": model, "tokenizer": tokenizer, "labels": labels, "trainer": trainer}


MiniLMFineTuner = MiniLMPerceptionTrainer


def calibrate_temperature(logits: Sequence[Sequence[float]], labels: Sequence[int]) -> TemperatureScaler:
    """Convenience wrapper returning a fitted temperature scaler."""
    return TemperatureScaler().fit(logits, labels)


__all__ = [
    "DeterministicPerception", "MiniLMFineTuner", "MiniLMPerceptionTrainer", "Observation", "PerceptionEngine", "PerceptionModel",
    "PerceptionObservation", "StrategyFidelity", "TemperatureScaler", "TwinPerception",
    "calibrate_temperature", "classify_strategy_fidelity",
]
