"""Read-only preview of the fused MindMate-v1 corpus.

Used by the Streamlit UI so visitors can see what the merged dataset
actually contains without loading the full 30k records into widgets.
"""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from functools import lru_cache
from typing import Any, Dict, List

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATASET_PATH = os.path.join(BASE_DIR, "data", "mindmate_v1.jsonl")

SOURCE_META: Dict[str, Dict[str, str]] = {
    "mentalchat16k": {
        "label": "MentalChat16K",
        "blurb": "Expert patient / therapist Q&A",
        "accent": "#8fbf9a",
    },
    "mental_health_conversations": {
        "label": "MH Conversations",
        "blurb": "Real counselling-style dialogues",
        "accent": "#e2b657",
    },
    "go_emotions": {
        "label": "GoEmotions",
        "blurb": "Emotion-labeled lines + supportive replies",
        "accent": "#e8c4b8",
    },
}

# Keep the public gallery gentle; the full corpus still feeds RAG.
_GALLERY_SKIP = (
    "sexual abuse",
    "sexually",
    "rape",
    "suicid",
    "self-harm",
    "self harm",
    "overdose",
    "kill myself",
    "incest",
    "porn",
    "std",
    "red light",
)


def _emotion_list(raw: Any) -> List[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        return [part.strip() for part in raw.split(",") if part.strip()]
    if isinstance(raw, (list, tuple)):
        return [str(item).strip() for item in raw if str(item).strip()]
    return [str(raw)]


def _clip(text: Any, limit: int = 280) -> str:
    blob = " ".join(str(text or "").split())
    if len(blob) <= limit:
        return blob
    return blob[: limit - 1].rstrip() + "…"


def _too_sensitive(text: str) -> bool:
    low = (text or "").lower()
    return any(token in low for token in _GALLERY_SKIP)


def _trim_record(rec: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": rec.get("id") or "",
        "source": rec.get("source") or "unknown",
        "doc_type": rec.get("doc_type") or "qa",
        "emotions": _emotion_list(rec.get("emotions")),
        "text": _clip(rec.get("text"), 320),
        "response": _clip(rec.get("response"), 320),
    }


@lru_cache(maxsize=4)
def load_corpus_preview(
    dataset_path: str = DEFAULT_DATASET_PATH,
    samples_per_source: int = 3,
) -> Dict[str, Any]:
    """Stream the JSONL once. Returns stats + a few gallery samples per source."""
    if not dataset_path or not os.path.isfile(dataset_path):
        return {
            "ok": False,
            "path": dataset_path,
            "n": 0,
            "sources": {},
            "doc_types": {},
            "emotions": [],
            "samples": {},
        }

    sources: Counter = Counter()
    doc_types: Counter = Counter()
    emotions: Counter = Counter()
    samples: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    with open(dataset_path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            src = str(rec.get("source") or "unknown")
            sources[src] += 1
            doc_types[str(rec.get("doc_type") or "unknown")] += 1
            for emotion in rec.get("emotions") or []:
                if emotion:
                    emotions[str(emotion)] += 1
            if len(samples[src]) < samples_per_source:
                text = str(rec.get("text") or "")
                reply = str(rec.get("response") or "")
                if (
                    text
                    and reply
                    and not _too_sensitive(text)
                    and not _too_sensitive(reply)
                ):
                    samples[src].append(_trim_record(rec))

    return {
        "ok": True,
        "path": dataset_path,
        "n": int(sum(sources.values())),
        "sources": dict(sources),
        "doc_types": dict(doc_types),
        "emotions": emotions.most_common(12),
        "samples": dict(samples),
    }


def source_label(source_id: str) -> str:
    meta = SOURCE_META.get(source_id)
    return meta["label"] if meta else source_id.replace("_", " ").title()


def empty_preview() -> Dict[str, Any]:
    return {
        "ok": False,
        "path": "",
        "n": 0,
        "sources": {},
        "doc_types": {},
        "emotions": [],
        "samples": {},
    }
