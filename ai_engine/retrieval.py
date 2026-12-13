"""Retrieve conversational examples from the fused MindMate-v1 store.

The LLM is only a synthesizer. This module decides *whether* dataset
examples are relevant enough to ground a turn.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Lower Chroma L2/cosine distance = closer match (measured on this store).
# Anxious-sleep ~0.51, loneliness ~0.75, greetings ~1.45, coding ~1.54.
DEFAULT_MAX_DISTANCE = float(os.getenv("MINDIMATE_MAX_DISTANCE") or 1.05)
DEFAULT_FETCH_K = 10
DEFAULT_KEEP_K = 4

_EMOTION_CUES: List[Tuple[str, Tuple[str, ...]]] = [
    ("anxiety", ("anxious", "anxiety", "panic", "panick", "worried", "worry", "nervous")),
    ("sadness", ("sad", "sadness", "cry", "tears", "depressed", "depression", "down")),
    ("loneliness", ("lonely", "loneliness", "alone", "isolated", "no one")),
    ("anger", ("angry", "anger", "furious", "mad", "frustrated", "rage")),
    ("overwhelm", ("overwhelm", "too much", "can't cope", "cannot cope", "swamped")),
    ("grief", ("grief", "grieving", "loss", "died", "passed away", "mourning")),
    ("shame", ("shame", "ashamed", "embarrassed", "humiliated")),
    ("numbness", ("numb", "empty", "nothing", "hollow")),
    ("hope", ("better", "hopeful", "relieved", "grateful")),
    ("confusion", ("confused", "don't know", "lost", "what do i")),
]

_INTENT_CUES: List[Tuple[str, Tuple[str, ...]]] = [
    ("sleep", ("sleep", "insomnia", "awake", "nightmare", "tired")),
    ("relationship", ("partner", "boyfriend", "girlfriend", "husband", "wife", "relationship", "argue", "fight")),
    ("work_school", ("work", "boss", "job", "school", "exam", "college", "deadline")),
    ("self_worth", ("worthless", "failure", "not enough", "hate myself")),
    ("advice", ("what should i", "how do i", "advice", "help me")),
    ("vent", ("i feel", "i'm so", "i am so", "it's been")),
]

_OFF_TOPIC = (
    "pytorch", "tensorflow", "javascript", "leetcode", "python code",
    "compile error", "github", "css", "html", "sql query", "programming",
)

_STRATEGY_CUES = {
    "grounding": ("breath", "breathe", "ground", "present moment", "feet on", "5-4-3-2-1", "inhale"),
    "validation": ("valid", "understandable", "makes sense", "you're allowed", "heard you"),
    "reframing": ("another way", "perspective", "reframe", "look at it", "maybe it's"),
    "psychoeducation": ("it's common", "anxiety is", "nervous system", "stress response", "brain"),
}


@dataclass
class TurnUnderstanding:
    emotion: str
    emotions: List[str]
    intent: str
    topic: str
    off_topic: bool
    search_query: str


@dataclass
class RetrievedExample:
    text: str
    source: str
    doc_type: str
    emotions: str
    record_id: str
    distance: float


@dataclass
class RetrievalBundle:
    understanding: TurnUnderstanding
    examples: List[RetrievedExample] = field(default_factory=list)
    used_dataset: bool = False
    strategy_hint: Optional[str] = None
    max_distance: float = DEFAULT_MAX_DISTANCE


def understand_turn(
    question: str,
    history_pairs: Sequence[Tuple[str, str]] = (),
) -> TurnUnderstanding:
    blob = f"{question} " + " ".join(user for user, _ in list(history_pairs)[-2:])
    low = blob.lower()
    emotions = [name for name, cues in _EMOTION_CUES if any(c in low for c in cues)]
    intent = "vent"
    for name, cues in _INTENT_CUES:
        if any(c in low for c in cues):
            intent = name
            break
    off_topic = any(tok in low for tok in _OFF_TOPIC) and not emotions
    emotion = emotions[0] if emotions else "unspecified"
    topic = intent if intent != "vent" else (emotion if emotion != "unspecified" else "general")
    recent = " ".join(user for user, _ in list(history_pairs)[-2:] if user.strip())
    query_parts = [question.strip()]
    if emotions:
        query_parts.append("emotions: " + ", ".join(emotions[:3]))
    if intent and intent != "vent":
        query_parts.append("topic: " + intent)
    if recent and recent.strip().lower() not in question.strip().lower():
        query_parts.append("earlier: " + recent[:240])
    return TurnUnderstanding(
        emotion=emotion,
        emotions=emotions,
        intent=intent,
        topic=topic,
        off_topic=off_topic,
        search_query=" | ".join(query_parts),
    )


def _is_complete_example(text: str) -> bool:
    low = (text or "").lower()
    return (
        "user:" in low
        or "someone expressing" in low
        or "supportive response:" in low
        or "helpful acknowledgment:" in low
    )


def diversify_hits(
    hits: Sequence[RetrievedExample],
    keep: int = DEFAULT_KEEP_K,
) -> List[RetrievedExample]:
    chosen: List[RetrievedExample] = []
    seen_ids = set()
    seen_sources = set()
    # First pass: best hit from each fused source.
    for hit in hits:
        rid = hit.record_id or hit.text[:80]
        if rid in seen_ids or hit.source in seen_sources:
            continue
        chosen.append(hit)
        seen_ids.add(rid)
        seen_sources.add(hit.source)
        if len(chosen) >= keep:
            return chosen
    for hit in hits:
        rid = hit.record_id or hit.text[:80]
        if rid in seen_ids:
            continue
        chosen.append(hit)
        seen_ids.add(rid)
        if len(chosen) >= keep:
            break
    return chosen


def infer_strategy_hint(examples: Sequence[RetrievedExample]) -> Optional[str]:
    blob = " ".join(ex.text.lower() for ex in examples[:4])
    if not blob.strip():
        return None
    scores = {sid: sum(1 for cue in cues if cue in blob) for sid, cues in _STRATEGY_CUES.items()}
    best = max(scores, key=lambda k: scores[k])
    if scores[best] <= 0:
        return None
    return best


def retrieve_examples(
    vector_store: Any,
    question: str,
    history_pairs: Sequence[Tuple[str, str]] = (),
    k: int = DEFAULT_FETCH_K,
    keep: int = DEFAULT_KEEP_K,
    max_distance: float = DEFAULT_MAX_DISTANCE,
) -> RetrievalBundle:
    understanding = understand_turn(question, history_pairs)
    if understanding.off_topic:
        return RetrievalBundle(understanding=understanding, used_dataset=False)

    raw: List[Tuple[Any, float]] = []
    try:
        raw = list(vector_store.similarity_search_with_score(understanding.search_query, k=k))
    except Exception:
        try:
            docs = vector_store.similarity_search(understanding.search_query, k=k)
            raw = [(d, 0.0) for d in docs]
        except Exception:
            raw = []

    hits: List[RetrievedExample] = []
    for doc, distance in raw:
        try:
            dist = float(distance)
        except (TypeError, ValueError):
            dist = 99.0
        text = str(getattr(doc, "page_content", "") or "")
        if not text.strip() or not _is_complete_example(text):
            continue
        if dist > max_distance:
            continue
        meta = getattr(doc, "metadata", None) or {}
        hits.append(
            RetrievedExample(
                text=text,
                source=str(meta.get("source") or "unknown"),
                doc_type=str(meta.get("doc_type") or ""),
                emotions=str(meta.get("emotions") or ""),
                record_id=str(meta.get("record_id") or ""),
                distance=dist,
            )
        )
    hits.sort(key=lambda h: h.distance)
    kept = diversify_hits(hits, keep=keep)
    return RetrievalBundle(
        understanding=understanding,
        examples=kept,
        used_dataset=bool(kept),
        strategy_hint=infer_strategy_hint(kept) if kept else None,
        max_distance=max_distance,
    )


def format_examples(bundle: RetrievalBundle) -> str:
    if not bundle.used_dataset or not bundle.examples:
        return (
            "[none passed the relevance threshold — do not invent dataset facts; "
            "acknowledge uncertainty and stay with the conversation only]"
        )
    blocks = []
    for i, ex in enumerate(bundle.examples, 1):
        snippet = ex.text.strip()
        if len(snippet) > 900:
            snippet = snippet[:897] + "…"
        blocks.append(
            f"Example {i} (source={ex.source}, type={ex.doc_type}, "
            f"emotions={ex.emotions or 'n/a'}, distance={ex.distance:.3f}):\n{snippet}"
        )
    return "\n\n".join(blocks)


def format_history(pairs: Sequence[Tuple[str, str]], limit: int = 8) -> str:
    if not pairs:
        return "[none yet]"
    lines = []
    for user, ai in list(pairs)[-limit:]:
        lines.append(f"User: {user}")
        lines.append(f"MindMate: {ai}")
    return "\n".join(lines)
