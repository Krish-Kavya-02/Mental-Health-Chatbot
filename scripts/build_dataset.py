"""
build_mindmate_dataset.py
=========================
Build the combined MindMate-v1 dataset by fusing THREE Hugging Face sources
into a single unified corpus for the MindMate RAG pipeline:

1. ShenLab/MentalChat16K
2. NickyNicky/nlp-mental-health-conversations
3. google-research-datasets/go_emotions

Usage
-----
    python scripts/build_dataset.py
    python scripts/build_dataset.py --output-dir ai_engine/data --force
    python scripts/build_dataset.py --max-go 5000
    python scripts/build_dataset.py --keep-all-go
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sys
from collections import Counter
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

try:
    from datasets import load_dataset
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "The 'datasets' library is required. Install it with:\n"
        "    pip install datasets"
    ) from exc


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MENTALCHAT16K_REPO = "ShenLab/MentalChat16K"
MH_CONVERSATIONS_REPO = "NickyNicky/nlp-mental-health-conversations"
GO_EMOTIONS_REPO = "google-research-datasets/go_emotions"
GO_EMOTIONS_FALLBACKS = (
    "google-research-datasets/go_emotions",
    "go_emotions",
)

DATASET_NAME = "mindmate_v1"

Record = Dict[str, Any]

GO_EMOTIONS_LABELS: List[str] = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval",
    "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
    "joy", "love", "nervousness", "optimism", "pride", "realization",
    "relief", "remorse", "sadness", "surprise", "neutral",
]

GO_EMOTION_INDEX = {name: i for i, name in enumerate(GO_EMOTIONS_LABELS)}

MENTAL_HEALTH_EMOTIONS: List[str] = [
    "grief", "sadness", "fear", "nervousness", "remorse", "disappointment",
    "anger", "disgust", "embarrassment", "annoyance", "confusion",
    "surprise",
]
MENTAL_HEALTH_EMOTION_SET = set(MENTAL_HEALTH_EMOTIONS)

MH_KEYWORDS: List[str] = [
    "depress", "anxious", "anxiety", "panic", "lonely", "loneliness",
    "suicid", "self-harm", "self harm", "therap", "counsel",
    "mental health", "bipolar", "ptsd", "trauma", "grief", "grieving",
    "stress", "stressful", "overwhelm", "hopeless", "worthless",
    "medication", "antidepressant", "meds", "burnout", "insomnia",
    "cant sleep", "can't sleep", "cry", "crying", "empty inside",
]

EMOTION_ACKNOWLEDGMENTS: Dict[str, str] = {
    "grief": (
        "I'm so sorry for your loss. Grief can feel overwhelming, and it's "
        "okay to take it one moment at a time. Would you like to talk about "
        "the person or what you're feeling right now?"
    ),
    "sadness": (
        "It sounds like you're carrying a lot of sadness right now, and that "
        "is completely valid. You don't have to go through this alone -- I'm "
        "here to listen whenever you're ready to share more."
    ),
    "fear": (
        "What you're feeling sounds genuinely frightening, and your fear "
        "makes sense. Let's slow down together -- what feels scariest right "
        "now?"
    ),
    "nervousness": (
        "It's completely natural to feel nervous about things that matter to "
        "you. Let's break it down together -- what part is making you most "
        "anxious?"
    ),
    "remorse": (
        "It sounds like something has been weighing on your conscience. "
        "Feeling remorse shows you care, and that matters. Would you like to "
        "talk through what happened?"
    ),
    "disappointment": (
        "That sounds really disappointing, and it's okay to feel let down "
        "when things don't go the way you hoped. Your feelings are valid."
    ),
    "anger": (
        "It sounds like you're really angry, and those feelings deserve to "
        "be heard. Anger often points to something that matters deeply to "
        "you -- would you like to explore what that is?"
    ),
    "disgust": (
        "That sounds like a really uncomfortable experience. It's okay to "
        "feel put off by it -- would you like to talk about what happened?"
    ),
    "embarrassment": (
        "That sounds embarrassing, and I want you to know everyone has "
        "moments like this. Be as kind to yourself as you'd be to a friend "
        "in the same situation."
    ),
    "annoyance": (
        "That sounds genuinely frustrating. It's okay to be annoyed when "
        "things feel unfair or repetitive. What's been getting to you most?"
    ),
    "confusion": (
        "It sounds like things feel confusing and unclear right now. You "
        "don't have to figure it all out at once -- let's untangle it "
        "together."
    ),
    "surprise": (
        "That sounds like it caught you off guard. Sudden surprises can be "
        "a lot to process -- how are you feeling about it now?"
    ),
}

DEFAULT_ACKNOWLEDGMENT = (
    "Thank you for sharing that with me. Whatever you're feeling right now "
    "is valid, and I'm here to listen and support you."
)

RANDOM_SEED = 42


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _as_mapping(row: Any) -> Mapping[str, Any]:
    """Normalize a Hugging Face row (dict, LazyRow, pandas-like) to a mapping."""
    if isinstance(row, Mapping):
        return row
    if hasattr(row, "keys") and hasattr(row, "__getitem__"):
        return {str(k): row[k] for k in row.keys()}
    if hasattr(row, "to_dict"):
        data = row.to_dict()
        if isinstance(data, Mapping):
            return data
    raise TypeError(f"Unsupported dataset row type: {type(row)!r}")


def _row_get(row: Any, *keys: str, default: Any = None) -> Any:
    """Return the first non-empty value among possible column names."""
    mapping = _as_mapping(row)
    lower_map = {str(k).lower(): k for k in mapping.keys()}
    for key in keys:
        if key in mapping:
            value = mapping[key]
        elif key.lower() in lower_map:
            value = mapping[lower_map[key.lower()]]
        else:
            continue
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        return value
    return default


def _clean_text(text: Any) -> str:
    """Basic normalization: collapse whitespace, strip."""
    if text is None:
        return ""
    return re.sub(r"\s+", " ", str(text)).strip()


def _is_mh_related(text: str, emotions: Sequence[str]) -> bool:
    """Heuristic relevance check: MH emotion label OR keyword match."""
    if MENTAL_HEALTH_EMOTION_SET.intersection(emotions):
        return True
    lowered = text.lower()
    return any(keyword in lowered for keyword in MH_KEYWORDS)


def _primary_emotion(emotions: Sequence[str]) -> Optional[str]:
    """Pick the most clinically relevant emotion from a multi-label set."""
    for emotion in MENTAL_HEALTH_EMOTIONS:
        if emotion in emotions:
            return emotion
    return emotions[0] if emotions else None


def _make_acknowledgment(emotions: Sequence[str]) -> str:
    """Build a templated supportive reply for a go_emotions comment."""
    primary = _primary_emotion(emotions)
    if primary is None:
        return DEFAULT_ACKNOWLEDGMENT
    return EMOTION_ACKNOWLEDGMENTS.get(primary, DEFAULT_ACKNOWLEDGMENT)


def _decode_emotions(raw_labels: Any) -> List[str]:
    """Decode go_emotions labels whether they are ints, numpy ints, or names."""
    if raw_labels is None:
        return []

    if isinstance(raw_labels, (str, bytes)):
        items: Iterable[Any] = [raw_labels]
    else:
        try:
            items = list(raw_labels)
        except TypeError:
            items = [raw_labels]

    emotions: List[str] = []
    seen = set()
    for item in items:
        name: Optional[str] = None
        if isinstance(item, str):
            candidate = item.strip().lower()
            if candidate in GO_EMOTION_INDEX:
                name = candidate
        else:
            try:
                idx = int(item)
            except (TypeError, ValueError):
                continue
            if 0 <= idx < len(GO_EMOTIONS_LABELS):
                name = GO_EMOTIONS_LABELS[idx]
        if name and name not in seen:
            seen.add(name)
            emotions.append(name)
    return emotions


def _load_hf_dataset(repo: str, fallbacks: Sequence[str] = ()) -> Any:
    """Load a Hugging Face dataset, trying fallback repo ids on failure."""
    last_error: Optional[BaseException] = None
    candidates = (repo,) + tuple(fb for fb in fallbacks if fb != repo)
    for name in candidates:
        try:
            return load_dataset(name)
        except Exception as exc:  # datasets versions raise different classes
            last_error = exc
            print(f"    ! failed to load '{name}': {exc}")
    raise RuntimeError(
        f"Could not load dataset '{repo}'. Last error: {last_error}"
    )


# ---------------------------------------------------------------------------
# Extraction 1: MentalChat16K (therapist Q&A)
# ---------------------------------------------------------------------------

def extract_mentalchat16k() -> List[Record]:
    """Extract ~16K expert patient/therapist Q&A pairs."""
    print(f"[1/3] Loading {MENTALCHAT16K_REPO} from Hugging Face ...")
    ds = _load_hf_dataset(MENTALCHAT16K_REPO)

    records: List[Record] = []
    seen = set()

    for split in ds.keys():
        n_split = 0
        for idx, row in enumerate(ds[split]):
            text = _clean_text(
                _row_get(row, "input", "question", "instruction", "Context")
            )
            response = _clean_text(
                _row_get(row, "output", "answer", "response", "Response")
            )
            if not text or not response:
                continue

            key = (text, response)
            if key in seen:
                continue
            seen.add(key)

            records.append({
                "id": f"mentalchat16k-{split}-{idx:06d}",
                "source": "mentalchat16k",
                "split": str(split),
                "text": text,
                "response": response,
                "emotions": [],
                "is_mental_health": True,
                "doc_type": "qa",
            })
            n_split += 1

        print(f"    {str(split):<12} -> {n_split} records")

    print(f"    total MentalChat16K records: {len(records)}")
    return records


# ---------------------------------------------------------------------------
# Extraction 2: mental-health conversations (therapist Q&A)
# ---------------------------------------------------------------------------

def extract_mh_conversations() -> List[Record]:
    """Extract Context/Response patient-therapist pairs."""
    print(f"[2/3] Loading {MH_CONVERSATIONS_REPO} from Hugging Face ...")
    ds = _load_hf_dataset(MH_CONVERSATIONS_REPO)

    records: List[Record] = []
    seen = set()

    for split in ds.keys():
        n_split = 0
        for idx, row in enumerate(ds[split]):
            text = _clean_text(_row_get(row, "Context", "context", "input"))
            response = _clean_text(
                _row_get(row, "Response", "response", "output")
            )
            if not text or not response:
                continue

            key = (text, response)
            if key in seen:
                continue
            seen.add(key)

            records.append({
                "id": f"mh_conv-{split}-{idx:06d}",
                "source": "mental_health_conversations",
                "split": str(split),
                "text": text,
                "response": response,
                "emotions": [],
                "is_mental_health": True,
                "doc_type": "qa",
            })
            n_split += 1

        print(f"    {str(split):<12} -> {n_split} records")

    print(f"    total conversation records: {len(records)}")
    return records


# ---------------------------------------------------------------------------
# Extraction 3: go_emotions (emotion-labeled comments, augmented)
# ---------------------------------------------------------------------------

def extract_go_emotions(
    max_rows: Optional[int] = None,
    keep_all: bool = False,
) -> List[Record]:
    """
    Extract go_emotions comments, decode emotion labels, filter to
    mental-health relevant rows, and augment each with a templated,
    emotion-aware supportive acknowledgment.
    """
    print(f"[3/3] Loading {GO_EMOTIONS_REPO} from Hugging Face ...")
    ds = _load_hf_dataset(GO_EMOTIONS_REPO, fallbacks=GO_EMOTIONS_FALLBACKS)

    records: List[Record] = []
    seen = set()

    for split in ("train", "validation", "test"):
        if split not in ds:
            continue

        n_split = 0
        for idx, row in enumerate(ds[split]):
            if max_rows is not None and len(records) >= max_rows:
                break

            text = _clean_text(_row_get(row, "text", "comment", "input"))
            if not text:
                continue
            if text in seen:
                continue
            seen.add(text)

            emotions = _decode_emotions(_row_get(row, "labels", "label", default=[]))

            if not keep_all and not _is_mh_related(text, emotions):
                continue

            records.append({
                "id": f"go_emotions-{split}-{idx:06d}",
                "source": "go_emotions",
                "split": split,
                "text": text,
                "response": _make_acknowledgment(emotions),
                "emotions": emotions,
                "is_mental_health": True,
                "doc_type": "emotion_insight",
            })
            n_split += 1

        print(f"    {split:<12} -> {n_split} records")

    print(f"    total go_emotions records: {len(records)}")
    return records


# ---------------------------------------------------------------------------
# Combine + save
# ---------------------------------------------------------------------------

def combine_datasets(
    mc16k: List[Record],
    mh_conv: List[Record],
    go: List[Record],
    shuffle: bool = True,
) -> List[Record]:
    """Merge all three sources into one shuffled, globally deduped corpus."""
    combined = mc16k + mh_conv + go

    deduped: List[Record] = []
    seen_texts = set()
    for rec in combined:
        text = rec.get("text")
        if not text or text in seen_texts:
            continue
        seen_texts.add(text)
        deduped.append(rec)

    if shuffle:
        random.seed(RANDOM_SEED)
        random.shuffle(deduped)

    print(
        f"\nCombined MindMate-v1 dataset: {len(deduped)} records "
        f"(deduped from {len(combined)})"
    )
    return deduped


def save_dataset(records: List[Record], output_dir: str) -> Dict[str, str]:
    """Save the combined dataset as JSONL (primary) + JSON + CSV."""
    os.makedirs(output_dir, exist_ok=True)

    jsonl_path = os.path.join(output_dir, f"{DATASET_NAME}.jsonl")
    json_path = os.path.join(output_dir, f"{DATASET_NAME}.json")
    csv_path = os.path.join(output_dir, f"{DATASET_NAME}.csv")

    with open(jsonl_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    fieldnames = [
        "id", "source", "split", "text", "response",
        "emotions", "is_mental_health", "doc_type",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            row = {key: rec.get(key, "") for key in fieldnames}
            emotions = rec.get("emotions") or []
            row["emotions"] = "|".join(str(e) for e in emotions)
            writer.writerow(row)

    print(f"\nSaved MindMate-v1 to '{output_dir}':")
    print(f"    - {jsonl_path}")
    print(f"    - {json_path}")
    print(f"    - {csv_path}")

    return {"jsonl": jsonl_path, "json": json_path, "csv": csv_path}


def print_stats(records: List[Record]) -> None:
    """Print summary statistics for the combined dataset."""
    print("\n" + "=" * 60)
    print("MindMate-v1 combined dataset summary")
    print("=" * 60)

    by_source = Counter(str(r.get("source", "unknown")) for r in records)
    by_type = Counter(str(r.get("doc_type", "unknown")) for r in records)

    print(f"Total records:   {len(records)}")
    for source, count in by_source.most_common():
        print(f"  {source:<32} {count}")
    print("By doc type:")
    for doc_type, count in by_type.most_common():
        print(f"  {doc_type:<32} {count}")

    label_counts: Counter[str] = Counter()
    for rec in records:
        for label in rec.get("emotions") or []:
            label_counts[str(label)] += 1
    if label_counts:
        print("\nTop 15 emotion labels (go_emotions):")
        for label, count in label_counts.most_common(15):
            print(f"  {label:<20} {count}")
    print("=" * 60 + "\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the combined MindMate-v1 dataset."
    )
    parser.add_argument(
        "--output-dir", default=os.path.join("ai_engine", "data"),
        help="Directory to write the dataset (default: ./ai_engine/data)",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Rebuild even if the dataset file already exists.",
    )
    parser.add_argument(
        "--max-go", type=int, default=None,
        help="Optional cap on the number of go_emotions records to keep.",
    )
    parser.add_argument(
        "--keep-all-go", action="store_true",
        help="Include go_emotions rows that are not mental-health relevant.",
    )
    parser.add_argument(
        "--no-shuffle", action="store_true",
        help="Keep datasets grouped by source instead of shuffling.",
    )
    return parser.parse_args(argv)


def build_dataset(
    output_dir: str = os.path.join("ai_engine", "data"),
    force: bool = False,
    max_go: Optional[int] = None,
    keep_all_go: bool = False,
    shuffle: bool = True,
    verbose: bool = True,
) -> str:
    """Build MindMate-v1 and return the path to the JSONL file."""
    jsonl_path = os.path.join(output_dir, f"{DATASET_NAME}.jsonl")
    if os.path.exists(jsonl_path) and not force:
        print(f"MindMate-v1 dataset already exists: {jsonl_path}")
        print("Use --force to rebuild.")
        return jsonl_path

    mc16k = extract_mentalchat16k()
    mh_conv = extract_mh_conversations()
    go = extract_go_emotions(max_rows=max_go, keep_all=keep_all_go)

    combined = combine_datasets(mc16k, mh_conv, go, shuffle=shuffle)
    save_dataset(combined, output_dir)

    if verbose:
        print_stats(combined)
    return jsonl_path


def main() -> None:
    args = parse_args()
    build_dataset(
        output_dir=args.output_dir,
        force=args.force,
        max_go=args.max_go,
        keep_all_go=args.keep_all_go,
        shuffle=not args.no_shuffle,
    )


if __name__ == "__main__":
    main()
