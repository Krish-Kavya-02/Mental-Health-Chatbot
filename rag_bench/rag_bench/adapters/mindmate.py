"""Optional wiring to this repository's chatbot.

This module is the *only* place the harness may import the application package.
Metrics, gold labels, and scoring never import it. Scores do not read
emotion tags, strategy hints, distance thresholds, or product flags.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, List, Sequence

from rag_bench.protocol import BaseAdapter
from rag_bench.types import ContextDoc, RetrievalOutput, SystemTurn, Turn


def _repo_root() -> Path:
    # .../Mental-Health/rag_bench/rag_bench/adapters/mindmate.py
    return Path(__file__).resolve().parents[3]


def _ensure_ai_engine_on_path() -> Path:
    root = _repo_root()
    engine = root / "ai_engine"
    for path in (engine, root):
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)
    return engine


def _pairs(history: Sequence[Turn]) -> List[tuple]:
    pairs: List[tuple] = []
    pending = None
    for turn in history:
        if turn.role in {"user", "human"}:
            pending = turn.text
        elif turn.role in {"assistant", "ai", "bot"} and pending is not None:
            pairs.append((pending, turn.text))
            pending = None
    return pairs


def _chat(history: Sequence[Turn]) -> List[tuple]:
    out = []
    for turn in history:
        role = "user" if turn.role in {"user", "human"} else "assistant"
        out.append((role, turn.text))
    return out


def _docs_from_bundle(bundle: Any) -> List[ContextDoc]:
    docs: List[ContextDoc] = []
    examples = getattr(bundle, "examples", None) or []
    for i, ex in enumerate(examples):
        docs.append(ContextDoc(
            id=str(getattr(ex, "record_id", "") or ""),
            text=str(getattr(ex, "text", "") or ""),
            rank=i,
        ))
    return docs


def _docs_from_payload(payload: dict) -> List[ContextDoc]:
    docs: List[ContextDoc] = []
    rows = payload.get("retrieval") or []
    if rows:
        for i, row in enumerate(rows):
            if isinstance(row, dict):
                docs.append(ContextDoc(
                    id=str(row.get("record_id") or row.get("id") or ""),
                    text=str(row.get("text") or ""),
                    rank=i,
                ))
            else:
                docs.append(ContextDoc(id="", text=str(row), rank=i))
        return docs
    for i, text in enumerate(payload.get("source_documents") or []):
        docs.append(ContextDoc(id="", text=str(text), rank=i))
    return docs


class MindMateAdapter(BaseAdapter):
    """Thin translator. Not part of the metric definitions."""

    name = "mindmate"
    uses_gold_corpus = False
    supports_retrieve = True
    supports_generate = False
    supports_ask = True

    def __init__(self) -> None:
        self._engine_dir = _ensure_ai_engine_on_path()
        self._store = None
        self._ask = None

    def _vector_store(self):
        if self._store is not None:
            return self._store
        persist = self._engine_dir / "chroma_db"
        if not persist.is_dir():
            raise FileNotFoundError(
                f"Chroma database not found at {persist}. "
                "Retrieval scoring needs ai_engine/chroma_db."
            )
        import chromadb
        from langchain_community.embeddings.huggingface import HuggingFaceEmbeddings
        from langchain_community.vectorstores.chroma import Chroma

        client = chromadb.PersistentClient(path=str(persist))
        embeddings = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        self._store = Chroma(
            client=client,
            embedding_function=embeddings,
            collection_name="mindmate_collection",
        )
        return self._store

    def retrieve(self, query: str, history: Sequence[Turn]) -> RetrievalOutput:
        from ai_engine.retrieval import retrieve_examples

        bundle = retrieve_examples(self._vector_store(), query, _pairs(history))
        return RetrievalOutput(documents=_docs_from_bundle(bundle))

    def ask(self, query: str, history: Sequence[Turn]) -> SystemTurn:
        if self._ask is None:
            from ai_engine.rag_pipeline import create_rag_pipeline
            self._ask = create_rag_pipeline()
        payload = self._ask(query, _chat(history))
        if not isinstance(payload, dict):
            payload = {"reply": str(payload or "")}
        return SystemTurn(
            answer=str(payload.get("reply") or payload.get("answer") or ""),
            documents=_docs_from_payload(payload),
            raw={},  # drop product fields so they cannot leak into scoring
        )
