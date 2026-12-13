"""Provider-neutral retrieval and assistant compatibility helpers.

The original repository exposed a callable from this module and a number of
tests import its prompt/history helpers.  The callable is retained, but model
generation now goes through ``AssistantService`` and the provider-neutral LLM
package.  Retrieval remains local and optional; a missing vector store is a
normal degraded state rather than an application-startup failure.
"""

from __future__ import annotations

import os
import re
import sys
from functools import lru_cache
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

try:
    from langdetect import detect
except Exception:  # pragma: no cover - optional dependency
    def detect(_text: str) -> str:
        return "en"

try:
    from langchain_core.prompts import PromptTemplate
except Exception:  # pragma: no cover - only needed by legacy prompt callers
    PromptTemplate = Any  # type: ignore[misc,assignment]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(BASE_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from ai_engine.retrieval import (  # noqa: E402
    RetrievalBundle,
    format_examples,
    format_history,
    retrieve_examples,
)
from ai_engine.services.assistant import AssistantService  # noqa: E402


_CASUAL_EXACT = {
    "hi", "hii", "hiii", "hello", "hey", "heya", "hiya", "yo", "sup",
    "hey there", "hello there", "hi there", "good morning", "good afternoon",
    "good evening", "good night", "how are you", "how are you doing",
    "hows it going", "how's it going", "what's up", "whats up", "thanks",
    "thank you", "thx", "ty", "ok", "okay", "k", "kk", "bye", "goodbye",
    "good bye", "see ya", "see you", "cya", "hola", "namaste",
}


def strategy_block(instruction: Optional[str]) -> str:
    text = (instruction or "").strip()
    if not text:
        return ""
    return (
        "After you interact with them like a person, use this response strategy "
        "and lean this way (still sound like a friend, not a worksheet or a lecture):\n"
        f"{text}\n"
    )


def apply_strategy_instruction(prompt: Any, instruction: Optional[str]) -> None:
    partials = getattr(prompt, "partial_variables", None)
    if isinstance(partials, dict) and "strategy_section" in partials:
        partials["strategy_section"] = strategy_block(instruction)


def is_casual_opener(text: Any) -> bool:
    blob = re.sub(r"[^a-z\s']+", " ", str(text or "").strip().lower())
    blob = re.sub(r"\s+", " ", blob).strip()
    if not blob or len(blob) > 50:
        return False
    blob = re.sub(r"\b(mira|mindmate|there|friend)\b", " ", blob)
    blob = re.sub(r"\s+", " ", blob).strip()
    return blob in _CASUAL_EXACT or bool(re.fullmatch(r"(?:h+i+|he+y+|hello+)", blob))


def is_english(text: Any) -> bool:
    blob = str(text or "").strip()
    if not blob:
        return False
    if len(blob) < 40 and len(blob.split()) < 8:
        return True
    try:
        return detect(blob) == "en"
    except Exception:
        return True


def _history_pairs(chat_history: Sequence[Any], current_question: str = "") -> List[Tuple[str, str]]:
    del current_question
    pairs: List[Tuple[str, str]] = []
    pending_user: Optional[str] = None
    for entry in chat_history:
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            continue
        role, message = entry[0], str(entry[1])
        if role in ("user", "human"):
            pending_user = message
        elif role in ("assistant", "ai", "bot") and pending_user is not None:
            pairs.append((pending_user, message))
            pending_user = None
    return pairs


def _format_life_context(life_context: Optional[Mapping[str, Any]]) -> str:
    if not isinstance(life_context, Mapping) or not life_context.get("consented", True):
        return "No personal context is available. Do not infer personal facts."
    rows = []
    for event in list(life_context.get("events") or [])[:8]:
        if isinstance(event, Mapping) and event.get("evidence"):
            rows.append("- " + str(event.get("description") or "")[:240])
    return "User-provided context (reference only):\n" + ("\n".join(rows) if rows else "None")


@lru_cache(maxsize=1)
def _load_vector_store() -> Any:
    if str(os.getenv("MINDMATE_ENABLE_RETRIEVAL", "1")).lower() in {"0", "false", "off", "no"}:
        return None
    persist_dir = os.path.join(BASE_DIR, "chroma_db")
    if not os.path.isdir(persist_dir):
        return None
    try:
        import chromadb
        from langchain_community.embeddings.huggingface import HuggingFaceEmbeddings
        from langchain_community.vectorstores.chroma import Chroma

        embeddings = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",
            # Retrieval is optional and must never download model weights
            # during a private chat turn. Missing cached weights => no RAG.
            model_kwargs={"device": "cpu", "local_files_only": True},
            encode_kwargs={"normalize_embeddings": True},
        )
        client = chromadb.PersistentClient(path=persist_dir, settings=chromadb.Settings(anonymized_telemetry=False))
        store = Chroma(
            client=client,
            embedding_function=embeddings,
            collection_name="mindmate_collection",
        )
        if store._collection.count() <= 0:
            return None
        return store
    except Exception:
        return None


def _retrieve(question: str, history: Sequence[Tuple[str, str]]) -> RetrievalBundle | None:
    if is_casual_opener(question):
        return None
    store = _load_vector_store()
    if store is None:
        return None
    try:
        return retrieve_examples(store, question, history, k=10, keep=4)
    except Exception:
        return None


def create_rag_pipeline() -> Callable[..., Dict[str, Any]]:
    """Return the existing callable contract with a safe offline fallback."""

    # The app opts into the cloud-first router explicitly.  Legacy callers
    # constructing ``AssistantService()`` retain their offline-demo default.
    assistant = AssistantService(
        provider=os.getenv("LLM_PROVIDER") or "chatgpt_oauth",
        retriever=_retrieve,
    )

    def retrieve(question: str, chat_history: Sequence[Any]) -> RetrievalBundle | None:
        return _retrieve(question, _history_pairs(chat_history, question))

    def ask_with_followups(
        question: str,
        chat_history: Sequence[Any],
        strategy_instruction: Optional[str] = None,
        retrieval_bundle: Optional[RetrievalBundle] = None,
        life_context: Optional[Dict[str, Any]] = None,
        cloud_consent: bool = False,
    ) -> Dict[str, Any]:
        pairs = _history_pairs(chat_history, question)
        bundle = None if is_casual_opener(question) else (retrieval_bundle or retrieve(question, chat_history))
        result = assistant.ask(
            question,
            pairs,
            strategy_instruction=strategy_instruction,
            retrieval_bundle=bundle,
            life_context=life_context,
            cloud_consent=cloud_consent,
        )
        examples = []
        source_documents = []
        if bundle is not None:
            examples = list(getattr(bundle, "examples", []) or [])
            source_documents = [str(getattr(item, "text", "")) for item in examples]
        payload: Dict[str, Any] = {
            **result,
            "reply": result["reply"],
            "source_documents": source_documents,
            "followups": [],
            "retrieval": result.get("retrieval") or [
                {
                    "source": str(getattr(item, "source", "")),
                    "text": str(getattr(item, "text", ""))[:500],
                    "distance": float(getattr(item, "distance", 0.0)),
                }
                for item in examples
            ],
            "used_dataset": bool(getattr(bundle, "used_dataset", False)) if bundle is not None else False,
            "response_time": result.get("response_time", 0.0),
        }
        return payload

    ask_with_followups.retrieve = retrieve  # type: ignore[attr-defined]
    return ask_with_followups


if __name__ == "__main__":  # pragma: no cover
    ask = create_rag_pipeline()
    print(ask("I feel anxious and cannot sleep.", [])['reply'])


__all__ = [
    "RetrievalBundle",
    "apply_strategy_instruction",
    "create_rag_pipeline",
    "format_examples",
    "format_history",
    "is_casual_opener",
    "is_english",
    "strategy_block",
    "_history_pairs",
]
