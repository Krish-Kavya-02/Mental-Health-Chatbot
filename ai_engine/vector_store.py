from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List, Optional

import chromadb
from dotenv import load_dotenv
from langchain_community.embeddings.huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores.chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "data", "mindmate_v1.jsonl")
PERSIST_DIR = os.path.join(BASE_DIR, "chroma_db")
COLLECTION_NAME = "mindmate_collection"

REPO_ROOT = os.path.dirname(BASE_DIR)
BUILD_SCRIPT = os.path.join(REPO_ROOT, "scripts", "build_dataset.py")


def ensure_dataset() -> None:
    """Build MindMate-v1 via scripts/build_dataset.py if it's missing."""
    if os.path.exists(DATASET_PATH):
        return

    if not os.path.exists(BUILD_SCRIPT):
        sys.exit(
            f"Dataset not found at '{DATASET_PATH}' and builder script "
            f"'{BUILD_SCRIPT}' is missing.\n"
            "Run: python scripts/build_dataset.py"
        )

    print("Combined dataset not found — building MindMate-v1 first ...")
    sys.path.insert(0, REPO_ROOT)
    from scripts import build_dataset
    build_dataset.build_dataset(
        output_dir=os.path.join(BASE_DIR, "data")
    )


def _as_emotion_list(raw: Any) -> List[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        return [part.strip() for part in raw.split(",") if part.strip()]
    if isinstance(raw, (list, tuple)):
        return [str(item).strip() for item in raw if str(item).strip()]
    return [str(raw)]


def _sanitize_metadata(meta: Dict[str, Any]) -> Dict[str, Any]:
    """Chroma only accepts str / int / float metadata values."""
    clean: Dict[str, Any] = {}
    for key, value in meta.items():
        if value is None:
            continue
        if isinstance(value, bool):
            clean[str(key)] = int(value)
        elif isinstance(value, (str, int, float)):
            clean[str(key)] = value
        else:
            clean[str(key)] = str(value)
    return clean


def record_to_document(rec: Dict[str, Any]) -> Optional[Document]:
    """Render one MindMate-v1 record as a LangChain Document, or None if empty."""
    text = rec.get("text") or ""
    response = rec.get("response") or ""
    emotions = _as_emotion_list(rec.get("emotions"))
    doc_type = rec.get("doc_type", "qa") or "qa"

    if not str(text).strip() and not str(response).strip():
        return None

    if doc_type == "emotion_insight":
        emotion_str = ", ".join(emotions) or "mixed emotions"
        page_content = (
            f'Someone expressing {emotion_str} said: "{text}"\n'
            f"Helpful acknowledgment: {response}"
        )
    else:
        page_content = f"User: {text}\nSupportive Response: {response}"

    return Document(
        page_content=page_content,
        metadata=_sanitize_metadata({
            "source": rec.get("source", "unknown") or "unknown",
            "doc_type": doc_type,
            "emotions": ", ".join(emotions),
            "is_mental_health": bool(rec.get("is_mental_health", True)),
            "record_id": rec.get("id", "") or "",
        }),
    )


def load_documents() -> List[Document]:
    """
    Load MindMate-v1 records and convert them into LangChain Documents.

    Two record types are rendered differently:

      * "qa"              -> "User: <text>\\nSupportive Response: <response>"
      * "emotion_insight" -> "Someone expressing <emotions> said: \\"<text>\\"\\n
                             Helpful acknowledgment: <response>"
    """
    ensure_dataset()

    print(f"Loading MindMate-v1 dataset from {DATASET_PATH} ...")
    docs: List[Document] = []
    skipped = 0
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue
            if not isinstance(rec, dict):
                skipped += 1
                continue
            doc = record_to_document(rec)
            if doc is not None:
                docs.append(doc)

    print(f"Created {len(docs)} documents" + (f" (skipped {skipped} bad lines)." if skipped else "."))
    return docs


def _user_prefix(page_content: str) -> str:
    """Keep the user utterance attached to continuation chunks."""
    for marker in ("User:", "Someone expressing"):
        if page_content.startswith(marker) or f"\n{marker}" in page_content[:80]:
            first = page_content.split("\n", 1)[0]
            return first[:280]
    return ""


def _chunk_documents(docs: List[Document]) -> List[Document]:
    """Keep conversational examples intact whenever possible.

    Splitting Q&A in the middle used to retrieve orphaned therapist sentences
    without the user line. Whole pairs stay together under ~1800 chars.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1400,
        chunk_overlap=80,
        separators=["\nSupportive Response:", "\nHelpful acknowledgment:", "\n", ". ", " ", ""],
        length_function=len,
    )

    chunked: List[Document] = []
    for doc in docs:
        if len(doc.page_content) <= 1800:
            chunked.append(doc)
            continue
        parts = splitter.split_documents([doc])
        prefix = _user_prefix(doc.page_content)
        for part in parts:
            if prefix and prefix not in part.page_content[: len(prefix) + 8]:
                part.page_content = prefix + "\n" + part.page_content
            chunked.append(part)
    return chunked


def _make_embeddings():
    return HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def _make_vector_store(embeddings):
    """Persistent on-disk Chroma client (not in-memory)."""
    os.makedirs(PERSIST_DIR, exist_ok=True)
    client = chromadb.PersistentClient(path=PERSIST_DIR)
    return Chroma(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
    )


def create_vector_store(force: bool = False):
    """Build and persist the Chroma vector store from MindMate-v1."""
    embeddings = _make_embeddings()
    db = _make_vector_store(embeddings)

    try:
        existing = db._collection.count()
    except Exception:
        existing = 0

    if existing > 0 and not force:
        print(
            f"Vector store '{COLLECTION_NAME}' already has {existing} chunks "
            f"at {PERSIST_DIR}. Skipping rebuild (pass force=True to overwrite)."
        )
        return db

    if force and existing > 0:
        print(f"Force rebuild: deleting existing collection ({existing} chunks) ...")
        db._client.delete_collection(COLLECTION_NAME)
        db = _make_vector_store(embeddings)

    docs = load_documents()
    chunked_docs = _chunk_documents(docs)
    total = len(chunked_docs)
    print(f"Split into {total} chunks.")

    batch_size = 500
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        db.add_documents(chunked_docs[start:end])
        print(f"    embedded {end}/{total} chunks")

        if start == 0 and not os.path.isdir(PERSIST_DIR):
            sys.exit(
                f"ERROR: chroma persist dir was not created at {PERSIST_DIR}. "
                "Aborting so we don't waste a full embedding run in memory."
            )

    try:
        stored = db._collection.count()
    except Exception:
        stored = total

    print(
        f"Vector store '{COLLECTION_NAME}' created with {stored} chunks "
        f"and persisted to {PERSIST_DIR}."
    )
    return db


if __name__ == "__main__":
    force = "--force" in sys.argv
    create_vector_store(force=force)
