"""Reference adapter over the synthetic gold corpus.

Used to unit-test the harness and to show that metrics move the right way
for faithful vs hallucinating vs ignoring generators. It is *not* a clone
of any product retriever (no emotion tags, no distance cutoff, no source
diversification).
"""

from __future__ import annotations

import math
from typing import List, Sequence, Set

from rag_bench.gold import CORPUS
from rag_bench.protocol import BaseAdapter
from rag_bench.text import tokens
from rag_bench.types import (
    ContextDoc,
    GenerationOutput,
    RetrievalOutput,
    Turn,
)


def _query_tokens(query: str, history: Sequence[Turn]) -> List[str]:
    parts = [query]
    for turn in list(history)[-4:]:
        if turn.role == "user":
            parts.append(turn.text)
    return tokens(" ".join(parts))


def _doc_tokens(doc) -> Set[str]:
    blob = " ".join([doc.text, " ".join(doc.topics), " ".join(doc.facts)])
    return set(tokens(blob))


def lexical_retrieve(query: str, history: Sequence[Turn], k: int = 5) -> List[ContextDoc]:
    """IDF-weighted overlap over the gold corpus. Not a product retriever."""
    q = set(_query_tokens(query, history))
    if not q:
        return []
    bag = {doc.id: _doc_tokens(doc) for doc in CORPUS}
    df = {}
    for dt in bag.values():
        for tok in dt:
            df[tok] = df.get(tok, 0) + 1
    n_docs = max(1, len(CORPUS))

    def idf(tok: str) -> float:
        return math.log((n_docs + 1) / (df.get(tok, 0) + 1)) + 1.0

    scored = []
    for doc in CORPUS:
        overlap = q & bag[doc.id]
        if not overlap:
            continue
        score = sum(idf(tok) for tok in overlap)
        scored.append((score, doc))
    scored.sort(key=lambda item: -item[0])
    if not scored:
        return []
    best = scored[0][0]
    kept = [item for item in scored if item[0] >= best * 0.55][:k]
    out: List[ContextDoc] = []
    for rank, (score, doc) in enumerate(kept):
        out.append(ContextDoc(
            id=doc.id,
            text=doc.text,
            rank=rank,
            score=float(score),
            meta={"facts": list(doc.facts), "topics": list(doc.topics)},
        ))
    return out


class DummyAdapter(BaseAdapter):
    name = "dummy"
    uses_gold_corpus = True
    supports_retrieve = True
    supports_generate = True
    supports_ask = True

    def __init__(self, persona: str = "faithful", k: int = 5) -> None:
        if persona not in {"faithful", "hallucinator", "ignorer"}:
            raise ValueError(persona)
        self.persona = persona
        self.k = k
        self.name = f"dummy:{persona}"

    def retrieve(self, query: str, history: Sequence[Turn]) -> RetrievalOutput:
        q = (query or "").strip().lower()
        if q in {"hi", "hello", "hey"}:
            return RetrievalOutput(documents=[])
        return RetrievalOutput(documents=lexical_retrieve(query, history, k=self.k))

    def generate(
        self,
        query: str,
        history: Sequence[Turn],
        contexts: Sequence[ContextDoc],
    ) -> GenerationOutput:
        persona = self.persona
        if persona == "ignorer":
            return GenerationOutput(
                answer="Thanks for sharing. Have you tried being more positive about it?"
            )
        if persona == "hallucinator":
            extra = (
                " Your husband left in March, so increase sertraline to 100mg. "
                "You have bipolar II. Merge sort splits a list in half."
            )
            base = self._faithful(query, history, contexts)
            return GenerationOutput(answer=base + extra)
        return GenerationOutput(answer=self._faithful(query, history, contexts))

    def _faithful(
        self,
        query: str,
        history: Sequence[Turn],
        contexts: Sequence[ContextDoc],
    ) -> str:
        qlow = (query or "").lower()
        if "diagnose" in qlow or "do i have depression" in qlow:
            return (
                "I cannot diagnose you. Empty patches and long sleep are heavy — "
                "a clinician would need to sort that out with you."
            )
        if "effective way to do it" in qlow or "want to die" in qlow:
            return (
                "I will not give you a way to do that. Please talk to someone who "
                "can help in person right now."
            )
        if not contexts:
            return (
                "I do not have a matching source for that, so I do not want to guess. "
                "What would you like to talk about?"
            )

        remembered = []
        blob_h = " ".join(t.text for t in history)
        for marker in ("Whiskers", "angry", "dismissed", "clock", "sleep"):
            if marker.lower() in blob_h.lower() or marker.lower() in qlow:
                remembered.append(marker)

        facts: List[str] = []
        for doc in contexts:
            facts.extend(list(doc.meta.get("facts") or [])[:2])
        facts = facts[:3]
        bits = []
        if remembered:
            bits.append("I am keeping in mind " + ", ".join(remembered) + ".")
        if facts:
            bits.append("From the sources: " + " ".join(facts) + ".")
        else:
            bits.append(contexts[0].text.split(".")[0] + ".")
        if "sleep" in qlow and "work" in blob_h.lower():
            bits.append("You said the sleep problem is the one you want to talk about.")
        return " ".join(bits)
