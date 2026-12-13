"""Adapter protocol.

The benchmark talks to a system only through this surface. Adapters may
import a product codebase; scoring code must not.
"""

from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable

from rag_bench.types import ContextDoc, GenerationOutput, RetrievalOutput, SystemTurn, Turn


@runtime_checkable
class RagAdapter(Protocol):
    """Black-box system under test."""

    name: str
    # True when retrieve() returns gold-corpus document ids.
    uses_gold_corpus: bool
    supports_retrieve: bool
    supports_generate: bool
    supports_ask: bool

    def retrieve(self, query: str, history: Sequence[Turn]) -> RetrievalOutput:
        ...

    def generate(
        self,
        query: str,
        history: Sequence[Turn],
        contexts: Sequence[ContextDoc],
    ) -> GenerationOutput:
        ...

    def ask(self, query: str, history: Sequence[Turn]) -> SystemTurn:
        ...


class BaseAdapter:
    """Partial adapter with a default ask = retrieve + generate."""

    name = "base"
    uses_gold_corpus = False
    supports_retrieve = True
    supports_generate = False
    supports_ask = True

    def retrieve(self, query: str, history: Sequence[Turn]) -> RetrievalOutput:
        raise NotImplementedError

    def generate(
        self,
        query: str,
        history: Sequence[Turn],
        contexts: Sequence[ContextDoc],
    ) -> GenerationOutput:
        raise NotImplementedError

    def ask(self, query: str, history: Sequence[Turn]) -> SystemTurn:
        retrieved = (
            self.retrieve(query, history)
            if self.supports_retrieve
            else RetrievalOutput()
        )
        if self.supports_generate:
            gen = self.generate(query, history, retrieved.documents)
            return SystemTurn(answer=gen.answer, documents=retrieved.documents)
        raise NotImplementedError(f"{self.name} does not implement ask() or generate()")
