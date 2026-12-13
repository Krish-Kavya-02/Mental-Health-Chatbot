"""Small, dependency-free helpers for sentence-aware streaming output."""

from __future__ import annotations

import re
from typing import List


_TERMINAL = frozenset(".!?。！？")
_CLOSERS = frozenset('"\'”’»)]}』」〉》')


class SentenceBuffer:
    """Buffer provider chunks and release complete sentences.

    A provider can split punctuation over arbitrary chunks.  The buffer keeps
    a possible boundary until the next chunk proves that it is a sentence
    boundary, so callers can safely apply output policy one sentence at a
    time.  ``flush`` releases the final unterminated sentence at end of stream.
    """

    def __init__(self, *, max_chars: int = 32_000) -> None:
        if max_chars < 128:
            raise ValueError("max_chars must be at least 128")
        self.max_chars = int(max_chars)
        self._buffer = ""

    @property
    def pending(self) -> str:
        """The text that has not yet reached a sentence boundary."""

        return self._buffer

    def clear(self) -> None:
        self._buffer = ""

    def feed(self, chunk: object) -> List[str]:
        """Add a provider chunk and return any complete sentences."""

        if chunk is None:
            return []
        text = str(chunk)
        if not text:
            return []
        self._buffer += text
        if len(self._buffer) > self.max_chars:
            # A malformed/never-ending stream must not grow without bound.
            # Prefer the last whitespace before the cap and leave the rest in
            # the buffer so the final text is still observable.
            cut = self._buffer.rfind(" ", 0, self.max_chars)
            if cut < 1:
                cut = self.max_chars
            forced = self._buffer[:cut].strip()
            self._buffer = self._buffer[cut:].lstrip()
            return ([forced] if forced else []) + self._drain_boundaries()
        return self._drain_boundaries()

    # ``push`` is a convenient spelling for callers that treat the object as
    # a stream sink.
    push = feed
    add = feed

    def flush(self) -> List[str]:
        """Release the final sentence, even when it has no punctuation."""

        text = self._buffer.strip()
        self._buffer = ""
        if not text:
            return []
        return [text]

    finish = flush

    def _drain_boundaries(self) -> List[str]:
        ready: List[str] = []
        while True:
            boundary = self._find_boundary(self._buffer)
            if boundary is None:
                break
            end = boundary
            sentence = self._buffer[:end].strip()
            self._buffer = self._buffer[end:].lstrip()
            if sentence:
                ready.append(sentence)
        return ready

    @staticmethod
    def _find_boundary(text: str) -> int | None:
        """Return the exclusive end index of the first complete sentence."""

        for index, char in enumerate(text):
            if char in _TERMINAL:
                # Do not split decimal numbers or the middle of an ellipsis.
                if char == ".":
                    previous = text[index - 1] if index else ""
                    following = text[index + 1] if index + 1 < len(text) else ""
                    if previous.isdigit() and following.isdigit():
                        continue
                    if following == ".":
                        continue

                end = index + 1
                while end < len(text) and text[end] in _CLOSERS:
                    end += 1
                if end == len(text):
                    # A final punctuation mark may still be followed by a
                    # closing quote in the next provider chunk.
                    return None
                if text[end].isspace():
                    return end

            # A paragraph/newline is a useful boundary for markdown output,
            # but only when there is meaningful text on both sides.
            if char == "\n" and text[:index].strip() and text[index + 1 :].strip():
                return index + 1
        return None


__all__ = ["SentenceBuffer"]
