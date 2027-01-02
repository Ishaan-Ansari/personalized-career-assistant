"""Splits loaded documents into overlapping chunks for embedding."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from src.ingestion.loader import Document

__all__ = ["Chunk", "TextChunker"]

_SEPARATORS = ("\n\n", "\n", ". ", " ")


@dataclass(frozen=True)
class Chunk:
    """A piece of a document. ``score`` is only set on search results."""

    text: str
    metadata: dict[str, Any]
    score: float | None = None


class TextChunker:
    """Splits text into chunks of at most ``chunk_size`` characters.

    Text is cut at the coarsest natural boundary that keeps a piece within the limit (blank
    line, line break, sentence end, space) and is hard-cut only when it has none. Pieces are
    then packed greedily, and each chunk starts with the trailing whole pieces of the
    previous chunk that fit in ``chunk_overlap`` characters.
    """

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 150) -> None:
        if chunk_size < 1:
            raise ValueError("chunk_size must be at least 1.")
        if not 0 <= chunk_overlap < chunk_size:
            raise ValueError("chunk_overlap must be at least 0 and smaller than chunk_size.")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_text(self, text: str) -> list[str]:
        """Splits text into non-blank chunks, each at most ``chunk_size`` characters long."""
        text = text.replace("\r\n", "\n").strip()
        if not text:
            return []

        chunks: list[str] = []
        current: list[str] = []  # pieces of the chunk being built, overlap first
        size = 0
        fresh = 0  # pieces in `current` that are not overlap from the previous chunk
        for piece in self._split(text, _SEPARATORS):
            if current and size + len(piece) > self.chunk_size:
                if fresh:
                    chunks.append("".join(current))
                current = self._overlap_tail(current)
                size = sum(len(kept) for kept in current)
                while current and size + len(piece) > self.chunk_size:
                    size -= len(current.pop(0))
                fresh = 0
            current.append(piece)
            size += len(piece)
            fresh += 1
        if fresh:
            chunks.append("".join(current))
        return [chunk.strip() for chunk in chunks if chunk.strip()]

    def chunk_documents(self, documents: Sequence[Document]) -> list[Chunk]:
        """Chunks each document, adding ``chunk_index`` and ``chunk_count`` to its metadata."""
        chunks: list[Chunk] = []
        for document in documents:
            pieces = self.chunk_text(document.text)
            for index, piece in enumerate(pieces):
                metadata = {**document.metadata, "chunk_index": index, "chunk_count": len(pieces)}
                chunks.append(Chunk(text=piece, metadata=metadata))
        return chunks

    def _split(self, text: str, separators: tuple[str, ...]) -> list[str]:
        """Cuts text into pieces within the size limit, each keeping the separator after it."""
        if len(text) <= self.chunk_size:
            return [text]
        if not separators:
            return [text[i : i + self.chunk_size] for i in range(0, len(text), self.chunk_size)]
        separator, finer = separators[0], separators[1:]
        parts = text.split(separator)
        pieces = [part + separator for part in parts[:-1]] + [parts[-1]]
        result: list[str] = []
        for piece in pieces:
            if piece:
                result.extend(self._split(piece, finer))
        return result

    def _overlap_tail(self, pieces: list[str]) -> list[str]:
        tail: list[str] = []
        total = 0
        for piece in reversed(pieces):
            if total + len(piece) > self.chunk_overlap:
                break
            tail.append(piece)
            total += len(piece)
        tail.reverse()
        return tail
