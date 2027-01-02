"""Retrieves the stored chunks most relevant to a question."""

from __future__ import annotations

import logging
from typing import Any

from logger import log_event, pipeline_logger
from src.ingestion.chunker import Chunk
from src.retrieval.embeddings import EmbeddingClient
from src.retrieval.vector_store import VectorStore

__all__ = ["Retriever"]

logger = pipeline_logger.getChild("retriever")


class Retriever:
    """Embeds a question and finds the stored chunks most similar to it."""

    def __init__(
        self,
        embedder: EmbeddingClient,
        vector_store: VectorStore,
        default_top_k: int = 5,
    ) -> None:
        if default_top_k < 1:
            raise ValueError("default_top_k must be at least 1.")
        self.embedder = embedder
        self.vector_store = vector_store
        self.default_top_k = default_top_k

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[Chunk]:
        """Returns the chunks most similar to ``query``, best first.

        Args:
            query: The user's question.
            top_k: Maximum number of chunks. Defaults to ``default_top_k``.
            filters: Metadata the chunks must match, for example ``{"doc_type": "resume"}``.

        Raises:
            ValueError: If the query is blank or ``top_k`` is below 1.
        """
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Query cannot be empty.")
        limit = self.default_top_k if top_k is None else top_k

        chunks = self.vector_store.similarity_search(
            self.embedder.embed_query(cleaned_query), top_k=limit, filters=filters
        )
        log_event(
            logger,
            logging.INFO,
            "retriever.ok",
            requested=limit,
            returned=len(chunks),
            best_score=chunks[0].score if chunks else None,
            filtered=bool(filters),
        )
        return chunks
