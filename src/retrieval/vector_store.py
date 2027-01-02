"""Chroma-backed vector store for career document chunks."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from collections import defaultdict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any
from urllib.parse import urlsplit

import chromadb

from logger import log_event, pipeline_logger
from src.config import settings
from src.ingestion.chunker import Chunk

__all__ = ["VectorStore", "VectorStoreError"]

logger = pipeline_logger.getChild("vector_store")

_UPSERT_BATCH_SIZE = 200
_PROXY_VARIABLES = (
    "HTTP_PROXY",
    "http_proxy",
    "HTTPS_PROXY",
    "https_proxy",
    "ALL_PROXY",
    "all_proxy",
)


class VectorStoreError(RuntimeError):
    """The vector store is unreachable, misconfigured, or rejected a request."""


class VectorStore:
    """Stores career document chunks in a Chroma collection and searches them by similarity.

    The collection uses cosine distance and is created on first use. Chunk IDs derive from the
    source file and chunk position, so ingesting a file again replaces its earlier chunks,
    including leftovers when the new version is shorter.
    """

    def __init__(
        self,
        url: str | None = None,
        collection_name: str | None = None,
        *,
        client: Any | None = None,
    ) -> None:
        """Connects to Chroma and opens, or creates, the collection.

        Args:
            url: Address of the Chroma server. Defaults to ``settings.VECTOR_STORE_URL``.
            collection_name: Defaults to ``settings.VECTOR_STORE_COLLECTION``.
            client: An already connected Chroma client, mainly for tests.

        Raises:
            VectorStoreError: If Chroma is unreachable or the collection uses another metric.
        """
        self.url = url or settings.VECTOR_STORE_URL
        self.collection_name = collection_name or settings.VECTOR_STORE_COLLECTION
        self._client = client if client is not None else _connect(self.url)
        with _chroma_errors("setup"):
            limit = int(self._client.get_max_batch_size())
            self._collection = self._client.get_or_create_collection(
                self.collection_name,
                configuration={"hnsw": {"space": "cosine"}},
                embedding_function=None,
            )
        self._batch_size = max(1, min(_UPSERT_BATCH_SIZE, limit))
        _require_cosine(self._collection, self.collection_name)
        log_event(
            logger,
            logging.INFO,
            "vector_store.ready",
            url=self.url,
            collection=self.collection_name,
            chunks=self.count(),
        )

    def add_documents(
        self,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
    ) -> int:
        """Stores chunks, replacing earlier versions of the same files.

        Chunks are keyed by source file and position, so adding a file again overwrites its
        chunks in place and then removes any that are no longer part of it.

        Args:
            chunks: The chunks to store.
            embeddings: One vector per chunk, in the same order.

        Returns:
            The number of chunks stored.

        Raises:
            ValueError: If ``chunks`` and ``embeddings`` differ in length.
            VectorStoreError: If Chroma rejects the request, for example because a vector has
                a different size than those already in the collection.
        """
        if len(chunks) != len(embeddings):
            raise ValueError(f"Got {len(chunks)} chunks but {len(embeddings)} embeddings.")
        if not chunks:
            return 0

        started = time.perf_counter()
        records = {
            _chunk_id(chunk): (chunk, embedding) for chunk, embedding in zip(chunks, embeddings)
        }
        ids = list(records)
        vectors = [[float(value) for value in records[i][1]] for i in ids]
        texts = [records[i][0].text for i in ids]
        metadatas = [_to_chroma_metadata(records[i][0].metadata) for i in ids]

        with _chroma_errors("upsert"):
            for start in range(0, len(ids), self._batch_size):
                end = start + self._batch_size
                self._collection.upsert(
                    ids=ids[start:end],
                    embeddings=vectors[start:end],
                    documents=texts[start:end],
                    metadatas=metadatas[start:end],
                )
        removed = self._remove_stale(records)

        log_event(
            logger,
            logging.INFO,
            "vector_store.upserted",
            collection=self.collection_name,
            chunks=len(ids),
            stale_removed=removed,
            latency_ms=round((time.perf_counter() - started) * 1000, 1),
        )
        return len(ids)

    def similarity_search(
        self,
        query_embedding: Sequence[float],
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[Chunk]:
        """Returns the chunks closest to a query vector, best first.

        Args:
            query_embedding: The embedded question.
            top_k: Maximum number of chunks to return.
            filters: Metadata the chunks must match, for example ``{"doc_type": "resume"}``.
                Several keys must all match, and a list value matches any of its items.

        Returns:
            Chunks whose ``score`` is the cosine similarity (1.0 means identical direction).

        Raises:
            ValueError: If ``top_k`` is below 1.
            VectorStoreError: If Chroma rejects the query.
        """
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        vector = [float(value) for value in query_embedding]
        where = _build_where(filters)

        with _chroma_errors("query"):
            result = self._collection.query(
                query_embeddings=[vector],
                n_results=top_k,
                where=where,
                include=["documents", "metadatas", "distances"],
            )

        return [
            Chunk(text=text, metadata=dict(metadata or {}), score=1.0 - distance)
            for text, metadata, distance in zip(
                result["documents"][0], result["metadatas"][0], result["distances"][0]
            )
        ]

    def count(self) -> int:
        """Returns the number of chunks in the collection."""
        with _chroma_errors("count"):
            return int(self._collection.count())

    def delete_collection(self) -> None:
        """Deletes the whole collection with every chunk in it.

        The store cannot be used afterwards; create a new ``VectorStore`` to start again. Use this
        to reset the index, for example after switching the embedding model.

        Raises:
            VectorStoreError: If the collection does not exist or Chroma rejects the request.
        """
        with _chroma_errors("collection delete"):
            self._client.delete_collection(self.collection_name)
        log_event(logger, logging.INFO, "vector_store.deleted", collection=self.collection_name)

    def _remove_stale(self, records: dict[str, tuple[Chunk, Sequence[float]]]) -> int:
        current: dict[str, set[str]] = defaultdict(set)
        for chunk_id, (chunk, _) in records.items():
            source_path = chunk.metadata.get("source_path")
            if source_path is not None:
                current[str(source_path)].add(chunk_id)

        removed = 0
        with _chroma_errors("stale chunk cleanup"):
            for source_path, keep in current.items():
                stored = self._collection.get(where={"source_path": source_path}, include=[])
                stale = [chunk_id for chunk_id in stored["ids"] if chunk_id not in keep]
                for start in range(0, len(stale), self._batch_size):
                    self._collection.delete(ids=stale[start : start + self._batch_size])
                removed += len(stale)
        return removed


def _connect(url: str) -> Any:
    try:
        parts = urlsplit(url)
        host, port = parts.hostname, parts.port
    except ValueError as exc:
        raise VectorStoreError(f"Invalid vector store URL '{url}'.") from exc
    if parts.scheme not in ("http", "https") or not host:
        raise VectorStoreError(
            f"Invalid vector store URL '{url}'. Expected something like http://127.0.0.1:8000."
        )
    use_ssl = parts.scheme == "https"
    try:
        with _loopback_without_proxy(host):
            return chromadb.HttpClient(host=host, port=port or (443 if use_ssl else 80), ssl=use_ssl)
    except Exception as exc:  # chromadb reports every connection problem as a bare ValueError
        raise VectorStoreError(
            f"Could not connect to Chroma at {url}. Start it with `docker compose up -d chroma` "
            f"and check VECTOR_STORE_URL. Underlying error: {str(exc) or type(exc).__name__}"
        ) from exc


@contextmanager
def _loopback_without_proxy(host: str) -> Iterator[None]:
    """Keeps a local Chroma out of any configured proxy while the client builds its session.

    A proxy cannot reach services on this machine, and httpx, which the Chroma client uses,
    sends loopback requests to it unless NO_PROXY says otherwise. The variable is restored
    afterwards because the client reads it only when it is created.
    """
    loopback = host.lower() in ("localhost", "::1") or host.startswith("127.")
    if not loopback or not any(os.environ.get(name) for name in _PROXY_VARIABLES):
        yield
        return

    key = "no_proxy" if "no_proxy" in os.environ else "NO_PROXY"
    previous = os.environ.get(key)
    entries = [entry.strip() for entry in (previous or "").split(",") if entry.strip()]
    if "*" in entries or host.lower() in (entry.lower() for entry in entries):
        yield
        return

    os.environ[key] = ",".join([*entries, host])
    log_event(logger, logging.DEBUG, "vector_store.proxy_bypass", host=host)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


@contextmanager
def _chroma_errors(action: str) -> Iterator[None]:
    try:
        yield
    except VectorStoreError:
        raise
    except Exception as exc:
        raise VectorStoreError(f"Chroma {action} failed: {_explain(exc)}") from exc


def _explain(exc: Exception) -> str:
    message = str(exc) or type(exc).__name__
    if "dimension" in message.lower():
        message += (
            " (the collection was built with a different embedding model; re-ingest into a "
            "new collection, or call delete_collection() on this one to start over)"
        )
    return message


def _require_cosine(collection: Any, name: str) -> None:
    try:
        space = collection.configuration["hnsw"]["space"]
    except (AttributeError, KeyError, TypeError):
        return
    if space != "cosine":
        raise VectorStoreError(
            f"Collection '{name}' already exists with the '{space}' distance metric, but "
            "similarity scores here assume 'cosine'. Choose another VECTOR_STORE_COLLECTION "
            "or delete that collection."
        )


def _chunk_id(chunk: Chunk) -> str:
    source_path = chunk.metadata.get("source_path")
    position = chunk.metadata.get("chunk_index")
    if source_path is not None and position is not None:
        key = f"{source_path}\x00{position}"
    else:
        key = f"text\x00{chunk.text}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _to_chroma_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Reduces metadata to what Chroma accepts: non-empty, flat, with simple values."""
    clean: dict[str, Any] = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            clean[str(key)] = value
        elif isinstance(value, (list, tuple, set, dict)):
            clean[str(key)] = json.dumps(value, default=str)
        else:
            clean[str(key)] = str(value)
    clean.setdefault("source", "unknown")
    return clean


def _build_where(filters: dict[str, Any] | None) -> dict[str, Any] | None:
    """Converts simple ``{key: value}`` filters into Chroma's single-operator ``where`` form."""
    if not filters:
        return None
    clauses: list[dict[str, Any]] = []
    for key, value in filters.items():
        if isinstance(value, (list, tuple, set)):
            clauses.append({key: {"$in": list(value)}})
        else:
            clauses.append({key: value})
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}
