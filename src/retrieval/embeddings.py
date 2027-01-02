"""Embedding client for the career assistant, built on the shared OpenAI client."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence

import openai

from logger import log_event, pipeline_logger
from src.config import settings
from utilities import ai_generator
from utilities.openai_errors import describe_openai_error

__all__ = ["EmbeddingClient", "EmbeddingError"]

logger = pipeline_logger.getChild("embeddings")

_MAX_BATCH_SIZE = 2048  # the most inputs OpenAI accepts in one embeddings request


class EmbeddingError(RuntimeError):
    """Embedding failed: missing API key, provider failure, or an unexpected response.

    Attributes:
        status_code: HTTP status returned by the provider, if it responded at all.
        retryable: Whether trying the same request again later may succeed.
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


class EmbeddingClient:
    """Turns text into embedding vectors with an OpenAI embedding model.

    Uses the shared client from ``utilities.ai_generator``, so timeouts and retries come from
    ``LLM_TIMEOUT_SECONDS`` and ``LLM_MAX_RETRIES``. Text is never logged, since it is
    personal career data.
    """

    def __init__(self, model_name: str | None = None, *, batch_size: int | None = None) -> None:
        """Creates a client.

        Args:
            model_name: OpenAI embedding model. Defaults to ``settings.EMBEDDING_MODEL``.
            batch_size: Texts per request. Defaults to ``settings.EMBEDDING_BATCH_SIZE``.

        Raises:
            EmbeddingError: If no API key is configured.
            ValueError: If ``batch_size`` is outside 1 to 2048.
        """
        api_key = settings.OPENAI_API_KEY
        if api_key is None or not api_key.get_secret_value().strip():
            raise EmbeddingError(
                "OPENAI_API_KEY is not set. Provide it in the environment or in the .env file."
            )
        self.model_name = model_name or settings.EMBEDDING_MODEL
        self.batch_size = settings.EMBEDDING_BATCH_SIZE if batch_size is None else batch_size
        if not 1 <= self.batch_size <= _MAX_BATCH_SIZE:
            raise ValueError(f"batch_size must be between 1 and {_MAX_BATCH_SIZE}.")

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embeds texts in batches and returns one vector per text, in the same order.

        Raises:
            ValueError: If any text is blank.
            EmbeddingError: If the provider call fails or returns the wrong number of vectors.
        """
        if not texts:
            return []
        for position, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    f"texts[{position}] is blank; embedding inputs must be non-empty strings."
                )

        started = time.perf_counter()
        vectors: list[list[float]] = []
        total_tokens = 0
        batches = 0
        for offset in range(0, len(texts), self.batch_size):
            batch_vectors, batch_tokens = self._embed_batch(
                list(texts[offset : offset + self.batch_size]), offset
            )
            vectors.extend(batch_vectors)
            total_tokens += batch_tokens or 0
            batches += 1

        log_event(
            logger,
            logging.INFO,
            "embeddings.ok",
            model=self.model_name,
            texts=len(texts),
            batches=batches,
            total_tokens=total_tokens or None,
            latency_ms=_elapsed_ms(started),
        )
        return vectors

    def embed_query(self, text: str) -> list[float]:
        """Embeds a single question or search phrase."""
        if not text or not text.strip():
            raise ValueError("Query text cannot be empty.")
        return self.embed_documents([text])[0]

    def _embed_batch(self, batch: list[str], offset: int) -> tuple[list[list[float]], int | None]:
        started = time.perf_counter()
        try:
            response = ai_generator.get_openai_client().embeddings.create(
                model=self.model_name, input=batch
            )
        except openai.OpenAIError as exc:
            failure = describe_openai_error(
                exc,
                subject="embedding",
                model_setting="EMBEDDING_MODEL",
                too_long_hint="an input exceeds the model's token limit; lower CHUNK_SIZE",
            )
            log_event(
                logger,
                logging.ERROR,
                "embeddings.failed",
                model=self.model_name,
                first_text=offset,
                batch_size=len(batch),
                latency_ms=_elapsed_ms(started),
                error_type=type(exc).__name__,
                status_code=failure.status_code,
                retryable=failure.retryable,
            )
            raise EmbeddingError(
                failure.message, status_code=failure.status_code, retryable=failure.retryable
            ) from exc

        items = sorted(response.data, key=lambda item: item.index)
        if len(items) != len(batch):
            raise EmbeddingError(
                f"Expected {len(batch)} embeddings but the provider returned {len(items)}."
            )
        usage = getattr(response, "usage", None)
        tokens = usage.total_tokens if usage else None
        return [[float(value) for value in item.embedding] for item in items], tokens


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)
