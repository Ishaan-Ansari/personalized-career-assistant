import logging
from types import SimpleNamespace

import openai
import pytest
from openai.types import CreateEmbeddingResponse
from pydantic import SecretStr

from src.config import settings
from src.retrieval.embeddings import EmbeddingClient, EmbeddingError
from utilities import ai_generator


class FakeOpenAI:
    """Returns a 2-number vector per text: its length and 1.0, so ordering is checkable."""

    def __init__(self, error=None, reverse=False, drop=0):
        self.calls = []
        self._error = error
        self._reverse = reverse
        self._drop = drop
        self.embeddings = SimpleNamespace(create=self._create)

    def _create(self, *, model, input):
        self.calls.append({"model": model, "input": list(input)})
        if self._error is not None:
            raise self._error
        data = [
            {"object": "embedding", "index": index, "embedding": [float(len(text)), 1.0]}
            for index, text in enumerate(input)
        ]
        if self._reverse:
            data.reverse()
        if self._drop:
            data = data[: -self._drop]
        tokens = 3 * len(input)
        return CreateEmbeddingResponse.model_validate(
            {
                "object": "list",
                "model": model,
                "data": data,
                "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
            }
        )


@pytest.fixture
def install_fake_openai(monkeypatch):
    monkeypatch.setattr(settings, "OPENAI_API_KEY", SecretStr("test-key"))

    def install(**kwargs):
        fake = FakeOpenAI(**kwargs)
        monkeypatch.setattr(ai_generator, "get_openai_client", lambda: fake)
        return fake

    return install


def test_embed_documents_batches_requests_and_keeps_input_order(install_fake_openai):
    fake = install_fake_openai(reverse=True)
    texts = ["a" * length for length in (1, 2, 3, 4, 5)]

    vectors = EmbeddingClient(batch_size=2).embed_documents(texts)

    assert [call["input"] for call in fake.calls] == [texts[0:2], texts[2:4], texts[4:5]]
    assert all(call["model"] == settings.EMBEDDING_MODEL for call in fake.calls)
    assert [vector[0] for vector in vectors] == [1.0, 2.0, 3.0, 4.0, 5.0]


def test_empty_input_makes_no_request(install_fake_openai):
    fake = install_fake_openai()

    assert EmbeddingClient().embed_documents([]) == []
    assert fake.calls == []


@pytest.mark.parametrize("texts", [["fine", ""], ["fine", "   "]])
def test_blank_text_is_rejected_before_any_request(install_fake_openai, texts):
    fake = install_fake_openai()

    with pytest.raises(ValueError, match=r"texts\[1\]"):
        EmbeddingClient().embed_documents(texts)

    assert fake.calls == []


def test_embed_query_returns_a_single_vector(install_fake_openai):
    install_fake_openai()
    client = EmbeddingClient()

    assert client.embed_query("python") == [6.0, 1.0]
    with pytest.raises(ValueError):
        client.embed_query("  ")


@pytest.mark.parametrize(
    "error_class, status, body, retryable, hint",
    [
        (openai.RateLimitError, 429, {"message": "Quota hit"}, True, "Quota hit"),
        (openai.AuthenticationError, 401, None, False, "OPENAI_API_KEY"),
        (openai.NotFoundError, 404, None, False, "EMBEDDING_MODEL"),
    ],
)
def test_provider_errors_become_embedding_errors(
    install_fake_openai, status_error, caplog, error_class, status, body, retryable, hint
):
    error = status_error(error_class, status, body)
    install_fake_openai(error=error)
    caplog.set_level(logging.DEBUG, logger="pipeline")

    with pytest.raises(EmbeddingError) as caught:
        EmbeddingClient().embed_documents(["secret resume text"])

    assert caught.value.status_code == status
    assert caught.value.retryable is retryable
    assert hint in str(caught.value)
    assert caught.value.__cause__ is error
    assert "event=embeddings.failed" in caplog.text
    assert "secret resume text" not in caplog.text


def test_a_wrong_number_of_vectors_is_an_error(install_fake_openai):
    install_fake_openai(drop=1)

    with pytest.raises(EmbeddingError, match="Expected 2 embeddings"):
        EmbeddingClient().embed_documents(["a", "b"])


def test_missing_api_key_fails_fast(monkeypatch):
    monkeypatch.setattr(settings, "OPENAI_API_KEY", None)

    with pytest.raises(EmbeddingError, match="OPENAI_API_KEY"):
        EmbeddingClient()


@pytest.mark.parametrize("size", [0, 2049])
def test_batch_size_must_be_within_the_api_limit(install_fake_openai, size):
    install_fake_openai()

    with pytest.raises(ValueError):
        EmbeddingClient(batch_size=size)


def test_the_summary_log_has_counts_but_never_the_text(install_fake_openai, caplog):
    install_fake_openai()
    caplog.set_level(logging.DEBUG, logger="pipeline")

    EmbeddingClient(batch_size=2).embed_documents(["secret one", "secret two", "secret three"])

    for expected in ("event=embeddings.ok", "texts=3", "batches=2", "total_tokens=9"):
        assert expected in caplog.text
    assert "secret" not in caplog.text
