import logging
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import openai
import pytest
from openai.types.chat import ChatCompletion
from pydantic import SecretStr

from src.config import settings
from src.generation.llm import (
    LLMClient,
    LLMConfigurationError,
    LLMRequestError,
    LLMResponseError,
)
from utilities import ai_generator

try:  # openai 3.x talks to the API through httpx2; earlier versions use httpx
    import httpx2 as httpx
except ImportError:
    import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
REQUEST = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")


def completion(content="Hello there", finish_reason="stop"):
    return ChatCompletion.model_validate(
        {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-4o-mini-2024-07-18",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": finish_reason,
                    "message": {"role": "assistant", "content": content},
                }
            ],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
        }
    )


class FakeOpenAI:
    def __init__(self, result=None, error=None):
        self.calls = []
        self._result = result
        self._error = error
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **payload):
        self.calls.append(payload)
        if self._error is not None:
            raise self._error
        return self._result


@pytest.fixture
def install_fake_openai(monkeypatch):
    monkeypatch.setattr(settings, "OPENAI_API_KEY", SecretStr("test-key"))

    def install(result=None, error=None):
        fake = FakeOpenAI(result, error)
        monkeypatch.setattr(ai_generator, "get_openai_client", lambda: fake)
        return fake

    return install


def status_error(cls, status, body=None):
    response = httpx.Response(status, request=REQUEST)
    return cls("provider error", response=response, body=body)


def test_generate_matches_the_pipeline_call_and_sends_both_messages(install_fake_openai, caplog):
    fake = install_fake_openai(result=completion("  Use the STAR method.  "))
    caplog.set_level(logging.DEBUG, logger="pipeline")

    answer = LLMClient(model_name=settings.LLM_MODEL).generate(
        system_prompt="system rules", user_prompt="my secret resume text"
    )

    assert answer == "Use the STAR method."
    payload = fake.calls[0]
    assert payload["model"] == settings.LLM_MODEL
    assert payload["temperature"] == settings.LLM_TEMPERATURE
    assert payload["messages"] == [
        {"role": "system", "content": "system rules"},
        {"role": "user", "content": "my secret resume text"},
    ]
    assert "event=llm.generate.ok" in caplog.text
    assert "input_tokens=11" in caplog.text
    assert "my secret resume text" not in caplog.text
    assert "system rules" not in caplog.text


def test_per_call_overrides_apply_without_changing_the_client(install_fake_openai):
    fake = install_fake_openai(result=completion())
    client = LLMClient()

    client.generate(user_prompt="hi", temperature=0.9, max_tokens=50)
    client.generate(user_prompt="hi")

    assert (fake.calls[0]["temperature"], fake.calls[0]["max_tokens"]) == (0.9, 50)
    assert fake.calls[1]["temperature"] == settings.LLM_TEMPERATURE
    assert "max_tokens" not in fake.calls[1]


def test_truncated_completion_is_returned_with_a_warning(install_fake_openai, caplog):
    install_fake_openai(result=completion("Cut off mid", finish_reason="length"))
    caplog.set_level(logging.DEBUG, logger="pipeline")

    result = LLMClient().generate_with_metadata(user_prompt="hi", max_tokens=5)

    assert result.text == "Cut off mid"
    assert (result.finish_reason, result.input_tokens, result.output_tokens) == ("length", 11, 7)
    assert result.model == "gpt-4o-mini-2024-07-18"
    assert result.latency_ms >= 0
    assert "event=llm.generate.truncated" in caplog.text


@pytest.mark.parametrize(
    "error, status, retryable, hint",
    [
        (status_error(openai.RateLimitError, 429, {"message": "Quota hit"}), 429, True, "Quota hit"),
        (status_error(openai.AuthenticationError, 401), 401, False, "OPENAI_API_KEY"),
        (status_error(openai.InternalServerError, 503), 503, True, "503"),
        (
            status_error(
                openai.BadRequestError, 400, {"message": "too long", "code": "context_length_exceeded"}
            ),
            400,
            False,
            "retrieve fewer or shorter chunks",
        ),
    ],
)
def test_provider_status_errors_become_request_errors(
    install_fake_openai, caplog, error, status, retryable, hint
):
    install_fake_openai(error=error)
    caplog.set_level(logging.DEBUG, logger="pipeline")

    with pytest.raises(LLMRequestError) as caught:
        LLMClient().generate(user_prompt="hi")

    assert caught.value.status_code == status
    assert caught.value.retryable is retryable
    assert hint in str(caught.value)
    assert caught.value.__cause__ is error
    assert "event=llm.generate.failed" in caplog.text


@pytest.mark.parametrize(
    "error",
    [openai.APITimeoutError(request=REQUEST), openai.APIConnectionError(request=REQUEST)],
)
def test_network_failures_are_retryable_request_errors(install_fake_openai, error):
    install_fake_openai(error=error)

    with pytest.raises(LLMRequestError) as caught:
        LLMClient().generate(user_prompt="hi")

    assert caught.value.retryable is True
    assert caught.value.status_code is None


@pytest.mark.parametrize("content", [None, "", "   "])
def test_completion_without_text_raises_response_error(install_fake_openai, content):
    install_fake_openai(result=completion(content, finish_reason="content_filter"))

    with pytest.raises(LLMResponseError, match="content_filter"):
        LLMClient().generate(user_prompt="hi")


def test_blank_user_prompt_is_rejected_before_any_request(install_fake_openai):
    fake = install_fake_openai(result=completion())

    with pytest.raises(ValueError):
        LLMClient().generate(user_prompt="  ")

    assert fake.calls == []


def test_missing_api_key_fails_fast(monkeypatch):
    monkeypatch.setattr(settings, "OPENAI_API_KEY", None)

    with pytest.raises(LLMConfigurationError, match="OPENAI_API_KEY"):
        LLMClient()


@pytest.mark.parametrize(
    "kwargs",
    [{"model_name": "not-a-model"}, {"temperature": 3.0}, {"max_tokens": 0}],
)
def test_invalid_configuration_is_rejected(install_fake_openai, kwargs):
    install_fake_openai()

    with pytest.raises(LLMConfigurationError):
        LLMClient(**kwargs)


def test_importing_the_generator_module_does_not_require_an_api_key(tmp_path):
    env = {key: value for key, value in os.environ.items() if key != "OPENAI_API_KEY"}
    env["PYTHONPATH"] = str(REPO_ROOT)

    result = subprocess.run(
        [sys.executable, "-c", "import utilities.ai_generator"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
