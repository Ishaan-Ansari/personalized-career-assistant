"""LLM client for the career assistant, built on utilities.ai_generator."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Any

import openai

from logger import pipeline_logger
from src.config import settings
from src.constants import GPT_Model
from utilities.ai_generator import OpenAI_Text_Config, OpenAITextGenerator

__all__ = [
    "LLMClient",
    "LLMConfigurationError",
    "LLMError",
    "LLMRequestError",
    "LLMResponse",
    "LLMResponseError",
]

logger = pipeline_logger.getChild("llm")

_MAX_TEMPERATURE = 2.0
_RETRYABLE_STATUS_CODES = frozenset({408, 409, 429})
_STATUS_HINTS = {
    401: "check OPENAI_API_KEY",
    403: "check the permissions of OPENAI_API_KEY",
    404: "check LLM_MODEL",
    429: "rate limit or quota exceeded",
}


class LLMError(RuntimeError):
    """Base class for errors raised by LLMClient."""


class LLMConfigurationError(LLMError):
    """The client is misconfigured: missing API key, unsupported model, or bad sampling options."""


class LLMRequestError(LLMError):
    """The provider call failed after the SDK's own retries were exhausted.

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


class LLMResponseError(LLMError):
    """The provider answered, but the completion contains no usable text."""


@dataclass(frozen=True)
class LLMResponse:
    """A completed generation together with its usage metadata."""

    text: str
    model: str
    input_tokens: int | None
    output_tokens: int | None
    finish_reason: str | None
    latency_ms: float


class LLMClient:
    """Generates career-assistant answers with OpenAI chat models.

    Wraps ``utilities.ai_generator.OpenAITextGenerator``. Defaults come from
    ``src.config.settings`` and explicit arguments override them. Timeouts and retries are
    applied by the shared OpenAI client from ``LLM_TIMEOUT_SECONDS`` and ``LLM_MAX_RETRIES``.
    Each request uses its own generator because the generator keeps per-request state, so one
    LLMClient can be shared across threads.

    Prompt and response text is never logged, since it contains personal career data.
    """

    def __init__(
        self,
        model_name: str | None = None,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> None:
        """Creates a client.

        Args:
            model_name: OpenAI model to use. Defaults to ``settings.LLM_MODEL``.
            temperature: Sampling temperature. Defaults to ``settings.LLM_TEMPERATURE``.
            max_tokens: Cap on generated tokens. Defaults to ``settings.LLM_MAX_TOKENS``.

        Raises:
            LLMConfigurationError: If the API key is missing, the model is not listed in
                ``GPT_Model``, or a sampling option is out of range.
        """
        api_key = settings.OPENAI_API_KEY
        if api_key is None or not api_key.get_secret_value().strip():
            raise LLMConfigurationError(
                "OPENAI_API_KEY is not set. Provide it in the environment or in the .env file."
            )

        self.model_name = model_name or settings.LLM_MODEL
        self.temperature = settings.LLM_TEMPERATURE if temperature is None else temperature
        self.max_tokens = settings.LLM_MAX_TOKENS if max_tokens is None else max_tokens
        self._config = self._build_config(self.model_name, self.temperature, self.max_tokens)

        _log(
            logging.INFO,
            "llm.client.ready",
            model=self.model_name,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

    def generate(
        self,
        *,
        user_prompt: str,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Returns the model's answer as text.

        Accepts the same arguments as ``generate_with_metadata`` and raises the same errors.
        """
        return self.generate_with_metadata(
            user_prompt=user_prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        ).text

    def generate_with_metadata(
        self,
        *,
        user_prompt: str,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Returns the model's answer together with token usage and latency.

        Args:
            user_prompt: The user message. Must not be blank.
            system_prompt: Optional system message.
            temperature: Overrides the client's temperature for this call.
            max_tokens: Overrides the client's token cap for this call.

        Raises:
            ValueError: If ``user_prompt`` is blank.
            LLMConfigurationError: If an override is out of range.
            LLMRequestError: If the provider call fails after the SDK's retries.
            LLMResponseError: If the completion has no text.
        """
        if not user_prompt or not user_prompt.strip():
            raise ValueError("user_prompt cannot be empty.")

        config = self._config_for(temperature, max_tokens)
        _log(
            logging.DEBUG,
            "llm.generate.start",
            model=config.model,
            system_chars=len(system_prompt or ""),
            user_chars=len(user_prompt),
        )

        started = time.perf_counter()
        try:
            completion = OpenAITextGenerator(config).generate_raw_response(
                user_prompt=user_prompt,
                system_prompt=system_prompt or None,
            )
        except openai.OpenAIError as exc:
            error = _to_request_error(exc)
            _log(
                logging.ERROR,
                "llm.generate.failed",
                model=config.model,
                latency_ms=_elapsed_ms(started),
                error_type=type(exc).__name__,
                status_code=error.status_code,
                retryable=error.retryable,
            )
            raise error from exc

        return _to_response(completion, config, _elapsed_ms(started))

    def _config_for(
        self, temperature: float | None, max_tokens: int | None
    ) -> OpenAI_Text_Config:
        if temperature is None and max_tokens is None:
            return self._config
        return self._build_config(
            self.model_name,
            self.temperature if temperature is None else temperature,
            self.max_tokens if max_tokens is None else max_tokens,
        )

    @staticmethod
    def _build_config(
        model: str, temperature: float, max_tokens: int | None
    ) -> OpenAI_Text_Config:
        supported = GPT_Model.values()
        if model not in supported:
            raise LLMConfigurationError(
                f"Unsupported LLM model '{model}'. Supported models: {', '.join(supported)}."
            )
        if not 0.0 <= temperature <= _MAX_TEMPERATURE:
            raise LLMConfigurationError(
                f"temperature must be between 0 and {_MAX_TEMPERATURE:g}, got {temperature}."
            )
        if max_tokens is not None and max_tokens <= 0:
            raise LLMConfigurationError(f"max_tokens must be positive, got {max_tokens}.")
        return OpenAI_Text_Config(model=model, temperature=temperature, max_tokens=max_tokens)


def _to_response(completion: Any, config: OpenAI_Text_Config, latency_ms: float) -> LLMResponse:
    choice = completion.choices[0] if completion.choices else None
    text = ((choice.message.content or "") if choice else "").strip()
    finish_reason = choice.finish_reason if choice else None
    usage = completion.usage
    input_tokens = usage.prompt_tokens if usage else None
    output_tokens = usage.completion_tokens if usage else None
    model = getattr(completion, "model", None) or config.model

    if not text:
        _log(
            logging.ERROR,
            "llm.generate.empty",
            model=model,
            latency_ms=latency_ms,
            finish_reason=finish_reason,
            output_tokens=output_tokens,
        )
        raise LLMResponseError(
            f"The model returned an empty response (finish_reason={finish_reason})."
        )

    if finish_reason == "length":
        _log(
            logging.WARNING,
            "llm.generate.truncated",
            model=model,
            output_tokens=output_tokens,
            max_tokens=config.max_tokens,
        )
    _log(
        logging.INFO,
        "llm.generate.ok",
        model=model,
        latency_ms=latency_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        finish_reason=finish_reason,
        response_chars=len(text),
    )
    return LLMResponse(
        text=text,
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        finish_reason=finish_reason,
        latency_ms=latency_ms,
    )


def _to_request_error(exc: openai.OpenAIError) -> LLMRequestError:
    if isinstance(exc, openai.APITimeoutError):
        return LLMRequestError("The LLM request timed out.", retryable=True)
    if isinstance(exc, openai.APIConnectionError):
        return LLMRequestError("Could not connect to the LLM provider.", retryable=True)
    if isinstance(exc, openai.APIStatusError):
        status = exc.status_code
        hint = _STATUS_HINTS.get(status)
        if getattr(exc, "code", None) == "context_length_exceeded":
            hint = "the prompt exceeds the model's context window; retrieve fewer or shorter chunks"
        hint_text = f" ({hint})" if hint else ""
        return LLMRequestError(
            f"The LLM provider returned HTTP {status}{hint_text}: {_provider_message(exc)}",
            status_code=status,
            retryable=status in _RETRYABLE_STATUS_CODES or status >= 500,
        )
    return LLMRequestError(f"The LLM request failed: {exc}")


def _provider_message(exc: openai.APIStatusError) -> str:
    body = exc.body
    if isinstance(body, dict) and body.get("message"):
        return str(body["message"])
    return exc.message


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)


def _log(level: int, event: str, **fields: Any) -> None:
    """Emits a logfmt-style event line, skipping fields whose value is None."""
    if not logger.isEnabledFor(level):
        return
    pairs = [f"{key}={_format_value(value)}" for key, value in fields.items() if value is not None]
    logger.log(level, "%s", " ".join([f"event={event}", *pairs]))


def _format_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:g}"
    text = str(value)
    if not text or any(char.isspace() or char in '"=' for char in text):
        return json.dumps(text)
    return text
