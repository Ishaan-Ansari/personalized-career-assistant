"""Translation of OpenAI SDK errors shared by the LLM and embedding clients."""

from __future__ import annotations

from dataclasses import dataclass

import openai

__all__ = ["OpenAIFailure", "describe_openai_error"]

_RETRYABLE_STATUS_CODES = frozenset({408, 409, 429})


@dataclass(frozen=True)
class OpenAIFailure:
    """A provider failure reduced to what callers need to report and act on."""

    message: str
    status_code: int | None = None
    retryable: bool = False


def describe_openai_error(
    exc: openai.OpenAIError,
    *,
    subject: str,
    model_setting: str,
    too_long_hint: str,
) -> OpenAIFailure:
    """Summarizes an exception raised by the OpenAI SDK after its own retries.

    Args:
        exc: The exception to describe.
        subject: What was being requested, used in messages such as "The LLM request timed out."
        model_setting: Name of the setting that selects the model, used in the 404 hint.
        too_long_hint: Advice to show when the input exceeds the model's context window.
    """
    if isinstance(exc, openai.APITimeoutError):
        return OpenAIFailure(f"The {subject} request timed out.", retryable=True)
    if isinstance(exc, openai.APIConnectionError):
        return OpenAIFailure(f"Could not connect to the {subject} provider.", retryable=True)
    if isinstance(exc, openai.APIStatusError):
        status = exc.status_code
        hints = {
            401: "check OPENAI_API_KEY",
            403: "check the permissions of OPENAI_API_KEY",
            404: f"check {model_setting}",
            429: "rate limit or quota exceeded",
        }
        hint = hints.get(status)
        if getattr(exc, "code", None) == "context_length_exceeded":
            hint = too_long_hint
        hint_text = f" ({hint})" if hint else ""
        return OpenAIFailure(
            f"The {subject} provider returned HTTP {status}{hint_text}: {_provider_message(exc)}",
            status_code=status,
            retryable=status in _RETRYABLE_STATUS_CODES or status >= 500,
        )
    return OpenAIFailure(f"The {subject} request failed: {exc}")


def _provider_message(exc: openai.APIStatusError) -> str:
    body = exc.body
    if isinstance(body, dict) and body.get("message"):
        return str(body["message"])
    return exc.message
