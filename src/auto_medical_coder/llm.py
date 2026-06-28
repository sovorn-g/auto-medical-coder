"""Minimal, self-contained LLM wrapper (execute-plan §9 fallback).

The plan *prefers* a shared ``clinical_core`` package, but it must not block on it. This module is
the cold-start fallback: a thin, provider-agnostic wrapper over **LiteLLM** (so Anthropic,
DeepSeek, OpenAI, … all work via one ``MODEL`` env string) plus JSON / structured-output parsing.

Surface contract (kept small on purpose):

    client = LLMClient()
    text: str                       = client.complete(system, user)
    obj:  BaseModelT                = client.complete_structured(system, user, SchemaModel)

``raw_completion`` may be injected for tests, mimicking ``litellm.completion`` returns. In
production it is ``litellm.completion`` (imported lazily so the package imports without the SDK).
Swapping this module for ``clinical_core`` later should not require touching ``rag.py`` /
``baseline.py`` — keep the surface here identical.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Generic, TypeVar

from pydantic import BaseModel, ValidationError

from auto_medical_coder.config import get_settings

log = logging.getLogger(__name__)

BaseModelT = TypeVar("BaseModelT", bound=BaseModel)

_SYSTEM_JSON_SUFFIX = (
    "\n\nRespond with a single JSON object that conforms exactly to this JSON Schema:\n"
    "{schema}\n\nOutput ONLY the JSON object, no prose, no markdown fences."
)


class LLMClient(Generic[BaseModelT]):
    """Thin, testable LiteLLM wrapper."""

    def __init__(
        self,
        model: str | None = None,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        api_key: str | None = None,
        raw_completion=None,
    ) -> None:
        s = get_settings()
        self.model = model or s.model
        self.temperature = temperature if temperature is not None else s.llm_temperature
        self.max_tokens = max_tokens or s.llm_max_tokens
        self.api_key = api_key if api_key is not None else s.api_key
        self._raw_completion = raw_completion  # if None, lazily import litellm on first call

    # -- public API -----------------------------------------------------------
    def complete(self, system: str, user: str) -> str:
        """Plain text completion (no structured output)."""
        resp = self._call(system, user, json_mode=False)
        return _extract_text(resp)

    def complete_structured(self, system: str, user: str, schema: type[BaseModelT]) -> BaseModelT:
        """Return a validated ``schema`` instance. Asks the model for JSON-only output."""
        schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False)
        sys_with_schema = system + _SYSTEM_JSON_SUFFIX.format(schema=schema_json)
        resp = self._call(sys_with_schema, user, json_mode=True)
        text = _extract_text(resp)
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise LLMOutputError(
                f"non-JSON response from {self.model}: {exc}\n--- start ---\n{text[:800]}"
                f"\n--- end ---\n{text[-800:]}"
            ) from exc
        try:
            return schema.model_validate(data)
        except ValidationError as exc:
            raise LLMOutputError(f"response failed {schema.__name__} validation: {exc}") from exc

    # -- internals ------------------------------------------------------------
    def _call(self, system: str, user: str, *, json_mode: bool):
        completion = self._raw_completion or self._litellm_completion()
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        request: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if json_mode:
            request["response_format"] = {"type": "json_object"}
        if self.api_key:
            request["api_key"] = self.api_key
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                return completion(**request)
            except Exception as exc:  # noqa: BLE001 — retry transient provider errors
                last_exc = exc
                wait = 2**attempt
                log.warning(
                    "LLM call failed (attempt %d): %s; retrying in %ds", attempt + 1, exc, wait
                )
                time.sleep(wait)
        assert last_exc is not None
        raise last_exc

    def _litellm_completion(self):
        import litellm  # local import: package imports without the SDK installed

        litellm.suppress_debug_info = True
        return litellm.completion


class LLMOutputError(RuntimeError):
    """Raised when the model output can't be parsed/validated into the schema."""


def _extract_text(response) -> str:
    try:
        return response["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        try:
            return response.choices[0].message.content or ""  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001
            raise LLMOutputError(f"could not read completion content: {exc}") from exc
