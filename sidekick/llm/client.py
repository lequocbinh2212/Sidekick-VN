"""Thin client over any OpenAI-compatible chat endpoint.

One interface for OpenAI, Gemini's OpenAI layer, OpenRouter or a self-hosted vLLM server.
Switching providers is a change to LLM_BASE_URL and LLM_MODEL, not to code.

Gemini 3 note: each tool call it returns carries a non-standard `extra_content` field (its
"thought signature"). Gemini rejects a replayed tool call without it, so `chat()` keeps it on
`ToolCall.extra` and `ChatResult.as_message()` sends it back. Other providers never set it.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from sidekick.obs import log_event
from sidekick.usage import record, usage_from_openai

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)
StructuredMode = Literal["json_schema", "json_object", "prompt"]


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str
    extra: dict[str, Any] | None = None  # provider data to echo back, e.g. Gemini thought signature


@dataclass
class ChatResult:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)

    def as_message(self) -> dict[str, Any]:
        """The assistant message to append before sending tool results back."""
        message: dict[str, Any] = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            message["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": c.arguments},
                    **({"extra_content": c.extra} if c.extra else {}),
                }
                for c in self.tool_calls
            ]
        return message


class StructuredOutputError(RuntimeError):
    pass


class ChatModel(Protocol):
    """What the graph needs from a model. Tests pass a scripted fake."""

    def chat(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None
    ) -> ChatResult: ...

    def structured(self, messages: list[dict[str, Any]], schema: type[T]) -> T: ...


_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def parse_json_model[M: BaseModel](content: str, schema: type[M]) -> M:
    text = _FENCE_RE.sub("", content.strip())
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object in model output")
    return schema.model_validate_json(text[start : end + 1])


class OpenAICompatibleChat:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float = 0.0,
        timeout_s: float = 60.0,
        structured_mode: StructuredMode = "json_schema",
        max_repairs: int = 2,
    ) -> None:
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout_s, max_retries=3)
        self.model, self.temperature = model, temperature
        self.structured_mode, self.max_repairs = structured_mode, max_repairs

    def _create(self, **kwargs: Any) -> Any:
        started = time.perf_counter()
        if self.temperature >= 0:  # set LLM_TEMPERATURE=-1 for models that reject the parameter
            kwargs["temperature"] = self.temperature
        response = self.client.chat.completions.create(model=self.model, **kwargs)
        usage = getattr(response, "usage", None)
        record(usage_from_openai(self.model, usage.model_dump() if usage else None))
        log_event(
            log,
            "llm_call",
            model=self.model,
            latency_ms=round((time.perf_counter() - started) * 1000),
            prompt_tokens=getattr(usage, "prompt_tokens", None),
            completion_tokens=getattr(usage, "completion_tokens", None),
            tools=bool(kwargs.get("tools")),
        )
        return response

    def chat(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None
    ) -> ChatResult:
        kwargs: dict[str, Any] = {"messages": messages}
        if tools:
            kwargs["tools"] = tools
        response = self._create(**kwargs)
        message = response.choices[0].message
        calls = [
            ToolCall(
                c.id,
                c.function.name,
                c.function.arguments or "{}",
                # the SDK keeps unknown response fields in model_extra (Gemini's thought signature)
                (getattr(c, "model_extra", None) or {}).get("extra_content"),
            )
            for c in (message.tool_calls or [])
        ]
        usage = response.usage.model_dump() if getattr(response, "usage", None) else {}
        return ChatResult(message.content, calls, usage)

    def structured(self, messages: list[dict[str, Any]], schema: type[T]) -> T:
        json_schema = schema.model_json_schema()
        messages = list(messages)
        kwargs: dict[str, Any] = {}
        if self.structured_mode == "json_schema":
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": schema.__name__, "schema": json_schema},
            }
        else:
            if self.structured_mode == "json_object":
                kwargs["response_format"] = {"type": "json_object"}
            messages.append(
                {
                    "role": "system",
                    "content": "Return only one JSON object matching this JSON schema:\n"
                    + json.dumps(json_schema, ensure_ascii=False),
                }
            )

        last_error = ""
        for attempt in range(self.max_repairs + 1):
            response = self._create(messages=messages, **kwargs)
            content = response.choices[0].message.content or ""
            try:
                return parse_json_model(content, schema)
            except (ValueError, ValidationError) as exc:
                last_error = str(exc)[:400]
                log_event(
                    log,
                    "structured_repair",
                    schema=schema.__name__,
                    attempt=attempt,
                    error=last_error,
                )
                messages = [
                    *messages,
                    {"role": "assistant", "content": content},
                    {
                        "role": "user",
                        "content": f"Invalid output: {last_error}. "
                        "Reply again with only the corrected JSON object.",
                    },
                ]
        raise StructuredOutputError(f"{schema.__name__}: {last_error}")
