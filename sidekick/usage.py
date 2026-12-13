"""Token and request accounting for paid API calls, scoped to a block of code.

    with track_usage() as meter:
        retriever.retrieve(question)      # every API call made inside is recorded
    meter.totals(), meter.cost(prices)

What each call records:
- LLM chat: input tokens split into cache hits (provider prompt cache, cheaper), cache writes
  (Anthropic-style cache creation; Gemini's implicit cache has none) and cache misses; output and
  reasoning (thinking) tokens. Taken from the provider's `usage` field. When the provider does not
  report cache hits, every input token counts as a miss (a small overestimate).
- Embeddings: input tokens. The Gemini API does not return them, so they are counted with its free
  `count_tokens` endpoint, only while a meter is active (evals, and each API /chat or /confirm
  request): one extra request per embedding call.
- Reranking: requests, because the Ranking API is priced per query, not per token.

Calls answered by our own caches are recorded with `local_cache=True`: nothing is billed, but the
record shows what the configuration would cost without the cache. Recording is a no-op when no
meter is active.
"""

from __future__ import annotations

import contextvars
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal

Kind = Literal["llm", "embedding", "rerank"]


@dataclass(frozen=True)
class Usage:
    kind: Kind
    model: str
    input_tokens: int = 0  # all prompt tokens, cache hits and writes included
    cache_hit_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0  # visible output, reasoning excluded
    reasoning_tokens: int = 0  # billed as output by Gemini and OpenAI
    requests: int = 1
    local_cache: bool = False  # answered by our cache: costs nothing now

    @property
    def cache_miss_tokens(self) -> int:
        return max(self.input_tokens - self.cache_hit_tokens - self.cache_write_tokens, 0)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens + self.reasoning_tokens


def usage_from_openai(model: str, usage: Mapping[str, Any] | None) -> Usage:
    """Parse an OpenAI-compatible `usage` block (OpenAI, Gemini's OpenAI layer, vLLM...)."""
    u = dict(usage or {})
    prompt = int(u.get("prompt_tokens") or 0)
    completion = int(u.get("completion_tokens") or 0)
    total = int(u.get("total_tokens") or prompt + completion)
    pdet = u.get("prompt_tokens_details") or {}
    cdet = u.get("completion_tokens_details") or {}
    cached = int(pdet.get("cached_tokens") or 0)
    write = int(
        u.get("cache_creation_input_tokens")
        or pdet.get("cache_write_tokens")
        or pdet.get("cache_creation_tokens")
        or 0
    )
    reasoning = int(cdet.get("reasoning_tokens") or 0)
    if reasoning and total == prompt + completion:
        output = completion - reasoning  # OpenAI style: completion already includes reasoning
    else:
        reasoning = reasoning or max(total - prompt - completion, 0)  # thoughts reported apart
        output = completion
    return Usage("llm", model, prompt, cached, write, output, reasoning)


class UsageMeter:
    """Collects the Usage records made while it is active (thread-safe)."""

    def __init__(self) -> None:
        self.records: list[Usage] = []
        self._lock = threading.Lock()

    def add(self, usage: Usage) -> None:
        with self._lock:
            self.records.append(usage)

    def totals(self) -> dict[str, int]:
        """Token and request counts; `billed_*` excludes calls answered by our caches."""
        out = {
            "llm_calls": 0,
            "llm_input_tokens": 0,
            "llm_cache_hit_tokens": 0,
            "llm_cache_write_tokens": 0,
            "llm_cache_miss_tokens": 0,
            "llm_output_tokens": 0,
            "llm_reasoning_tokens": 0,
            "embedding_input_tokens": 0,
            "rerank_requests": 0,
            "total_tokens": 0,
            "billed_tokens": 0,
            "billed_rerank_requests": 0,
            "local_cache_hits": 0,
        }
        for r in self.records:
            if r.kind == "llm":
                out["llm_calls"] += r.requests
                out["llm_input_tokens"] += r.input_tokens
                out["llm_cache_hit_tokens"] += r.cache_hit_tokens
                out["llm_cache_write_tokens"] += r.cache_write_tokens
                out["llm_cache_miss_tokens"] += r.cache_miss_tokens
                out["llm_output_tokens"] += r.output_tokens
                out["llm_reasoning_tokens"] += r.reasoning_tokens
            elif r.kind == "embedding":
                out["embedding_input_tokens"] += r.input_tokens
            else:
                out["rerank_requests"] += r.requests
            out["total_tokens"] += r.total_tokens
            if r.local_cache:
                out["local_cache_hits"] += 1
            else:
                out["billed_tokens"] += r.total_tokens
                out["billed_rerank_requests"] += r.requests if r.kind == "rerank" else 0
        return out

    def cost(self, prices: Mapping[str, Price]) -> dict[str, Any]:
        """USD: `billed` = what this run paid; `list` = the same calls with no local cache."""
        billed = listed = 0.0
        unpriced: set[str] = set()
        for r in self.records:
            price = prices.get(r.model)
            if price is None:
                if not r.model.startswith(("local:", "hash:")):
                    unpriced.add(r.model)
                continue
            c = price.cost(r)
            listed += c
            billed += 0.0 if r.local_cache else c
        return {"billed_usd": billed, "list_usd": listed, "unpriced_models": sorted(unpriced)}


_active: contextvars.ContextVar[tuple[UsageMeter, ...]] = contextvars.ContextVar(
    "usage_meters", default=()
)


@contextmanager
def track_usage() -> Iterator[UsageMeter]:
    """Record every API call made inside the block. Meters nest: outer ones see inner calls."""
    meter = UsageMeter()
    token = _active.set((*_active.get(), meter))
    try:
        yield meter
    finally:
        _active.reset(token)


def tracking() -> bool:
    return bool(_active.get())


def record(usage: Usage) -> None:
    for meter in _active.get():
        meter.add(usage)


def record_cached(usage: Usage | None) -> None:
    """Record a call our cache answered (costs nothing now, shows the uncached cost)."""
    if usage is not None:
        record(replace(usage, local_cache=True))


# --- prices --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Price:
    """USD list prices. Token prices are per 1M tokens; `per_1k_requests` for per-query APIs."""

    input_per_1m: float = 0.0
    cached_input_per_1m: float | None = None  # None = same as input
    cache_write_per_1m: float | None = None  # None = same as input
    output_per_1m: float = 0.0  # reasoning tokens are billed at this rate too
    per_1k_requests: float = 0.0

    def cost(self, u: Usage) -> float:
        hit = self.input_per_1m if self.cached_input_per_1m is None else self.cached_input_per_1m
        write = self.input_per_1m if self.cache_write_per_1m is None else self.cache_write_per_1m
        tokens = (
            u.cache_miss_tokens * self.input_per_1m
            + u.cache_hit_tokens * hit
            + u.cache_write_tokens * write
            + (u.output_tokens + u.reasoning_tokens) * self.output_per_1m
        ) / 1_000_000
        return tokens + u.requests * self.per_1k_requests / 1000 if self.per_1k_requests else tokens


def load_prices(path: str | Path) -> dict[str, Price]:
    import yaml

    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    fields = set(Price.__dataclass_fields__)
    return {
        model: Price(**{k: v for k, v in spec.items() if k in fields})
        for model, spec in (data.get("models") or {}).items()
    }


def usage_dict(u: Usage) -> dict[str, Any]:
    return {**asdict(u), "cache_miss_tokens": u.cache_miss_tokens, "total_tokens": u.total_tokens}
