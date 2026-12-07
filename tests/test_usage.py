"""Token counter: parsing provider usage, cost, scoping, and the instrumented clients (offline)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from sidekick.retrieval.chunking import Chunk
from sidekick.retrieval.embeddings import CachedEmbedder, GeminiEmbedder
from sidekick.retrieval.rerank import CachedReranker
from sidekick.usage import (
    Price,
    Usage,
    load_prices,
    record,
    record_cached,
    track_usage,
    usage_from_openai,
)

ROOT = Path(__file__).resolve().parents[1]


def test_parses_plain_gemini_usage() -> None:
    u = usage_from_openai("m", {"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14})
    assert (u.input_tokens, u.cache_miss_tokens, u.output_tokens, u.reasoning_tokens) == (
        11,
        11,
        3,
        0,
    )
    assert u.total_tokens == 14


def test_reasoning_inside_completion_openai_style() -> None:
    u = usage_from_openai(
        "m",
        {
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "total_tokens": 150,
            "completion_tokens_details": {"reasoning_tokens": 30},
        },
    )
    assert (u.output_tokens, u.reasoning_tokens, u.total_tokens) == (20, 30, 150)


def test_reasoning_reported_outside_completion_gemini_style() -> None:
    u = usage_from_openai("m", {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 150})
    assert (u.output_tokens, u.reasoning_tokens) == (20, 30)  # thoughts = total - prompt - out


def test_cache_hit_write_and_miss_split() -> None:
    u = usage_from_openai(
        "m",
        {
            "prompt_tokens": 100,
            "completion_tokens": 5,
            "total_tokens": 105,
            "prompt_tokens_details": {"cached_tokens": 60},
            "cache_creation_input_tokens": 10,
        },
    )
    assert (u.cache_hit_tokens, u.cache_write_tokens, u.cache_miss_tokens) == (60, 10, 30)


def test_price_per_case() -> None:
    llm = Price(
        input_per_1m=0.25, cached_input_per_1m=0.025, cache_write_per_1m=0.3, output_per_1m=1.5
    )
    u = Usage(
        "llm",
        "m",
        input_tokens=1_000_000,
        cache_hit_tokens=400_000,
        cache_write_tokens=100_000,
        output_tokens=150_000,
        reasoning_tokens=50_000,
    )
    # miss 500k x 0.25 + hit 400k x 0.025 + write 100k x 0.3 + out (150k + 50k) x 1.5, per 1M
    assert llm.cost(u) == pytest.approx(0.125 + 0.01 + 0.03 + 0.3)
    rerank = Price(per_1k_requests=1.0)
    assert rerank.cost(Usage("rerank", "r", requests=2)) == pytest.approx(0.002)


def test_meters_scope_and_nest() -> None:
    record(Usage("llm", "m", input_tokens=5))  # no meter active: ignored
    with track_usage() as outer:
        record(Usage("llm", "m", input_tokens=1))
        with track_usage() as inner:
            record(Usage("embedding", "e", input_tokens=2))
        record_cached(Usage("rerank", "r"))
    record(Usage("llm", "m", input_tokens=7))  # after exit: ignored
    assert [r.input_tokens for r in inner.records] == [2]
    assert [r.input_tokens for r in outer.records] == [1, 2, 0]
    totals = outer.totals()
    assert totals["llm_input_tokens"] == 1 and totals["embedding_input_tokens"] == 2
    assert totals["rerank_requests"] == 1 and totals["billed_rerank_requests"] == 0
    assert totals["local_cache_hits"] == 1


def test_billed_versus_list_cost_and_unpriced_models() -> None:
    prices = {"e": Price(input_per_1m=1.0)}
    with track_usage() as m:
        record(Usage("embedding", "e", input_tokens=1000))
        record_cached(Usage("embedding", "e", input_tokens=3000))
        record(Usage("embedding", "local:x", input_tokens=99))  # local model: free, not flagged
        record(Usage("llm", "mystery", input_tokens=1))
    cost = m.cost(prices)
    assert cost["billed_usd"] == pytest.approx(0.001)
    assert cost["list_usd"] == pytest.approx(0.004)
    assert cost["unpriced_models"] == ["mystery"]


def test_pricing_file_loads() -> None:
    prices = load_prices(ROOT / "evals/pricing.yaml")
    assert {
        "gemini-3.1-flash-lite",
        "gemini-embedding-001",
        "semantic-ranker-default@latest",
    } <= set(prices)
    assert (
        prices["gemini-3.1-flash-lite"].output_per_1m > prices["gemini-3.1-flash-lite"].input_per_1m
    )


# --- instrumented clients ----------------------------------------------------------------------
def test_llm_client_records_usage() -> None:
    from sidekick.llm.client import OpenAICompatibleChat

    chat = OpenAICompatibleChat(base_url="http://localhost:1", api_key="k", model="gemini-x")
    message = SimpleNamespace(content="Hà Nội", tool_calls=None)
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        usage=SimpleNamespace(
            prompt_tokens=11,
            completion_tokens=3,
            model_dump=lambda: {"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14},
        ),
    )
    chat.client = SimpleNamespace(  # type: ignore[assignment]
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: response))
    )
    with track_usage() as m:
        chat.chat([{"role": "user", "content": "thủ đô?"}])
    assert m.records == [Usage("llm", "gemini-x", input_tokens=11, output_tokens=3)]


class FakeGeminiModels:
    def __init__(self) -> None:
        self.counted: list[list[str]] = []

    def embed_content(self, *, model: str, contents: list[str], config: Any) -> Any:
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0, 0.0]) for _ in contents])

    def count_tokens(self, *, model: str, contents: list[str]) -> Any:
        self.counted.append(list(contents))
        return SimpleNamespace(total_tokens=10 * len(contents))


def test_gemini_embedder_counts_tokens_only_while_measuring(tmp_path: Path) -> None:
    gemini = GeminiEmbedder(api_key="k", dim=2)
    fake = FakeGeminiModels()
    gemini.client = SimpleNamespace(models=fake)  # type: ignore[assignment]

    gemini.embed_query("a")
    assert fake.counted == []  # the app itself never pays for counting

    cached = CachedEmbedder(gemini, tmp_path / "e.sqlite")
    with track_usage() as m:
        cached.embed_documents(["x", "y"])  # API call: billed
        cached.embed_documents(["x", "y"])  # cache: recorded as list cost only
    t = m.totals()
    assert t["embedding_input_tokens"] == 40 and t["billed_tokens"] == 20
    assert t["local_cache_hits"] == 1


def test_cached_vertex_query_counts_as_list_cost(tmp_path: Path) -> None:
    class FakeVertex:
        name, model = "vertex:m", "m"

        def rerank(self, query: str, chunks: list[Chunk]) -> list[float]:
            record(self.usage_for(chunks))
            return [0.5] * len(chunks)

        def usage_for(self, chunks: list[Chunk]) -> Usage:
            return Usage("rerank", self.model, requests=1)

    chunks = [Chunk(f"c#{i}", "c", "T", "S", f"text {i}") for i in range(3)]
    cached = CachedReranker(FakeVertex(), tmp_path / "r.sqlite")
    with track_usage() as m:
        cached.rerank("q", chunks)
        cached.rerank("q", chunks)
    t = m.totals()
    assert t["rerank_requests"] == 2 and t["billed_rerank_requests"] == 1
