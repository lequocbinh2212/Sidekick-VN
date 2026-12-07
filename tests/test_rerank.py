"""Reranking: retriever integration, cache and the Vertex client, offline (no network)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from sidekick.config import Settings
from sidekick.retrieval import rerank as rerank_module
from sidekick.retrieval.chunking import Chunk
from sidekick.retrieval.hybrid import HybridRetriever, make_reranker
from sidekick.retrieval.rerank import (
    CachedReranker,
    LocalReranker,
    RerankerUnavailable,
    VertexReranker,
)

CHUNKS = [
    Chunk("a#1", "a", "Rút tiền", "Phí", "Phí rút tiền về ngân hàng là 3.300đ từ lần thứ 6."),
    Chunk("b#1", "b", "Nạp tiền", "Phí", "Nạp tiền vào ví từ ngân hàng liên kết miễn phí."),
    Chunk("c#1", "c", "Bảo mật", "Mất máy", "Khi mất điện thoại, khóa ví qua tổng đài."),
]


class KeywordReranker:
    """Fake cross-encoder: favours one chunk id or marker word, records what it was asked."""

    name = "fake:keyword"

    def __init__(self, word: str) -> None:
        self.word, self.seen = word, []

    def rerank(self, query: str, chunks: list[Chunk]) -> list[float]:
        self.seen.append([c.chunk_id for c in chunks])
        return [1.0 if self.word == c.chunk_id or self.word in c.text else 0.1 for c in chunks]


class BrokenReranker:
    name = "fake:broken"

    def rerank(self, query: str, chunks: list[Chunk]) -> list[float]:
        raise RuntimeError("service down")


def test_reranker_reorders_the_fused_candidates() -> None:
    plain = HybridRetriever(CHUNKS, mode="bm25")
    fused = [h.chunk.chunk_id for h in plain.retrieve("phí ngân hàng", top_k=3)]
    assert len(fused) >= 2

    reranker = KeywordReranker(fused[1])  # the cross-encoder prefers the fused runner-up
    hits = HybridRetriever(CHUNKS, mode="bm25", reranker=reranker, rerank_candidates=2).retrieve(
        "phí ngân hàng", top_k=3
    )
    assert reranker.seen == [fused[:2]]  # only the top fused candidates are sent
    assert [h.chunk.chunk_id for h in hits][:2] == [fused[1], fused[0]]
    assert hits[0].rerank_score == 1.0


def test_reranker_failure_keeps_the_fused_order() -> None:
    plain = HybridRetriever(CHUNKS, mode="bm25").retrieve("phí ngân hàng", top_k=3)
    broken = HybridRetriever(CHUNKS, mode="bm25", reranker=BrokenReranker()).retrieve(
        "phí ngân hàng", top_k=3
    )
    assert [h.chunk.chunk_id for h in broken] == [h.chunk.chunk_id for h in plain]
    assert all(h.rerank_score is None for h in broken)


def test_permanent_reranker_failure_switches_it_off() -> None:
    class Unavailable:
        name, calls = "fake:unavailable", 0

        def rerank(self, query: str, chunks: list[Chunk]) -> list[float]:
            self.calls += 1
            raise RerankerUnavailable("HTTP 403 SERVICE_DISABLED")

    fake = Unavailable()
    retriever = HybridRetriever(CHUNKS, mode="bm25", reranker=fake)
    for _ in range(3):
        assert retriever.retrieve("phí ngân hàng", top_k=3)  # still answers from the fused order
    assert fake.calls == 1 and retriever.reranker is None


def test_rerank_cache_scores_each_pair_once(tmp_path: Path) -> None:
    path = tmp_path / "rerank.sqlite"
    inner = KeywordReranker("Phí")
    cached = CachedReranker(inner, path)
    first = cached.rerank("phí rút tiền", CHUNKS[:2])
    assert cached.rerank("phí rút tiền", [CHUNKS[1], CHUNKS[0], CHUNKS[2]])[:2] == first[::-1]
    assert inner.seen == [["a#1", "b#1"], ["c#1"]]  # only the unseen pair was sent

    restarted = KeywordReranker("Phí")
    assert CachedReranker(restarted, path).rerank("phí rút tiền", CHUNKS) == [*first, 0.1]
    assert restarted.seen == []

    edited = Chunk("a#1", "a", "Rút tiền", "Phí", "Phí rút tiền mới: 2.200đ.")
    CachedReranker(restarted, path).rerank("phí rút tiền", [edited])
    assert restarted.seen == [["a#1"]]  # changed text is scored again


class FakeCreds:
    valid, token = True, "test-token"


def _vertex(monkeypatch: pytest.MonkeyPatch, status: int, body: dict[str, Any]) -> list[Any]:
    calls: list[Any] = []

    def fake_post(
        url: str, *, json: dict[str, Any], headers: dict[str, str], timeout: float
    ) -> Any:
        calls.append({"url": url, "json": json, "headers": headers})
        return httpx.Response(status, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(rerank_module.httpx, "post", fake_post)
    return calls


def test_vertex_request_and_score_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _vertex(
        monkeypatch, 200, {"records": [{"id": "c#1", "score": 0.9}, {"id": "a#1", "score": 0.4}]}
    )
    reranker = VertexReranker(FakeCreds(), "my-project", "semantic-ranker-default@latest")
    assert reranker.rerank("mất điện thoại", CHUNKS) == [0.4, 0.0, 0.9]  # unscored → 0
    sent = calls[0]
    assert (
        "/projects/my-project/locations/global/rankingConfigs/default_ranking_config:rank"
        in sent["url"]
    )
    assert sent["headers"]["Authorization"] == "Bearer test-token"
    assert sent["json"]["model"] == "semantic-ranker-default@latest"
    assert sent["json"]["records"][0] == {
        "id": "a#1",
        "title": "Rút tiền > Phí",
        "content": CHUNKS[0].text,
    }


def test_vertex_stops_calling_after_a_permanent_error(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _vertex(monkeypatch, 403, {"error": {"status": "PERMISSION_DENIED"}})
    reranker = VertexReranker(FakeCreds(), "p", "m")
    for _ in range(3):
        with pytest.raises(RuntimeError, match="HTTP 403"):
            reranker.rerank("q", CHUNKS)
    assert len(calls) == 1  # API disabled or no permission: no point calling again


def test_vertex_retries_rate_limits_then_gives_up_for_this_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _vertex(monkeypatch, 429, {"error": {"status": "RESOURCE_EXHAUSTED"}})
    monkeypatch.setattr(rerank_module.time, "sleep", lambda s: None)
    reranker = VertexReranker(FakeCreds(), "p", "m")
    with pytest.raises(httpx.HTTPStatusError):
        reranker.rerank("q", CHUNKS)
    assert len(calls) == 1 + reranker.retries  # retried with backoff, not disabled
    with pytest.raises(httpx.HTTPStatusError):
        reranker.rerank("q", CHUNKS)  # the next question tries again
    assert len(calls) == 2 * (1 + reranker.retries)


def test_make_reranker_respects_settings(tmp_path: Path) -> None:
    assert make_reranker(Settings(_env_file=None, reranker="none")) is None
    missing = Settings(
        _env_file=None, reranker="vertex", vertex_credentials=str(tmp_path / "x.json")
    )
    assert make_reranker(missing) is None


def test_local_reranker_scores_query_passage_pairs(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Any] = []

    class FakeCrossEncoder:
        def __init__(self, model: str) -> None:
            seen.append(model)

        def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
            seen.append(pairs)
            return [float(len(p)) for _, p in pairs]

    fake_module = type(sys)("sentence_transformers")
    fake_module.CrossEncoder = FakeCrossEncoder  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

    reranker = make_reranker(
        Settings(_env_file=None, reranker="local")  # empty RERANK_MODEL = default model
    )
    assert reranker is not None and reranker.name == "local:thanhtantran/Vietnamese_Reranker"
    scores = LocalReranker("m").rerank("mất điện thoại", CHUNKS[:2])
    assert seen[-1] == [("mất điện thoại", f"{c.header}\n{c.text}") for c in CHUNKS[:2]]
    assert scores == [float(len(f"{c.header}\n{c.text}")) for c in CHUNKS[:2]]
