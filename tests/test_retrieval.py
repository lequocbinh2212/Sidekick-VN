"""Unit tests for the retrieval pipeline: parsing, chunking, BM25, date filtering, fusion.

These check deterministic contracts on tiny hand-made documents. Retrieval *quality* on the
real corpus (Recall@k over 61 questions) is measured by `evals/run.py --tracks offline` and
gated in CI by data/eval/thresholds.yaml.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest

from sidekick.config import Settings
from sidekick.retrieval.chunking import Chunk, chunk_corpus, chunk_document
from sidekick.retrieval.documents import parse_markdown
from sidekick.retrieval.embeddings import HashEmbedder
from sidekick.retrieval.hybrid import HybridRetriever, InMemoryDenseStore, build_retriever
from sidekick.retrieval.ingest import ingest

from .conftest import TODAY

FEES = """---
doc_id: t-fee
title: Phí rút tiền
effective_from: 2025-01-01
---
# Phí rút tiền

Ví Demo hỗ trợ rút tiền về ngân hàng liên kết.

## Biểu phí
Rút tiền về ngân hàng miễn phí 5 lần mỗi tháng.

> Ghi chú biên tập: không phải nội dung.

## Biểu phí
Từ lần thứ 6, phí là 3.300đ mỗi giao dịch.
"""

TOPUP_OLD = """---
doc_id: t-topup-v1
title: Nạp tiền mặt
effective_from: 2025-01-01
effective_to: 2025-06-30
---
## Nạp tiền mặt
Nạp tiền mặt tại cửa hàng tiện lợi, tối đa 10 triệu đồng.
"""

TOPUP_NEW = """---
doc_id: t-topup
title: Nạp tiền mặt
effective_from: 2025-07-01
---
## Nạp tiền mặt
Nạp tiền mặt tại cửa hàng tiện lợi, tối đa 20 triệu đồng.
"""

SECURITY = """---
doc_id: t-sec
title: Bảo mật tài khoản
---
## Mã OTP
Không bao giờ chia sẻ mã OTP cho bất kỳ ai, kể cả nhân viên.
"""


@pytest.fixture(scope="module")
def mini_chunks() -> list[Chunk]:
    docs = [parse_markdown(t) for t in (FEES, TOPUP_OLD, TOPUP_NEW, SECURITY)]
    return chunk_corpus(docs)


def ids(hits: list) -> list[str]:
    return [h.chunk.chunk_id for h in hits]


# --- parsing and chunking ---------------------------------------------------------------------
def test_front_matter_is_required() -> None:
    with pytest.raises(ValueError, match="front matter"):
        parse_markdown("# No metadata\nbody")


def test_chunk_ids_sections_and_skipped_lines() -> None:
    chunks = chunk_document(parse_markdown(FEES))
    assert [c.chunk_id for c in chunks] == [
        "t-fee#tong-quan",
        "t-fee#bieu-phi",
        "t-fee#bieu-phi-2",
    ]
    assert all(c.title == "Phí rút tiền" for c in chunks)
    joined = " ".join(c.text for c in chunks)
    assert "Ghi chú biên tập" not in joined  # "> " editorial notes are not content
    assert "# Phí rút tiền" not in joined  # the article title line is not content


def test_validity_dates_are_inclusive(mini_chunks: list[Chunk]) -> None:
    old = next(c for c in mini_chunks if c.doc_id == "t-topup-v1")
    assert old.is_valid_on(dt.date(2025, 1, 1))
    assert old.is_valid_on(dt.date(2025, 6, 30))
    assert not old.is_valid_on(dt.date(2025, 7, 1))
    assert not old.is_valid_on(dt.date(2024, 12, 31))


# --- BM25 ranking -----------------------------------------------------------------------------
def test_relevant_chunk_ranks_first(mini_chunks: list[Chunk]) -> None:
    r = HybridRetriever(mini_chunks, mode="bm25")
    assert ids(r.retrieve("chia sẻ mã OTP", top_k=3, as_of=TODAY))[0] == "t-sec#ma-otp"
    assert ids(r.retrieve("phí rút tiền lần thứ 6", top_k=3, as_of=TODAY))[0] == "t-fee#bieu-phi-2"


def test_top_k_is_respected(mini_chunks: list[Chunk]) -> None:
    r = HybridRetriever(mini_chunks, mode="bm25")
    assert len(r.retrieve("tiền", top_k=2, as_of=TODAY)) == 2


def test_query_without_diacritics_uses_shadow_tokens(mini_chunks: list[Chunk]) -> None:
    with_shadow = HybridRetriever(mini_chunks, mode="bm25")
    without = HybridRetriever(mini_chunks, mode="bm25", accent_free_shadow=False)
    query = "nhan vien"  # the document says "nhân viên"
    assert ids(with_shadow.retrieve(query, top_k=1, as_of=TODAY)) == ["t-sec#ma-otp"]
    assert ids(without.retrieve(query, top_k=1, as_of=TODAY)) == []


# --- dates: never answer from an expired version ----------------------------------------------
def test_expired_version_is_never_returned(mini_chunks: list[Chunk]) -> None:
    r = HybridRetriever(mini_chunks, mode="bm25")
    now = ids(r.retrieve("nạp tiền mặt tối đa", top_k=5, as_of=TODAY))
    assert "t-topup#nap-tien-mat" in now
    assert not any(cid.startswith("t-topup-v1") for cid in now)

    back_then = ids(r.retrieve("nạp tiền mặt tối đa", top_k=5, as_of=dt.date(2025, 3, 1)))
    assert "t-topup-v1#nap-tien-mat" in back_then
    assert "t-topup#nap-tien-mat" not in back_then  # not yet in force


def test_real_corpus_hides_superseded_article(chunks: list[Chunk]) -> None:
    r = HybridRetriever(chunks, mode="bm25")
    hits = r.retrieve("Nạp tiền vào ví (phiên bản cũ)", top_k=10, as_of=TODAY)
    assert hits and all(h.chunk.doc_id != "hc-004-v1" for h in hits)


# --- hybrid fusion ----------------------------------------------------------------------------
def test_hybrid_without_vectors_falls_back_to_bm25(mini_chunks: list[Chunk]) -> None:
    assert HybridRetriever(mini_chunks, mode="hybrid").mode == "bm25"


def test_vectors_are_used_only_from_the_ingested_collection(tmp_path: Path) -> None:
    """Another collection may hold vectors of another model: never query it."""
    from sidekick.retrieval.dense import QdrantStore

    def settings(collection: str) -> Settings:
        return Settings(
            embedding_provider="hash",
            reranker="none",
            retrieval_mode="hybrid",
            index_dir=str(tmp_path / "index"),
            qdrant_url="",
            qdrant_path=str(tmp_path / "qdrant"),
            qdrant_collection=collection,
        )

    ingest(settings("ingested"))
    other = QdrantStore("other", "", str(tmp_path / "qdrant"))  # leftover, 8-d vectors
    other.recreate(dim=8)
    other.upsert([Chunk("x#y", "x", "t", "s", "text")], [[0.1] * 8])
    other.client.close()

    ingested = build_retriever(settings("ingested"))
    assert ingested.mode == "hybrid"
    assert isinstance(ingested.dense, QdrantStore)
    ingested.dense.client.close()  # embedded Qdrant allows one client at a time

    retriever = build_retriever(settings("other"))
    assert retriever.mode == "bm25" and retriever.dense is None
    assert retriever.retrieve("phí rút tiền", top_k=1)


def test_rrf_scores_are_sum_of_reciprocal_ranks(mini_chunks: list[Chunk]) -> None:
    embedder, store = HashEmbedder(), InMemoryDenseStore()
    store.recreate(embedder.dim)
    store.upsert(mini_chunks, embedder.embed_documents([c.index_text for c in mini_chunks]))
    r = HybridRetriever(mini_chunks, mode="hybrid", embedder=embedder, dense=store, rrf_k=60)
    assert r.mode == "hybrid"

    hits = r.retrieve("chia sẻ mã OTP", top_k=5, as_of=TODAY)
    assert hits[0].chunk.chunk_id == "t-sec#ma-otp"
    for h in hits:
        expected = sum(1 / (60 + rank) for rank in (h.bm25_rank, h.dense_rank) if rank)
        assert h.score == pytest.approx(expected)
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
