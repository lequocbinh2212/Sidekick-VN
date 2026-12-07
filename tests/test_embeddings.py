"""Embedding cache, Gemini and local embedders, offline (no network, no tokens, no download)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from sidekick.config import Settings
from sidekick.retrieval.embeddings import CachedEmbedder, GeminiEmbedder, make_embedder


class CountingEmbedder:
    """Fake embedder that records every text it was asked to embed."""

    def __init__(self, name: str = "fake:1") -> None:
        self.name, self.calls = name, []

    def _vec(self, text: str, kind: str) -> list[float]:
        return [float(len(text)), 1.0 if kind == "query" else 0.0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += texts
        return [self._vec(t, "document") for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.calls.append(text)
        return self._vec(text, "query")


def test_cache_embeds_each_text_once_and_survives_restarts(tmp_path: Path) -> None:
    path = tmp_path / "embeddings.sqlite"
    inner = CountingEmbedder()
    cached = CachedEmbedder(inner, path)

    first = cached.embed_documents(["phí rút tiền", "hạn mức", "phí rút tiền"])
    assert inner.calls == ["phí rút tiền", "hạn mức"]  # the duplicate is embedded once
    assert cached.embed_documents(["hạn mức", "phí rút tiền"]) == [first[1], first[0]]
    assert inner.calls == ["phí rút tiền", "hạn mức"]  # all from cache

    q = cached.embed_query("phí rút tiền")  # same text, other kind: its own vector
    assert q != first[0] and inner.calls[-1] == "phí rút tiền"
    cached.embed_query("phí rút tiền")
    assert len(inner.calls) == 3

    restarted_inner = CountingEmbedder()
    restarted = CachedEmbedder(restarted_inner, path)  # e.g. the next ingest or API start
    assert restarted.embed_documents(["phí rút tiền"]) == [first[0]]
    assert restarted.embed_query("phí rút tiền") == q
    assert restarted_inner.calls == []


def test_cache_keys_include_the_model(tmp_path: Path) -> None:
    path = tmp_path / "embeddings.sqlite"
    CachedEmbedder(CountingEmbedder("gemini:a:768"), path).embed_documents(["x"])
    other = CountingEmbedder("gemini:a:1536")
    CachedEmbedder(other, path).embed_documents(["x"])
    assert other.calls == ["x"]  # another size is another model: never served a stale vector


class FakeModels:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []

    def embed_content(self, *, model: str, contents: list[str], config: Any) -> Any:
        self.requests.append(
            {
                "model": model,
                "n": len(contents),
                "task": config.task_type,
                "dim": config.output_dimensionality,
            }
        )
        values = [[3.0, 4.0] + [0.0] * (config.output_dimensionality - 2) for _ in contents]
        return SimpleNamespace(embeddings=[SimpleNamespace(values=v) for v in values])


def test_gemini_uses_task_types_batches_and_normalises() -> None:
    embedder = GeminiEmbedder(api_key="test-key", model="gemini-embedding-001", dim=768)
    fake = FakeModels()
    embedder.client = SimpleNamespace(models=fake)  # type: ignore[assignment]

    docs = embedder.embed_documents([f"đoạn {i}" for i in range(250)])
    query = embedder.embed_query("phí rút tiền về ngân hàng")

    assert [r["n"] for r in fake.requests] == [100, 100, 50, 1]
    assert {r["task"] for r in fake.requests[:3]} == {"RETRIEVAL_DOCUMENT"}
    assert fake.requests[3]["task"] == "RETRIEVAL_QUERY"
    assert {r["dim"] for r in fake.requests} == {768}
    assert len(docs) == 250 and len(query) == 768
    assert np.isclose(np.linalg.norm(query), 1.0)  # 3-4-5 vector scaled to unit length
    assert embedder.name == "gemini:gemini-embedding-001:768"


def test_make_embedder_builds_cached_gemini(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        embedding_provider="gemini",
        embedding_model="gemini-embedding-001",
        embedding_dim=1536,
        llm_api_key="test-key",
        index_dir=str(tmp_path),
    )
    embedder = make_embedder(settings)
    assert isinstance(embedder, CachedEmbedder)
    assert isinstance(embedder.inner, GeminiEmbedder)
    assert embedder.name == "gemini:gemini-embedding-001:1536"
    assert settings.embedding_cache_path.exists()


def test_make_embedder_builds_cached_local(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeSentenceTransformer:
        def __init__(self, model: str) -> None:
            self.model = model

        def encode(self, texts: list[str], normalize_embeddings: bool) -> np.ndarray:
            return np.ones((len(texts), 4), dtype=np.float32) / 2

    fake_module = type(sys)("sentence_transformers")
    fake_module.SentenceTransformer = FakeSentenceTransformer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

    settings = Settings(
        _env_file=None,
        embedding_provider="local",
        index_dir=str(tmp_path),
    )
    embedder = make_embedder(settings)
    assert isinstance(embedder, CachedEmbedder)
    assert embedder.name == "local:AITeamVN/Vietnamese_Embedding"
    assert embedder.embed_query("phí rút tiền") == [0.5] * 4
    assert settings.embedding_cache_path.exists()
