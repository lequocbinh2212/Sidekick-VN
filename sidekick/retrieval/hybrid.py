"""Hybrid retrieval: BM25 + dense vectors, fused with reciprocal rank fusion, filtered by date.

Why both: BM25 nails exact terms users and documents share ("3.300đ", "Thông tư 41", "VietQR");
dense vectors catch paraphrases ("mất phí không" vs "được miễn phí"). RRF combines rankings
without having to calibrate BM25 scores against cosine similarities.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import bm25s
import numpy as np

from sidekick.config import Settings
from sidekick.retrieval.chunking import Chunk, chunk_corpus
from sidekick.retrieval.documents import load_corpus
from sidekick.retrieval.embeddings import Embedder, make_embedder
from sidekick.retrieval.rerank import (
    CachedReranker,
    LocalReranker,
    Reranker,
    RerankerUnavailable,
    VertexReranker,
)
from sidekick.vi.normalize import normalize_text
from sidekick.vi.tokenize import document_tokens, query_tokens

log = logging.getLogger(__name__)
Mode = Literal["hybrid", "bm25", "dense"]


class DenseStore(Protocol):
    def exists(self) -> bool: ...
    def recreate(self, dim: int) -> None: ...
    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None: ...
    def search(self, vector: list[float], limit: int) -> list[tuple[str, float]]: ...


class InMemoryDenseStore:
    """Cosine search in NumPy; used in tests and as a no-infrastructure fallback."""

    def __init__(self) -> None:
        self._ids: list[str] = []
        self._matrix = np.zeros((0, 0), dtype=np.float32)

    def exists(self) -> bool:
        return bool(self._ids)

    def recreate(self, dim: int) -> None:
        self._ids, self._matrix = [], np.zeros((0, dim), dtype=np.float32)

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        self._ids += [c.chunk_id for c in chunks]
        new = np.asarray(vectors, dtype=np.float32)
        self._matrix = new if self._matrix.size == 0 else np.vstack([self._matrix, new])

    def search(self, vector: list[float], limit: int) -> list[tuple[str, float]]:
        q = np.asarray(vector, dtype=np.float32)
        norms = np.linalg.norm(self._matrix, axis=1) * (np.linalg.norm(q) or 1.0)
        sims = self._matrix @ q / np.where(norms == 0, 1.0, norms)
        order = np.argsort(-sims)[:limit]
        return [(self._ids[i], float(sims[i])) for i in order]


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None
    rerank_score: float | None = None


class HybridRetriever:
    def __init__(
        self,
        chunks: list[Chunk],
        *,
        mode: Mode = "hybrid",
        embedder: Embedder | None = None,
        dense: DenseStore | None = None,
        accent_free_shadow: bool = True,
        rrf_k: int = 60,
        candidates: int = 20,
        reranker: Reranker | None = None,
        rerank_candidates: int = 20,
    ) -> None:
        self.chunks = chunks
        self.reranker, self.rerank_candidates = reranker, rerank_candidates
        self._by_id = {c.chunk_id: i for i, c in enumerate(chunks)}
        self.shadow, self.rrf_k, self.candidates = accent_free_shadow, rrf_k, candidates
        self.embedder, self.dense = embedder, dense
        # Lucene-variant Okapi BM25 (k1=1.5, b=0.75); float64 so ties rank deterministically
        self.bm25 = bm25s.BM25(k1=1.5, b=0.75, method="lucene", dtype="float64")
        self.bm25.index(
            [document_tokens(c.index_text, accent_free_shadow) for c in chunks],
            show_progress=False,
        )
        has_dense = embedder is not None and dense is not None
        if mode != "bm25" and not has_dense:
            log.warning("No embedder/vector index available: falling back to BM25 only")
        self.mode: Mode = mode if has_dense else "bm25"

    def _bm25_ranking(self, query: str, valid: set[int]) -> list[int]:
        tokens = query_tokens(query, self.shadow)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        top = np.argsort(-scores, kind="stable")[: self.candidates * 3]
        return [int(i) for i in top if scores[i] > 0 and i in valid][: self.candidates]

    def _dense_ranking(self, query: str, valid: set[int]) -> list[int]:
        assert self.embedder is not None and self.dense is not None
        hits = self.dense.search(self.embedder.embed_query(query), limit=self.candidates * 3)
        ranked = [self._by_id[cid] for cid, _ in hits if cid in self._by_id]
        return [i for i in ranked if i in valid][: self.candidates]

    def retrieve(
        self, query: str, top_k: int = 5, as_of: dt.date | None = None
    ) -> list[RetrievedChunk]:
        query = normalize_text(query)
        day = as_of or dt.date.today()
        valid = {i for i, c in enumerate(self.chunks) if c.is_valid_on(day)}

        bm25 = self._bm25_ranking(query, valid) if self.mode != "dense" else []
        dense = self._dense_ranking(query, valid) if self.mode != "bm25" else []
        bm25_rank = {idx: r for r, idx in enumerate(bm25, 1)}
        dense_rank = {idx: r for r, idx in enumerate(dense, 1)}

        scores: dict[int, float] = {}
        for ranks in (bm25_rank, dense_rank):
            for idx, r in ranks.items():
                scores[idx] = scores.get(idx, 0.0) + 1.0 / (self.rrf_k + r)
        ordered = sorted(scores, key=lambda i: scores[i], reverse=True)
        reranked = self._rerank(query, ordered[: self.rerank_candidates])
        if reranked:
            ordered = sorted(reranked, key=lambda i: reranked[i], reverse=True)
        return [
            RetrievedChunk(
                self.chunks[i], scores[i], bm25_rank.get(i), dense_rank.get(i), reranked.get(i)
            )
            for i in ordered[:top_k]
        ]

    def _rerank(self, query: str, pool: list[int]) -> dict[int, float]:
        """Cross-encoder scores for the pool; empty (keep the fused order) if unavailable."""
        if self.reranker is None or not pool:
            return {}
        try:
            scores = self.reranker.rerank(query, [self.chunks[i] for i in pool])
        except RerankerUnavailable as exc:  # e.g. API disabled: switch off, say so once
            log.error("Reranker %s switched off for this process: %s", self.reranker.name, exc)
            self.reranker = None
            return {}
        except Exception as exc:  # a transient outage must not break retrieval
            log.warning("Reranker %s failed, keeping the fused order: %s", self.reranker.name, exc)
            return {}
        return dict(zip(pool, scores, strict=True))


# --- persistence -------------------------------------------------------------------------------
def save_chunks(chunks: list[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> list[Chunk]:
    with path.open(encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f if line.strip()]


def meta_path(settings: Settings) -> Path:
    return Path(settings.index_dir) / "meta.json"


def build_retriever(settings: Settings) -> HybridRetriever:
    """Load the chunk index (building it from the corpus if needed) and attach the vector store."""
    if settings.chunks_path.exists():
        chunks = load_chunks(settings.chunks_path)
    else:
        log.warning("No chunk index at %s; chunking the corpus in memory", settings.chunks_path)
        chunks = chunk_corpus(load_corpus(Path(settings.corpus_dir) / "help_center"))

    embedder: Embedder | None = None
    dense: DenseStore | None = None
    if settings.retrieval_mode != "bm25" and settings.embedding_provider != "none":
        embedder = make_embedder(settings)
        meta = json.loads(meta_path(settings).read_text()) if meta_path(settings).exists() else {}
        # Use the vectors only if the last ingest wrote them with this embedder to this collection:
        # another collection may hold vectors of another model (or size) and fail at query time.
        if (
            embedder is not None
            and meta.get("embedder") == embedder.name
            and meta.get("collection") == settings.qdrant_collection
        ):
            from sidekick.retrieval.dense import QdrantStore

            store = QdrantStore(
                settings.qdrant_collection, settings.qdrant_url, settings.qdrant_path
            )
            dense = store if store.exists() else None
        else:
            log.warning(
                "Vector index missing or built with another embedder or collection; "
                "run `make ingest`"
            )
    return HybridRetriever(
        chunks,
        mode=settings.retrieval_mode,
        embedder=embedder if dense else None,
        dense=dense,
        accent_free_shadow=settings.bm25_accent_free_shadow,
        rrf_k=settings.rrf_k,
        candidates=settings.retrieval_candidates,
        reranker=make_reranker(settings),
        rerank_candidates=settings.rerank_candidates,
    )


DEFAULT_RERANK_MODELS = {
    "local": "thanhtantran/Vietnamese_Reranker",
    "vertex": "semantic-ranker-default@latest",
}


def make_reranker(settings: Settings) -> Reranker | None:
    if settings.reranker == "none":
        return None
    model = settings.rerank_model or DEFAULT_RERANK_MODELS[settings.reranker]
    if settings.reranker == "local":
        return CachedReranker(LocalReranker(model), settings.rerank_cache_path)
    if not Path(settings.vertex_credentials).exists():
        log.warning("RERANKER=vertex but %s is missing; not reranking", settings.vertex_credentials)
        return None
    vertex = VertexReranker.from_key_file(
        settings.vertex_credentials, model, settings.vertex_project
    )
    return CachedReranker(vertex, settings.rerank_cache_path)
