"""Reranking: a cross-encoder reads the query and each candidate together and scores them.

The first stage (BM25 + dense, fused with RRF) finds candidates cheaply; the reranker reorders the
best of them. Vertex AI's Ranking API is the hosted option. Scores are per (query, passage) pair,
so they are cached like embeddings: a repeated question costs no API call.
"""

from __future__ import annotations

import hashlib
import logging
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Protocol

import httpx

from sidekick.obs import log_event
from sidekick.retrieval.chunking import Chunk
from sidekick.usage import Usage, record, record_cached, tracking

log = logging.getLogger(__name__)

RANK_URL = (
    "https://discoveryengine.googleapis.com/v1/projects/{project}/locations/global/"
    "rankingConfigs/default_ranking_config:rank"
)


class RerankerUnavailable(RuntimeError):
    """The reranker cannot succeed until its configuration changes; stop calling it."""


class Reranker(Protocol):
    name: str

    def rerank(self, query: str, chunks: list[Chunk]) -> list[float]:
        """One relevance score per chunk, in the order given."""
        ...


class VertexReranker:
    """Vertex AI Ranking API (Discovery Engine `rank`), authenticated with a service account key.

    A 4xx answer other than 429 (API disabled, missing permission, bad model) will not fix itself,
    so the reranker switches itself off for the rest of the process instead of calling again.
    """

    retries, backoff_s = 2, 1.0  # extra attempts on 429 / 5xx / connection errors

    def __init__(self, credentials: Any, project: str, model: str, timeout_s: float = 10.0) -> None:
        self._creds, self.project, self.model = credentials, project, model
        self.timeout_s, self.name = timeout_s, f"vertex:{model}"
        self._lock = threading.Lock()
        self._disabled: str | None = None

    @classmethod
    def from_key_file(cls, path: str, model: str, project: str = "") -> VertexReranker:
        from google.oauth2 import service_account

        creds = service_account.Credentials.from_service_account_file(
            path, scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
        return cls(creds, project or creds.project_id, model)

    def _token(self) -> str:
        with self._lock:
            if not self._creds.valid:
                from google.auth.transport.requests import Request

                self._creds.refresh(Request())
            return str(self._creds.token)

    def rerank(self, query: str, chunks: list[Chunk]) -> list[float]:
        if self._disabled:
            raise RerankerUnavailable(self._disabled)
        records = [{"id": c.chunk_id, "title": c.header, "content": c.text} for c in chunks]
        body = {
            "model": self.model,
            "query": query,
            "records": records,
            "topN": len(records),
            "ignoreRecordDetailsInResponse": True,
        }
        for attempt in range(self.retries + 1):
            try:
                response = httpx.post(
                    RANK_URL.format(project=self.project),
                    json=body,
                    headers={"Authorization": f"Bearer {self._token()}"},
                    timeout=self.timeout_s,
                )
            except httpx.TransportError:
                if attempt == self.retries:
                    raise
            else:
                if response.status_code != 429 and response.status_code < 500:
                    break
                if attempt == self.retries:
                    break
            time.sleep(self.backoff_s * 2**attempt)  # transient: back off and try again
        if 400 <= response.status_code < 500 and response.status_code != 429:
            self._disabled = (
                f"Vertex ranking disabled: HTTP {response.status_code} {response.text[:300]}"
            )
            raise RerankerUnavailable(self._disabled)
        response.raise_for_status()
        record(self.usage_for(chunks))
        scores = {r["id"]: float(r.get("score", 0.0)) for r in response.json().get("records", [])}
        return [scores.get(c.chunk_id, 0.0) for c in chunks]

    def usage_for(self, chunks: list[Chunk]) -> Usage:
        """Priced per query; one query covers up to 100 records."""
        return Usage("rerank", self.model, requests=max(1, -(-len(chunks) // 100)))


class LocalReranker:
    """sentence-transformers cross-encoder, e.g. a Vietnamese bge-reranker-v2-m3 fine-tune."""

    def __init__(self, model: str) -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model)
        self.name = f"local:{model}"

    def rerank(self, query: str, chunks: list[Chunk]) -> list[float]:
        pairs = [(query, f"{c.header}\n{c.text}") for c in chunks]
        return [float(s) for s in self.model.predict(pairs)]


class CachedReranker:
    """Persistent cache of (model, query, passage) scores; only unseen pairs reach the API."""

    def __init__(self, inner: Reranker, path: Path) -> None:
        self.inner, self.name = inner, inner.name
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.execute("CREATE TABLE IF NOT EXISTS scores (key TEXT PRIMARY KEY, score REAL)")
        self._conn.commit()
        self._lock = threading.Lock()

    def _key(self, query: str, chunk: Chunk) -> str:
        return hashlib.sha256(
            f"{self.name}\n{query}\n{chunk.header}\n{chunk.text}".encode()
        ).hexdigest()

    def rerank(self, query: str, chunks: list[Chunk]) -> list[float]:
        keys = [self._key(query, c) for c in chunks]
        with self._lock:
            found: dict[str, float] = {}
            for key in keys:
                row = self._conn.execute(
                    "SELECT score FROM scores WHERE key = ?", (key,)
                ).fetchone()
                if row is not None:
                    found[key] = row[0]
        missing = [c for c, k in zip(chunks, keys, strict=True) if k not in found]
        if missing:
            new = {
                self._key(query, c): s
                for c, s in zip(missing, self.inner.rerank(query, missing), strict=True)
            }
            with self._lock, self._conn:
                self._conn.executemany("INSERT OR REPLACE INTO scores VALUES (?, ?)", new.items())
            found.update(new)
        usage_for = getattr(self.inner, "usage_for", None)
        if not missing and usage_for is not None and tracking():
            record_cached(usage_for(chunks))  # what this query costs without the cache
        log_event(log, "rerank", reranker=self.name, cached=len(chunks) - len(missing))
        return [found[k] for k in keys]
