"""Pluggable embedders. Swapping the model is a config change, which keeps ablations cheap.

Every API-backed embedder is wrapped in `CachedEmbedder`, so a text is embedded once per model:
rebuilding the index or asking a question seen before costs no tokens.
"""

from __future__ import annotations

import hashlib
import logging
import sqlite3
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from sidekick.config import Settings
from sidekick.obs import log_event
from sidekick.usage import Usage, record, record_cached, tracking
from sidekick.vi.tokenize import document_tokens

log = logging.getLogger(__name__)


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class OpenAICompatibleEmbedder:
    """Any /v1/embeddings endpoint: OpenAI, Gemini's OpenAI layer, a TEI or vLLM server."""

    def __init__(self, base_url: str, api_key: str, model: str, batch_size: int = 64) -> None:
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model, self.batch_size, self.name = model, batch_size, f"openai:{model}"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            response = self.client.embeddings.create(model=self.model, input=batch)
            vectors.extend(item.embedding for item in sorted(response.data, key=lambda d: d.index))
            tokens = getattr(getattr(response, "usage", None), "prompt_tokens", 0) or 0
            record(Usage("embedding", self.model, input_tokens=tokens))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class GeminiEmbedder:
    """Google's gemini-embedding-001 (multilingual, Vietnamese included) via the google-genai SDK.

    Documents and queries use the retrieval task types, which embed them differently on purpose.
    `dim` truncates the vector (Matryoshka); only the full 3072-d output comes back unit-length,
    so vectors are L2-normalised here. 429 and 5xx responses are retried with backoff.
    """

    batch_size = 100  # texts per batchEmbedContents request

    def __init__(self, api_key: str, model: str = "gemini-embedding-001", dim: int = 768) -> None:
        from google import genai
        from google.genai import types

        retry = types.HttpRetryOptions(attempts=5, initial_delay=2.0, max_delay=60.0)
        self.client = genai.Client(
            api_key=api_key, http_options=types.HttpOptions(retry_options=retry)
        )
        self.model, self.dim, self.name = model, dim, f"gemini:{model}:{dim}"

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        from google.genai import types

        config = types.EmbedContentConfig(task_type=task_type, output_dimensionality=self.dim)
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch: list[Any] = texts[start : start + self.batch_size]  # SDK hints want a wider list
            response = self.client.models.embed_content(
                model=self.model, contents=batch, config=config
            )
            for item in response.embeddings or []:
                v = np.asarray(item.values, dtype=np.float32)
                vectors.append((v / (np.linalg.norm(v) or 1.0)).tolist())
            if tracking():
                record(self.usage_for(batch))
        if len(vectors) != len(texts):
            raise RuntimeError(f"Gemini returned {len(vectors)} embeddings for {len(texts)} texts")
        return vectors

    def usage_for(self, texts: list[str]) -> Usage:
        """Billable usage of embedding these texts. The embed API reports no token counts, so
        they come from the free count_tokens endpoint (exact for this model)."""
        contents: list[Any] = list(texts)
        tokens = self.client.models.count_tokens(model=self.model, contents=contents).total_tokens
        return Usage("embedding", self.model, input_tokens=tokens or 0)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "RETRIEVAL_QUERY")[0]


def cache_key(name: str, kind: str, text: str) -> str:
    """Cache key: embedder name (model), kind (document or query) and the text itself."""
    return hashlib.sha256(f"{name}\n{kind}\n{text}".encode()).hexdigest()


class CachedEmbedder:
    """Persistent cache in front of any embedder (SQLite, float32 vectors).

    The key hashes the embedder name (model and dimension), the kind (document or query) and the
    text, so changing model or size never returns a stale vector. Only hashes are stored, not the
    texts themselves.
    """

    def __init__(self, inner: Embedder, path: Path) -> None:
        self.inner, self.name = inner, inner.name
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS embeddings (key TEXT PRIMARY KEY, vector BLOB NOT NULL)"
        )
        self._conn.commit()
        self._lock = threading.Lock()

    def _key(self, kind: str, text: str) -> str:
        return cache_key(self.name, kind, text)

    def _get(
        self, kind: str, texts: list[str], compute: Callable[[list[str]], list[list[float]]]
    ) -> list[list[float]]:
        keys = [self._key(kind, t) for t in texts]
        with self._lock:
            found: dict[str, bytes] = {}
            for key in set(keys):
                row = self._conn.execute(
                    "SELECT vector FROM embeddings WHERE key = ?", (key,)
                ).fetchone()
                if row is not None:
                    found[key] = row[0]
        missing = list(dict.fromkeys(t for t, k in zip(texts, keys, strict=True) if k not in found))
        if missing:
            new = {
                self._key(kind, t): np.asarray(v, dtype=np.float32).tobytes()
                for t, v in zip(missing, compute(missing), strict=True)
            }
            with self._lock, self._conn:
                self._conn.executemany(
                    "INSERT OR REPLACE INTO embeddings VALUES (?, ?)", new.items()
                )
            found.update(new)
        hits = [t for t, k in zip(texts, keys, strict=True) if t not in missing]
        usage_for = getattr(self.inner, "usage_for", None)
        if hits and usage_for is not None and tracking():
            record_cached(usage_for(hits))
        log_event(log, "embed", embedder=self.name, kind=kind, cached=len(texts) - len(missing))
        return [np.frombuffer(found[k], dtype=np.float32).tolist() for k in keys]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._get("document", texts, self.inner.embed_documents)

    def embed_query(self, text: str) -> list[float]:
        return self._get("query", [text], lambda ts: [self.inner.embed_query(ts[0])])[0]


class LocalEmbedder:
    """sentence-transformers model, e.g. AITeamVN/Vietnamese_Embedding or BAAI/bge-m3."""

    def __init__(self, model: str) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model)
        self.name = f"local:{model}"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = self.model.encode(texts, normalize_embeddings=True).tolist()
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class HashEmbedder:
    """Deterministic bag-of-tokens hashing vectoriser. For tests and CI only, not for quality."""

    def __init__(self, dim: int = 256) -> None:
        self.dim, self.name = dim, f"hash:{dim}"

    def _vector(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in document_tokens(text, accent_free_shadow=False):
            h = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16)
            vec[h % self.dim] += 1.0 if (h >> 8) % 2 else -1.0
        norm = float(np.linalg.norm(vec))
        return (vec / norm if norm else vec).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


DEFAULT_MODELS = {"gemini": "gemini-embedding-001", "local": "AITeamVN/Vietnamese_Embedding"}


def make_embedder(settings: Settings) -> Embedder | None:
    provider = settings.embedding_provider
    if provider == "none":
        return None
    if provider == "hash":
        return HashEmbedder()
    model = settings.embedding_model or DEFAULT_MODELS.get(provider, "")
    if not model:
        raise ValueError(f"EMBEDDING_PROVIDER={provider} needs EMBEDDING_MODEL")
    inner: Embedder
    if provider == "gemini":
        inner = GeminiEmbedder(
            api_key=settings.embedding_api_key or settings.llm_api_key,
            model=model,
            dim=settings.embedding_dim,
        )
    elif provider == "local":
        inner = LocalEmbedder(model)
    else:
        inner = OpenAICompatibleEmbedder(
            base_url=settings.embedding_base_url or settings.llm_base_url,
            api_key=settings.embedding_api_key or settings.llm_api_key,
            model=model,
        )
    return CachedEmbedder(inner, settings.embedding_cache_path)
