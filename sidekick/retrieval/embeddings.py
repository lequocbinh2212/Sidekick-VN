"""Pluggable embedders. Swapping the model is a config change, which keeps ablation A1 cheap."""

from __future__ import annotations

import hashlib
from typing import Protocol

import numpy as np

from sidekick.config import Settings
from sidekick.vi.tokenize import document_tokens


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
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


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


def make_embedder(settings: Settings) -> Embedder | None:
    provider = settings.embedding_provider
    if provider == "none":
        return None
    if provider == "hash":
        return HashEmbedder()
    if not settings.embedding_model:
        raise ValueError(f"EMBEDDING_PROVIDER={provider} needs EMBEDDING_MODEL")
    if provider == "local":
        return LocalEmbedder(settings.embedding_model)
    return OpenAICompatibleEmbedder(
        base_url=settings.embedding_base_url or settings.llm_base_url,
        api_key=settings.embedding_api_key or settings.llm_api_key,
        model=settings.embedding_model,
    )
