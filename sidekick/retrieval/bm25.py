"""Okapi BM25, small and dependency-free (the corpus is hundreds of chunks, not millions)."""

from __future__ import annotations

import math
from collections import Counter


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self._tf: list[Counter[str]] = []
        self._len: list[int] = []
        self._idf: dict[str, float] = {}
        self._avg_len = 0.0

    def fit(self, corpus_tokens: list[list[str]]) -> BM25Index:
        self._tf = [Counter(tokens) for tokens in corpus_tokens]
        self._len = [len(tokens) for tokens in corpus_tokens]
        n = len(corpus_tokens)
        self._avg_len = sum(self._len) / n if n else 0.0
        df: Counter[str] = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        return self

    def score(self, query: list[str], idx: int) -> float:
        tf, length = self._tf[idx], self._len[idx]
        norm = self.k1 * (1 - self.b + self.b * length / (self._avg_len or 1))
        total = 0.0
        for term in query:
            freq = tf.get(term, 0)
            if freq:
                total += self._idf[term] * freq * (self.k1 + 1) / (freq + norm)
        return total

    def search(self, query: list[str], top_n: int = 20) -> list[tuple[int, float]]:
        scored = ((i, self.score(query, i)) for i in range(len(self._tf)))
        hits = [(i, s) for i, s in scored if s > 0]
        return sorted(hits, key=lambda x: x[1], reverse=True)[:top_n]
