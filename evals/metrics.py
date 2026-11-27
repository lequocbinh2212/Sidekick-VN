"""Metrics with uncertainty: every headline number gets a bootstrap 95% interval."""

from __future__ import annotations

import random
from dataclasses import dataclass
from math import comb


@dataclass(frozen=True)
class Estimate:
    value: float
    low: float
    high: float
    n: int

    def __str__(self) -> str:
        return f"{self.value:.3f} [{self.low:.3f}, {self.high:.3f}] (n={self.n})"

    def to_dict(self) -> dict[str, float | int]:
        return {
            "value": round(self.value, 4),
            "ci95_low": round(self.low, 4),
            "ci95_high": round(self.high, 4),
            "n": self.n,
        }


def bootstrap(values: list[float], resamples: int = 1000, seed: int = 0) -> Estimate:
    """Mean with a percentile bootstrap 95% CI. Small eval sets have wide intervals: report them."""
    if not values:
        return Estimate(float("nan"), float("nan"), float("nan"), 0)
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(resamples))
    return Estimate(
        sum(values) / n, means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1], n
    )


def recall_at_k(ranked: list[str], gold: list[str], k: int) -> float:
    """1 if any gold chunk is in the top k (each question needs one supporting passage)."""
    return float(any(g in ranked[:k] for g in gold))


def reciprocal_rank(ranked: list[str], gold: list[str], k: int = 10) -> float:
    for rank, chunk_id in enumerate(ranked[:k], 1):
        if chunk_id in gold:
            return 1.0 / rank
    return 0.0


def pass_hat_k(n: int, c: int, k: int) -> float:
    """τ-bench pass^k: probability that k i.i.d. attempts at a task all succeed."""
    return comb(c, k) / comb(n, k) if n >= k else float("nan")
