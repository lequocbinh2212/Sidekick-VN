from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest

from sidekick.retrieval.chunking import Chunk, chunk_corpus
from sidekick.retrieval.documents import load_corpus
from sidekick.wallet.seed import seed
from sidekick.wallet.service import WalletService

ROOT = Path(__file__).resolve().parents[1]
SECRET = "test-secret"
TODAY = dt.date(2026, 11, 20)


@pytest.fixture
def wallet() -> WalletService:
    w = WalletService(":memory:", SECRET, today=lambda: TODAY)
    seed(w)
    return w


@pytest.fixture(scope="session")
def chunks() -> list[Chunk]:
    return chunk_corpus(load_corpus(ROOT / "data/corpus/help_center"))
