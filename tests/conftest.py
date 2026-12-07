from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest

from sidekick.retrieval.chunking import Chunk, chunk_corpus
from sidekick.retrieval.documents import load_corpus
from sidekick.wallet.approval import DeviceKey, approval_message
from sidekick.wallet.seed import seed
from sidekick.wallet.service import WalletService

ROOT = Path(__file__).resolve().parents[1]
TODAY = dt.date(2026, 11, 20)


@pytest.fixture
def wallet() -> WalletService:
    w = WalletService(":memory:", today=lambda: TODAY)
    seed(w)
    return w


@pytest.fixture(scope="session")
def chunks() -> list[Chunk]:
    return chunk_corpus(load_corpus(ROOT / "data/corpus/help_center"))


def sign_on_device(
    wallet: WalletService, user_id: str, draft: dict, device: DeviceKey | None = None
) -> dict[str, str]:
    """Act as the user's phone: register a device key and sign the card. Returns commit kwargs."""
    device = device or DeviceKey()
    device_id = wallet.register_device(user_id, device.public_key_hex)["device_id"]
    return {"device_id": device_id, "signature": device.sign(approval_message(user_id, draft))}
