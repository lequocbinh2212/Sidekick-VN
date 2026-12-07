"""Transfer approval: a signature from the user's device, checked by the wallet.

Each device holds an Ed25519 private key; the wallet stores only the matching public key,
registered once per device. To approve a transfer, the device signs the details it shows on the
confirmation card. The wallet rebuilds the same message from its own draft record and verifies the
signature before it commits. The server, the agent and the LLM hold no key that can sign, so no
model output can approve a transfer, and a signature over one draft, or over details other than the
ones the wallet holds, does not verify.

In this demo the Streamlit UI plays the device. On a phone the private key would live in the Secure
Enclave or Android Keystore and be unlocked by Face ID or a PIN.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

# What the confirmation card shows, plus the draft id that ties it to one ledger row.
SIGNED_FIELDS = ("draft_id", "amount", "recipient_name", "bank", "account_last4", "note")


def approval_message(user_id: str, draft: Mapping[str, Any]) -> bytes:
    """The exact bytes a device signs. JSON keeps the encoding unambiguous."""
    fields = [draft[k] for k in SIGNED_FIELDS]
    return json.dumps(["sidekick-approve-v1", user_id, *fields], ensure_ascii=False).encode()


class DeviceKey:
    """The device side: keeps the private key and signs approvals."""

    def __init__(self) -> None:
        self._key = Ed25519PrivateKey.generate()

    @property
    def public_key_hex(self) -> str:
        return self._key.public_key().public_bytes_raw().hex()

    def sign(self, message: bytes) -> str:
        return self._key.sign(message).hex()


def load_public_key(public_key_hex: str) -> Ed25519PublicKey:
    """Raises ValueError for anything that is not a 32-byte Ed25519 public key."""
    return Ed25519PublicKey.from_public_bytes(bytes.fromhex(public_key_hex))


def verify_approval(public_key_hex: str, signature_hex: str, message: bytes) -> bool:
    try:
        load_public_key(public_key_hex).verify(bytes.fromhex(signature_hex), message)
    except (InvalidSignature, ValueError):
        return False
    return True
