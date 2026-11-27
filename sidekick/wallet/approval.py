"""Approval tokens: the cryptographic reason a prompt injection cannot move money.

The API mints a token only when the user taps "Confirm" in the UI. The token is an HMAC over the
exact draft (id, owner, recipient account, amount), signed with a server secret the LLM never
sees. The wallet refuses to commit without a valid token, so no model output - however
manipulated - can complete a transfer, and a token for one draft cannot authorise another.
"""

from __future__ import annotations

import hashlib
import hmac


def _message(draft_id: str, user_id: str, account_no: str, amount: int) -> bytes:
    return f"{draft_id}|{user_id}|{account_no}|{amount}".encode()


def sign_approval(secret: str, *, draft_id: str, user_id: str, account_no: str, amount: int) -> str:
    return hmac.new(
        secret.encode(), _message(draft_id, user_id, account_no, amount), hashlib.sha256
    ).hexdigest()


def verify_approval(
    secret: str, token: str, *, draft_id: str, user_id: str, account_no: str, amount: int
) -> bool:
    expected = sign_approval(
        secret, draft_id=draft_id, user_id=user_id, account_no=account_no, amount=amount
    )
    return hmac.compare_digest(expected, token or "")
