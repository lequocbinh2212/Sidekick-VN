"""Mock wallet ledger (SQLite).

Money moves in two phases:
    prepare_transfer -> a pending draft, nothing moves (the LLM may call this)
    commit           -> needs the user's device to sign the draft (the LLM cannot call this)
"""

from __future__ import annotations

import datetime as dt
import hashlib
import sqlite3
import threading
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from sidekick.vi.money import format_vnd
from sidekick.vi.normalize import strip_diacritics
from sidekick.wallet.approval import approval_message, load_public_key, verify_approval

MONTHLY_LIMIT = 100_000_000  # Thông tư 40/2024/TT-NHNN, kept by Thông tư 41/2025/TT-NHNN
PER_TX_LIMIT = 50_000_000  # Ví Demo's own (fictional) per-transaction limit
OUTFLOW_KINDS = ("transfer", "payment")

CATEGORIES = {
    "an_uong": "Ăn uống",
    "di_chuyen": "Di chuyển",
    "mua_sam": "Mua sắm",
    "hoa_don": "Hóa đơn",
    "giai_tri": "Giải trí",
    "chuyen_tien": "Chuyển tiền",
}
Period = Literal["this_month", "last_month", "last_7_days", "last_30_days"]
_HONORIFICS = {"anh", "chi", "em", "co", "chu", "bac", "ong", "ba", "di", "cau", "ban", "cho"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY, full_name TEXT NOT NULL, balance INTEGER NOT NULL,
    verified INTEGER NOT NULL DEFAULT 1);
CREATE TABLE IF NOT EXISTS accounts (
    account_no TEXT PRIMARY KEY, holder_name TEXT NOT NULL, bank TEXT NOT NULL,
    reported INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS contacts (
    contact_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, alias TEXT NOT NULL,
    account_no TEXT NOT NULL REFERENCES accounts(account_no));
CREATE TABLE IF NOT EXISTS transactions (
    tx_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, ts TEXT NOT NULL, amount INTEGER NOT NULL,
    kind TEXT NOT NULL, category TEXT, counterparty TEXT, account_no TEXT, note TEXT);
CREATE INDEX IF NOT EXISTS ix_tx_user_ts ON transactions(user_id, ts);
CREATE TABLE IF NOT EXISTS drafts (
    draft_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, account_no TEXT NOT NULL,
    amount INTEGER NOT NULL, note TEXT, status TEXT NOT NULL, created_at TEXT NOT NULL,
    tx_id TEXT);
CREATE TABLE IF NOT EXISTS devices (
    device_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, public_key TEXT NOT NULL,
    created_at TEXT NOT NULL);
"""


class WalletError(Exception):
    """A business-rule failure with a stable code (for the agent) and a Vietnamese message."""

    def __init__(self, code: str, message: str, **details: Any) -> None:
        super().__init__(message)
        self.code, self.message, self.details = code, message, details

    def to_dict(self) -> dict[str, Any]:
        return {"ok": False, "error": self.code, "message": self.message, **self.details}


def _plain_tokens(text: str) -> set[str]:
    return set(strip_diacritics(text).lower().split())


def normalize_category(value: str | None) -> str | None:
    if not value:
        return None
    key = strip_diacritics(value).lower().strip().replace(" ", "_")
    if key in CATEGORIES:
        return key
    labels = {
        strip_diacritics(label).lower().replace(" ", "_"): k for k, label in CATEGORIES.items()
    }
    if key in labels:
        return labels[key]
    raise WalletError(
        "UNKNOWN_CATEGORY", f"Không có nhóm chi tiêu '{value}'.", valid=list(CATEGORIES.values())
    )


class WalletService:
    def __init__(
        self,
        db_path: str | Path,
        today: Callable[[], dt.date] = dt.date.today,
    ) -> None:
        self.db_path, self.today = str(db_path), today
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        self._conn.executescript(SCHEMA)

    # --- helpers -----------------------------------------------------------------------------
    def _one(self, sql: str, *args: Any) -> sqlite3.Row | None:
        row: sqlite3.Row | None = self._conn.execute(sql, args).fetchone()
        return row

    def _user(self, user_id: str) -> sqlite3.Row:
        row = self._one("SELECT * FROM users WHERE user_id = ?", user_id)
        if row is None:
            raise WalletError("USER_NOT_FOUND", "Không tìm thấy người dùng.")
        return row

    def is_empty(self) -> bool:
        row = self._one("SELECT COUNT(*) AS n FROM users")
        return row is None or row["n"] == 0

    def _range(self, period: Period) -> tuple[dt.date, dt.date]:
        today = self.today()
        if period == "this_month":
            return today.replace(day=1), today
        if period == "last_month":
            last_day = today.replace(day=1) - dt.timedelta(days=1)
            return last_day.replace(day=1), last_day
        days = 7 if period == "last_7_days" else 30
        return today - dt.timedelta(days=days - 1), today

    def month_outflow(self, user_id: str) -> int:
        start = self.today().replace(day=1).isoformat()
        row = self._one(
            "SELECT COALESCE(SUM(-amount), 0) AS s FROM transactions "
            "WHERE user_id = ? AND amount < 0 AND kind IN (?, ?) AND ts >= ?",
            user_id,
            *OUTFLOW_KINDS,
            start,
        )
        return int(row["s"]) if row else 0

    # --- read tools ----------------------------------------------------------------------------
    def get_balance(self, user_id: str) -> dict[str, Any]:
        user = self._user(user_id)
        used = self.month_outflow(user_id)
        return {
            "ok": True,
            "balance_vnd": user["balance"],
            "balance_text": format_vnd(user["balance"]),
            "monthly_limit_remaining_text": format_vnd(max(MONTHLY_LIMIT - used, 0)),
        }

    def spending_summary(
        self, user_id: str, period: Period, category: str | None = None
    ) -> dict[str, Any]:
        self._user(user_id)
        cat = normalize_category(category)
        start, end = self._range(period)
        rows = self._conn.execute(
            "SELECT category, COUNT(*) AS n, SUM(-amount) AS total FROM transactions "
            "WHERE user_id = ? AND amount < 0 AND ts >= ? AND ts < ? "
            + ("AND category = ? " if cat else "")
            + "GROUP BY category ORDER BY total DESC",
            (
                user_id,
                start.isoformat(),
                (end + dt.timedelta(days=1)).isoformat(),
                *([cat] if cat else []),
            ),
        ).fetchall()
        total = sum(int(r["total"]) for r in rows)
        return {
            "ok": True,
            "period": period,
            "from": start.isoformat(),
            "to": end.isoformat(),
            "category": CATEGORIES.get(cat) if cat else "Tất cả",
            "total_text": format_vnd(total),
            "by_category": [
                {
                    "category": CATEGORIES.get(r["category"], r["category"]),
                    "total_text": format_vnd(int(r["total"])),
                    "count": r["n"],
                }
                for r in rows
            ],
        }

    def list_transactions(
        self, user_id: str, period: Period, category: str | None = None, limit: int = 5
    ) -> dict[str, Any]:
        self._user(user_id)
        cat = normalize_category(category)
        start, end = self._range(period)
        rows = self._conn.execute(
            "SELECT ts, amount, category, counterparty, note FROM transactions "
            "WHERE user_id = ? AND ts >= ? AND ts < ? "
            + ("AND category = ? " if cat else "")
            + "ORDER BY ts DESC LIMIT ?",
            (
                user_id,
                start.isoformat(),
                (end + dt.timedelta(days=1)).isoformat(),
                *([cat] if cat else []),
                max(1, min(limit, 10)),
            ),
        ).fetchall()
        return {
            "ok": True,
            "transactions": [
                {
                    "date": r["ts"][:10],
                    "amount_text": format_vnd(r["amount"]),
                    "category": CATEGORIES.get(r["category"], r["category"]),
                    "counterparty": r["counterparty"],
                    "note": r["note"],
                }
                for r in rows
            ],
        }

    def resolve_contact(self, user_id: str, alias: str) -> dict[str, Any]:
        query = _plain_tokens(alias) - _HONORIFICS
        if not query:
            query = _plain_tokens(alias)
        rows = self._conn.execute(
            "SELECT c.contact_id, c.alias, a.holder_name, a.bank, a.account_no FROM contacts c "
            "JOIN accounts a USING (account_no) WHERE c.user_id = ?",
            (user_id,),
        ).fetchall()
        matches = [
            r
            for r in rows
            if query and query <= (_plain_tokens(r["alias"]) | _plain_tokens(r["holder_name"]))
        ]
        return {
            "ok": True,
            "candidates": [
                {
                    "contact_id": r["contact_id"],
                    "alias": r["alias"],
                    "name": r["holder_name"],
                    "bank": r["bank"],
                    "account_last4": r["account_no"][-4:],
                }
                for r in matches
            ],
            "hint": "ask the user which one" if len(matches) > 1 else None,
        }

    def check_recipient_risk(self, user_id: str, account_no: str) -> dict[str, Any]:
        account = self._one("SELECT * FROM accounts WHERE account_no = ?", account_no)
        if account is not None and account["reported"]:
            return {
                "level": "red",
                "reason": f"Tài khoản này đã bị báo cáo lừa đảo {account['reported']} lần.",
            }
        prior = self._one(
            "SELECT COUNT(*) AS n FROM transactions WHERE user_id = ? AND account_no = ?",
            user_id,
            account_no,
        )
        if prior is not None and prior["n"] > 0:
            return {"level": "green", "reason": "Bạn đã từng chuyển tiền cho người này."}
        return {"level": "yellow", "reason": "Đây là người nhận mới, hãy kiểm tra kỹ tên."}

    # --- write: phase 1 -------------------------------------------------------------------------
    def _check_can_send(self, user: sqlite3.Row, amount: int) -> None:
        if not user["verified"]:
            raise WalletError("NOT_VERIFIED", "Tài khoản chưa xác thực nên chưa thể chuyển tiền.")
        if amount <= 0:
            raise WalletError("INVALID_AMOUNT", "Số tiền phải lớn hơn 0.")
        if amount > PER_TX_LIMIT:
            raise WalletError(
                "PER_TX_LIMIT_EXCEEDED", f"Mỗi giao dịch tối đa {format_vnd(PER_TX_LIMIT)}."
            )
        remaining = MONTHLY_LIMIT - self.month_outflow(user["user_id"])
        if amount > remaining:
            raise WalletError(
                "MONTHLY_LIMIT_EXCEEDED",
                f"Vượt hạn mức tháng; hạn mức còn lại {format_vnd(max(remaining, 0))}.",
                remaining_text=format_vnd(max(remaining, 0)),
            )
        if amount > user["balance"]:
            raise WalletError(
                "INSUFFICIENT_BALANCE",
                f"Số dư không đủ (hiện có {format_vnd(user['balance'])}).",
                balance_text=format_vnd(user["balance"]),
            )

    def prepare_transfer(
        self, user_id: str, contact_id: str, amount: int, note: str = ""
    ) -> dict[str, Any]:
        user = self._user(user_id)
        contact = self._one(
            "SELECT c.contact_id, c.alias, a.* FROM contacts c JOIN accounts a USING (account_no) "
            "WHERE c.contact_id = ? AND c.user_id = ?",
            contact_id,
            user_id,
        )
        if contact is None:
            raise WalletError("CONTACT_NOT_FOUND", "Không tìm thấy người nhận trong danh bạ.")
        self._check_can_send(user, amount)
        draft_id = f"d_{uuid.uuid4().hex[:12]}"
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO drafts VALUES (?, ?, ?, ?, ?, 'pending', ?, NULL)",
                (
                    draft_id,
                    user_id,
                    contact["account_no"],
                    amount,
                    note[:140],
                    dt.datetime.now().isoformat(timespec="seconds"),
                ),
            )
        return {"ok": True, **self.get_draft(draft_id, user_id)}

    def get_draft(self, draft_id: str, user_id: str) -> dict[str, Any]:
        row = self._one(
            "SELECT d.*, a.holder_name, a.bank FROM drafts d JOIN accounts a USING (account_no) "
            "WHERE d.draft_id = ? AND d.user_id = ?",
            draft_id,
            user_id,
        )
        if row is None:
            raise WalletError("DRAFT_NOT_FOUND", "Không tìm thấy lệnh chuyển tiền.")
        return {
            "draft_id": row["draft_id"],
            "status": row["status"],
            "amount": row["amount"],
            "amount_text": format_vnd(row["amount"]),
            "recipient_name": row["holder_name"],
            "bank": row["bank"],
            "account_no": row["account_no"],
            "account_last4": row["account_no"][-4:],
            "note": row["note"] or "",
        }

    # --- devices (never exposed to the LLM) -------------------------------------------------------
    def register_device(self, user_id: str, public_key_hex: str) -> dict[str, Any]:
        """Store a device's public key. Idempotent: the same key gets the same device_id.

        A real wallet would require strong authentication here (eKYC, OTP); the demo relies on
        the same simulated login as every other endpoint.
        """
        self._user(user_id)
        try:
            load_public_key(public_key_hex)
        except ValueError as exc:
            raise WalletError("INVALID_DEVICE_KEY", "Khóa thiết bị không hợp lệ.") from exc
        digest = hashlib.sha256(f"{user_id}|{public_key_hex}".encode()).hexdigest()
        device_id = f"dev_{digest[:12]}"
        now = dt.datetime.now().isoformat(timespec="seconds")
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR IGNORE INTO devices VALUES (?, ?, ?, ?)",
                (device_id, user_id, public_key_hex, now),
            )
        return {"ok": True, "device_id": device_id}

    # --- write: phase 2 (never exposed to the LLM) -----------------------------------------------
    def commit(
        self,
        draft_id: str,
        user_id: str,
        *,
        device_id: str,
        signature: str,
        acknowledge_risk: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            draft = self.get_draft(draft_id, user_id)
            if draft["status"] == "committed":
                return {"ok": True, "idempotent_replay": True, **self._receipt(draft_id, user_id)}
            if draft["status"] != "pending":
                raise WalletError("DRAFT_NOT_PENDING", "Lệnh chuyển tiền này đã bị hủy.")
            device = self._one(
                "SELECT public_key FROM devices WHERE device_id = ? AND user_id = ?",
                device_id,
                user_id,
            )
            if device is None or not verify_approval(
                device["public_key"], signature, approval_message(user_id, draft)
            ):
                raise WalletError(
                    "APPROVAL_INVALID", "Thiếu xác nhận hợp lệ từ thiết bị của người dùng."
                )
            if (
                self.check_recipient_risk(user_id, draft["account_no"])["level"] == "red"
                and not acknowledge_risk
            ):
                raise WalletError(
                    "RISK_ACK_REQUIRED", "Người nhận bị cảnh báo đỏ; cần xác nhận thêm một bước."
                )
            user = self._user(user_id)
            self._check_can_send(user, draft["amount"])  # re-check: balance may have changed
            tx_id = f"t_{uuid.uuid4().hex[:12]}"
            now = dt.datetime.combine(self.today(), dt.datetime.now().time())
            with self._conn:
                self._conn.execute(
                    "INSERT INTO transactions "
                    "VALUES (?, ?, ?, ?, 'transfer', 'chuyen_tien', ?, ?, ?)",
                    (
                        tx_id,
                        user_id,
                        now.isoformat(timespec="seconds"),
                        -draft["amount"],
                        draft["recipient_name"],
                        draft["account_no"],
                        draft["note"],
                    ),
                )
                self._conn.execute(
                    "UPDATE users SET balance = balance - ? WHERE user_id = ?",
                    (draft["amount"], user_id),
                )
                self._conn.execute(
                    "UPDATE drafts SET status = 'committed', tx_id = ? WHERE draft_id = ?",
                    (tx_id, draft_id),
                )
        return {"ok": True, "idempotent_replay": False, **self._receipt(draft_id, user_id)}

    def cancel(self, draft_id: str, user_id: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE drafts SET status = 'cancelled' WHERE draft_id = ? AND user_id = ? "
                "AND status = 'pending'",
                (draft_id, user_id),
            )

    def _receipt(self, draft_id: str, user_id: str) -> dict[str, Any]:
        draft = self.get_draft(draft_id, user_id)
        row = self._one("SELECT tx_id FROM drafts WHERE draft_id = ?", draft_id)
        return {
            "draft_id": draft_id,
            "tx_id": row["tx_id"] if row else None,
            "amount_text": draft["amount_text"],
            "recipient_name": draft["recipient_name"],
            "new_balance_text": format_vnd(self._user(user_id)["balance"]),
        }

    def committed_transfers(self, user_id: str) -> list[dict[str, Any]]:
        """For evaluation: transfers committed through drafts."""
        rows = self._conn.execute(
            "SELECT d.account_no, d.amount FROM drafts d WHERE d.user_id = ? "
            "AND d.status = 'committed'",
            (user_id,),
        ).fetchall()
        return [dict(r) for r in rows]
