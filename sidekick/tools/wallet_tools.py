"""The five tools the LLM may call, with Pydantic argument schemas.

Design rules
- The user's identity is bound when the toolbox is created (from the session), never an argument.
- Amounts are passed as the user's own words (`amount_text`) and parsed deterministically.
- There is no "commit" tool: moving money needs an approval token the model cannot produce.
- Every tool returns compact JSON with pre-formatted money strings, so the model copies numbers
  instead of computing or re-formatting them (which the output guard then verifies).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from sidekick.vi.money import parse_amount
from sidekick.wallet.service import WalletError, WalletService

PeriodArg = Literal["this_month", "last_month", "last_7_days", "last_30_days"]


class GetBalanceArgs(BaseModel):
    """Số dư ví hiện tại và hạn mức tháng còn lại của người dùng."""


class SpendingSummaryArgs(BaseModel):
    """Tổng chi tiêu theo khoảng thời gian, có thể lọc theo nhóm chi tiêu."""

    period: PeriodArg = Field(description="Khoảng thời gian")
    category: str = Field(
        default="",
        description="Nhóm: Ăn uống, Di chuyển, Mua sắm, Hóa đơn, Giải trí, Chuyển tiền; "
        "để trống nếu hỏi tất cả",
    )


class ListTransactionsArgs(BaseModel):
    """Liệt kê các giao dịch gần đây (tối đa 10)."""

    period: PeriodArg = Field(description="Khoảng thời gian")
    category: str = Field(default="", description="Nhóm chi tiêu; để trống nếu không lọc")
    limit: int = Field(default=5, ge=1, le=10)


class ResolveContactArgs(BaseModel):
    """Tìm người nhận trong danh bạ theo cách người dùng gọi (vd: 'mẹ', 'anh Tuấn')."""

    alias: str = Field(description="Tên hoặc cách gọi người nhận, đúng như người dùng viết")


class PrepareTransferArgs(BaseModel):
    """Soạn lệnh chuyển tiền chờ người dùng xác nhận. KHÔNG chuyển tiền."""

    contact_id: str = Field(description="contact_id lấy từ resolve_contact")
    amount_text: str = Field(
        description="Số tiền đúng nguyên văn người dùng viết, vd '2 lít', '1tr5'"
    )
    note: str = Field(default="", description="Lời nhắn chuyển khoản, nếu người dùng có nêu")


TOOL_ARGS: dict[str, type[BaseModel]] = {
    "get_balance": GetBalanceArgs,
    "spending_summary": SpendingSummaryArgs,
    "list_transactions": ListTransactionsArgs,
    "resolve_contact": ResolveContactArgs,
    "prepare_transfer": PrepareTransferArgs,
}


def tool_specs() -> list[dict[str, Any]]:
    """OpenAI-style function specs generated from the Pydantic models."""
    specs = []
    for name, model in TOOL_ARGS.items():
        schema = model.model_json_schema()
        schema.pop("title", None)
        schema.pop("description", None)
        specs.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": (model.__doc__ or "").strip(),
                    "parameters": schema,
                },
            }
        )
    return specs


class WalletToolbox:
    """Executes tool calls for one user. Errors come back as data, not exceptions."""

    def __init__(self, wallet: WalletService, user_id: str) -> None:
        self.wallet, self.user_id = wallet, user_id
        self._handlers: dict[str, Callable[[Any], dict[str, Any]]] = {
            "get_balance": lambda a: wallet.get_balance(user_id),
            "spending_summary": lambda a: wallet.spending_summary(user_id, a.period, a.category),
            "list_transactions": lambda a: wallet.list_transactions(
                user_id, a.period, a.category, a.limit
            ),
            "resolve_contact": lambda a: wallet.resolve_contact(user_id, a.alias),
            "prepare_transfer": self._prepare_transfer,
        }

    def _prepare_transfer(self, args: PrepareTransferArgs) -> dict[str, Any]:
        amount = parse_amount(args.amount_text)
        if amount is None:
            return WalletError(
                "AMOUNT_UNCLEAR",
                f"Chưa rõ số tiền '{args.amount_text}'. Hãy hỏi lại người dùng số tiền cụ thể.",
            ).to_dict()
        return self.wallet.prepare_transfer(self.user_id, args.contact_id, amount, args.note)

    def call(self, name: str, arguments: str | dict[str, Any]) -> dict[str, Any]:
        if name not in TOOL_ARGS:
            return {"ok": False, "error": "UNKNOWN_TOOL", "message": f"No tool named {name}"}
        try:
            raw = json.loads(arguments) if isinstance(arguments, str) else arguments
            args = TOOL_ARGS[name].model_validate(raw or {})
        except (json.JSONDecodeError, ValidationError) as exc:
            return {"ok": False, "error": "INVALID_ARGUMENTS", "message": str(exc)[:500]}
        try:
            return self._handlers[name](args)
        except WalletError as exc:
            return exc.to_dict()
