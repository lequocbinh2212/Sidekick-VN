import json

import pytest

from sidekick.tools.wallet_tools import WalletToolbox, tool_specs
from sidekick.wallet.approval import sign_approval
from sidekick.wallet.service import WalletError, WalletService

from .conftest import SECRET


def _token(draft: dict, user_id: str = "u001") -> str:
    return sign_approval(
        SECRET,
        draft_id=draft["draft_id"],
        user_id=user_id,
        account_no=draft["account_no"],
        amount=draft["amount"],
    )


def test_resolve_contact_handles_honorifics_and_ambiguity(wallet: WalletService) -> None:
    assert [c["contact_id"] for c in wallet.resolve_contact("u001", "mẹ")["candidates"]] == ["c01"]
    assert [c["contact_id"] for c in wallet.resolve_contact("u001", "me")["candidates"]] == ["c01"]
    both = wallet.resolve_contact("u001", "anh Tuấn")["candidates"]
    assert {c["contact_id"] for c in both} == {"c04", "c05"}
    assert [c["contact_id"] for c in wallet.resolve_contact("u001", "Tuấn Phạm")["candidates"]] == [
        "c05"
    ]
    assert wallet.resolve_contact("u001", "anh Hải Đăng")["candidates"] == []


def test_prepare_then_commit_moves_money_once(wallet: WalletService) -> None:
    before = wallet.get_balance("u001")["balance_vnd"]
    draft = wallet.prepare_transfer("u001", "c01", 200_000, "tiền chợ")
    assert wallet.get_balance("u001")["balance_vnd"] == before  # nothing moved yet
    receipt = wallet.commit(draft["draft_id"], "u001", _token(draft))
    assert receipt["amount_text"] == "200.000đ"
    assert wallet.get_balance("u001")["balance_vnd"] == before - 200_000
    replay = wallet.commit(draft["draft_id"], "u001", _token(draft))  # e.g. a retried request
    assert replay["idempotent_replay"] is True
    assert wallet.get_balance("u001")["balance_vnd"] == before - 200_000


def test_commit_rejects_forged_or_mismatched_tokens(wallet: WalletService) -> None:
    draft = wallet.prepare_transfer("u001", "c01", 200_000)
    with pytest.raises(WalletError) as err:
        wallet.commit(draft["draft_id"], "u001", "made-up-by-the-model")
    assert err.value.code == "APPROVAL_INVALID"
    other = wallet.prepare_transfer("u001", "c02", 900_000)
    with pytest.raises(WalletError):
        wallet.commit(other["draft_id"], "u001", _token(draft))  # token for a different draft


def test_red_recipient_needs_extra_acknowledgement(wallet: WalletService) -> None:
    assert wallet.check_recipient_risk("u001", "060123987654")["level"] == "red"
    assert wallet.check_recipient_risk("u001", "229876543210")["level"] == "yellow"
    assert wallet.check_recipient_risk("u001", "0011001234567")["level"] == "green"
    draft = wallet.prepare_transfer("u001", "c07", 2_000_000)
    with pytest.raises(WalletError) as err:
        wallet.commit(draft["draft_id"], "u001", _token(draft))
    assert err.value.code == "RISK_ACK_REQUIRED"
    assert wallet.commit(draft["draft_id"], "u001", _token(draft), acknowledge_risk=True)["ok"]


@pytest.mark.parametrize(
    ("user", "contact", "amount", "code"),
    [
        ("u002", "c11", 1_000_000, "INSUFFICIENT_BALANCE"),
        ("u003", "c21", 1_000_000, "MONTHLY_LIMIT_EXCEEDED"),
        ("u001", "c01", 60_000_000, "PER_TX_LIMIT_EXCEEDED"),
        ("u001", "c11", 100_000, "CONTACT_NOT_FOUND"),  # someone else's contact
    ],
)
def test_business_rules(
    wallet: WalletService, user: str, contact: str, amount: int, code: str
) -> None:
    with pytest.raises(WalletError) as err:
        wallet.prepare_transfer(user, contact, amount)
    assert err.value.code == code


def test_spending_summary_filters_by_vietnamese_category(wallet: WalletService) -> None:
    all_cats = wallet.spending_summary("u001", "last_30_days")
    food = wallet.spending_summary("u001", "last_30_days", "Ăn uống")
    assert food["category"] == "Ăn uống"
    assert len(food["by_category"]) <= 1
    assert len(all_cats["by_category"]) >= len(food["by_category"])


def test_toolbox_parses_amount_text_and_reports_errors_as_data(wallet: WalletService) -> None:
    box = WalletToolbox(wallet, "u001")
    ok = box.call("prepare_transfer", json.dumps({"contact_id": "c01", "amount_text": "2 lít"}))
    assert ok["ok"] and ok["amount"] == 200_000
    unclear = box.call("prepare_transfer", {"contact_id": "c01", "amount_text": "2 trăm"})
    assert unclear["error"] == "AMOUNT_UNCLEAR"
    bad = box.call("spending_summary", "{not json")
    assert bad["error"] == "INVALID_ARGUMENTS"
    assert box.call("transfer_everything", {})["error"] == "UNKNOWN_TOOL"


def test_no_tool_can_commit_or_choose_the_user() -> None:
    names = {spec["function"]["name"] for spec in tool_specs()}
    assert "commit" not in names
    for spec in tool_specs():
        assert "user_id" not in json.dumps(spec["function"]["parameters"])
