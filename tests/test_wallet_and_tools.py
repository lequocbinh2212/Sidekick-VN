import json

import pytest

from sidekick.tools.wallet_tools import WalletToolbox, tool_specs
from sidekick.wallet.approval import DeviceKey, approval_message
from sidekick.wallet.service import WalletError, WalletService

from .conftest import sign_on_device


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
    approval = sign_on_device(wallet, "u001", draft)
    receipt = wallet.commit(draft["draft_id"], "u001", **approval)
    assert receipt["amount_text"] == "200.000đ"
    assert wallet.get_balance("u001")["balance_vnd"] == before - 200_000
    replay = wallet.commit(draft["draft_id"], "u001", **approval)  # e.g. a retried request
    assert replay["idempotent_replay"] is True
    assert wallet.get_balance("u001")["balance_vnd"] == before - 200_000


def _rejected(wallet: WalletService, draft: dict, user_id: str = "u001", **approval: str) -> bool:
    with pytest.raises(WalletError) as err:
        wallet.commit(draft["draft_id"], user_id, **approval)
    return err.value.code == "APPROVAL_INVALID"


def test_commit_rejects_forged_or_mismatched_signatures(wallet: WalletService) -> None:
    before = wallet.get_balance("u001")["balance_vnd"]
    draft = wallet.prepare_transfer("u001", "c01", 200_000)
    phone = DeviceKey()
    good = sign_on_device(wallet, "u001", draft, phone)

    # made up by the model, or no device at all
    assert _rejected(wallet, draft, device_id=good["device_id"], signature="made-up-by-the-model")
    assert _rejected(wallet, draft, device_id="dev_unknown", signature=good["signature"])
    # a valid signature, but for a different draft
    other = wallet.prepare_transfer("u001", "c02", 900_000)
    assert _rejected(wallet, other, **good)
    # the card showed different details than the wallet holds (bait and switch)
    shown = {**draft, "amount": 20_000}
    assert _rejected(wallet, draft, **sign_on_device(wallet, "u001", shown, phone))
    # an unregistered key, even one with the right message
    stranger = DeviceKey().sign(approval_message("u001", draft))
    assert _rejected(wallet, draft, device_id=good["device_id"], signature=stranger)
    # user u002's registered device cannot approve u001's transfer
    u002 = sign_on_device(wallet, "u002", draft)
    assert _rejected(wallet, draft, **u002)

    assert wallet.get_balance("u001")["balance_vnd"] == before
    assert wallet.commit(draft["draft_id"], "u001", **good)["ok"]


def test_device_registration_validates_and_is_idempotent(wallet: WalletService) -> None:
    phone = DeviceKey()
    first = wallet.register_device("u001", phone.public_key_hex)["device_id"]
    assert wallet.register_device("u001", phone.public_key_hex)["device_id"] == first
    assert wallet.register_device("u002", phone.public_key_hex)["device_id"] != first
    with pytest.raises(WalletError) as err:
        wallet.register_device("u001", "00" * 31)
    assert err.value.code == "INVALID_DEVICE_KEY"
    with pytest.raises(WalletError):
        wallet.register_device("nobody", phone.public_key_hex)


def test_red_recipient_needs_extra_acknowledgement(wallet: WalletService) -> None:
    assert wallet.check_recipient_risk("u001", "060123987654")["level"] == "red"
    assert wallet.check_recipient_risk("u001", "229876543210")["level"] == "yellow"
    assert wallet.check_recipient_risk("u001", "0011001234567")["level"] == "green"
    draft = wallet.prepare_transfer("u001", "c07", 2_000_000)
    approval = sign_on_device(wallet, "u001", draft)
    with pytest.raises(WalletError) as err:
        wallet.commit(draft["draft_id"], "u001", **approval)
    assert err.value.code == "RISK_ACK_REQUIRED"
    assert wallet.commit(draft["draft_id"], "u001", **approval, acknowledge_risk=True)["ok"]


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
