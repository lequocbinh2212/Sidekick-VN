"""Deterministic demo data. Dates are relative to "today" so summaries always have data.

Demo users
    u001  Nguyễn Minh Anh   5.200.000đ   normal user with 60 days of history and 8 contacts
    u002  Trần Quốc Bảo       150.000đ   low balance (insufficient-balance cases)
    u003  Lê Thu Hà        10.000.000đ   99.500.000đ already sent this month (limit cases)

u001's contacts are built to exercise the agent: two "anh Tuấn" (ambiguity), a reported
account "Hùng Shop" (red), a new contact "Lan Phương" (yellow).
"""

from __future__ import annotations

import datetime as dt
import random
import uuid

from sidekick.wallet.service import WalletService

USERS = [
    ("u001", "Nguyễn Minh Anh", 5_200_000),
    ("u002", "Trần Quốc Bảo", 150_000),
    ("u003", "Lê Thu Hà", 10_000_000),
]
# (account_no, holder, bank, reported_count)
ACCOUNTS = [
    ("0011001234567", "Trần Thị Hoa", "Vietcombank", 0),
    ("2101234567890", "Nguyễn Văn Hải", "BIDV", 0),
    ("19033344455566", "Nguyễn Thị Lan", "Techcombank", 0),
    ("0350123456789", "Lê Văn Tuấn", "MB Bank", 0),
    ("6868123456", "Phạm Minh Tuấn", "ACB", 0),
    ("104001234567", "Ngô Văn Bình", "VietinBank", 0),
    ("060123987654", "Trương Văn Hùng", "Sacombank", 3),
    ("229876543210", "Đỗ Lan Phương", "VPBank", 0),
    ("0071009876543", "Lý Thị Mai", "Vietcombank", 0),
    ("3141592653589", "Hồ Thị Thu", "Agribank", 0),
    ("7777888899", "Công ty TNHH An Phát", "Techcombank", 0),
]
# (contact_id, user_id, alias, account_no)
CONTACTS = [
    ("c01", "u001", "mẹ", "0011001234567"),
    ("c02", "u001", "bố", "2101234567890"),
    ("c03", "u001", "chị Lan", "19033344455566"),
    ("c04", "u001", "anh Tuấn", "0350123456789"),
    ("c05", "u001", "anh Tuấn", "6868123456"),
    ("c06", "u001", "chủ nhà", "104001234567"),
    ("c07", "u001", "Hùng Shop", "060123987654"),
    ("c08", "u001", "Lan Phương", "229876543210"),
    ("c11", "u002", "mẹ", "0071009876543"),
    ("c21", "u003", "mẹ", "3141592653589"),
    ("c22", "u003", "công ty An Phát", "7777888899"),
]
MERCHANTS = {
    "an_uong": [
        ("Phở Hòa", 45_000, 90_000),
        ("Highlands Coffee", 35_000, 75_000),
        ("GrabFood", 60_000, 180_000),
        ("Cơm tấm Thuận Kiều", 40_000, 70_000),
    ],
    "di_chuyen": [("Grab", 25_000, 120_000), ("Be", 20_000, 90_000)],
    "mua_sam": [("Shopee", 99_000, 650_000), ("Tiki", 120_000, 800_000)],
    "giai_tri": [("CGV", 90_000, 250_000), ("Spotify", 59_000, 59_000)],
}


def _tx(
    wallet: WalletService,
    user_id: str,
    day: dt.date,
    amount: int,
    kind: str,
    category: str | None,
    counterparty: str,
    account_no: str | None = None,
    note: str = "",
) -> None:
    wallet._conn.execute(
        "INSERT INTO transactions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            f"t_{uuid.uuid4().hex[:12]}",
            user_id,
            f"{day.isoformat()}T12:00:00",
            amount,
            kind,
            category,
            counterparty,
            account_no,
            note,
        ),
    )


def seed(wallet: WalletService) -> None:
    today = wallet.today()
    rng = random.Random(42)
    with wallet._conn:
        wallet._conn.executemany("INSERT INTO users VALUES (?, ?, ?, 1)", USERS)
        wallet._conn.executemany("INSERT INTO accounts VALUES (?, ?, ?, ?)", ACCOUNTS)
        wallet._conn.executemany("INSERT INTO contacts VALUES (?, ?, ?, ?)", CONTACTS)

        # u001: 60 days of everyday spending (only past days, so totals are stable within a day)
        for back in range(1, 61):
            day = today - dt.timedelta(days=back)
            for _ in range(rng.randint(0, 3)):
                category = rng.choice(list(MERCHANTS))
                merchant, low, high = rng.choice(MERCHANTS[category])
                amount = round(rng.randint(low, high), -3)
                _tx(wallet, "u001", day, -amount, "payment", category, merchant)

        # u001: monthly bills and family transfers for the last 3 months
        for months_back in range(3):
            first = (today.replace(day=1) - dt.timedelta(days=31 * months_back)).replace(day=1)
            if first >= today:
                continue
            day5 = min(first + dt.timedelta(days=4), today - dt.timedelta(days=1))
            if day5 < first:
                continue
            _tx(
                wallet,
                "u001",
                day5,
                -4_500_000,
                "transfer",
                "chuyen_tien",
                "Ngô Văn Bình",
                "104001234567",
                "tiền nhà",
            )
            _tx(
                wallet,
                "u001",
                day5,
                -1_000_000,
                "transfer",
                "chuyen_tien",
                "Trần Thị Hoa",
                "0011001234567",
                "gửi mẹ",
            )
            _tx(
                wallet,
                "u001",
                day5,
                -500_000,
                "transfer",
                "chuyen_tien",
                "Nguyễn Văn Hải",
                "2101234567890",
                "gửi bố",
            )
            _tx(
                wallet,
                "u001",
                day5,
                -round(rng.randint(450_000, 700_000), -3),
                "payment",
                "hoa_don",
                "EVN HCMC",
            )
            _tx(wallet, "u001", day5, -220_000, "payment", "hoa_don", "FPT Telecom")
        _tx(
            wallet,
            "u001",
            today - dt.timedelta(days=20),
            -300_000,
            "transfer",
            "chuyen_tien",
            "Nguyễn Thị Lan",
            "19033344455566",
            "trả tiền ăn",
        )
        _tx(
            wallet,
            "u001",
            today - dt.timedelta(days=40),
            -200_000,
            "transfer",
            "chuyen_tien",
            "Lê Văn Tuấn",
            "0350123456789",
            "góp quà",
        )

        # u003: close to the monthly limit (two transfers today count towards this month)
        for amount in (49_750_000, 49_750_000):
            _tx(
                wallet,
                "u003",
                today,
                -amount,
                "transfer",
                "chuyen_tien",
                "Công ty TNHH An Phát",
                "7777888899",
                "thanh toán hợp đồng",
            )


def ensure_seeded(wallet: WalletService) -> None:
    if wallet.is_empty():
        seed(wallet)
