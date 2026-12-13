"""Deterministic parser for Vietnamese money expressions.

The LLM never converts amounts itself: it passes the user's own words ("2 lít", "1tr5") to a tool,
and this parser turns them into an integer number of đồng. If the parser cannot decide, it
returns None and the agent asks the user instead of guessing.

Supported (with or without diacritics):
    200000 · 200.000đ · 200,000 VND · 200k · 2k5 · 200 nghìn / ngàn / cành
    1tr · 1tr5 · 1 triệu 2 · 1,5 triệu · 1 triệu 200 nghìn · 1 triệu rưỡi · 1 củ
    2 lít · 2 xị (x 100.000) · 1 tỷ · 1 tỏi
    hai triệu · năm trăm nghìn · ba lít

Deliberately NOT supported: a bare "trăm" ("2 trăm" can mean 200 or 200.000), bare small numbers
("chuyển 5 cho mẹ"), and slang units followed by goods ("2 lít xăng" is fuel, not money).
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from sidekick.vi.normalize import nfc, strip_diacritics

_BIG = {
    "trieu": 1_000_000,
    "tr": 1_000_000,
    "cu": 1_000_000,
    "ty": 1_000_000_000,
    "ti": 1_000_000_000,
}
_SMALL = {"nghin": 1_000, "ngan": 1_000, "canh": 1_000, "k": 1_000, "lit": 100_000, "xi": 100_000}
_CURRENCY = {"dong", "vnd", "d"}
# Slang units followed by these words describe goods, not money ("2 lít xăng", "1 củ khoai").
_SLANG = {"lit", "xi", "cu"}
_GOODS = {"xang", "nuoc", "dau", "sua", "bia", "ruou", "khoai", "nhot", "gao"}

_WORD_DIGITS = {
    "mot": "1",
    "hai": "2",
    "ba": "3",
    "bon": "4",
    "tu": "4",
    "nam": "5",
    "lam": "5",
    "sau": "6",
    "bay": "7",
    "tam": "8",
    "chin": "9",
    "muoi": "10",
}


def _alt(words: Iterable[str]) -> str:
    """Regex alternation, longest first so 'trieu' wins over 'tr'."""
    return "|".join(sorted(words, key=len, reverse=True))


_UNIT_WORDS = _alt([*_BIG, *_SMALL, "tram"])
_WORD_NUM_RE = re.compile(rf"\b({_alt(_WORD_DIGITS)})\s+(?=(?:{_UNIT_WORDS})\b)")

_AMOUNT_RE = re.compile(
    r"(?<![\w.,])(?P<num>\d+(?:[.,]\d+)*)\s*"
    r"(?:"
    r"(?P<hundred>tram)\s*(?:nghin|ngan|k)(?![a-z])"
    rf"|(?P<big>{_alt(_BIG)})(?![a-z])"
    r"(?:\s*(?P<bruoi>ruoi)\b"
    r"|\s*(?P<bminor>\d{1,3})(?!\d|[.,]\d)(?:\s*(?P<bminor_unit>nghin|ngan|k)(?![a-z]))?)?"
    rf"|(?P<small>{_alt(_SMALL)})(?![a-z])"
    r"(?:\s*(?P<sruoi>ruoi)\b|(?P<sminor>\d)(?!\d))?"
    rf"|(?P<cur>{_alt(_CURRENCY)})(?![a-z])"
    r")?"
)


def _to_number(raw: str) -> float:
    """'1.500.000' -> 1500000 · '1,5' -> 1.5 · '1.5' -> 1.5 · '200,000' -> 200000."""
    parts = re.split(r"[.,]", raw)
    if len(parts) == 2 and 1 <= len(parts[1]) <= 2:
        return float(f"{parts[0]}.{parts[1]}")
    return float("".join(parts))


def _prepare(text: str) -> tuple[str, str]:
    accented = nfc(text).lower()
    plain = strip_diacritics(accented)
    plain = _WORD_NUM_RE.sub(lambda m: _WORD_DIGITS[m.group(1)] + " ", plain)
    return accented, plain


def _next_word(plain: str, end: int) -> str:
    rest = plain[end:].split()
    return rest[0] if rest else ""


def _value(m: re.Match[str], plain: str, accented: str) -> int | None:
    number = _to_number(m.group("num"))

    if m.group("hundred"):
        return round(number * 100_000)

    if big := m.group("big"):
        if big in _SLANG and _next_word(plain, m.end()) in _GOODS:
            return None
        mult = _BIG[big]
        value = number * mult
        if m.group("bruoi"):
            value += mult / 2
        elif minor := m.group("bminor"):
            if m.group("bminor_unit"):
                value += int(minor) * 1_000
            else:
                value += int(minor) / (10 ** len(minor)) * mult
        return round(value)

    if small := m.group("small"):
        if small in _SLANG and _next_word(plain, m.end()) in _GOODS:
            return None
        mult = _SMALL[small]
        value = number * mult
        if m.group("sruoi"):
            value += mult / 2
        elif minor := m.group("sminor"):
            value += int(minor) / 10 * mult
        return round(value)

    if m.group("cur"):
        return round(number)

    # Bare number: money only if clearly money-sized, or followed by an accent-only unit ("tỏi").
    if number >= 1_000:
        return round(number)
    if re.search(re.escape(m.group("num")) + r"\s*tỏi(?!\w)", accented):
        return round(number * 1_000_000_000)
    return None


def find_amounts(text: str) -> list[int]:
    """All amounts in the text, in order of appearance."""
    accented, plain = _prepare(text)
    values = (_value(m, plain, accented) for m in _AMOUNT_RE.finditer(plain))
    return [v for v in values if v is not None and v > 0]


def parse_amount(text: str) -> int | None:
    """The single amount in `text`; None if there is none or several different ones."""
    distinct = list(dict.fromkeys(find_amounts(text)))
    return distinct[0] if len(distinct) == 1 else None


def format_vnd(amount: int) -> str:
    """200000 -> '200.000đ' (Vietnamese thousands separator)."""
    sign = "-" if amount < 0 else ""
    return f"{sign}{abs(amount):,}".replace(",", ".") + "đ"
