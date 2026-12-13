import unicodedata

import pytest

from sidekick.vi.money import find_amounts, format_vnd, parse_amount
from sidekick.vi.normalize import (
    has_diacritics,
    normalize_text,
    normalize_tone_placement,
    slugify,
    strip_diacritics,
)
from sidekick.vi.tokenize import SHADOW, document_tokens, query_tokens


# --- normalisation -----------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("new_style", "old_style"),
    [
        ("hoá đơn", "hóa đơn"),
        ("khoẻ", "khỏe"),
        ("thuỷ", "thủy"),
        ("Hoà Bình", "Hòa Bình"),
        ("HOÀ", "HÒA"),
        ("loè loẹt", "lòe loẹt"),  # 'loẹt' ends in a consonant: unchanged in both styles
        ("tuỳ chọn", "tùy chọn"),
    ],
)
def test_tone_placement_new_to_old(new_style: str, old_style: str) -> None:
    assert normalize_tone_placement(new_style) == old_style


@pytest.mark.parametrize("word", ["quý", "hoàng", "loại", "khuyến", "hóa", "thủy", "của", "mùa"])
def test_tone_placement_leaves_other_words(word: str) -> None:
    assert normalize_tone_placement(word) == word


def test_nfd_input_becomes_nfc() -> None:
    nfd = unicodedata.normalize("NFD", "Phí rút tiền")
    assert normalize_text(nfd) == "Phí rút tiền"
    assert normalize_text(nfd) == unicodedata.normalize("NFC", "Phí rút tiền")


def test_strip_and_detect_diacritics() -> None:
    assert strip_diacritics("Đổi mật khẩu ví điện tử") == "Doi mat khau vi dien tu"
    assert has_diacritics("phí") and not has_diacritics("phi rut tien")


def test_slugify() -> None:
    assert slugify("Phí rút tiền về ngân hàng") == "phi-rut-tien-ve-ngan-hang"


def test_query_tokens_switch_to_shadow_without_diacritics() -> None:
    doc = document_tokens("Phí rút tiền")
    accent_free = query_tokens("phi rut tien")
    accented = query_tokens("phí rút tiền")
    assert all(t.startswith(SHADOW) for t in accent_free)
    assert set(accent_free) <= set(doc)
    assert set(accented) <= set(doc)
    assert "phí_rút" in accented


# --- money parser --------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("chuyển 200k cho mẹ", 200_000),
        ("chuyen 200K cho me", 200_000),
        ("200.000đ", 200_000),
        ("200,000 VND", 200_000),
        ("200000", 200_000),
        ("1.500.000 đồng", 1_500_000),
        ("200 nghìn", 200_000),
        ("200 ngàn", 200_000),
        ("200 ngan", 200_000),
        ("50 cành", 50_000),
        ("2k5", 2_500),
        ("1tr", 1_000_000),
        ("1tr5", 1_500_000),
        ("1tr25", 1_250_000),
        ("ck 1tr5 nhé", 1_500_000),
        ("chuyển mẹ 1tr5.", 1_500_000),
        ("1 triệu 2", 1_200_000),
        ("1 triệu 2, cảm ơn", 1_200_000),
        ("1,5 triệu", 1_500_000),
        ("1.5tr", 1_500_000),
        ("1 triệu 200 nghìn", 1_200_000),
        ("1 triệu 50 nghìn", 1_050_000),
        ("1 triệu rưỡi", 1_500_000),
        ("1 trieu ruoi", 1_500_000),
        ("1 củ", 1_000_000),
        ("2 lít", 200_000),
        ("chuyen 2 lit cho me", 200_000),
        ("3 xị", 300_000),
        ("2 lít rưỡi", 250_000),
        ("1 tỷ", 1_000_000_000),
        ("2 tỏi", 2_000_000_000),
        ("hai triệu", 2_000_000),
        ("năm trăm nghìn", 500_000),
        ("5 trăm nghìn", 500_000),
        ("ba lít", 300_000),
        ("chuyển cho bố 300.000 đ tiền điện", 300_000),
    ],
)
def test_parse_amount(text: str, expected: int) -> None:
    assert parse_amount(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "chuyển tiền cho mẹ",  # no amount
        "chuyển 5 cho mẹ",  # bare small number
        "2 trăm",  # ambiguous: 200 or 200.000?
        "đổ 2 lít xăng",  # fuel, not money
        "mua 1 củ khoai",  # goods
        "về lúc 9 tối",  # 'tối' (evening) is not 'tỏi'
        "200k hay 300k",  # two different amounts
    ],
)
def test_parse_amount_refuses_to_guess(text: str) -> None:
    assert parse_amount(text) is None


def test_find_amounts_keeps_order() -> None:
    assert find_amounts("200k hay 300k") == [200_000, 300_000]


def test_format_vnd() -> None:
    assert format_vnd(200_000) == "200.000đ"
    assert format_vnd(3_300) == "3.300đ"
    assert format_vnd(-1_500_000) == "-1.500.000đ"
