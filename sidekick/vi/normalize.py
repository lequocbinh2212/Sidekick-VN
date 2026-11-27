"""Vietnamese text normalisation.

Two silent sources of retrieval misses in Vietnamese:

1. Unicode form. "ộ" can be one precomposed code point (NFC) or "o" + two combining marks (NFD).
   They render identically but never match in BM25 or exact lookups.
2. Tone-mark placement. "hoá"/"hóa", "khoẻ"/"khỏe", "thuỷ"/"thủy" are the same word written in
   the "new" and "old" styles. Keyboards and documents mix both.

`normalize_text` fixes both. We normalise to the old style (mark on the first vowel of an open
"oa", "oe", "uy" syllable), which is what most Vietnamese users type today.
"""

from __future__ import annotations

import re
import unicodedata

# Combining tone marks: huyền, sắc, hỏi, ngã, nặng.
_TONES = {"̀", "́", "̉", "̃", "̣"}
_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
_SPACE_RE = re.compile(r"\s+")


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _old_style_word(word: str) -> str:
    """Move the tone from the 2nd to the 1st vowel of a word-final "oa", "oe" or "uy"."""
    decomposed = unicodedata.normalize("NFD", word)
    chars: list[list[str]] = []  # [base, *combining marks]
    for ch in decomposed:
        if unicodedata.combining(ch) and chars:
            chars[-1].append(ch)
        else:
            chars.append([ch])
    if len(chars) < 2:
        return word
    first, second = chars[-2], chars[-1]
    pair = first[0].lower() + second[0].lower()
    if pair not in {"oa", "oe", "uy"}:
        return word
    if pair == "uy" and len(chars) >= 3 and chars[-3][0].lower() == "q":
        return word  # "quý": u belongs to the consonant "qu", the tone stays on y
    tone = [m for m in second[1:] if m in _TONES]
    if not tone or any(m in _TONES for m in first[1:]):
        return word
    first.extend(tone)
    second[:] = [second[0], *[m for m in second[1:] if m not in _TONES]]
    return unicodedata.normalize("NFC", "".join("".join(c) for c in chars))


def normalize_tone_placement(text: str) -> str:
    return _WORD_RE.sub(lambda m: _old_style_word(m.group(0)), nfc(text))


def normalize_text(text: str) -> str:
    """NFC, old-style tone placement, collapsed whitespace."""
    return _SPACE_RE.sub(" ", normalize_tone_placement(text)).strip()


def strip_diacritics(text: str) -> str:
    """'Phí rút tiền' -> 'Phi rut tien'. Also maps đ/Đ to d/D."""
    decomposed = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return unicodedata.normalize("NFC", stripped.replace("đ", "d").replace("Đ", "D"))


def has_diacritics(text: str) -> bool:
    return strip_diacritics(text) != nfc(text)


def slugify(text: str) -> str:
    """ASCII slug used for stable chunk ids: 'Phí rút tiền' -> 'phi-rut-tien'."""
    ascii_text = strip_diacritics(text).lower()
    return re.sub(r"[^a-z0-9]+", "-", ascii_text).strip("-")
