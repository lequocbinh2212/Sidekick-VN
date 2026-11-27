"""Tokenisation for BM25.

Vietnamese words are often two or more syllables ("chuyển khoản", "ngân hàng"). A proper word
segmenter (pyvi, underthesea) is an ablation for Tier 2; here we index syllables plus adjacent
syllable bigrams, which captures most compounds with no extra dependency.

Accent-free shadow tokens: many users type without diacritics ("phi rut tien"). Documents are
indexed with both accented tokens and "~"-prefixed accent-free tokens. A query typed without any
diacritics is matched against the shadow namespace only; an accented query uses accented tokens.
"""

from __future__ import annotations

import re
from itertools import pairwise

from sidekick.vi.normalize import has_diacritics, normalize_text, strip_diacritics

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
SHADOW = "~"


def syllables(text: str) -> list[str]:
    return _TOKEN_RE.findall(normalize_text(text).lower())


def _with_bigrams(tokens: list[str]) -> list[str]:
    return tokens + [f"{a}_{b}" for a, b in pairwise(tokens)]


def document_tokens(text: str, accent_free_shadow: bool = True) -> list[str]:
    tokens = _with_bigrams(syllables(text))
    if accent_free_shadow:
        tokens += [SHADOW + strip_diacritics(t) for t in tokens]
    return tokens


def query_tokens(text: str, accent_free_shadow: bool = True) -> list[str]:
    tokens = _with_bigrams(syllables(text))
    if accent_free_shadow and not has_diacritics(text):
        return [SHADOW + strip_diacritics(t) for t in tokens]
    return tokens
