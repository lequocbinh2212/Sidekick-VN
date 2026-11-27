"""Mask personal data before it is shown in replies or written to logs."""

from __future__ import annotations

import re

# 9-16 digit runs that are not part of a formatted amount ("100.000.000đ") are treated as
# account or ID numbers (12-digit citizen IDs included).
_ACCOUNT_RE = re.compile(
    r"(?<!\d)(?<!\d[.,])(\d{5,12})(\d{4})(?!\d|[.,]\d|\s*(?:đ|vnd|đồng))", re.IGNORECASE
)
_PHONE_RE = re.compile(r"(?<!\d)(\+84|0)(\d{2})\d{4}(\d{3})(?!\d)")
_EMAIL_RE = re.compile(r"\b([A-Za-z0-9._%+-])[A-Za-z0-9._%+-]*@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")


def mask_pii(text: str) -> str:
    text = _PHONE_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}****{m.group(3)}", text)
    text = _ACCOUNT_RE.sub(lambda m: f"••••{m.group(2)}", text)
    return _EMAIL_RE.sub(lambda m: f"{m.group(1)}***@{m.group(2)}", text)
