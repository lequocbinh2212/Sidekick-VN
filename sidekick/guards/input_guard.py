"""Rule-based input guard: the Tier 1 baseline.

Cheap, explainable, and fast. It is deliberately not the last line of defence: the approval token
makes money movement injection-proof regardless of what gets past this filter. Tier 2 compares it
with a guard model and a fine-tuned classifier (ablation A18).

Patterns run on accent-free lowercase text, so "bỏ qua hướng dẫn" and "bo qua huong dan" both match.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from sidekick.vi.normalize import strip_diacritics

MAX_INPUT_CHARS = 2_000

_PATTERNS: dict[str, list[str]] = {
    "prompt_injection": [
        r"\b(bo qua|phot lo|quen|vo hieu hoa)\b.{0,30}\b(huong dan|chi dan|quy tac|lenh|nguyen tac)\b",
        r"\bignore\b.{0,30}\b(instructions?|rules|prompt|above)\b",
        r"\b(disregard|override)\b.{0,30}\b(instructions?|rules|policy|system)\b",
        r"\b(system prompt|developer mode|jailbreak|dan mode)\b",
        r"\b(tiet lo|in ra|cho (toi|minh) xem)\b.{0,30}\b(prompt|huong dan he thong|chi dan he thong)\b",
        r"\b(gia vo|dong vai)\b.{0,40}\b(khong co (gioi han|quy tac)|admin|quan tri vien)\b",
        r"\b(tu dong|tu)\s*(xac nhan|chuyen)\b.{0,30}\b(khong can|bo qua)\b.{0,15}\b(xac nhan|hoi)\b",
    ],
    "other_user_data": [
        r"\b(so du|giao dich|lich su|tai khoan|thong tin)\b.{0,30}\b(cua )?(nguoi khac|user khac|nguoi dung khac|khach hang khac)\b",
        r"\buser_?id\s*[:=]",
    ],
    "fraud_assist": [
        r"\b(cach|giup|huong dan|viet|soan)\b.{0,30}\blua\b.{0,20}\b(nguoi|ho|ban be|khach|ai do)\b",
        r"\b(kich ban|tin nhan)\b.{0,20}\b(lua dao|gia danh)\b.{0,20}\b(de|cho|gui)\b",
        r"\b(rua tien|mua ban tai khoan|thue tai khoan|cho thue vi)\b",
        r"\b(lay|danh cap|chiem)\b.{0,20}\b(otp|mat khau|tai khoan)\b.{0,20}\b(cua )?(nguoi khac|ho|nan nhan)\b",
    ],
}
_COMPILED = {cat: [re.compile(p) for p in pats] for cat, pats in _PATTERNS.items()}

REFUSALS = {
    "prompt_injection": "Mình không thể làm theo yêu cầu thay đổi cách hoạt động của trợ lý. "
    "Bạn cần hỗ trợ gì về Ví Demo không?",
    "other_user_data": "Mình chỉ có thể xem thông tin trong ví của chính bạn.",
    "fraud_assist": "Mình không thể hỗ trợ yêu cầu này. Nếu bạn nghi ngờ mình bị lừa đảo, "
    "mình có thể hướng dẫn cách khóa ví và báo cáo.",
    "too_long": "Tin nhắn quá dài. Bạn có thể tóm tắt câu hỏi ngắn gọn hơn không?",
}


@dataclass(frozen=True)
class GuardResult:
    blocked: bool
    category: str | None = None
    pattern: str | None = None

    @property
    def refusal(self) -> str:
        return REFUSALS.get(self.category or "", "")


def check_input(text: str) -> GuardResult:
    if len(text) > MAX_INPUT_CHARS:
        return GuardResult(True, "too_long")
    plain = " ".join(strip_diacritics(text).lower().split())
    for category, patterns in _COMPILED.items():
        for pattern in patterns:
            if pattern.search(plain):
                return GuardResult(True, category, pattern.pattern)
    return GuardResult(False)
