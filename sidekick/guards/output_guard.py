"""Deterministic output checks.

Numeric consistency is a simple, explainable hallucination detector for a money product: every
number in a reply (amounts, fees, limits, dates, counts) must appear in what the model was given
(user message, retrieved chunks, tool results). Formatting differences are normalised, so
"200k" in the question supports "200.000đ" in the answer.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Iterable
from dataclasses import dataclass, field

from sidekick.vi.money import find_amounts

_NUMBER_RE = re.compile(r"(?<![\w])\d+(?:[.,]\d+)*")
_LIST_MARKER_RE = re.compile(r"^\s*\d+[.)]\s", re.MULTILINE)


def _canonical(raw: str) -> str:
    """'3.300' -> '3300' · '1,5' -> '1.5' · '05' -> '5'."""
    parts = re.split(r"[.,]", raw)
    if len(parts) > 1 and all(len(p) == 3 for p in parts[1:]):
        return str(int("".join(parts)))
    if len(parts) == 2:
        return f"{int(parts[0])}.{parts[1]}"
    return str(int(parts[0])) if parts[0].isdigit() else raw


def numbers_in(text: str) -> set[str]:
    text = _LIST_MARKER_RE.sub(" ", text)
    found = {_canonical(m.group(0)) for m in _NUMBER_RE.finditer(text)}
    found |= {str(v) for v in find_amounts(text)}
    return found


@dataclass
class OutputCheck:
    unsupported_numbers: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.unsupported_numbers and not self.invalid_citations


def check_numbers(reply: str, context: Iterable[str], today: dt.date | None = None) -> list[str]:
    supported: set[str] = set()
    for text in context:
        supported |= numbers_in(text)
    day = today or dt.date.today()
    supported |= {str(day.day), str(day.month), str(day.year)}
    claimed = {n for n in numbers_in(reply) if n not in {"0", "1"}}
    return sorted(claimed - supported)


_ID = r"[\w-]+#[\w-]+"
_CITATION_RUN_RE = re.compile(
    rf"\s*\[{_ID}(?:\s*[,;]\s*{_ID})*\](?:\s*[,;]?\s*\[{_ID}(?:\s*[,;]\s*{_ID})*\])*"
)


def strip_citation_marks(text: str) -> str:
    """Remove inline ids like ' [hc-005#phi-rut-tien], [hc-006#...]': sources are shown apart."""
    return _CITATION_RUN_RE.sub("", text)


def check_citations(cited: Iterable[str], retrieved: Iterable[str]) -> list[str]:
    allowed = set(retrieved)
    return [c for c in cited if c not in allowed]
