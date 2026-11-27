"""Load the Markdown corpus (YAML front matter + body)."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    body: str
    category: str = ""
    source: str = ""
    effective_from: dt.date | None = None
    effective_to: dt.date | None = None
    superseded_by: str | None = None
    path: str = ""


def _as_date(value: object) -> dt.date | None:
    if value in (None, ""):
        return None
    if isinstance(value, dt.date):
        return value
    return dt.date.fromisoformat(str(value))


def parse_markdown(text: str, path: str = "") -> Document:
    if not text.startswith("---"):
        raise ValueError(f"{path}: missing YAML front matter")
    _, front, body = text.split("---", 2)
    meta = yaml.safe_load(front) or {}
    for key in ("doc_id", "title"):
        if key not in meta:
            raise ValueError(f"{path}: front matter needs '{key}'")
    return Document(
        doc_id=str(meta["doc_id"]),
        title=str(meta["title"]),
        body=body.strip(),
        category=str(meta.get("category", "")),
        source=str(meta.get("source", "")),
        effective_from=_as_date(meta.get("effective_from")),
        effective_to=_as_date(meta.get("effective_to")),
        superseded_by=meta.get("superseded_by"),
        path=path,
    )


def load_corpus(corpus_dir: str | Path) -> list[Document]:
    paths = sorted(Path(corpus_dir).rglob("*.md"))
    docs = [parse_markdown(p.read_text(encoding="utf-8"), str(p)) for p in paths]
    ids = [d.doc_id for d in docs]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise ValueError(f"duplicate doc_id(s): {sorted(duplicates)}")
    return docs
