"""Structure-aware chunking: one chunk per "## " section of a help article.

Help articles are short and already organised by question, so a section is the natural unit of
retrieval and citation. Each chunk carries a contextual header ("Article title > Section") that is
prepended before embedding and BM25 indexing; a section such as "Phí rút tiền" alone loses which
product it belongs to. (Tier 2 compares this against fixed-size, recursive, semantic and
LLM-written contextual chunking.)
"""

from __future__ import annotations

import datetime as dt
from dataclasses import asdict, dataclass

from sidekick.retrieval.documents import Document
from sidekick.vi.normalize import normalize_text, slugify

OVERVIEW = "Tổng quan"


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    source: str = ""
    effective_from: str | None = None  # ISO dates, JSON-friendly
    effective_to: str | None = None
    superseded_by: str | None = None

    @property
    def header(self) -> str:
        return f"{self.title} > {self.section}"

    @property
    def index_text(self) -> str:
        """What BM25 and the embedder see: contextual header + body."""
        return f"{self.header}\n{self.text}"

    def is_valid_on(self, day: dt.date) -> bool:
        start = dt.date.fromisoformat(self.effective_from) if self.effective_from else None
        end = dt.date.fromisoformat(self.effective_to) if self.effective_to else None
        return (start is None or start <= day) and (end is None or day <= end)

    def to_dict(self) -> dict[str, str | None]:
        return asdict(self)


def _sections(body: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, list[str]]] = [(OVERVIEW, [])]
    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("## "):
            sections.append((stripped[3:].strip(), []))
        elif stripped.startswith("# ") or stripped.startswith(">"):
            continue  # article title and editorial notes are not content
        else:
            sections[-1][1].append(line)
    return [(name, "\n".join(lines).strip()) for name, lines in sections if "".join(lines).strip()]


def chunk_document(doc: Document) -> list[Chunk]:
    chunks: list[Chunk] = []
    seen: dict[str, int] = {}
    for section, text in _sections(doc.body):
        slug = slugify(section) or "section"
        seen[slug] = seen.get(slug, 0) + 1
        if seen[slug] > 1:
            slug = f"{slug}-{seen[slug]}"
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}#{slug}",
                doc_id=doc.doc_id,
                title=normalize_text(doc.title),
                section=normalize_text(section),
                text=normalize_text(text),
                source=doc.source,
                effective_from=doc.effective_from.isoformat() if doc.effective_from else None,
                effective_to=doc.effective_to.isoformat() if doc.effective_to else None,
                superseded_by=doc.superseded_by,
            )
        )
    return chunks


def chunk_corpus(docs: list[Document]) -> list[Chunk]:
    return [chunk for doc in docs for chunk in chunk_document(doc)]
