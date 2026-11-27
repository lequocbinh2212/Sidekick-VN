# ADR 0004 · Hybrid retrieval with accent-free matching and date validity

- **Status:** accepted (Tier 1)
- **Context:** Vietnamese users type with and without diacritics; financial answers hinge on exact
  numbers; policies change on known dates.
- **Decision:** section-level chunks with contextual headers; in-house BM25 on syllables + bigrams
  with accent-free shadow tokens; optional dense vectors in Qdrant; reciprocal rank fusion;
  `effective_from`/`effective_to` filtering.
- **Consequences:** works offline with zero infrastructure (BM25 only); accent-free Recall@5 0.20 →
  0.93; paraphrases still need the dense side (Tier 2 ablations A1–A4).
