# ADR 0004 · Hybrid retrieval with accent-free matching and date validity

- **Status:** accepted
- **Context:** Vietnamese users type with and without diacritics; financial answers hinge on exact
  numbers; policies change on known dates.
- **Decision:** section-level chunks with contextual headers; in-house BM25 on syllables + bigrams
  with accent-free shadow tokens; optional dense vectors in Qdrant; reciprocal rank fusion;
  `effective_from`/`effective_to` filtering; an optional cross-encoder reranker (local or Vertex AI).
- **Consequences:** works offline with zero infrastructure (BM25 only); the shadow tokens lift
  accent-free Hit@5 from 0.20 to 0.87; paraphrases need the dense side, and a reranker lifts Hit@1
  to 1.00 on accented questions (see `evals/results/ablation/summary.md`).
