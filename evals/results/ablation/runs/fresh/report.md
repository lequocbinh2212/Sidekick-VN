# Retrieval ablation · `fresh`

`{"questions": 100, "rewrite": false, "generate": false, "abstain": {}, "fresh_caches": true, "llm": "gemini-3.1-flash-lite", "prices": "evals/pricing.yaml", "label": "fresh", "env": {}}`

## Accented questions: answerable (46)

| Config | R@1 | R@5 | Hit@1 | Hit@5 | MRR [95% CI] |
| --- | --- | --- | --- | --- | --- |
| dense-local | 0.692 | 0.928 | 0.804 | 0.957 | 0.870 [0.794–0.946] |
| hybrid-gemini+vertex | 0.877 | 1.000 | 1.000 | 1.000 | 1.000 [1.000–1.000] |
| hybrid-local+local | 0.779 | 0.971 | 0.891 | 0.978 | 0.935 [0.873–0.986] |
| hybrid-local+vertex | 0.877 | 1.000 | 1.000 | 1.000 | 1.000 [1.000–1.000] |
| bm25+vertex | 0.833 | 0.957 | 0.957 | 0.957 | 0.957 [0.891–1.000] |

## Accented questions: unanswerable (4)

| Config | Abstain rate (returns nothing) |
| --- | --- |
| dense-local | 0.000 |
| hybrid-gemini+vertex | 0.000 |
| hybrid-local+local | 0.000 |
| hybrid-local+vertex | 0.000 |
| bm25+vertex | 0.000 |

## No diacritics: answerable (46)

| Config | R@1 | R@5 | Hit@1 | Hit@5 | MRR [95% CI] |
| --- | --- | --- | --- | --- | --- |
| dense-local | 0.109 | 0.370 | 0.130 | 0.413 | 0.233 [0.142–0.334] |
| hybrid-gemini+vertex | 0.692 | 0.949 | 0.804 | 0.957 | 0.862 [0.775–0.942] |
| hybrid-local+local | 0.217 | 0.496 | 0.261 | 0.543 | 0.387 [0.282–0.493] |
| hybrid-local+vertex | 0.649 | 0.906 | 0.761 | 0.913 | 0.830 [0.732–0.924] |
| bm25+vertex | 0.649 | 0.906 | 0.761 | 0.913 | 0.826 [0.726–0.922] |

## No diacritics: unanswerable (4)

| Config | Abstain rate (returns nothing) |
| --- | --- |
| dense-local | 0.000 |
| hybrid-gemini+vertex | 0.000 |
| hybrid-local+local | 0.000 |
| hybrid-local+vertex | 0.000 |
| bm25+vertex | 0.000 |

## Cost, tokens and latency (all 100 questions)

| Config | Embed tokens | Rerank queries | LLM in (hit / write / miss) | LLM out + reasoning | Billed USD | List USD / 1k q | p50 / p95 ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dense-local | 0 | 0 | 0 (0 / 0 / 0) | 0 + 0 | 0.00000 | 0.0000 | 13 / 14 |
| hybrid-gemini+vertex | 1378 | 100 | 0 (0 / 0 / 0) | 0 + 0 | 0.10021 | 1.0021 | 873 / 1078 |
| hybrid-local+local | 0 | 0 | 0 (0 / 0 / 0) | 0 + 0 | 0.00000 | 0.0000 | 187 / 209 |
| hybrid-local+vertex | 0 | 100 | 0 (0 / 0 / 0) | 0 + 0 | 0.10000 | 1.0000 | 368 / 433 |
| bm25+vertex | 0 | 100 | 0 (0 / 0 / 0) | 0 + 0 | 0.09800 | 1.0000 | 291 / 424 |

One-time index build (embedding the corpus chunks):

- local: 0 embedding tokens, billed $0.00000, list $0.00000
- gemini: 3843 embedding tokens, billed $0.00058, list $0.00058
