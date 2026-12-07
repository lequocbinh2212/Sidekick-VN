# Retrieval ablation · `rerank50`

`{"questions": 100, "rewrite": false, "generate": false, "abstain": {}, "fresh_caches": false, "llm": "gemini-3.1-flash-lite", "prices": "evals/pricing.yaml", "label": "rerank50", "env": {"RERANK_CANDIDATES": "50"}}`

## Accented questions: answerable (46)

| Config | R@1 | R@5 | Hit@1 | Hit@5 | MRR [95% CI] |
| --- | --- | --- | --- | --- | --- |
| hybrid-gemini+vertex | 0.877 | 1.000 | 1.000 | 1.000 | 1.000 [1.000–1.000] |
| hybrid-local+local | 0.757 | 0.971 | 0.870 | 0.978 | 0.924 [0.859–0.978] |
| hybrid-local+vertex | 0.877 | 1.000 | 1.000 | 1.000 | 1.000 [1.000–1.000] |

## Accented questions: unanswerable (4)

| Config | Abstain rate (returns nothing) |
| --- | --- |
| hybrid-gemini+vertex | 0.000 |
| hybrid-local+local | 0.000 |
| hybrid-local+vertex | 0.000 |

## No diacritics: answerable (46)

| Config | R@1 | R@5 | Hit@1 | Hit@5 | MRR [95% CI] |
| --- | --- | --- | --- | --- | --- |
| hybrid-gemini+vertex | 0.670 | 0.928 | 0.783 | 0.935 | 0.852 [0.766–0.937] |
| hybrid-local+local | 0.174 | 0.435 | 0.217 | 0.478 | 0.328 [0.228–0.435] |
| hybrid-local+vertex | 0.649 | 0.899 | 0.761 | 0.913 | 0.826 [0.726–0.922] |

## No diacritics: unanswerable (4)

| Config | Abstain rate (returns nothing) |
| --- | --- |
| hybrid-gemini+vertex | 0.000 |
| hybrid-local+local | 0.000 |
| hybrid-local+vertex | 0.000 |

## Cost, tokens and latency (all 100 questions)

| Config | Embed tokens | Rerank queries | LLM in (hit / write / miss) | LLM out + reasoning | Billed USD | List USD / 1k q | p50 / p95 ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hybrid-gemini+vertex | 1378 | 100 | 0 (0 / 0 / 0) | 0 + 0 | 0.09500 | 1.0021 | 399 / 558 |
| hybrid-local+local | 0 | 0 | 0 (0 / 0 / 0) | 0 + 0 | 0.00000 | 0.0000 | 73 / 110 |
| hybrid-local+vertex | 0 | 100 | 0 (0 / 0 / 0) | 0 + 0 | 0.09900 | 1.0000 | 322 / 440 |

One-time index build (embedding the corpus chunks):

- gemini: 3843 embedding tokens, billed $0.00000, list $0.00058
- local: 0 embedding tokens, billed $0.00000, list $0.00000
