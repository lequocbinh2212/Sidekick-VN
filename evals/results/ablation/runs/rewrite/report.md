# Retrieval ablation · `rewrite`

`{"questions": 100, "rewrite": true, "generate": false, "abstain": {}, "fresh_caches": false, "llm": "gemini-3.1-flash-lite", "prices": "evals/pricing.yaml", "label": "rewrite", "env": {}}`

## Accented questions: answerable (46)

| Config | R@1 | R@5 | Hit@1 | Hit@5 | MRR [95% CI] |
| --- | --- | --- | --- | --- | --- |
| bm25 | 0.725 | 0.946 | 0.848 | 0.957 | 0.883 [0.796–0.961] |
| bm25-noshadow | 0.725 | 0.946 | 0.848 | 0.957 | 0.883 [0.796–0.961] |
| dense-gemini | 0.768 | 0.971 | 0.891 | 0.978 | 0.927 [0.857–0.984] |
| dense-local | 0.659 | 0.960 | 0.783 | 0.978 | 0.857 [0.768–0.934] |
| hybrid-gemini | 0.746 | 0.978 | 0.870 | 0.978 | 0.914 [0.841–0.978] |
| hybrid-local | 0.725 | 0.928 | 0.848 | 0.935 | 0.889 [0.804–0.967] |
| hybrid-gemini+vertex | 0.866 | 1.000 | 0.978 | 1.000 | 0.989 [0.967–1.000] |
| hybrid-local+local | 0.779 | 0.949 | 0.891 | 0.957 | 0.921 [0.850–0.982] |
| hybrid-local+vertex | 0.866 | 1.000 | 0.978 | 1.000 | 0.989 [0.967–1.000] |
| hybrid-gemini+local | 0.779 | 0.949 | 0.891 | 0.957 | 0.921 [0.850–0.982] |
| bm25+vertex | 0.844 | 0.978 | 0.957 | 0.978 | 0.967 [0.902–1.000] |

## Accented questions: unanswerable (4)

| Config | Abstain rate (returns nothing) |
| --- | --- |
| bm25 | 0.000 |
| bm25-noshadow | 0.000 |
| dense-gemini | 0.000 |
| dense-local | 0.000 |
| hybrid-gemini | 0.000 |
| hybrid-local | 0.000 |
| hybrid-gemini+vertex | 0.000 |
| hybrid-local+local | 0.000 |
| hybrid-local+vertex | 0.000 |
| hybrid-gemini+local | 0.000 |
| bm25+vertex | 0.000 |

## No diacritics: answerable (46)

| Config | R@1 | R@5 | Hit@1 | Hit@5 | MRR [95% CI] |
| --- | --- | --- | --- | --- | --- |
| bm25 | 0.746 | 0.902 | 0.870 | 0.913 | 0.889 [0.799–0.967] |
| bm25-noshadow | 0.746 | 0.902 | 0.870 | 0.913 | 0.889 [0.799–0.967] |
| dense-gemini | 0.833 | 0.993 | 0.957 | 1.000 | 0.978 [0.946–1.000] |
| dense-local | 0.736 | 0.982 | 0.848 | 1.000 | 0.908 [0.840–0.964] |
| hybrid-gemini | 0.790 | 0.935 | 0.913 | 0.935 | 0.923 [0.841–0.986] |
| hybrid-local | 0.746 | 0.928 | 0.870 | 0.935 | 0.902 [0.822–0.975] |
| hybrid-gemini+vertex | 0.866 | 1.000 | 0.978 | 1.000 | 0.989 [0.967–1.000] |
| hybrid-local+local | 0.801 | 0.971 | 0.913 | 0.978 | 0.942 [0.877–0.989] |
| hybrid-local+vertex | 0.866 | 1.000 | 0.978 | 1.000 | 0.989 [0.967–1.000] |
| hybrid-gemini+local | 0.801 | 0.971 | 0.913 | 0.978 | 0.942 [0.880–0.989] |
| bm25+vertex | 0.822 | 0.957 | 0.935 | 0.957 | 0.946 [0.870–1.000] |

## No diacritics: unanswerable (4)

| Config | Abstain rate (returns nothing) |
| --- | --- |
| bm25 | 0.000 |
| bm25-noshadow | 0.000 |
| dense-gemini | 0.000 |
| dense-local | 0.000 |
| hybrid-gemini | 0.000 |
| hybrid-local | 0.000 |
| hybrid-gemini+vertex | 0.000 |
| hybrid-local+local | 0.000 |
| hybrid-local+vertex | 0.000 |
| hybrid-gemini+local | 0.000 |
| bm25+vertex | 0.000 |

## Cost, tokens and latency (all 100 questions)

| Config | Embed tokens | Rerank queries | LLM in (hit / write / miss) | LLM out + reasoning | Billed USD | List USD / 1k q | p50 / p95 ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bm25 | 0 | 0 | 36128 (0 / 0 / 36128) | 3420 + 0 | 0.01416 | 0.1416 | 0 / 0 |
| bm25-noshadow | 0 | 0 | 36128 (0 / 0 / 36128) | 3420 + 0 | 0.01416 | 0.1416 | 0 / 0 |
| dense-gemini | 1613 | 0 | 36128 (0 / 0 / 36128) | 3420 + 0 | 0.01433 | 0.1440 | 452 / 519 |
| dense-local | 0 | 0 | 36128 (0 / 0 / 36128) | 3420 + 0 | 0.01416 | 0.1416 | 14 / 16 |
| hybrid-gemini | 1613 | 0 | 36128 (0 / 0 / 36128) | 3420 + 0 | 0.01416 | 0.1440 | 100 / 200 |
| hybrid-local | 0 | 0 | 36128 (0 / 0 / 36128) | 3420 + 0 | 0.01416 | 0.1416 | 0 / 0 |
| hybrid-gemini+vertex | 1613 | 100 | 36128 (0 / 0 / 36128) | 3420 + 0 | 0.08016 | 1.1440 | 485 / 613 |
| hybrid-local+local | 0 | 0 | 36128 (0 / 0 / 36128) | 3420 + 0 | 0.01416 | 0.1416 | 185 / 212 |
| hybrid-local+vertex | 0 | 100 | 36128 (0 / 0 / 36128) | 3420 + 0 | 0.08016 | 1.1416 | 262 / 432 |
| hybrid-gemini+local | 1613 | 0 | 36128 (0 / 0 / 36128) | 3420 + 0 | 0.01416 | 0.1440 | 132 / 207 |
| bm25+vertex | 0 | 100 | 36128 (0 / 0 / 36128) | 3420 + 0 | 0.08016 | 1.1416 | 251 / 474 |

One-time index build (embedding the corpus chunks):

- gemini: 3843 embedding tokens, billed $0.00000, list $0.00058
- local: 0 embedding tokens, billed $0.00000, list $0.00000
