# Retrieval ablation · `abstain`

`{"questions": 100, "rewrite": false, "generate": false, "abstain": {"vertex": 0.3, "local": 0.05}, "fresh_caches": false, "llm": "gemini-3.1-flash-lite", "prices": "evals/pricing.yaml", "label": "abstain", "env": {}}`

## Accented questions: answerable (46)

| Config | R@1 | R@5 | Hit@1 | Hit@5 | MRR [95% CI] |
| --- | --- | --- | --- | --- | --- |
| hybrid-gemini+vertex | 0.877 | 1.000 | 1.000 | 1.000 | 1.000 [1.000–1.000] |
| hybrid-local+local | 0.736 | 0.906 | 0.848 | 0.913 | 0.877 [0.783–0.957] |
| hybrid-local+vertex | 0.877 | 1.000 | 1.000 | 1.000 | 1.000 [1.000–1.000] |
| hybrid-gemini+local | 0.714 | 0.906 | 0.826 | 0.913 | 0.866 [0.772–0.946] |
| bm25+vertex | 0.833 | 0.957 | 0.957 | 0.957 | 0.957 [0.891–1.000] |

## Accented questions: unanswerable (4)

| Config | Abstain rate (returns nothing) |
| --- | --- |
| hybrid-gemini+vertex | 0.750 |
| hybrid-local+local | 0.250 |
| hybrid-local+vertex | 0.750 |
| hybrid-gemini+local | 0.250 |
| bm25+vertex | 0.750 |

## No diacritics: answerable (46)

| Config | R@1 | R@5 | Hit@1 | Hit@5 | MRR [95% CI] |
| --- | --- | --- | --- | --- | --- |
| hybrid-gemini+vertex | 0.649 | 0.841 | 0.761 | 0.848 | 0.793 [0.674–0.908] |
| hybrid-local+local | 0.022 | 0.022 | 0.022 | 0.022 | 0.022 [0.000–0.087] |
| hybrid-local+vertex | 0.627 | 0.819 | 0.739 | 0.826 | 0.779 [0.663–0.895] |
| hybrid-gemini+local | 0.022 | 0.022 | 0.022 | 0.022 | 0.022 [0.000–0.087] |
| bm25+vertex | 0.627 | 0.819 | 0.739 | 0.826 | 0.775 [0.656–0.895] |

## No diacritics: unanswerable (4)

| Config | Abstain rate (returns nothing) |
| --- | --- |
| hybrid-gemini+vertex | 0.500 |
| hybrid-local+local | 1.000 |
| hybrid-local+vertex | 0.500 |
| hybrid-gemini+local | 1.000 |
| bm25+vertex | 0.500 |

## Cost, tokens and latency (all 100 questions)

| Config | Embed tokens | Rerank queries | LLM in (hit / write / miss) | LLM out + reasoning | Billed USD | List USD / 1k q | p50 / p95 ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hybrid-gemini+vertex | 1378 | 100 | 0 (0 / 0 / 0) | 0 + 0 | 0.00000 | 1.0021 | 104 / 136 |
| hybrid-local+local | 0 | 0 | 0 (0 / 0 / 0) | 0 + 0 | 0.00000 | 0.0000 | 0 / 0 |
| hybrid-local+vertex | 0 | 100 | 0 (0 / 0 / 0) | 0 + 0 | 0.00000 | 1.0000 | 0 / 0 |
| hybrid-gemini+local | 1378 | 0 | 0 (0 / 0 / 0) | 0 + 0 | 0.00000 | 0.0021 | 90 / 153 |
| bm25+vertex | 0 | 100 | 0 (0 / 0 / 0) | 0 + 0 | 0.00000 | 1.0000 | 0 / 0 |

One-time index build (embedding the corpus chunks):

- gemini: 3843 embedding tokens, billed $0.00000, list $0.00058
- local: 0 embedding tokens, billed $0.00000, list $0.00000
