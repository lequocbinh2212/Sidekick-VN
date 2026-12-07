# Retrieval ablation · `core`

`{"questions": 100, "rewrite": false, "generate": false, "abstain": {}, "fresh_caches": false, "llm": "gemini-3.1-flash-lite", "prices": "evals/pricing.yaml", "label": "core", "env": {}}`

## Accented questions: answerable (46)

| Config | R@1 | R@5 | Hit@1 | Hit@5 | MRR [95% CI] |
| --- | --- | --- | --- | --- | --- |
| bm25 | 0.725 | 0.859 | 0.848 | 0.870 | 0.864 [0.764–0.951] |
| bm25-noshadow | 0.725 | 0.859 | 0.848 | 0.870 | 0.864 [0.764–0.951] |
| dense-gemini | 0.812 | 0.993 | 0.935 | 1.000 | 0.967 [0.924–1.000] |
| dense-local | 0.692 | 0.928 | 0.804 | 0.957 | 0.870 [0.794–0.946] |
| hybrid-gemini | 0.725 | 0.957 | 0.848 | 0.957 | 0.884 [0.799–0.958] |
| hybrid-local | 0.703 | 0.957 | 0.826 | 0.957 | 0.876 [0.792–0.949] |
| hybrid-gemini+vertex | 0.877 | 1.000 | 1.000 | 1.000 | 1.000 [1.000–1.000] |
| hybrid-local+local | 0.779 | 0.971 | 0.891 | 0.978 | 0.935 [0.873–0.986] |
| hybrid-local+vertex | 0.877 | 1.000 | 1.000 | 1.000 | 1.000 [1.000–1.000] |
| hybrid-gemini+local | 0.757 | 0.971 | 0.870 | 0.978 | 0.924 [0.859–0.978] |
| bm25+vertex | 0.833 | 0.957 | 0.957 | 0.957 | 0.957 [0.891–1.000] |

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
| bm25 | 0.703 | 0.870 | 0.826 | 0.870 | 0.842 [0.739–0.935] |
| bm25-noshadow | 0.098 | 0.174 | 0.130 | 0.196 | 0.163 [0.074–0.267] |
| dense-gemini | 0.714 | 0.938 | 0.804 | 0.957 | 0.871 [0.789–0.951] |
| dense-local | 0.109 | 0.370 | 0.130 | 0.413 | 0.233 [0.142–0.334] |
| hybrid-gemini | 0.714 | 0.902 | 0.826 | 0.913 | 0.863 [0.772–0.948] |
| hybrid-local | 0.359 | 0.612 | 0.413 | 0.674 | 0.528 [0.415–0.643] |
| hybrid-gemini+vertex | 0.692 | 0.949 | 0.804 | 0.957 | 0.862 [0.775–0.942] |
| hybrid-local+local | 0.217 | 0.496 | 0.261 | 0.543 | 0.387 [0.282–0.493] |
| hybrid-local+vertex | 0.649 | 0.906 | 0.761 | 0.913 | 0.830 [0.732–0.924] |
| hybrid-gemini+local | 0.185 | 0.489 | 0.217 | 0.522 | 0.368 [0.266–0.473] |
| bm25+vertex | 0.649 | 0.906 | 0.761 | 0.913 | 0.826 [0.726–0.922] |

## No diacritics: unanswerable (4)

| Config | Abstain rate (returns nothing) |
| --- | --- |
| bm25 | 0.000 |
| bm25-noshadow | 0.250 |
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
| bm25 | 0 | 0 | 0 (0 / 0 / 0) | 0 + 0 | 0.00000 | 0.0000 | 0 / 0 |
| bm25-noshadow | 0 | 0 | 0 (0 / 0 / 0) | 0 + 0 | 0.00000 | 0.0000 | 0 / 0 |
| dense-gemini | 1378 | 0 | 0 (0 / 0 / 0) | 0 + 0 | 0.00008 | 0.0021 | 131 / 532 |
| dense-local | 0 | 0 | 0 (0 / 0 / 0) | 0 + 0 | 0.00000 | 0.0000 | 0 / 15 |
| hybrid-gemini | 1378 | 0 | 0 (0 / 0 / 0) | 0 + 0 | 0.00000 | 0.0021 | 99 / 127 |
| hybrid-local | 0 | 0 | 0 (0 / 0 / 0) | 0 + 0 | 0.00000 | 0.0000 | 0 / 0 |
| hybrid-gemini+vertex | 1378 | 100 | 0 (0 / 0 / 0) | 0 + 0 | 0.10000 | 1.0021 | 487 / 807 |
| hybrid-local+local | 0 | 0 | 0 (0 / 0 / 0) | 0 + 0 | 0.00000 | 0.0000 | 1 / 208 |
| hybrid-local+vertex | 0 | 100 | 0 (0 / 0 / 0) | 0 + 0 | 0.03900 | 1.0000 | 1 / 415 |
| hybrid-gemini+local | 1378 | 0 | 0 (0 / 0 / 0) | 0 + 0 | 0.00000 | 0.0021 | 164 / 224 |
| bm25+vertex | 0 | 100 | 0 (0 / 0 / 0) | 0 + 0 | 0.09800 | 1.0000 | 272 / 455 |

One-time index build (embedding the corpus chunks):

- gemini: 3843 embedding tokens, billed $0.00000, list $0.00058
- local: 0 embedding tokens, billed $0.00000, list $0.00000
