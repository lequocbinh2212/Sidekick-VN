# Retrieval ablation · `dim3072`

`{"questions": 100, "rewrite": false, "generate": false, "abstain": {}, "fresh_caches": false, "llm": "gemini-3.1-flash-lite", "prices": "evals/pricing.yaml", "label": "dim3072", "env": {"EMBEDDING_DIM": "3072"}}`

## Accented questions: answerable (46)

| Config | R@1 | R@5 | Hit@1 | Hit@5 | MRR [95% CI] |
| --- | --- | --- | --- | --- | --- |
| dense-gemini | 0.812 | 0.993 | 0.935 | 1.000 | 0.967 [0.924–1.000] |
| hybrid-gemini | 0.725 | 0.935 | 0.848 | 0.935 | 0.883 [0.797–0.958] |

## Accented questions: unanswerable (4)

| Config | Abstain rate (returns nothing) |
| --- | --- |
| dense-gemini | 0.000 |
| hybrid-gemini | 0.000 |

## No diacritics: answerable (46)

| Config | R@1 | R@5 | Hit@1 | Hit@5 | MRR [95% CI] |
| --- | --- | --- | --- | --- | --- |
| dense-gemini | 0.746 | 0.938 | 0.848 | 0.957 | 0.893 [0.813–0.966] |
| hybrid-gemini | 0.725 | 0.880 | 0.848 | 0.891 | 0.870 [0.776–0.955] |

## No diacritics: unanswerable (4)

| Config | Abstain rate (returns nothing) |
| --- | --- |
| dense-gemini | 0.000 |
| hybrid-gemini | 0.000 |

## Cost, tokens and latency (all 100 questions)

| Config | Embed tokens | Rerank queries | LLM in (hit / write / miss) | LLM out + reasoning | Billed USD | List USD / 1k q | p50 / p95 ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dense-gemini | 1378 | 0 | 0 (0 / 0 / 0) | 0 + 0 | 0.00021 | 0.0021 | 489 / 554 |
| hybrid-gemini | 1378 | 0 | 0 (0 / 0 / 0) | 0 + 0 | 0.00000 | 0.0021 | 109 / 146 |

One-time index build (embedding the corpus chunks):

- gemini: 3843 embedding tokens, billed $0.00058, list $0.00058
