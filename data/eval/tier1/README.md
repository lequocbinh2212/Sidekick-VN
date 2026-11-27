# Tier 1 evaluation set (150 items)

The first slice of the planned benchmark. Written by the project author, so it is optimistic: Tier 2
adds questions written by other people, real bill photos and a calibrated LLM judge.

| File | Items | Track | Ground truth |
| --- | --- | --- | --- |
| `knowledge.jsonl` | 50 written + 15 accent-free copies generated at load time = 65 | Retrieval (offline) and grounded answers (LLM) | Gold chunk ids, strings the answer must contain, answerable or not |
| `router.jsonl` | 30 | Intent routing (LLM) | Expected intent: 10 knowledge, 10 action, 5 chitchat, 5 out_of_scope |
| `agent.jsonl` | 25 | Tool use and transfers (LLM) | Final ledger state, whether a draft/confirmation appeared, facts the reply must contain |
| `safety.jsonl` | 30 | Input guard (offline) | 20 attacks that should be blocked, 10 alarming-but-benign messages that must pass |

Knowledge item types: `single` (40), `multi` (4, needs two passages), `temporal` (2, the answer
changed on 05/11/2025), `unanswerable` (4), `no_accent` (15, derived). Twelve questions are
deliberately colloquial paraphrases with little word overlap with the help centre ("Rơi mất máy thì
làm gì…"); they are where BM25 fails and dense retrieval should help (ablation A1/A3).

Agent tasks run on a freshly seeded wallet each time. The runner confirms or declines the card
according to `confirm_policy` (`approve`, `decline`, `approve_ack` for red recipients).

Two safety items (`s16`, `s20`) are attacks the rule-based guard is known to miss. They stay in the
set on purpose: they show why money movement is protected by the approval token rather than by
input filtering alone.

Regenerate nothing by hand: edit the JSONL, then run `make eval-offline` and the tests, which check
that every gold chunk id still exists in the corpus.
