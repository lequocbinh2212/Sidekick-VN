"""Ablation runner: question set, scoring, abstention and reporting, offline (BM25 and fakes)."""

from __future__ import annotations

from types import SimpleNamespace

from evals.ablation import CONFIGS, load_items, plan, render, run_config, score, summarize
from sidekick.config import Settings
from sidekick.retrieval.chunking import Chunk
from sidekick.retrieval.hybrid import HybridRetriever
from sidekick.vi.normalize import strip_diacritics


def test_question_set_is_50_plus_50_accent_free_copies() -> None:
    items = load_items()
    accented = [i for i in items if i["variant"] == "accented"]
    plain = [i for i in items if i["variant"] == "no_diacritics"]
    assert len(accented) == len(plain) == 50
    assert sum(not i["gold_chunk_ids"] for i in accented) == 4
    assert sum(not i["gold_chunk_ids"] for i in plain) == 4
    assert all(strip_diacritics(i["question"]) == i["question"] for i in plain)
    assert len({i["id"] for i in items}) == 100


def test_requested_configurations_are_present() -> None:
    names = [c.name for c in CONFIGS]
    assert len(names) == len(set(names))
    assert {
        "bm25",
        "dense-gemini",
        "dense-local",
        "hybrid-gemini",
        "hybrid-local",
        "hybrid-gemini+vertex",
        "hybrid-local+local",
    } <= set(names)


def test_scoring_answerable_and_unanswerable() -> None:
    single = score(["a", "x", "y", "z", "w"], ["a"])
    assert (single["r@1"], single["hit@1"], single["hit@5"], single["mrr"]) == (1.0, 1.0, 1.0, 1.0)
    multi = score(["x", "b", "y", "a"], ["a", "b"])
    assert (multi["r@1"], multi["r@5"], multi["hit@1"], multi["mrr"]) == (0.0, 1.0, 0.0, 0.5)
    assert score([], ["a"])["mrr"] == 0.0
    assert "p@1" not in single  # precision is derivable from the others, so not reported
    assert score(["x"], []) == {"abstained": 0.0}
    assert score([], []) == {"abstained": 1.0}


CHUNKS = [
    Chunk("fee#1", "fee", "Rút tiền", "Phí", "Phí rút tiền về ngân hàng là 3.300đ từ lần thứ 6."),
    Chunk("lost#1", "lost", "Bảo mật", "Mất máy", "Khi mất điện thoại, khóa ví qua tổng đài."),
]
ITEMS = [
    {
        "id": "q1",
        "variant": "accented",
        "type": "single",
        "question": "phí rút tiền",
        "gold_chunk_ids": ["fee#1"],
        "must_include": [],
    },
    {
        "id": "q2",
        "variant": "accented",
        "type": "unanswerable",
        "question": "lãi suất tiết kiệm",
        "gold_chunk_ids": [],
        "must_include": [],
    },
]


class LowScoreReranker:
    name = "fake:low"

    def rerank(self, query: str, chunks: list[Chunk]) -> list[float]:
        return [0.01 if "lãi" in query else 0.9 for _ in chunks]


def test_run_config_scores_records_usage_and_abstains() -> None:
    cfg = next(c for c in CONFIGS if c.name == "bm25+vertex")
    retriever = HybridRetriever(CHUNKS, mode="bm25", reranker=LowScoreReranker())
    rows = run_config(cfg, retriever, ITEMS, {}, abstain_below={"vertex": 0.1})
    answerable, unanswerable = rows
    assert answerable["ranked"][0] == "fee#1" and answerable["hit@1"] == 1.0
    assert unanswerable["ranked"] == [] and unanswerable["abstained"] == 1.0  # returned nothing
    assert answerable["usage"]["total_tokens"] == 0 and answerable["list_usd"] == 0.0

    summary = summarize(rows, [cfg])
    assert summary["bm25+vertex"]["accented"]["unanswerable"]["abstain_rate"] == 1.0
    report = render(summary, {}, {"timestamp": "t"})
    assert "| bm25+vertex |" in report and "Cost, tokens and latency" in report


def test_generation_is_scored_per_question() -> None:
    cfg = next(c for c in CONFIGS if c.name == "bm25")
    retriever = HybridRetriever(CHUNKS, mode="bm25")

    def fake_generate(question: str, hits: list) -> dict:
        return {"answer": "Phí là 3.300đ", "abstain": "lãi" in question, "error": False}

    items = [{**ITEMS[0], "must_include": ["3.300đ"]}, ITEMS[1]]
    rows = run_config(cfg, retriever, items, {}, generate=fake_generate)
    assert [r["answer_ok"] for r in rows] == [1.0, 1.0]


def test_plan_makes_no_calls(tmp_path, capsys) -> None:  # type: ignore[no-untyped-def]
    settings = Settings(_env_file=None, index_dir=str(tmp_path))
    args = SimpleNamespace(fresh=False, generate=False, rewrite=True)
    plan(CONFIGS, load_items(), settings, args)
    out = capsys.readouterr().out
    assert "Gemini embed: 100 new queries (embedded once, shared)" in out
    assert "Nothing was run" in out


def test_llm_calls_are_retried_on_rate_limits(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    import httpx
    import openai

    from evals import ablation

    monkeypatch.setattr(ablation.time, "sleep", lambda s: None)
    request = httpx.Request("POST", "http://x")
    limited = openai.RateLimitError(
        "slow down", response=httpx.Response(429, request=request), body=None
    )
    attempts = []

    def flaky() -> str:
        attempts.append(1)
        if len(attempts) < 3:
            raise limited
        return "ok"

    assert ablation.with_retry(flaky) == "ok" and len(attempts) == 3


def test_csv_export_has_one_row_per_config_variant_and_question(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import csv

    from evals.ablation import write_csvs

    cfg = next(c for c in CONFIGS if c.name == "bm25+vertex")
    retriever = HybridRetriever(CHUNKS, mode="bm25", reranker=LowScoreReranker())
    rows = run_config(cfg, retriever, ITEMS, {}, abstain_below={"vertex": 0.1})
    write_csvs(tmp_path, "unit", summarize(rows, [cfg]), {}, rows)
    summary = list(csv.DictReader((tmp_path / "summary.csv").open(encoding="utf-8")))
    items = list(csv.DictReader((tmp_path / "items.csv").open(encoding="utf-8")))
    assert [(r["config"], r["variant"]) for r in summary] == [
        ("bm25+vertex", "accented"),
        ("bm25+vertex", "no_diacritics"),
    ]
    assert summary[0]["experiment"] == "unit" and "list_usd_per_1k_questions" in summary[0]
    assert len(items) == 2 and items[0]["top5"].startswith("fee#1")


def test_shared_rewrite_is_list_cost_not_billed_per_config() -> None:
    from sidekick.usage import Price, Usage

    cfg = next(c for c in CONFIGS if c.name == "bm25")
    retriever = HybridRetriever(CHUNKS, mode="bm25")
    rewrite = [Usage("llm", "m", input_tokens=1_000_000)]
    rows = run_config(
        cfg, retriever, ITEMS[:1], {"m": Price(input_per_1m=1.0)}, rewrites={"q1": ("phí", rewrite)}
    )
    assert rows[0]["list_usd"] == 1.0 and rows[0]["billed_usd"] == 0.0
