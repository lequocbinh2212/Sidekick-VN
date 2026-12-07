"""Retrieval ablation: which first stage, embedder and reranker work best, and at what cost.

    uv run python -m evals.ablation --plan          # what would run; no model or API call
    uv run python -m evals.ablation                 # every configuration, retrieval only
    uv run python -m evals.ablation --configs bm25,hybrid-local+vertex
    uv run python -m evals.ablation --rewrite       # the LLM rewrites each question first
    uv run python -m evals.ablation --generate ...  # + LLM answers (accuracy, abstention)

Questions: the 50 written knowledge questions plus an accent-free copy of every one (100 items).
46 have gold passages; 4 are unanswerable. Each configuration is scored per variant (accented,
no diacritics):
- R@k   share of the gold passages found in the top k
- Hit@k any gold passage in the top k (what evals/run.py reports as recall_at_k)
- MRR   1 / rank of the first gold passage in the top 10
Precision@k is left out: with a fixed top k and one or two gold passages per question it is fully
determined by the above (P@1 = Hit@1, P@5 = R@5 x gold passages / 5).
Nothing is relevant for the 4 unanswerable questions, so they are scored on the abstain rate:
whether the configuration returns nothing (`--abstain` below a reranker score), and with
`--generate` whether the LLM declines to answer.

Cost: every question records its own usage (embedding tokens, rerank queries, LLM tokens split into
cache hit / write / miss, output and reasoning). `billed` is what this run paid; `list` is the same
calls without our local caches, i.e. the configuration's production cost (evals/pricing.yaml).

Dense vectors are held in memory (no Qdrant), so the running API's index lock does not matter.
Local models load on the GPU: stop the API first (both need ~4.4 GB) or pass --device cpu.
Writes evals/reports/ablation-<timestamp>[-<label>]/: report.md, summary.csv, items.csv (one row per
question), summary.json and items.jsonl. Published results: evals/results/ablation/.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import sqlite3
import statistics
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from evals.datasets import knowledge_items
from evals.metrics import bootstrap, reciprocal_rank
from sidekick.config import Settings, get_settings
from sidekick.retrieval.chunking import Chunk, chunk_corpus
from sidekick.retrieval.documents import load_corpus
from sidekick.retrieval.hybrid import HybridRetriever, InMemoryDenseStore, Mode, RetrievedChunk
from sidekick.usage import (
    Price,
    Usage,
    UsageMeter,
    load_prices,
    record_cached,
    track_usage,
)
from sidekick.vi.normalize import normalize_text, strip_diacritics

PRICES = Path("evals/pricing.yaml")
TOP_K = 10


def with_retry[T](call: Callable[[], T], attempts: int = 6) -> T:
    """Retry an LLM call on rate limits and connection errors, so a long run is not lost."""
    import openai

    transient = (openai.RateLimitError, openai.APIConnectionError, openai.InternalServerError)
    for attempt in range(attempts):
        try:
            return call()
        except transient:
            if attempt == attempts - 1:
                raise
            time.sleep(min(60.0, 2.0 * 2**attempt))
    raise AssertionError("unreachable")


@dataclass(frozen=True)
class Config:
    name: str
    mode: Mode
    embedder: str | None = None  # gemini | local
    reranker: str | None = None  # vertex | local
    shadow: bool = True  # BM25 accent-free shadow tokens
    why: str = ""


CONFIGS = [
    Config("bm25", "bm25", why="baseline: no model, no API"),
    Config("bm25-noshadow", "bm25", shadow=False, why="extra: value of accent-free shadow tokens"),
    Config("dense-gemini", "dense", "gemini"),
    Config("dense-local", "dense", "local"),
    Config("hybrid-gemini", "hybrid", "gemini"),
    Config("hybrid-local", "hybrid", "local"),
    Config("hybrid-gemini+vertex", "hybrid", "gemini", "vertex"),
    Config("hybrid-local+local", "hybrid", "local", "local"),
    Config("hybrid-local+vertex", "hybrid", "local", "vertex", why="extra: free first stage"),
    Config("hybrid-gemini+local", "hybrid", "gemini", "local", why="extra: completes the grid"),
    Config("bm25+vertex", "bm25", reranker="vertex", why="extra: is dense needed with a reranker?"),
]


# --- data and scoring -------------------------------------------------------------------------
def load_items() -> list[dict[str, Any]]:
    """The 50 written questions, then an accent-free copy of every one."""
    written = [{**i, "variant": "accented"} for i in knowledge_items() if i["type"] != "no_accent"]
    copies = [
        {
            **i,
            "id": f"{i['id']}-noaccent",
            "question": strip_diacritics(i["question"]),
            "variant": "no_diacritics",
        }
        for i in written
    ]
    return written + copies


def score(ranked: list[str], gold: list[str]) -> dict[str, float]:
    if not gold:  # unanswerable: the right outcome is to return nothing
        return {"abstained": float(not ranked)}
    rel = set(gold)

    def found(k: int) -> int:
        return len(rel & set(ranked[:k]))

    return {
        "r@1": found(1) / len(rel),
        "r@5": found(5) / len(rel),
        "hit@1": float(found(1) > 0),
        "hit@5": float(found(5) > 0),
        "mrr": reciprocal_rank(ranked, gold, TOP_K),
    }


# --- building configurations ------------------------------------------------------------------
class Factory:
    """Loads each embedder, vector index and reranker once and shares them across configs."""

    def __init__(self, settings: Settings, chunks: list[Chunk]) -> None:
        self.settings, self.chunks = settings, chunks
        self._dense: dict[str, tuple[Any, InMemoryDenseStore]] = {}
        self._rerankers: dict[str, Any] = {}
        self.index_usage: dict[str, UsageMeter] = {}

    def dense(self, kind: str) -> tuple[Any, InMemoryDenseStore]:
        if kind not in self._dense:
            from sidekick.retrieval.embeddings import make_embedder

            s = self.settings.model_copy(update={"embedding_provider": kind, "embedding_model": ""})
            embedder = make_embedder(s)
            assert embedder is not None, kind
            with track_usage() as meter:  # one-time cost of indexing the corpus
                vectors = embedder.embed_documents([c.index_text for c in self.chunks])
            store = InMemoryDenseStore()
            store.recreate(len(vectors[0]))
            store.upsert(self.chunks, vectors)
            self._dense[kind], self.index_usage[kind] = (embedder, store), meter
        return self._dense[kind]

    def reranker(self, kind: str) -> Any:
        if kind not in self._rerankers:
            from sidekick.retrieval.hybrid import make_reranker

            s = self.settings.model_copy(update={"reranker": kind, "rerank_model": ""})
            reranker = make_reranker(s)
            if reranker is None:  # e.g. vertex without its key file: fail, do not score silently
                raise SystemExit(f"reranker {kind!r} unavailable (check VERTEX_CREDENTIALS)")
            self._rerankers[kind] = reranker
        return self._rerankers[kind]

    def retriever(self, cfg: Config) -> HybridRetriever:
        embedder, store = self.dense(cfg.embedder) if cfg.embedder else (None, None)
        return HybridRetriever(
            self.chunks,
            mode=cfg.mode,
            embedder=embedder,
            dense=store,
            accent_free_shadow=cfg.shadow,
            rrf_k=self.settings.rrf_k,
            candidates=self.settings.retrieval_candidates,
            reranker=self.reranker(cfg.reranker) if cfg.reranker else None,
            rerank_candidates=self.settings.rerank_candidates,
        )


# --- optional LLM stages ----------------------------------------------------------------------
def rewrite_all(
    settings: Settings, items: list[dict[str, Any]]
) -> dict[str, tuple[str, list[Usage]]]:
    """Router rewrite of each question (as the app does before retrieval), once per question."""
    from sidekick.graph.runtime import make_llm
    from sidekick.llm.client import StructuredOutputError
    from sidekick.llm.prompts import PromptRegistry
    from sidekick.llm.schemas import RouterDecision

    llm, system = make_llm(settings), PromptRegistry(settings.prompts_dir).get("router").system
    out: dict[str, tuple[str, list[Usage]]] = {}
    for item in items:
        message = normalize_text(item["question"])
        with track_usage() as meter:
            try:
                messages = [
                    {"role": "system", "content": system},
                    {"role": "user", "content": message},
                ]
                d = with_retry(partial(llm.structured, messages, RouterDecision))
                query = d.standalone_query or message
            except StructuredOutputError:
                query = message
        out[item["id"]] = (query, meter.records)
    return out


def make_generator(settings: Settings) -> Callable[[str, list[RetrievedChunk]], dict[str, Any]]:
    """Answer from the retrieved passages, mirroring Nodes.answer (same prompt and context)."""
    from sidekick.graph.runtime import make_llm
    from sidekick.llm.client import StructuredOutputError
    from sidekick.llm.prompts import PromptRegistry
    from sidekick.llm.schemas import Answer

    llm, prompts = make_llm(settings), PromptRegistry(settings.prompts_dir)

    def generate(question: str, hits: list[RetrievedChunk]) -> dict[str, Any]:
        context = (
            "\n\n".join(
                f"[{h.chunk.chunk_id}] {h.chunk.title} > {h.chunk.section}\n{h.chunk.text}"
                for h in hits[: settings.retrieval_top_k]
            )
            or "(không có đoạn nào phù hợp)"
        )
        system = prompts.get("answer").render(today=dt.date.today().isoformat(), context=context)
        try:
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": question},
            ]
            a = with_retry(partial(llm.structured, messages, Answer))
            return {"answer": a.answer, "abstain": a.abstain, "error": False}
        except StructuredOutputError:
            return {"answer": "", "abstain": True, "error": True}

    return generate


# --- running ----------------------------------------------------------------------------------
def run_config(
    cfg: Config,
    retriever: HybridRetriever,
    items: list[dict[str, Any]],
    prices: dict[str, Price],
    *,
    rewrites: dict[str, tuple[str, list[Usage]]] | None = None,
    abstain_below: dict[str, float] | None = None,
    generate: Callable[[str, list[RetrievedChunk]], dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    rows = []
    threshold = (abstain_below or {}).get(cfg.reranker or "")
    for item in items:
        query, rewrite_usage = (rewrites or {}).get(item["id"], (item["question"], []))
        with track_usage() as meter:
            for u in rewrite_usage:  # paid once (reported as a one-time cost), but every
                record_cached(u)  # configuration pays it in production: list cost only
            started = time.perf_counter()
            hits = retriever.retrieve(query, top_k=TOP_K)
            latency = (time.perf_counter() - started) * 1000
            top_score = hits[0].rerank_score if hits else None
            abstained = threshold is not None and top_score is not None and top_score < threshold
            ranked = [] if abstained else [h.chunk.chunk_id for h in hits]
            answer = generate(item["question"], [] if abstained else hits) if generate else None
        row: dict[str, Any] = {
            "config": cfg.name,
            "id": item["id"],
            "variant": item["variant"],
            "type": item["type"],
            "question": item["question"],
            "query": query,
            "gold": item["gold_chunk_ids"],
            "ranked": ranked,
            "top_rerank_score": top_score,
            "latency_ms": round(latency, 1),
            **score(ranked, item["gold_chunk_ids"]),
            "usage": meter.totals(),
            "billed_usd": (cost := meter.cost(prices))["billed_usd"],
            "list_usd": cost["list_usd"],
            "unpriced": cost["unpriced_models"],
        }
        if answer is not None:
            answerable = bool(item["gold_chunk_ids"])
            includes = all(s in answer["answer"] for s in item.get("must_include") or [])
            row["answer"] = answer
            row["answer_ok"] = float(
                (not answer["abstain"] and includes) if answerable else answer["abstain"]
            )
        rows.append(row)
    return rows


# --- summarising ------------------------------------------------------------------------------
def _mean(rows: list[dict[str, Any]], key: str) -> float:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return sum(vals) / len(vals) if vals else float("nan")


def summarize(rows: list[dict[str, Any]], configs: list[Config]) -> dict[str, Any]:
    by_config: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_config[r["config"]].append(r)
    out: dict[str, Any] = {}
    for cfg in configs:
        rs = by_config.get(cfg.name, [])
        if not rs:
            continue
        entry: dict[str, Any] = {"why": cfg.why, "n": len(rs)}
        for variant in ("accented", "no_diacritics"):
            ans = [r for r in rs if r["variant"] == variant and r["gold"]]
            una = [r for r in rs if r["variant"] == variant and not r["gold"]]
            mrr = bootstrap([r["mrr"] for r in ans])
            entry[variant] = {
                "answerable": {
                    "n": len(ans),
                    **{k: _mean(ans, k) for k in ("r@1", "r@5", "hit@1", "hit@5")},
                    "mrr": mrr.value,
                    "mrr_ci95": [mrr.low, mrr.high],
                },
                "unanswerable": {"n": len(una), "abstain_rate": _mean(una, "abstained")},
            }
            if any("answer_ok" in r for r in rs):
                entry[variant]["answer_accuracy"] = _mean(ans, "answer_ok")
                entry[variant]["llm_abstains_on_unanswerable"] = _mean(una, "answer_ok")
        tokens: dict[str, int] = defaultdict(int)
        for r in rs:
            for k, v in r["usage"].items():
                tokens[k] += v
        lat = sorted(r["latency_ms"] for r in rs)
        reranked = [r for r in rs if cfg.reranker]
        entry.update(
            tokens=dict(tokens),
            billed_usd=sum(r["billed_usd"] for r in rs),
            list_usd=sum(r["list_usd"] for r in rs),
            list_usd_per_1k_questions=1000 * sum(r["list_usd"] for r in rs) / len(rs),
            latency_ms_p50=statistics.median(lat),
            latency_ms_p95=lat[min(len(lat) - 1, int(0.95 * len(lat)))],
            unpriced_models=sorted({m for r in rs for m in r["unpriced"]}),
            rerank_failed=sum(r["top_rerank_score"] is None for r in reranked),
        )
        out[cfg.name] = entry
    return out


def render(summary: dict[str, Any], index_cost: dict[str, Any], meta: dict[str, Any]) -> str:
    def f(x: float) -> str:
        return "–" if x != x else f"{x:.3f}"  # NaN-safe

    lines = [f"# Retrieval ablation · {meta['timestamp']}", "", f"`{json.dumps(meta)}`", ""]
    first = next(iter(summary.values()), None)

    def count(variant: str, group: str) -> int:
        return first[variant][group]["n"] if first else 0

    for variant, title in (("accented", "Accented questions"), ("no_diacritics", "No diacritics")):
        lines += [
            f"## {title}: answerable ({count(variant, 'answerable')})",
            "",
            "| Config | R@1 | R@5 | Hit@1 | Hit@5 | MRR [95% CI] |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for name, e in summary.items():
            a = e[variant]["answerable"]
            ci = "{} [{}–{}]".format(f(a["mrr"]), f(a["mrr_ci95"][0]), f(a["mrr_ci95"][1]))
            cells = " | ".join(f(a[k]) for k in ("r@1", "r@5", "hit@1", "hit@5"))
            lines.append(f"| {name} | {cells} | {ci} |")
        lines += ["", f"## {title}: unanswerable ({count(variant, 'unanswerable')})", ""]
        lines += ["| Config | Abstain rate (returns nothing) |", "| --- | --- |"]
        lines += [
            f"| {n} | {f(e[variant]['unanswerable']['abstain_rate'])} |" for n, e in summary.items()
        ]
        if any("answer_accuracy" in e[variant] for e in summary.values()):
            lines += ["", "| Config | LLM answer accuracy | LLM abstains on unanswerable |"]
            lines += ["| --- | --- | --- |"]
            lines += [
                f"| {n} | {f(e[variant].get('answer_accuracy', float('nan')))} "
                f"| {f(e[variant].get('llm_abstains_on_unanswerable', float('nan')))} |"
                for n, e in summary.items()
            ]
        lines.append("")
    lines += [
        f"## Cost, tokens and latency (all {meta.get('questions', '?')} questions)",
        "",
        "| Config | Embed tokens | Rerank queries | LLM in (hit / write / miss) "
        "| LLM out + reasoning | Billed USD | List USD / 1k q | p50 / p95 ms |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for n, e in summary.items():
        t = e["tokens"]
        lines.append(
            f"| {n} | {t.get('embedding_input_tokens', 0)} | {t.get('rerank_requests', 0)} "
            f"| {t.get('llm_input_tokens', 0)} ({t.get('llm_cache_hit_tokens', 0)} / "
            f"{t.get('llm_cache_write_tokens', 0)} / {t.get('llm_cache_miss_tokens', 0)}) "
            f"| {t.get('llm_output_tokens', 0)} + {t.get('llm_reasoning_tokens', 0)} "
            f"| {e['billed_usd']:.5f} | {e['list_usd_per_1k_questions']:.4f} "
            f"| {e['latency_ms_p50']:.0f} / {e['latency_ms_p95']:.0f} |"
        )
    lines += [
        "",
        "One-time costs (index build per embedder; LLM rewrite, shared by all configs):",
        "",
    ]
    lines += [
        f"- {k}: {v['embedding_input_tokens']} embedding tokens, {v['llm_calls']} LLM calls "
        f"({v['llm_input_tokens']} in / {v['llm_output_tokens']} out), "
        f"billed ${v['billed_usd']:.5f}, list ${v['list_usd']:.5f}"
        for k, v in index_cost.items()
    ]
    warnings = [
        f"- {n}: reranker failed on {e['rerank_failed']} questions (fused order kept)"
        for n, e in summary.items()
        if e["rerank_failed"]
    ] + [
        f"- {n}: no price for {', '.join(e['unpriced_models'])}"
        for n, e in summary.items()
        if e["unpriced_models"]
    ]
    if warnings:
        lines += ["", "## Warnings", "", *warnings]
    return "\n".join(lines) + "\n"


# --- CSV export -------------------------------------------------------------------------------
SUMMARY_TOKENS = (
    "embedding_input_tokens",
    "rerank_requests",
    "billed_rerank_requests",
    "llm_calls",
    "llm_input_tokens",
    "llm_cache_hit_tokens",
    "llm_cache_write_tokens",
    "llm_cache_miss_tokens",
    "llm_output_tokens",
    "llm_reasoning_tokens",
    "total_tokens",
    "billed_tokens",
    "local_cache_hits",
)


def write_csvs(
    out: Path,
    experiment: str,
    summary: dict[str, Any],
    index_cost: dict[str, Any],
    rows: list[dict[str, Any]],
) -> None:
    """summary.csv: one row per configuration and variant. items.csv: one row per question."""
    by_name = {c.name: c for c in CONFIGS}
    srows = []
    for name, e in summary.items():
        cfg = by_name[name]
        index = index_cost.get(cfg.embedder or "", {})
        for variant in ("accented", "no_diacritics"):
            v = e[variant]
            a, u = v["answerable"], v["unanswerable"]
            srows.append(
                {
                    "experiment": experiment,
                    "config": name,
                    "mode": cfg.mode,
                    "embedder": cfg.embedder or "",
                    "reranker": cfg.reranker or "",
                    "variant": variant,
                    "n_answerable": a["n"],
                    **{k: a[k] for k in ("r@1", "r@5", "hit@1", "hit@5", "mrr")},
                    "mrr_ci95_low": a["mrr_ci95"][0],
                    "mrr_ci95_high": a["mrr_ci95"][1],
                    "n_unanswerable": u["n"],
                    "abstain_rate": u["abstain_rate"],
                    "answer_accuracy": v.get("answer_accuracy", ""),
                    "llm_abstains_on_unanswerable": v.get("llm_abstains_on_unanswerable", ""),
                    **{f"config_{k}": e["tokens"].get(k, 0) for k in SUMMARY_TOKENS},
                    "config_billed_usd": e["billed_usd"],
                    "config_list_usd": e["list_usd"],
                    "list_usd_per_1k_questions": e["list_usd_per_1k_questions"],
                    "latency_ms_p50": e["latency_ms_p50"],
                    "latency_ms_p95": e["latency_ms_p95"],
                    "rerank_failed": e["rerank_failed"],
                    "index_build_list_usd": index.get("list_usd", 0.0),
                }
            )
    irows = []
    for r in rows:
        irows.append(
            {
                "experiment": experiment,
                **{k: r[k] for k in ("config", "id", "variant", "type", "question", "query")},
                "gold": "|".join(r["gold"]),
                "top5": "|".join(r["ranked"][:5]),
                **{k: r.get(k, "") for k in ("r@1", "r@5", "hit@1", "hit@5", "mrr", "abstained")},
                "top_rerank_score": r["top_rerank_score"],
                "latency_ms": r["latency_ms"],
                **{k: r["usage"].get(k, 0) for k in SUMMARY_TOKENS},
                "billed_usd": r["billed_usd"],
                "list_usd": r["list_usd"],
                "answer_ok": r.get("answer_ok", ""),
                "answer_abstained": (r.get("answer") or {}).get("abstain", ""),
                "answer": (r.get("answer") or {}).get("answer", ""),
            }
        )
    for name, table in (("summary.csv", srows), ("items.csv", irows)):
        if table:
            with (out / name).open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(table[0]))
                w.writeheader()
                w.writerows(table)


# --- plan (no model or API call) --------------------------------------------------------------
def plan(configs: list[Config], items: list[dict[str, Any]], settings: Settings, args: Any) -> None:
    from sidekick.retrieval.embeddings import DEFAULT_MODELS, cache_key

    queries = [normalize_text(i["question"]) for i in items]
    names = {
        "gemini": f"gemini:{DEFAULT_MODELS['gemini']}:{settings.embedding_dim}",
        "local": f"local:{DEFAULT_MODELS['local']}",
    }
    cached: dict[str, int] = {}
    path = settings.embedding_cache_path
    if path.exists() and not args.fresh:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        for kind, name in names.items():
            cached[kind] = sum(
                con.execute(
                    "SELECT 1 FROM embeddings WHERE key = ?", (cache_key(name, "query", q),)
                ).fetchone()
                is not None
                for q in queries
            )
    print(f"{len(items)} questions ({len(items) // 2} accented + their no-diacritics copies)\n")
    for cfg in configs:
        calls = []
        if cfg.embedder == "gemini":
            new = len(items) - cached.get("gemini", 0)
            calls.append(f"Gemini embed: {new} new queries (embedded once, shared)")
        if cfg.embedder == "local" or cfg.reranker == "local":
            calls.append("local GPU model(s)")
        if cfg.reranker == "vertex":
            calls.append(f"Vertex ranking: up to {len(items)} queries (cached pairs are free)")
        if args.generate:
            calls.append(f"LLM answer: {len(items)} calls")
        print(f"  {cfg.name:22} {'; '.join(calls) or 'no model, no API'}   {cfg.why}")
    if args.rewrite:
        print(f"\n  + LLM rewrite: {len(items)} router calls, shared by every configuration")
    print("\nNothing was run. Drop --plan to run.")


# --- main ------------------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--configs", default="all", help="all | comma list of config names")
    parser.add_argument("--list", action="store_true", help="list configurations and exit")
    parser.add_argument("--plan", action="store_true", help="show what would run; no calls")
    parser.add_argument("--limit", type=int, default=None, help="first N questions per variant")
    parser.add_argument("--rewrite", action="store_true", help="LLM router rewrite before search")
    parser.add_argument("--generate", action="store_true", help="answer with the LLM as well")
    parser.add_argument(
        "--abstain",
        action="append",
        default=[],
        metavar="RERANKER=SCORE",
        help="return nothing when the top rerank score is below SCORE, e.g. vertex=0.1",
    )
    parser.add_argument("--fresh", action="store_true", help="empty caches: real calls and spend")
    parser.add_argument("--device", choices=["auto", "cpu"], default="auto")
    parser.add_argument("--label", default="", help="experiment name, used in folder and CSVs")
    parser.add_argument("--out", type=Path, default=Path("evals/reports"))
    args = parser.parse_args()

    if args.list:
        for c in CONFIGS:
            print(
                f"{c.name:22} mode={c.mode:6} embedder={c.embedder} reranker={c.reranker} {c.why}"
            )
        return
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""  # before torch is imported
    wanted = None if args.configs == "all" else set(args.configs.split(","))
    configs = [c for c in CONFIGS if wanted is None or c.name in wanted]
    if wanted and (unknown := wanted - {c.name for c in configs}):
        raise SystemExit(f"unknown configs: {sorted(unknown)} (see --list)")

    settings = get_settings()
    if args.fresh:
        settings = settings.model_copy(update={"index_dir": tempfile.mkdtemp(prefix="ablation-")})
    items = load_items()
    if args.limit:
        items = [i for i in items if i["variant"] == "accented"][: args.limit] + [
            i for i in items if i["variant"] == "no_diacritics"
        ][: args.limit]
    if args.plan:
        plan(configs, items, settings, args)
        return

    prices = load_prices(PRICES)
    abstain = {k: float(v) for k, v in (a.split("=", 1) for a in args.abstain)}
    chunks = chunk_corpus(load_corpus(Path(settings.corpus_dir) / "help_center"))
    factory = Factory(settings, chunks)
    rewrites = rewrite_all(settings, items) if args.rewrite else None
    generate = make_generator(settings) if args.generate else None

    rows: list[dict[str, Any]] = []
    for cfg in configs:
        started = time.perf_counter()
        retriever = factory.retriever(cfg)
        rows += run_config(
            cfg,
            retriever,
            items,
            prices,
            rewrites=rewrites,
            abstain_below=abstain,
            generate=generate,
        )
        print(f"{cfg.name}: {len(items)} questions in {time.perf_counter() - started:.1f}s")

    summary = summarize(rows, configs)
    index_cost = {k: {**m.totals(), **m.cost(prices)} for k, m in factory.index_usage.items()}
    if rewrites:  # the rewrites were paid once, before the configurations ran
        rewrite_meter = UsageMeter()
        for _, records in rewrites.values():
            for u in records:
                rewrite_meter.add(u)
        index_cost["rewrite"] = {**rewrite_meter.totals(), **rewrite_meter.cost(prices)}
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    meta = {
        "timestamp": stamp,
        "questions": len(items),
        "rewrite": args.rewrite,
        "generate": args.generate,
        "abstain": abstain,
        "fresh_caches": args.fresh,
        "llm": settings.llm_model,
        "prices": str(PRICES),
        "label": args.label,
        "env": {
            k: os.environ[k]
            for k in ("EMBEDDING_DIM", "RERANK_CANDIDATES", "RRF_K")
            if k in os.environ
        },
    }
    out = args.out / f"ablation-{stamp}{'-' + args.label if args.label else ''}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(
        json.dumps({"meta": meta, "configs": summary, "index_build": index_cost}, indent=2),
        encoding="utf-8",
    )
    with (out / "items.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    report = render(summary, index_cost, meta)
    (out / "report.md").write_text(report, encoding="utf-8")
    print("\n" + report)
    write_csvs(out, args.label or stamp, summary, index_cost, rows)
    print(f"Report: {out / 'report.md'}")


if __name__ == "__main__":
    main()
