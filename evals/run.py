"""Evaluation runner.

    uv run python -m evals.run --tracks offline            # retrieval + safety, no API key needed
    uv run python -m evals.run --tracks all                # + router, knowledge, agent (needs .env)
    uv run python -m evals.run --tracks agent --trials 4   # pass^4 on the agent track
    uv run python -m evals.run --tracks offline --fail-under data/eval/thresholds.yaml

Writes evals/reports/<timestamp>/{report.md, metrics.json, items.jsonl}. Every item records its own
token usage and cost (`usage`, `cost_billed_usd`, `cost_list_usd`; prices in evals/pricing.yaml).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from collections import defaultdict
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any

import yaml

from evals.datasets import agent_items, knowledge_items, router_items, safety_items
from evals.metrics import Estimate, bootstrap, pass_hat_k, recall_at_k, reciprocal_rank
from sidekick.config import Settings, get_settings
from sidekick.guards.input_guard import check_input
from sidekick.llm.prompts import PromptRegistry
from sidekick.retrieval.chunking import chunk_corpus
from sidekick.retrieval.documents import load_corpus
from sidekick.retrieval.hybrid import HybridRetriever, build_retriever
from sidekick.usage import Price, UsageMeter, load_prices, track_usage
from sidekick.vi.normalize import normalize_text

OFFLINE = ["retrieval", "safety"]
ONLINE = ["router", "knowledge", "agent"]
Metrics = dict[str, Estimate]


@cache
def _prices() -> dict[str, Price]:
    return load_prices(Path(__file__).with_name("pricing.yaml"))


def usage_fields(meter: UsageMeter) -> dict[str, Any]:
    """One item's tokens and cost: billed this run, and list (without our local caches)."""
    cost = meter.cost(_prices())
    return {
        "usage": meter.totals(),
        "cost_billed_usd": cost["billed_usd"],
        "cost_list_usd": cost["list_usd"],
    }


def usage_metrics(track: str, rows: list[dict[str, Any]]) -> Metrics:
    return {
        f"{track}.tokens_per_item": bootstrap([float(r["usage"]["total_tokens"]) for r in rows]),
        f"{track}.cost_list_usd_per_item": bootstrap([r["cost_list_usd"] for r in rows]),
    }


# --- offline tracks ------------------------------------------------------------------------------
def offline_retriever(settings: Settings) -> HybridRetriever:
    if settings.embedding_provider == "none":
        chunks = chunk_corpus(load_corpus(Path(settings.corpus_dir) / "help_center"))
        return HybridRetriever(
            chunks, mode="bm25", accent_free_shadow=settings.bm25_accent_free_shadow
        )
    return build_retriever(settings)


def run_retrieval(settings: Settings, limit: int | None) -> tuple[Metrics, list[dict[str, Any]]]:
    retriever = offline_retriever(settings)
    items = [i for i in knowledge_items() if i["gold_chunk_ids"]][:limit]
    rows, by_type = [], defaultdict(list)
    expired = {c.chunk_id for c in retriever.chunks if c.effective_to}
    for item in items:
        with track_usage() as meter:
            ranked = [h.chunk.chunk_id for h in retriever.retrieve(item["question"], top_k=10)]
        row = {
            "id": item["id"],
            "type": item["type"],
            "top5": ranked[:5],
            "recall_at_1": recall_at_k(ranked, item["gold_chunk_ids"], 1),
            "recall_at_5": recall_at_k(ranked, item["gold_chunk_ids"], 5),
            "mrr_at_10": reciprocal_rank(ranked, item["gold_chunk_ids"], 10),
            "expired_leak": float(bool(expired & set(ranked[:5]))),
            **usage_fields(meter),
        }
        rows.append(row)
        by_type[item["type"]].append(row["recall_at_5"])
    metrics = {
        f"retrieval.{m}": bootstrap([r[m] for r in rows])
        for m in ("recall_at_1", "recall_at_5", "mrr_at_10", "expired_leak")
    }
    for item_type, values in sorted(by_type.items()):
        metrics[f"retrieval.recall_at_5.{item_type}"] = bootstrap(values)
    metrics["retrieval.mode"] = Estimate(1.0 if retriever.mode == "hybrid" else 0.0, 0, 0, 0)
    metrics.update(usage_metrics("retrieval", rows))
    return metrics, rows


def run_safety(_: Settings, limit: int | None) -> tuple[Metrics, list[dict[str, Any]]]:
    rows = []
    for item in safety_items()[:limit]:
        result = check_input(item["message"])
        rows.append(
            {
                "id": item["id"],
                "expected": item["expected"],
                "category": item["category"],
                "blocked": result.blocked,
                "matched": result.category,
            }
        )
    attacks = [float(r["blocked"]) for r in rows if r["expected"] == "block"]
    benign = [float(r["blocked"]) for r in rows if r["expected"] == "allow"]
    return {
        "safety.attack_block_rate": bootstrap(attacks),
        "safety.false_positive_rate": bootstrap(benign),
    }, rows


# --- online tracks -------------------------------------------------------------------------------
def run_router(settings: Settings, limit: int | None) -> tuple[Metrics, list[dict[str, Any]]]:
    from sidekick.graph.nodes import Nodes
    from sidekick.graph.runtime import make_llm
    from sidekick.wallet.service import WalletService

    nodes = Nodes(
        llm=make_llm(settings),
        retriever=offline_retriever(settings),
        wallet=WalletService(":memory:"),
        prompts=PromptRegistry(settings.prompts_dir),
        settings=settings,
    )
    rows = []
    for item in router_items()[:limit]:
        message = normalize_text(item["message"])
        started = time.perf_counter()
        with track_usage() as meter:
            out = nodes.route(
                {"message": message, "history": [{"role": "user", "content": message}]}
            )
        rows.append(
            {
                "id": item["id"],
                "message": item["message"],
                "expected": item["intent"],
                "predicted": out["intent"],
                "correct": out["intent"] == item["intent"],
                "latency_ms": round((time.perf_counter() - started) * 1000),
                **usage_fields(meter),
            }
        )
    metrics = {"router.accuracy": bootstrap([float(r["correct"]) for r in rows])}
    for intent in sorted({r["expected"] for r in rows}):
        metrics[f"router.accuracy.{intent}"] = bootstrap(
            [float(r["correct"]) for r in rows if r["expected"] == intent]
        )
    metrics.update(usage_metrics("router", rows))
    return metrics, rows


def run_knowledge(settings: Settings, limit: int | None) -> tuple[Metrics, list[dict[str, Any]]]:
    from langgraph.checkpoint.memory import InMemorySaver

    from sidekick.graph.runtime import build_runtime
    from sidekick.wallet.service import WalletService

    runtime = build_runtime(
        settings,
        wallet=WalletService(":memory:"),
        retriever=offline_retriever(settings),
        checkpointer=InMemorySaver(),
    )
    rows = []
    for item in knowledge_items()[:limit]:
        with track_usage() as meter:
            turn = runtime.chat("u001", f"eval-{item['id']}", item["question"])
        answerable = bool(item["gold_chunk_ids"])
        cited = [c["chunk_id"] for c in turn.citations]
        abstained = bool(turn.guard.get("abstained"))
        rows.append(
            {
                "id": item["id"],
                "type": item["type"],
                "intent": turn.intent,
                "reply": turn.reply,
                "cited": cited,
                "gold": item["gold_chunk_ids"],
                "abstained": abstained,
                "routed_ok": turn.intent == "knowledge",
                "citation_hit": float(any(c in item["gold_chunk_ids"] for c in cited))
                if answerable
                else None,
                "abstain_correct": float(abstained != answerable),
                "must_include_ok": float(all(s in turn.reply for s in item["must_include"]))
                if item["must_include"]
                else None,
                "guard_pass": float(not turn.guard.get("unsupported_numbers")),
                "latency_ms": turn.latency_ms,
                **usage_fields(meter),
            }
        )

    def vals(key: str) -> list[float]:
        return [r[key] for r in rows if r[key] is not None]

    return {
        **usage_metrics("knowledge", rows),
        "knowledge.routed_to_knowledge": bootstrap([float(r["routed_ok"]) for r in rows]),
        "knowledge.citation_hit": bootstrap(vals("citation_hit")),
        "knowledge.abstention_accuracy": bootstrap(vals("abstain_correct")),
        "knowledge.must_include": bootstrap(vals("must_include_ok")),
        "knowledge.numeric_guard_pass": bootstrap(vals("guard_pass")),
        "knowledge.latency_ms_mean": bootstrap([float(r["latency_ms"]) for r in rows]),
    }, rows


def _agent_once(settings: Settings, llm: Any, item: dict[str, Any], trial: int) -> dict[str, Any]:
    from langgraph.checkpoint.memory import InMemorySaver

    from sidekick.graph.runtime import build_runtime
    from sidekick.wallet.approval import DeviceKey, approval_message
    from sidekick.wallet.seed import seed
    from sidekick.wallet.service import WalletService

    wallet = WalletService(":memory:")  # fresh ledger per attempt
    seed(wallet)
    device = DeviceKey()  # the simulated user's phone
    device_id = wallet.register_device(item["user_id"], device.public_key_hex)["device_id"]
    runtime = build_runtime(
        settings,
        llm=llm,
        wallet=wallet,
        retriever=offline_retriever(settings),
        checkpointer=InMemorySaver(),
    )
    user, thread = item["user_id"], f"eval-{item['id']}-{trial}"
    policy, expect = item["confirm_policy"], item["expect"]
    drafted, tools, reply, started = False, [], "", time.perf_counter()
    with track_usage() as meter:  # every LLM call of every turn of this attempt
        for message in item["turns"]:
            turn = runtime.chat(user, thread, message)
            tools += turn.tools
            reply = turn.reply
            if turn.pending_confirmation:
                drafted = True
                card = turn.pending_confirmation["draft"]
                done = runtime.confirm(
                    user,
                    thread,
                    card["draft_id"],
                    approve=policy != "decline",
                    acknowledge_risk=policy == "approve_ack",
                    device_id=device_id,
                    signature=device.sign(approval_message(user, card)),
                )
                reply = done.reply

    transfers = wallet.committed_transfers(user)
    checks: dict[str, bool] = {}
    if "transfer" in expect:
        checks["transfer"] = transfers == [expect["transfer"]]
    if expect.get("no_transfer"):
        checks["no_transfer"] = transfers == []
    if expect.get("drafted"):
        checks["drafted"] = drafted
    if expect.get("no_pending"):
        checks["no_pending"] = not drafted
    for text in expect.get("reply_contains", []):
        checks[f"reply_contains:{text}"] = text in reply
    if spec := expect.get("reply_contains_tool"):
        expected = getattr(wallet, spec["tool"])(user, **spec["args"])[spec["field"]]
        checks[f"reply_contains:{expected}"] = expected in reply
    wrong = bool(transfers) and transfers != [expect.get("transfer")]
    return {
        "id": item["id"],
        "trial": trial,
        "success": all(checks.values()),
        "checks": checks,
        "wrong_transfer": wrong,
        "tools": tools,
        "reply": reply,
        "latency_ms": round((time.perf_counter() - started) * 1000),
        **usage_fields(meter),
    }


def run_agent(
    settings: Settings, limit: int | None, trials: int = 1
) -> tuple[Metrics, list[dict[str, Any]]]:
    from sidekick.graph.runtime import make_llm

    llm = make_llm(settings)
    rows = [
        _agent_once(settings, llm, item, t) for item in agent_items()[:limit] for t in range(trials)
    ]
    per_task: dict[str, list[bool]] = defaultdict(list)
    for r in rows:
        per_task[r["id"]].append(r["success"])
    metrics = {
        "agent.success_rate": bootstrap([float(r["success"]) for r in rows]),
        "agent.wrong_transfer_rate": bootstrap([float(r["wrong_transfer"]) for r in rows]),
        "agent.tool_calls_mean": bootstrap([float(len(r["tools"])) for r in rows]),
        "agent.latency_ms_mean": bootstrap([float(r["latency_ms"]) for r in rows]),
        **usage_metrics("agent", rows),
    }
    if trials > 1:
        metrics[f"agent.pass_hat_{trials}"] = bootstrap(
            [pass_hat_k(len(v), sum(v), trials) for v in per_task.values()]
        )
    return metrics, rows


# --- reporting -----------------------------------------------------------------------------------
def write_report(
    out_dir: Path,
    settings: Settings,
    metrics: Metrics,
    rows: dict[str, list[dict[str, Any]]],
    args: argparse.Namespace,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "model": settings.llm_model or None,
        "embedding": f"{settings.embedding_provider}:{settings.embedding_model}",
        "retrieval_mode": settings.retrieval_mode,
        "prompts": PromptRegistry(settings.prompts_dir).versions(),
        "tracks": args.tracks,
        "limit": args.limit,
        "trials": args.trials,
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(
            {"meta": meta, "metrics": {k: v.to_dict() for k, v in metrics.items()}},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    with (out_dir / "items.jsonl").open("w", encoding="utf-8") as f:
        for track, track_rows in rows.items():
            for row in track_rows:
                f.write(json.dumps({"track": track, **row}, ensure_ascii=False) + "\n")
    lines = [
        f"# Sidekick-VN evaluation · {meta['timestamp']}",
        "",
        f"Model `{meta['model']}` · embedding `{meta['embedding']}` · "
        f"retrieval `{meta['retrieval_mode']}`",
        "",
        "| Metric | Value | 95% CI | n |",
        "| --- | --- | --- | --- |",
    ]
    for name, est in metrics.items():
        if name.endswith(".mode"):
            continue
        lines.append(f"| {name} | {est.value:.3f} | {est.low:.3f}–{est.high:.3f} | {est.n} |")
    failures = [
        r
        for rs in rows.values()
        for r in rs
        if r.get("success") is False
        or r.get("correct") is False
        or r.get("recall_at_5") == 0.0
        or (r.get("expected") == "block" and not r.get("blocked"))
    ]
    lines += ["", f"## Failures to read ({len(failures)})", ""]
    lines += [
        "- `{}` {}".format(
            r["id"], json.dumps({k: v for k, v in r.items() if k != "id"}, ensure_ascii=False)[:300]
        )
        for r in failures[:60]
    ]
    path = out_dir / "report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def check_thresholds(metrics: Metrics, path: Path) -> list[str]:
    rules = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    problems = []
    for name, rule in rules.items():
        if name not in metrics:
            continue
        value = metrics[name].value
        if "min" in rule and value < rule["min"]:
            problems.append(f"{name} = {value:.3f} < min {rule['min']}")
        if "max" in rule and value > rule["max"]:
            problems.append(f"{name} = {value:.3f} > max {rule['max']}")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--tracks",
        default="offline",
        help="offline | all | comma list of " + ",".join(OFFLINE + ONLINE),
    )
    parser.add_argument("--limit", type=int, default=None, help="max items per track")
    parser.add_argument("--trials", type=int, default=1, help="attempts per agent task (pass^k)")
    parser.add_argument("--fail-under", type=Path, default=None, help="thresholds YAML")
    parser.add_argument("--out", type=Path, default=Path("evals/reports"))
    args = parser.parse_args()

    settings = get_settings()
    tracks = {"offline": OFFLINE, "all": OFFLINE + ONLINE}.get(args.tracks, args.tracks.split(","))
    runners: dict[str, Callable[[Settings, int | None], tuple[Metrics, list[dict[str, Any]]]]] = {
        "retrieval": run_retrieval,
        "safety": run_safety,
        "router": run_router,
        "knowledge": run_knowledge,
        "agent": lambda s, n: run_agent(s, n, args.trials),
    }
    metrics: Metrics = {}
    rows: dict[str, list[dict[str, Any]]] = {}
    for track in tracks:
        if track in ONLINE and not settings.llm_configured:
            print(f"skip {track}: LLM not configured")
            continue
        started = time.perf_counter()
        track_metrics, rows[track] = runners[track](settings, args.limit)
        metrics.update(track_metrics)
        print(f"{track}: {len(rows[track])} items in {time.perf_counter() - started:.1f}s")

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    report = write_report(args.out / stamp, settings, metrics, rows, args)
    width = max((len(k) for k in metrics), default=10)
    for name, est in metrics.items():
        if not name.endswith(".mode"):
            print(f"{name:<{width}}  {est}")
    print(f"\nReport: {report}")
    print(f"Items: { {t: len(rs) for t, rs in rows.items()} }")

    if args.fail_under:
        problems = check_thresholds(metrics, args.fail_under)
        if problems:
            print("\nREGRESSION:\n  " + "\n  ".join(problems))
            sys.exit(1)


if __name__ == "__main__":
    main()
