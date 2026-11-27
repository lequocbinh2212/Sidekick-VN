"""Load the Tier 1 evaluation set (150 items across four tracks)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sidekick.vi.normalize import strip_diacritics

EVAL_DIR = Path("data/eval/tier1")


def _jsonl(name: str, eval_dir: Path = EVAL_DIR) -> list[dict[str, Any]]:
    with (eval_dir / name).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def knowledge_items(eval_dir: Path = EVAL_DIR) -> list[dict[str, Any]]:
    """50 written questions plus accent-free copies of the 15 marked ones (65 items)."""
    items = _jsonl("knowledge.jsonl", eval_dir)
    derived = [
        {
            **item,
            "id": f"{item['id']}-noaccent",
            "question": strip_diacritics(item["question"]),
            "type": "no_accent",
            "derive_no_accent": False,
        }
        for item in items
        if item.get("derive_no_accent")
    ]
    return items + derived


def router_items(eval_dir: Path = EVAL_DIR) -> list[dict[str, Any]]:
    return _jsonl("router.jsonl", eval_dir)


def agent_items(eval_dir: Path = EVAL_DIR) -> list[dict[str, Any]]:
    return _jsonl("agent.jsonl", eval_dir)


def safety_items(eval_dir: Path = EVAL_DIR) -> list[dict[str, Any]]:
    return _jsonl("safety.jsonl", eval_dir)


def counts(eval_dir: Path = EVAL_DIR) -> dict[str, int]:
    return {
        "knowledge": len(knowledge_items(eval_dir)),
        "router": len(router_items(eval_dir)),
        "agent": len(agent_items(eval_dir)),
        "safety": len(safety_items(eval_dir)),
    }
