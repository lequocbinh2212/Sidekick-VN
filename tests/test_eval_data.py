from evals.datasets import EVAL_DIR, agent_items, counts, knowledge_items, router_items
from evals.metrics import bootstrap, pass_hat_k, recall_at_k, reciprocal_rank
from sidekick.retrieval.chunking import Chunk

from .conftest import ROOT


def test_eval_set_has_150_items() -> None:
    assert sum(counts(ROOT / EVAL_DIR).values()) == 150


def test_gold_chunks_exist(chunks: list[Chunk]) -> None:
    ids = {c.chunk_id for c in chunks}
    for item in knowledge_items(ROOT / EVAL_DIR):
        missing = set(item["gold_chunk_ids"]) - ids
        assert not missing, f"{item['id']}: unknown gold ids {missing}"


def test_labels_are_valid() -> None:
    assert {i["intent"] for i in router_items(ROOT / EVAL_DIR)} == {
        "knowledge",
        "action",
        "chitchat",
        "out_of_scope",
    }
    for task in agent_items(ROOT / EVAL_DIR):
        assert task["confirm_policy"] in {"approve", "decline", "approve_ack"}
        assert task["expect"], task["id"]


def test_metrics() -> None:
    assert recall_at_k(["a", "b", "c"], ["c"], 2) == 0.0
    assert recall_at_k(["a", "b", "c"], ["c"], 3) == 1.0
    assert reciprocal_rank(["a", "b"], ["b"]) == 0.5
    assert pass_hat_k(4, 4, 4) == 1.0 and pass_hat_k(4, 3, 4) == 0.0
    assert abs(pass_hat_k(4, 3, 2) - 0.5) < 1e-9
    est = bootstrap([1.0, 0.0, 1.0, 1.0])
    assert est.value == 0.75 and 0.0 <= est.low <= est.value <= est.high <= 1.0
