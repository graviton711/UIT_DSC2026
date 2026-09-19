from __future__ import annotations

import importlib.util
import inspect
import json
from pathlib import Path

import pytest

from legal.training.grouped_reranker import (
    GROUP_SIZE,
    group_length_bucket_order,
    grouped_bce_loss,
    grouped_lce_loss,
    hash_group_order,
    load_locked_pair_groups,
    sha256_file,
    synchronized_group_plan,
)
from legal.training.reranker import train_transformer_reranker

ROOT = Path(__file__).resolve().parents[1]


def _pair_rows(group_count: int = 497) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for group_index in range(group_count):
        for pair_index in range(GROUP_SIZE):
            rows.append(
                {
                    "question_id": f"q-{group_index:03d}",
                    "query": f"query {group_index}",
                    "passage": f"passage {group_index} {pair_index}",
                    "document_id": f"d-{group_index:03d}-{pair_index}",
                    "chunk_id": f"c-{group_index:03d}-{pair_index}",
                    "label": int(pair_index == 0),
                }
            )
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _load_d2_script():
    path = ROOT / "scripts" / "d2_grouped_objective.py"
    spec = importlib.util.spec_from_file_location("d2_grouped_objective_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_locked_dataset_has_exact_497_groups_of_one_positive_and_five_negatives(
    tmp_path: Path,
) -> None:
    path = tmp_path / "pairs.jsonl"
    _write_jsonl(path, _pair_rows())
    groups = load_locked_pair_groups(
        path,
        expected_sha256=sha256_file(path),
        expected_groups=497,
    )
    assert len(groups) == 497
    assert all(len(group.rows) == 6 for group in groups)
    assert all(sum(int(row["label"]) for row in group.rows) == 1 for group in groups)


def test_locked_dataset_fails_fast_on_hash_or_duplicate_document(tmp_path: Path) -> None:
    path = tmp_path / "pairs.jsonl"
    rows = _pair_rows(group_count=1)
    _write_jsonl(path, rows)
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        load_locked_pair_groups(path, expected_sha256="0" * 64, expected_groups=1)

    rows[1]["document_id"] = rows[0]["document_id"]
    _write_jsonl(path, rows)
    with pytest.raises(ValueError, match="document_id thiếu/trùng"):
        load_locked_pair_groups(
            path,
            expected_sha256=sha256_file(path),
            expected_groups=1,
        )


def test_group_sampler_is_deterministic_and_never_splits_group() -> None:
    group_ids = [f"q-{index:03d}" for index in range(497)]
    lengths = [(index * 17) % 203 + 1 for index in range(497)]
    first = group_length_bucket_order(
        group_ids, lengths, seed=2026, global_groups_per_step=2
    )
    second = group_length_bucket_order(
        group_ids, lengths, seed=2026, global_groups_per_step=2
    )
    assert first == second
    assert sorted(first) == list(range(497))
    assert hash_group_order([group_ids[index] for index in first]) == hash_group_order(
        [group_ids[index] for index in second]
    )


def test_two_gpu_plan_has_249_steps_and_maskable_padding_without_group_loss() -> None:
    group_ids = [f"q-{index:03d}" for index in range(497)]
    plan = synchronized_group_plan(group_ids, world_size=2)
    assert plan["optimizer_steps"] == 249
    assert plan["padding_count"] == 1
    assert plan["slot_ids"][:-1] == group_ids
    assert plan["slot_ids"][-1] == f"PAD:{group_ids[0]}"
    assert len(set(plan["real_group_ids"])) == 497


def test_grouped_bce_matches_legacy_flattened_weighted_bce_and_masks_padding() -> None:
    torch = pytest.importorskip("torch")
    logits = torch.tensor(
        [[1.0, -1.0, 0.2, -0.3, 2.0, -2.0], [99.0] * 6], dtype=torch.float32
    )
    labels = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]]
    )
    mask = torch.tensor([1.0, 0.0])
    observed = grouped_bce_loss(logits, labels, mask, pos_weight=5.0)
    expected = torch.nn.functional.binary_cross_entropy_with_logits(
        logits[0],
        labels[0],
        pos_weight=torch.tensor(5.0),
        reduction="mean",
    )
    assert torch.allclose(observed, expected)


def test_grouped_lce_matches_reference_and_is_stable_for_large_logits() -> None:
    torch = pytest.importorskip("torch")
    logits = torch.tensor([[3.0, 1.0, 0.0, -1.0, -2.0, -3.0]])
    positive = torch.tensor([0])
    mask = torch.tensor([1.0])
    observed = grouped_lce_loss(logits, positive, mask, tau=1.0)
    expected = torch.nn.functional.cross_entropy(logits, positive)
    assert torch.allclose(observed, expected)

    worse = grouped_lce_loss(logits, torch.tensor([1]), mask, tau=1.0)
    assert worse > observed
    extreme = grouped_lce_loss(
        torch.tensor([[10000.0, 9999.0, -10000.0, 0.0, 1.0, 2.0]]),
        positive,
        mask,
        tau=1.0,
    )
    assert torch.isfinite(extreme)


def test_legacy_bce_entrypoint_remains_separate_from_grouped_modes() -> None:
    signature = inspect.signature(train_transformer_reranker)
    assert "mode" not in signature.parameters
    assert train_transformer_reranker.__module__ == "legal.training.reranker"


def test_d2_artifact_root_is_isolated_from_d1c() -> None:
    module = _load_d2_script()
    root = module.d2_output_root("unit")
    assert root.name == "d2-grouped-lce-20260918-unit"
    assert "d1-c-semihard" not in root.as_posix()
    with pytest.raises(ValueError):
        module.d2_output_root("../overwrite")


def test_candidate_manifest_does_not_need_scored_only_retrieval_blend_field() -> None:
    module = _load_d2_script()
    candidate_queries = [
        {"query_id": f"q-{index}", "dev_overlap": False}
        for index in range(module.EXPECTED_SHADOW_QUERIES)
    ]
    candidate = {"chunk_k": 5, "queries": candidate_queries}
    old_scored = {
        "chunk_k": 5,
        "retrieval_blend": 0.25,
        "queries": [{"query_id": row["query_id"]} for row in candidate_queries],
    }
    assert module._validate_frozen_manifest_contract(candidate, old_scored) == [
        row["query_id"] for row in candidate_queries
    ]
    old_scored["retrieval_blend"] = 0.5
    with pytest.raises(ValueError, match="scored retrieval_blend drift"):
        module._validate_frozen_manifest_contract(candidate, old_scored)
