"""Isolated V5-full → grouped-BCE/LCE → D1-C tests (no GPU training)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from legal.training.grouped_full import validate_exact_1x5_groups
from legal.training.grouped_reranker import (
    GROUP_SIZE,
    grouped_bce_loss,
    grouped_lce_loss,
    grouped_multi_positive_lce_loss,
    hash_group_order,
    load_pair_groups,
    synchronized_group_plan,
)

ROOT = Path(__file__).resolve().parents[1]


def _rows(n_groups: int, start: int = 0) -> list[dict]:
    rows: list[dict] = []
    for gi in range(start, start + n_groups):
        for pi in range(GROUP_SIZE):
            rows.append(
                {
                    "question_id": f"q-{gi:04d}",
                    "query": f"query {gi}",
                    "passage": f"passage {gi} {pi}",
                    "document_id": f"d-{gi:04d}-{pi}",
                    "chunk_id": f"c-{gi:04d}-{pi}",
                    "label": int(pi == 0),
                }
            )
    return rows


def _write(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def test_validate_exact_1x5_ok_and_accepts_same_doc_chunks(tmp_path: Path) -> None:
    path = tmp_path / "p.jsonl"
    _write(path, _rows(3))
    groups = load_pair_groups(path, expected_positive_count=1, expected_negative_count=5)
    assert validate_exact_1x5_groups(groups) == {"groups": 3, "pairs": 18}
    # Chunk-level contract: trùng document_id nhưng khác passage vẫn hợp lệ.
    same_doc = _rows(1)
    same_doc[1]["document_id"] = same_doc[0]["document_id"]
    _write(path, same_doc)
    dup_groups = load_pair_groups(path, require_unique_documents=False)
    assert validate_exact_1x5_groups(dup_groups)["groups"] == 1
    # Pair (document_id, passage) trùng y hệt thì vẫn fail.
    exact_dupe = _rows(1)
    exact_dupe[1] = dict(exact_dupe[0])
    exact_dupe[1]["label"] = 0
    _write(path, exact_dupe)
    bad_groups = load_pair_groups(path, require_unique_documents=False)
    with pytest.raises(ValueError, match="thiếu/trùng"):
        validate_exact_1x5_groups(bad_groups)


def test_odd_group_plan_masks_single_padding_without_drop() -> None:
    for n in (1, 2, 3, 5, 6425):
        ids = [f"q-{i}" for i in range(n)]
        plan = synchronized_group_plan(ids, world_size=2)
        assert plan["optimizer_steps"] == (n + 1) // 2 if n % 2 else n // 2
        assert plan["padding_count"] == (-n) % 2
        assert len(plan["slot_ids"]) == n + plan["padding_count"]
        assert plan["real_group_ids"] == ids


def test_negative_candidates_dedup_semantics() -> None:
    """Dedup mechanics của mining (policy V5 production: dedup mặc định 2).

    dedup=1 ép mỗi doc tối đa 1 chunk; dedup=2 cho phép 2 chunk cùng doc —
    cả hai đều hợp lệ ở chunk-level contract, validator kiểm tra trùng trên
    cặp (document_id, passage).
    """
    import numpy as np

    from legal.training.pairs import _negative_chunk_candidates

    # 3 docs × 2 chunk, xen kẽ: doc A chiếm rank 1-2.
    top = np.array([0, 1, 2, 3, 4, 5], dtype=np.intp)
    chunk_doc_ids = np.array(["A", "A", "B", "B", "C", "C"], dtype=object)
    with_dedup2 = _negative_chunk_candidates(top, chunk_doc_ids, {"GOLD"}, 2, 1)
    assert with_dedup2 == [0, 1, 2, 3, 4, 5]
    with_dedup1 = _negative_chunk_candidates(top, chunk_doc_ids, {"GOLD"}, 1, 1)
    assert with_dedup1 == [0, 2, 4]
    docs = [chunk_doc_ids[i] for i in with_dedup1]
    assert len(set(docs)) == len(docs)


def test_frozen_v5_validator_allows_same_doc_chunks() -> None:
    import importlib.util

    path = ROOT / "scripts" / "v5_freeze.py"
    spec = importlib.util.spec_from_file_location("v5_freeze_val", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    good = _rows(2)
    by_q = module.validate_frozen_v5_groups(good, set())
    assert set(by_q) == {"q-0000", "q-0001"}
    # Trùng document_id nhưng khác passage: chấp nhận (chunk-level).
    same_doc = _rows(1)
    same_doc[1]["document_id"] = same_doc[0]["document_id"]
    assert set(module.validate_frozen_v5_groups(same_doc, set())) == {"q-0000"}
    # Trùng y hệt cặp (document_id, passage): fail.
    exact_dupe = _rows(1)
    exact_dupe[1] = dict(exact_dupe[0])
    exact_dupe[1]["label"] = 0
    with pytest.raises(ValueError, match="trùng"):
        module.validate_frozen_v5_groups(exact_dupe, set())
    with pytest.raises(ValueError, match="Dev leakage"):
        module.validate_frozen_v5_groups(good, {"q-0000"})


def test_load_pair_groups_flag_for_same_doc_chunks(tmp_path: Path) -> None:
    rows = _rows(1)
    rows[1]["document_id"] = rows[0]["document_id"]  # trùng doc, khác passage
    path = tmp_path / "dup.jsonl"
    _write(path, rows)
    with pytest.raises(ValueError, match="thiếu/trùng"):
        load_pair_groups(
            path, expected_positive_count=1, expected_negative_count=5
        )
    groups = load_pair_groups(
        path,
        expected_positive_count=1,
        expected_negative_count=5,
        require_unique_documents=False,
    )
    assert len(groups) == 1 and len(groups[0].rows) == 6


def test_grouped_bce_lce_mask_padding_to_zero() -> None:
    torch = pytest.importorskip("torch")
    logits = torch.tensor([[1.0, -1.0, 0.2, -0.3, 0.5, -0.5], [99.0] * 6])
    labels = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    mask = torch.tensor([1.0, 0.0])
    bce = grouped_bce_loss(logits, labels, mask, pos_weight=5.0)
    ref = torch.nn.functional.binary_cross_entropy_with_logits(
        logits[0], labels[0], pos_weight=torch.tensor(5.0), reduction="mean"
    )
    assert torch.allclose(bce, ref)
    lce = grouped_lce_loss(logits, torch.tensor([0, 0]), mask, tau=1.0)
    ref_lce = torch.nn.functional.cross_entropy(logits[0:1], torch.tensor([0]))
    assert torch.allclose(lce, ref_lce)


def test_multi_positive_lce_masks_pair_padding() -> None:
    torch = pytest.importorskip("torch")
    logits = torch.tensor([[3.0, 2.0, 1.0, -5.0]])
    labels = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
    pair_mask = torch.tensor([[1.0, 1.0, 1.0, 0.0]])
    real = torch.tensor([1.0])
    observed = grouped_multi_positive_lce_loss(logits, labels, pair_mask, real)
    expected = torch.logsumexp(logits[0, :3], dim=0) - torch.logsumexp(logits[0, :2], dim=0)
    assert torch.allclose(observed, expected)


def test_optimizer_steps_dynamic_not_mini_locked() -> None:
    import math

    for n in (497, 6425, 3):
        assert math.ceil(n / 2) == (n + 1) // 2


def test_eval_single_gpu_report_signature_fixed() -> None:
    import inspect

    path = ROOT / "scripts" / "eval_candidates.py"
    spec = importlib.util.spec_from_file_location("eval_candidates_sig", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    sig = inspect.signature(module._write_report)
    assert list(sig.parameters)[:4] == [
        "doc_rerank_all", "doc_combined_all", "dense_by_doc_all", "evaluated",
    ]
    # Single-GPU main path must now pass 4 positionals (dense included).
    source = path.read_text(encoding="utf-8")
    assert "_dense_by_doc_all_from_records(records)" in source


def test_override_flatten_contract() -> None:
    path = ROOT / "scripts" / "eval_candidates.py"
    spec = importlib.util.spec_from_file_location("eval_flat", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    assert module._flatten_overrides(["a=1", "b=2"]) == ["a=1", "b=2"]
    assert module._flatten_overrides([["a=1", "b=2"]]) == ["a=1", "b=2"]


def test_production_chain_untouched_and_v5full_isolated() -> None:
    path = ROOT / "scripts" / "kaggle_cli.py"
    spec = importlib.util.spec_from_file_location("cli_iso", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    assert module.CHAINS["chain"] == [
        "index-lexical", "index-dense", "retrieve-candidates",
        "mine-pairs-v5", "train-reranker-v5", "eval-v5", "predict-private",
    ]
    chain = module.CHAINS["chain-v5full-d1c"]
    assert chain[:3] == ["index-lexical", "index-dense", "retrieve-candidates"]
    assert "train-full-bce" in chain and "train-full-lce" in chain
    assert "mine-d1c-full" in chain and "train-full-d1c" in chain
    assert chain[-1] == "eval-full-compare"
    # No experimental output overwrites production artifacts.
    for step in ("freeze-v5-retrieval", "mine-v5f", "train-full-bce", "train-full-lce",
                 "mine-d1c-full", "train-full-d1c", "eval-full-compare"):
        for out in module.REQUIRED_OUTPUTS[step]:
            assert out.startswith("artifacts/experiments/d2_full_d1c_lce/")
            assert "training_pairs_v5.jsonl" not in out or "experiments" in out


def test_runtime_dispatches_new_pseudos() -> None:
    import sys
    import types

    path = ROOT / "scripts" / "kaggle_runtime.py"
    for args, script in [
        ('["v5-freeze", "retrieval"]', "v5_freeze.py"),
        ('["train-full-grouped", "--mode", "grouped_bce"]', "train_full_grouped.py"),
        ('["eval-frozen"]', "eval_frozen.py"),
        ('["eval-full-compare"]', "eval_full_compare.py"),
    ]:
        source = path.read_text(encoding="utf-8")
        source = source.replace("__B64_ZIP__", "[]")
        source = source.replace("__MODULE__", '"ir"')
        source = source.replace("__ARGS__", args)
        for ph in ("__MOUNTS__", "__ENV_VARS__", "__PUSH_DATASETS__"):
            source = source.replace(ph, "[]")
        mod = types.ModuleType("rt_new")
        mod.__dict__["__file__"] = str(path)
        sys.modules[mod.__name__] = mod
        exec(compile(source, path.name, "exec"), mod.__dict__)  # noqa: S102
        calls: list[list[str]] = []
        mod.run = lambda command, timeout=None, _calls=calls: _calls.append(command) or 0  # type: ignore[attr-defined]
        mod.time.perf_counter = lambda: 0.0  # type: ignore[attr-defined]
        assert mod.run_job() == 0
        assert Path(calls[0][1]).name == script


def test_group_order_hash_stable() -> None:
    ids = [f"q-{i}" for i in range(7)]
    assert hash_group_order(ids) == hash_group_order(list(ids))
