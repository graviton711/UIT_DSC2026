from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

from legal.training.grouped_reranker import (
    grouped_multi_positive_lce_loss,
    load_pair_groups,
)

ROOT = Path(__file__).resolve().parents[1]


def _load_cli():
    path = ROOT / "scripts" / "kaggle_cli.py"
    spec = importlib.util.spec_from_file_location("lce_d1c_cli", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_runtime(args: str) -> types.ModuleType:
    path = ROOT / "scripts" / "kaggle_runtime.py"
    source = path.read_text(encoding="utf-8")
    source = source.replace("__B64_ZIP__", "[]")
    source = source.replace("__MODULE__", '"ir"')
    source = source.replace("__ARGS__", args)
    for placeholder in ("__MOUNTS__", "__ENV_VARS__", "__PUSH_DATASETS__"):
        source = source.replace(placeholder, "[]")
    module = types.ModuleType("lce_d1c_runtime")
    module.__dict__["__file__"] = str(path)
    sys.modules[module.__name__] = module
    exec(compile(source, path.name, "exec"), module.__dict__)  # noqa: S102
    return module


def test_production_chain_stays_main_v5_and_experiment_is_isolated() -> None:
    cli = _load_cli()
    assert cli.CHAINS["chain"] == [
        "index-lexical",
        "index-dense",
        "retrieve-candidates",
        "mine-pairs-v5",
        "train-reranker-v5",
        "eval-v5",
        "predict-private",
    ]
    experiment = cli.CHAINS["chain-lce-d1c"]
    assert experiment[:4] == [
        "index-lexical",
        "index-dense",
        "retrieve-candidates",
        "mine-pairs-v6",
    ]
    assert experiment[4:8] == [
        "train-lce-base",
        "mine-d1c",
        "train-lce-d1c",
        "eval-lce-d1c",
    ]
    assert experiment[-1] == "predict-lce-d1c"
    assert "train-ltr-lce-d1c" not in experiment


def test_ltr_variant_branches_only_after_final_reranker_checkpoint() -> None:
    cli = _load_cli()
    chain = cli.CHAINS["chain-lce-d1c-ltr"]
    assert chain.index("train-lce-d1c") < chain.index("dump-lce-d1c")
    assert chain.index("dump-lce-d1c") < chain.index("train-ltr-lce-d1c")
    assert chain[-1] == "predict-lce-d1c-ltr"
    assert cli.STEPS["train-lce-base"][-1] == "out-reranker-lce-base"
    assert cli.STEPS["train-lce-d1c"][-1] == "out-reranker-lce-d1c"
    assert cli.STEPS["mine-d1c"][-1] == "out-pairs-d1c"
    assert cli.STEPS["train-ltr-lce-d1c"][-1] == "out-rankings-lce-d1c"


def test_variable_group_loader_keeps_multi_positive_rows(tmp_path: Path) -> None:
    rows = [
        {
            "question_id": "q1",
            "query": "q",
            "passage": f"p{index}",
            "document_id": f"d{index // 2}",
            "chunk_id": f"c{index}",
            "label": int(index < 2),
        }
        for index in range(7)
    ]
    path = tmp_path / "pairs.jsonl"
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    groups = load_pair_groups(path)
    assert len(groups) == 1
    assert [int(row["label"]) for row in groups[0].rows].count(1) == 2
    assert len(groups[0].rows) == 7


def test_multi_positive_lce_matches_logsumexp_reference_and_masks_padding() -> None:
    torch = pytest.importorskip("torch")
    logits = torch.tensor([[3.0, 2.0, 1.0, -5.0], [99.0, 99.0, 99.0, 99.0]])
    labels = torch.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    pair_mask = torch.tensor([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
    real_mask = torch.tensor([1.0, 0.0])
    observed = grouped_multi_positive_lce_loss(
        logits, labels, pair_mask, real_mask
    )
    expected = torch.logsumexp(logits[0, :3], dim=0) - torch.logsumexp(
        logits[0, :2], dim=0
    )
    assert torch.allclose(observed, expected)


@pytest.mark.parametrize(
    ("args", "script"),
    [
        (
            '["train-grouped-lce", "--pairs", "p", "--output", "o", "--manifest", "m"]',
            "train_grouped_lce.py",
        ),
        (
            '["mine-d1c", "--incumbent", "m"]',
            "mine_d1c.py",
        ),
        (
            '["mine-d1c-stream", "--incumbent", "m"]',
            "mine_d1c_stream.py",
        ),
    ],
)
def test_runtime_dispatches_new_pseudo_commands(monkeypatch, args: str, script: str) -> None:
    runtime = _load_runtime(args)
    calls: list[list[str]] = []
    monkeypatch.setattr(
        runtime,
        "run",
        lambda command, timeout=None: calls.append(command) or 0,
    )
    monkeypatch.setattr(runtime.time, "perf_counter", lambda: 0.0)
    assert runtime.run_job() == 0
    assert Path(calls[0][1]).name == script
