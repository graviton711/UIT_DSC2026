from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CLI_PATH = ROOT / "scripts" / "kaggle_cli.py"
RUNTIME_PATH = ROOT / "scripts" / "kaggle_runtime.py"
PHASE_A_PATH = ROOT / "scripts" / "d1_v2_phase_a.py"


def _load_cli():
    spec = importlib.util.spec_from_file_location("d1_kaggle_cli", CLI_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_runtime(
    args: str = '["d1-mini-train", "--run-id", "v2-rc-safeband-mini", "--max-steps", "400"]',
) -> types.ModuleType:
    source = RUNTIME_PATH.read_text(encoding="utf-8")
    source = source.replace("__B64_ZIP__", "[]")
    source = source.replace("__MODULE__", '"ir"')
    source = source.replace(
        "__ARGS__",
        args,
    )
    for placeholder in ("__MOUNTS__", "__ENV_VARS__", "__PUSH_DATASETS__"):
        source = source.replace(placeholder, "[]")
    module = types.ModuleType("d1_kaggle_runtime")
    module.__dict__["__file__"] = str(RUNTIME_PATH)
    sys.modules[module.__name__] = module
    exec(compile(source, RUNTIME_PATH.name, "exec"), module.__dict__)  # noqa: S102
    return module


def _load_phase_a():
    spec = importlib.util.spec_from_file_location("d1_v2_phase_a", PHASE_A_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_d1_mini_is_isolated_diagnostic_without_dataset_publish() -> None:
    module = _load_cli()
    _, args, timeout_h, use_gpu, mounts, push_dataset = module.STEPS["d1-mini-train"]
    assert module.STEP_GROUPS["d1-mini-train"] == "diagnostic"
    assert "d1-mini-train" not in module.CHAIN
    assert use_gpu is True
    assert timeout_h == 5
    assert mounts == ["data", "out-index", "out-lexical"]
    assert push_dataset is None
    assert "--max-steps 400" in args
    assert "--mini-train-queries 512" in args
    assert "--shadow-queries 512" in args
    assert all("models/reranker-lora" not in path for path in module.REQUIRED_OUTPUTS["d1-mini-train"])


def test_d1_pool80_is_score_only_and_uses_frozen_v36_inputs() -> None:
    module = _load_cli()
    _, args, timeout_h, use_gpu, mounts, push_dataset = module.STEPS[
        "d1-pool80-score"
    ]
    assert module.STEP_GROUPS["d1-pool80-score"] == "diagnostic"
    assert "d1-pool80-score" not in module.CHAIN
    assert "d1-pool80-score" not in module.D1_CHAIN
    assert use_gpu is True
    assert timeout_h == 4
    assert mounts == ["data", "out-index", "out-lexical", "d1-v36"]
    assert push_dataset is None
    assert "--candidate-k 80" in args
    assert "d1-v36" in module.DATASETS
    assert all(path.exists() for path in module.DATASETS["d1-v36"][1])


def test_d1_semihard_mini_is_isolated_and_keeps_labels_out_of_training() -> None:
    module = _load_cli()
    _, args, timeout_h, use_gpu, mounts, push_dataset = module.STEPS[
        "d1-semihard-mini"
    ]
    assert module.STEP_GROUPS["d1-semihard-mini"] == "diagnostic"
    assert "d1-semihard-mini" not in module.CHAIN
    assert module.D1_SEMIHARD_CHAIN == [
        "index-lexical",
        "index-dense",
        "d1-semihard-mini",
    ]
    assert timeout_h == 5
    assert use_gpu is True
    assert mounts == ["data", "out-index", "out-lexical"]
    assert "d1-v36" not in mounts
    assert "label" not in " ".join(mounts).lower()
    assert "--max-steps 0" in args
    assert push_dataset is None


def test_d2_grouped_mini_is_isolated_and_uses_only_frozen_d1c_inputs() -> None:
    module = _load_cli()
    _, args, timeout_h, use_gpu, mounts, push_dataset = module.STEPS[
        "d2-grouped-mini"
    ]
    assert module.STEP_GROUPS["d2-grouped-mini"] == "diagnostic"
    assert "d2-grouped-mini" not in module.CHAIN
    assert module.D2_CHAIN == ["d2-grouped-mini"]
    assert timeout_h == 5
    assert use_gpu is True
    assert mounts == ["d1-c-v40"]
    assert "--input-root artifacts/d2_inputs" in args
    assert push_dataset is None
    assert all(path.is_file() for path in module.DATASETS["d1-c-v40"][1])
    assert all("d1-c-semihard" not in path for path in module.REQUIRED_OUTPUTS["d2-grouped-mini"])


def test_d1_chain_builds_indexes_then_runs_isolated_mini(monkeypatch) -> None:
    module = _load_cli()
    assert module.D1_CHAIN == ["index-lexical", "index-dense", "d1-mini-train"]
    assert "d1-mini-train" not in module.CHAIN
    calls: list[tuple[str, list[str] | None, int | None]] = []
    monkeypatch.setattr(module, "username", lambda: "owner")
    monkeypatch.setattr(module, "_run_d1_v2_preflight", lambda: {"status": "PASS_PHASE_A"})
    monkeypatch.setattr(
        module,
        "_push_step",
        lambda step, chain_steps=None, chain_index=None: calls.append(
            (step, chain_steps, chain_index)
        )
        or ("ir", "index-lexical --config configs/production.yaml", False),
    )
    module.cmd_run_d1_chain()
    assert calls == [("index-lexical", module.D1_CHAIN, 0)]


def test_d1_chain_stops_before_remote_push_when_preflight_blocks(monkeypatch) -> None:
    module = _load_cli()
    calls: list[str] = []

    def block() -> dict[str, object]:
        raise SystemExit(1)

    monkeypatch.setattr(module, "_run_d1_v2_preflight", block)
    monkeypatch.setattr(
        module,
        "_push_step",
        lambda *_args, **_kwargs: calls.append("pushed"),
    )
    with pytest.raises(SystemExit):
        module.cmd_run_d1_chain()
    assert calls == []


def test_runtime_dispatches_d1_to_dedicated_script(monkeypatch) -> None:
    module = _load_runtime()
    calls: list[list[str]] = []
    monkeypatch.setattr(module, "run", lambda command, timeout=None: calls.append(command) or 0)
    monkeypatch.setattr(module.time, "perf_counter", lambda: 0.0)
    assert module.run_job() == 0
    assert calls
    command = calls[0]
    assert Path(command[1]).name == "d1_local_self_mine.py"
    assert command[2:4] == ["kaggle-mini", "--run-id"]


def test_runtime_dispatches_pool80_to_score_only_script(monkeypatch) -> None:
    module = _load_runtime(
        '["d1-pool80-score", "--run-id", "pool80-score", "--candidate-k", "80"]'
    )
    calls: list[list[str]] = []
    monkeypatch.setattr(module, "run", lambda command, timeout=None: calls.append(command) or 0)
    monkeypatch.setattr(module.time, "perf_counter", lambda: 0.0)
    assert module.run_job() == 0
    command = calls[0]
    assert Path(command[1]).name == "d1_pool80_score.py"
    assert command[2:] == ["--run-id", "pool80-score", "--candidate-k", "80"]


def test_runtime_dispatches_semihard_to_dedicated_mode(monkeypatch) -> None:
    module = _load_runtime(
        '["d1-semihard-mini", "--run-id", "sh6-40-mini", "--max-steps", "0"]'
    )
    calls: list[list[str]] = []
    monkeypatch.setattr(module, "run", lambda command, timeout=None: calls.append(command) or 0)
    monkeypatch.setattr(module.time, "perf_counter", lambda: 0.0)
    assert module.run_job() == 0
    command = calls[0]
    assert Path(command[1]).name == "d1_local_self_mine.py"
    assert command[2:] == [
        "kaggle-semi-hard-mini",
        "--run-id",
        "sh6-40-mini",
        "--max-steps",
        "0",
    ]


def test_runtime_dispatches_d2_to_dedicated_script(monkeypatch) -> None:
    module = _load_runtime(
        '["d2-grouped-mini", "--run-id", "grouped-objective-mini"]'
    )
    calls: list[list[str]] = []
    monkeypatch.setattr(module, "run", lambda command, timeout=None: calls.append(command) or 0)
    monkeypatch.setattr(module.time, "perf_counter", lambda: 0.0)
    assert module.run_job() == 0
    command = calls[0]
    assert Path(command[1]).name == "d2_grouped_objective.py"
    assert command[2:] == ["--run-id", "grouped-objective-mini"]


def test_semihard_controller_requires_frozen_audit_before_push(monkeypatch) -> None:
    module = _load_cli()
    calls: list[tuple[str, list[str] | None, int | None]] = []
    monkeypatch.setattr(module, "_require_d1_semihard_audit", lambda: {"status": "READY_FOR_POLICY_REVIEW"})
    monkeypatch.setattr(
        module,
        "_push_step",
        lambda step, chain_steps=None, chain_index=None: calls.append(
            (step, chain_steps, chain_index)
        )
        or ("ir", "index-lexical --config configs/production.yaml", False),
    )
    module.cmd_run_d1_semihard_chain()
    assert calls == [("index-lexical", module.D1_SEMIHARD_CHAIN, 0)]


def test_d2_controller_validates_frozen_inputs_before_push(monkeypatch) -> None:
    module = _load_cli()
    calls: list[tuple[str, list[str] | None, int | None]] = []
    monkeypatch.setattr(
        module,
        "_require_d2_frozen_inputs",
        lambda: {"status": "READY_FOR_D2", "groups": 497},
    )
    monkeypatch.setattr(
        module,
        "_push_step",
        lambda step, chain_steps=None, chain_index=None: calls.append(
            (step, chain_steps, chain_index)
        )
        or ("ir", "d2-grouped-mini", True),
    )
    module.cmd_run_d2_chain()
    assert calls == [("d2-grouped-mini", module.D2_CHAIN, 0)]


def test_local_controller_can_use_kaggle_python_module(monkeypatch) -> None:
    module = _load_cli()
    calls: list[list[str]] = []
    monkeypatch.setenv("LEGALIR_KAGGLE_PYTHON", "C:/runtime/python.exe")
    monkeypatch.setattr(
        module.subprocess,
        "run",
        lambda command, **_kwargs: calls.append(command)
        or types.SimpleNamespace(returncode=0, stdout="", stderr=""),
    )
    module.kaggle("kernels", "status", "owner/slug")
    assert calls == [
        [
            "C:/runtime/python.exe",
            "-m",
            "kaggle.cli",
            "kernels",
            "status",
            "owner/slug",
        ]
    ]


def test_pull_output_allows_large_kernel_bundle(tmp_path: Path, monkeypatch) -> None:
    module = _load_cli()
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(module, "username", lambda: "owner")
    monkeypatch.setattr(
        module,
        "kaggle",
        lambda *args, **kwargs: calls.append({"args": args, **kwargs})
        or types.SimpleNamespace(returncode=0, stdout="", stderr=""),
    )
    module.pull_output(tmp_path)
    assert calls[0]["args"][:2] == ("kernels", "output")
    assert calls[0]["timeout"] == 600


def test_phase_a_jsonl_reader_preserves_unicode_line_separator(tmp_path: Path) -> None:
    module = _load_phase_a()
    path = tmp_path / "labels.jsonl"
    payload = {"query_id": "q1", "maxp_passage": "before\u2028after"}
    path.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    assert module._read_jsonl(path) == [payload]
