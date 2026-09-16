import importlib.util
from pathlib import Path

import pytest

from legal.cli import build_parser

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
_KAGGLE_CLI = SCRIPTS_DIR / "kaggle_cli.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("kaggle_cli_mod", _KAGGLE_CLI)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_steps() -> dict:
    module = _load_module()
    return module.STEPS


STEPS = _load_steps()

# Pseudo-commands — runtime intercept (kaggle_runtime.run_job) chạy script
# độc lập, không đi qua legal.cli parser.
PSEUDO_COMMANDS = {
    "migrate-datasets",
    "train-ltr",
    "eval-candidates-dev",
    "llm-fixer-smoke",
}


@pytest.mark.parametrize("step", sorted(STEPS))
def test_step_args_parse(step):
    if step in PSEUDO_COMMANDS:
        pytest.skip("pseudo-command — runtime intercept, không qua legal.cli parser")
    module, args, *_ = STEPS[step]
    parser = build_parser()
    try:
        parser.parse_args(["--task", module, *args.split()])
    except SystemExit as exc:
        pytest.fail(f"Step '{step}' có args không parse được: {args} (exit {exc.code})")


def test_run_forwards_ltr_null_override(monkeypatch) -> None:
    """Override sau `run <step>` phải tới được parser trong kernel."""
    module = _load_module()
    pushed: dict[str, str] = {}

    monkeypatch.setattr(module, "load_state", lambda: None)
    monkeypatch.setattr(module, "dataset_status", lambda _slug: ("complete", 1))
    monkeypatch.setattr(
        module,
        "push_kernel",
        lambda _module, args, _gpu, _mounts, _push: pushed.setdefault("args", args),
    )
    monkeypatch.setattr(module, "save_state", lambda _step: None)
    monkeypatch.setattr(module, "poll_kernel", lambda: "complete")
    monkeypatch.setattr(module, "finish_run", lambda _step, _status: None)

    module.cmd_run("evaluate-sparse", "--override", "reranker.ltr_model=null")

    assert "--override reranker.ltr_model=null" in pushed["args"]


def test_chain_parser_supports_timestamp_and_approved_delays() -> None:
    module = _load_module()

    start, delay, run_id = module._parse_chain_args(
        ("train-reranker", "--delay-seconds", "60", "--run-id", "chain-test")
    )

    assert start == "train-reranker"
    assert delay == 60
    assert run_id == "chain-test"


def test_run_chain_keeps_existing_step_order_and_pushes_ltr_output(monkeypatch, tmp_path) -> None:
    module = _load_module()
    events: list[tuple[str, str]] = []

    monkeypatch.setattr(module, "KAGGLE_DIR", tmp_path / "kaggle")
    monkeypatch.setattr(module, "load_state", lambda: None)
    monkeypatch.setattr(module, "cmd_run", lambda step: events.append(("run", step)))
    monkeypatch.setattr(module, "cmd_push_dataset", lambda name: events.append(("push", name)))
    monkeypatch.setattr(module, "_assert_chain_local_outputs", lambda _step: None)
    monkeypatch.setattr(module, "_assert_chain_outputs_fresh", lambda *_args: None)
    monkeypatch.setattr(module, "_assert_chain_dataset_published", lambda *_args: None)
    monkeypatch.setattr(module, "_dataset_version", lambda _name: ("ready", 1))
    monkeypatch.setattr(module, "_write_chain_marker", lambda *_args: None)
    monkeypatch.setattr(module.time, "sleep", lambda seconds: events.append(("sleep", str(seconds))) )

    module.cmd_run_chain("train-reranker", "--delay-seconds", "30", "--run-id", "chain-test")

    assert [event for event in events if event[0] == "run"] == [
        ("run", "train-reranker"),
        ("run", "eval-ir-reranker-dev-maxp-hybrid-chunkk5-full"),
        ("run", "train-ltr"),
        ("run", "predict-ir-chunk-sparse-ltr-cross-full"),
    ]
    assert ("push", "out-rankings") in events
    assert events.count(("sleep", "30")) == 3
