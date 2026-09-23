"""End-to-end orchestration tests for chain-v5full-d1c / chain-v5-lce-d1c.

Covers: chain graph + alias, dataset handoff DAG, slug isolation,
REQUIRED_OUTPUTS hardening, --dry-run without mutations, resume slicing,
kernel-side failure propagation, real staging-dir handoff simulation,
GPU config, frozen-dev consistency, production backward compat.

Kaggle network calls are mocked; file-layout helpers run for real on tmp dirs.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_cli():
    path = ROOT / "scripts" / "kaggle_cli.py"
    spec = importlib.util.spec_from_file_location("v5full_cli", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_runtime(args: str = "[]"):
    path = ROOT / "scripts" / "kaggle_runtime.py"
    source = path.read_text(encoding="utf-8")
    source = source.replace("__B64_ZIP__", "[]")
    source = source.replace("__MODULE__", '"ir"')
    source = source.replace("__ARGS__", args)
    for ph in ("__MOUNTS__", "__ENV_VARS__", "__PUSH_DATASETS__"):
        source = source.replace(ph, "[]")
    module = types.ModuleType("v5full_runtime")
    module.__dict__["__file__"] = str(path)
    sys.modules[module.__name__] = module
    exec(compile(source, path.name, "exec"), module.__dict__)  # noqa: S102
    return module


def test_chain_alias_matches_canonical() -> None:
    cli = _load_cli()
    assert cli.CHAINS["chain-v5-lce-d1c"] == cli.CHAINS["chain-v5full-d1c"]
    assert cli.CHAINS["chain-v5full-d1c"] == [
        "index-lexical",
        "index-dense",
        "retrieve-candidates",
        "freeze-v5-retrieval",
        "mine-v5f",
        "train-full-bce",
        "train-full-lce",
        "mine-d1c-full",
        "train-full-d1c",
        "eval-full-compare",
    ]


def test_production_chain_unchanged() -> None:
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


def test_handoff_dag_each_mount_is_available_upstream() -> None:
    cli = _load_cli()
    chain = cli.CHAINS["chain-v5full-d1c"]
    # Datasets có sẵn ngoài chain (production outputs + input data).
    available: set[str] = {"data", "out-lexical", "out-index", "out-candidates"}
    for step in chain:
        _module, _args, _timeout, _gpu, mounts, push = cli.STEPS[step]
        for mount in mounts:
            assert mount in available, f"{step} mount {mount} chưa có upstream"
        if push:
            available.add(push)
    # Mọi push trung gian đều được downstream tiêu thụ (trừ eval cuối).
    pushed = [cli.STEPS[s][-1] for s in chain if cli.STEPS[s][-1]]
    consumed: set[str] = set()
    for step in chain:
        consumed.update(cli.STEPS[step][4])
    for dataset in pushed:
        assert dataset in consumed or step == "eval-full-compare", dataset


def test_bce_lce_share_frozen_pairs_and_checkpoints_isolated() -> None:
    cli = _load_cli()
    bce_args = cli.STEPS["train-full-bce"][1]
    lce_args = cli.STEPS["train-full-lce"][1]
    assert "v5_pairs/frozen_train_manifest.jsonl" in bce_args
    assert "v5_pairs/frozen_train_manifest.jsonl" in lce_args
    assert "grouped_bce_v5" in bce_args and "grouped_lce_v5" not in bce_args
    assert "grouped_lce_v5" in lce_args and "grouped_bce_v5" not in lce_args
    assert "--mode grouped_bce" in bce_args
    assert "--mode grouped_lce" in lce_args
    # D1-C dùng đúng LCE incumbent, không phải BCE.
    mine_args = cli.STEPS["mine-d1c-full"][1]
    assert "grouped_lce_v5/final" in mine_args
    assert "grouped_bce_v5" not in mine_args
    # Chain full-scale bắt buộc dùng streaming entrypoint + frozen candidates
    # (không retrieval rebuild, không full-materialization).
    assert mine_args.split()[0] == "mine-d1c-stream"
    assert "--frozen-candidates" in mine_args
    assert "train_candidates/candidates.jsonl" in mine_args
    assert "--parallel 2" in mine_args


def test_eval_sees_same_frozen_dev_and_all_checkpoints() -> None:
    cli = _load_cli()
    mounts = cli.STEPS["eval-full-compare"][4]
    assert "exp-v5f-retrieval" in mounts
    assert "exp-full-bce" in mounts and "exp-full-lce" in mounts and "exp-full-d1c" in mounts


def test_exp_slugs_isolated_from_production() -> None:
    cli = _load_cli()
    production_slugs = {
        slug for name, (slug, _src) in cli.DATASETS.items() if not name.startswith("exp-")
    }
    for name in ("exp-v5f-retrieval", "exp-v5f-pairs", "exp-full-bce",
                 "exp-full-lce", "exp-d1c-lce", "exp-full-d1c"):
        slug = cli.DATASETS[name][0]
        assert slug not in production_slugs
        assert cli.DATASET_TITLES[name] and 6 <= len(cli.DATASET_TITLES[name]) <= 50


def test_required_outputs_cover_data_and_adapters() -> None:
    cli = _load_cli()
    req = cli.REQUIRED_OUTPUTS
    assert "frozen_train_manifest.jsonl" in req["mine-v5f"][-1]
    assert "dev500_candidates/candidates.jsonl" in req["freeze-v5-retrieval"][-1]
    for step, arm in (("train-full-bce", "grouped_bce_v5"),
                      ("train-full-lce", "grouped_lce_v5"),
                      ("train-full-d1c", "grouped_lce_d1c")):
        joined = "\n".join(req[step])
        assert "checkpoint_manifest.json" in joined
        assert f"{arm}/final/adapter_config.json" in joined
    assert "selected_pairs.jsonl" in req["mine-d1c-full"][-1]
    assert req["eval-full-compare"][-1].endswith("paired_metrics.json")


def test_dry_run_prints_plan_without_mutations(monkeypatch, capsys) -> None:
    cli = _load_cli()
    calls: list[str] = []
    monkeypatch.setattr(cli, "push_kernel", lambda *a, **k: calls.append("push"))
    monkeypatch.setattr(cli, "kaggle", lambda *a, **k: calls.append("kaggle") or None)
    cli.cmd_run_chain("--chain", "chain-v5full-d1c", "--dry-run")
    assert calls == []
    out = capsys.readouterr().out
    for step in cli.CHAINS["chain-v5full-d1c"]:
        assert step in out
    assert "exp-v5f-pairs" in out and "gpu=" in out


def test_dry_run_resume_slice_and_invalid_from(monkeypatch, capsys) -> None:
    cli = _load_cli()
    monkeypatch.setattr(cli, "push_kernel", lambda *a, **k: None)
    cli.cmd_run_chain("--chain", "chain-v5full-d1c", "--from", "train-full-bce", "--dry-run")
    out = capsys.readouterr().out
    assert "[1/5] train-full-bce" in out
    assert "index-lexical" not in out
    with pytest.raises(SystemExit):
        cli.cmd_run_chain("--chain", "chain-v5full-d1c", "--from", "khong-co-step", "--dry-run")


def test_runtime_stops_chain_when_push_fails(monkeypatch) -> None:
    runtime = _load_runtime()
    monkeypatch.setattr(runtime, "extract_bundle", lambda: None)
    monkeypatch.setattr(runtime, "setup_layout", lambda: None)
    monkeypatch.setattr(runtime, "install_deps", lambda: None)
    monkeypatch.setattr(runtime, "run_job", lambda: 0)
    monkeypatch.setattr(runtime, "collect_outputs", lambda: None)
    monkeypatch.setattr(runtime, "cleanup", lambda: None)
    monkeypatch.setattr(runtime, "push_dataset", lambda _name: False)
    runtime.PUSH_DATASETS = ["exp-v5f-pairs"]
    with pytest.raises(SystemExit) as exc:
        runtime.main()
    assert exc.value.code == 1


def test_runtime_no_handoff_after_job_failure(monkeypatch) -> None:
    runtime = _load_runtime()
    monkeypatch.setattr(runtime, "extract_bundle", lambda: None)
    monkeypatch.setattr(runtime, "setup_layout", lambda: None)
    monkeypatch.setattr(runtime, "install_deps", lambda: None)
    monkeypatch.setattr(runtime, "run_job", lambda: 3)
    monkeypatch.setattr(runtime, "collect_outputs", lambda: None)
    monkeypatch.setattr(runtime, "cleanup", lambda: None)
    pushed: list[str] = []
    handoff = {"called": False}
    monkeypatch.setattr(runtime, "push_dataset", lambda name: pushed.append(name) or True)
    monkeypatch.setattr(runtime, "push_next_chain_step",
                         lambda: handoff.update(called=True) or True)
    runtime.PUSH_DATASETS = ["exp-v5f-pairs"]
    with pytest.raises(SystemExit) as exc:
        runtime.main()
    assert exc.value.code == 1
    assert pushed == []
    assert handoff["called"] is False


def test_staging_handoff_preserves_bytes_with_real_dirs(tmp_path: Path) -> None:
    runtime = _load_runtime()
    # Fake stage N output: frozen pairs + manifest.
    product = tmp_path / "stage_out" / "v5_pairs"
    product.mkdir(parents=True)
    pairs = product / "frozen_train_manifest.jsonl"
    manifest = product / "dataset_manifest.json"
    pairs.write_text('{"question_id": "q1"}\n', encoding="utf-8")
    manifest.write_text('{"groups": 1}', encoding="utf-8")
    staging = tmp_path / "dataset-staging"
    runtime._stage_into(staging, [product], [])
    assert (staging / "v5_pairs" / "frozen_train_manifest.jsonl").is_file()
    # Fake stage N+1 mount: extract dataset vào run dir.
    target = tmp_path / "next" / "run_kaggle"
    target.mkdir(parents=True)
    runtime.extract_dataset_dir(staging / "v5_pairs", target / "v5_pairs")
    assert (target / "v5_pairs" / "frozen_train_manifest.jsonl").read_text(
        encoding="utf-8") == pairs.read_text(encoding="utf-8")
    assert (target / "v5_pairs" / "dataset_manifest.json").read_text(
        encoding="utf-8") == manifest.read_text(encoding="utf-8")


def test_train_steps_require_two_gpus() -> None:
    cli = _load_cli()
    for step in ("train-full-bce", "train-full-lce", "train-full-d1c"):
        _module, _args, _timeout, use_gpu, _mounts, _push = cli.STEPS[step]
        assert use_gpu is True
    import inspect

    from legal.training.grouped_full import train_full_grouped

    assert inspect.signature(train_full_grouped).parameters[
        "expected_gpu_count"].default == 2
