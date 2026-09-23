"""Compatibility toàn repository cho artifact D1-C stream mới (O1/O2).

- Light manifest (d1-sidecar-v1) KHÔNG được diễn giải lặng lẽ như full manifest:
  old validators phải raise (schema guard).
- `_resolve_sidecar`: ưu tiên .jsonl.gz, fallback .jsonl cũ.
- Kaggle chain contract cho mine-d1c-full không đổi: command, mounts,
  REQUIRED_OUTPUTS (run_manifest.json + selected_pairs.jsonl), dataset handoff.
- Downstream training tiêu thụ selected_pairs.jsonl plain (không đổi).
- Không consumer production nào đọc stream manifests như full `queries` array.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from legal.training.d1_self_mining import (
    _validate_candidate_manifest,
    validate_scored_manifest,
    validate_selection_manifest,
)


def _load_cli():
    path = ROOT / "scripts" / "kaggle_cli.py"
    spec = importlib.util.spec_from_file_location("compat_cli", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_light_manifest_rejected_by_full_validators(tmp_path: Path) -> None:
    """Cùng tên file manifest nhưng schema khác → old validators fail loud."""

    from legal.training.d1_sidecar import write_light_manifest

    manifest = tmp_path / "candidate_manifest.json"
    write_light_manifest(
        manifest, phase="translate", manifest_type="candidate", seed=2026,
        header={"schema_version": "d1-self-mine-v1"}, array_key="queries",
        counts={"records": 0}, digests={}, sidecars=[])
    raw = json.loads(manifest.read_text(encoding="utf-8"))
    assert raw["schema_version"] == "d1-sidecar-v1"
    with pytest.raises(ValueError):
        _validate_candidate_manifest(raw)
    with pytest.raises(ValueError):
        validate_scored_manifest(raw)
    with pytest.raises(ValueError):
        validate_selection_manifest(raw)


def test_resolve_sidecar_prefers_gz_falls_back_plain(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location(
        "mine_stream_mod", ROOT / "scripts" / "mine_d1c_stream.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    gz = tmp_path / "candidate_queries.jsonl.gz"
    plain = tmp_path / "candidate_queries.jsonl"
    # Chưa có gì → mặc định gz (ghi mới).
    assert module._resolve_sidecar(tmp_path, "candidate_queries") == gz
    # Chỉ có plain (artifact cũ) → đọc plain.
    plain.write_text("{}\n", encoding="utf-8")
    assert module._resolve_sidecar(tmp_path, "candidate_queries") == plain
    # Có cả hai → ưu tiên gz.
    gz.write_bytes(b"fake")
    assert module._resolve_sidecar(tmp_path, "candidate_queries") == gz
    gz.unlink()
    assert module._resolve_sidecar(tmp_path, "candidate_queries") == plain


def test_chain_contract_mine_d1c_full_unchanged() -> None:
    """Chain v5full: lệnh, mounts, outputs, dataset của mine-d1c-full giữ nguyên."""

    cli = _load_cli()
    step = cli.STEPS["mine-d1c-full"]
    _module, command, _gpus, _push, mounts, push_ds = step
    assert "mine-d1c-stream" in command
    assert "--parallel 2" in command
    assert "d1c_lce_incumbent/selected_pairs.jsonl" in command
    assert "d1c_lce_incumbent" in command
    for mount in ("data", "out-index", "out-lexical", "exp-full-lce", "exp-v5f-retrieval"):
        assert mount in mounts, mount
    assert push_ds == "exp-d1c-lce"
    assert cli.REQUIRED_OUTPUTS["mine-d1c-full"] == (
        "artifacts/experiments/d2_full_d1c_lce/run_kaggle/d1c_lce_incumbent/run_manifest.json",
        "artifacts/experiments/d2_full_d1c_lce/run_kaggle/d1c_lce_incumbent/selected_pairs.jsonl",
    )
    # Train step downstream đọc đúng pairs plain của stream.
    train_step = cli.STEPS["train-full-d1c"]
    assert "d1c_lce_incumbent/selected_pairs.jsonl" in train_step[1]
    assert "exp-d1c-lce" in train_step[4]


def test_no_production_consumer_parses_stream_manifests_as_full() -> None:
    """Mọi `["queries"]` trong scripts thuộc về old full manifests
    (d1_local_self_mine, bundles v36, audits) — không file nào trỏ vào
    thư mục stream d1c_lce_incumbent."""

    hits: list[str] = []
    for script in (ROOT / "scripts").glob("*.py"):
        text = script.read_text(encoding="utf-8")
        if '["queries"]' in text and "d1c_lce_incumbent" in text:
            hits.append(script.name)
    assert hits == []


def test_stream_entrypoint_args_backward_compatible() -> None:
    """Child args mới (identity) có default rỗng — lệnh chain cũ vẫn hợp lệ."""

    import os
    import subprocess

    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "mine_d1c_stream.py"), "--help"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=60, env=env, check=False)
    assert result.returncode == 0
    for flag in ("--resume", "--parallel", "--parts-dir", "--part-size-queries",
                 "--disk-reserve-gb", "--cleanup-candidate-sidecar",
                 "--keep-scored-parts", "--frozen-sha256", "--adapter-sha256"):
        assert flag in result.stdout, flag
