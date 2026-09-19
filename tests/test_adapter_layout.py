"""Layout chuẩn models/<adapter>/... + lệnh repair (bug eval-v5 19/09).

Dataset out-reranker-v5 v1 stage dạng <adapter>/... (1 tầng) thay vì chuẩn cũ
models/<adapter>/... (2 tầng) — extract ra sai chỗ mà không báo lỗi, eval crash
200 dòng HFValidationError ở from_pretrained. Khóa lại:
- push stage đúng chuẩn (ADAPTER_DATASETS + _stage_into),
- lệnh repair-adapter-layout dựng lại dataset sai tầng,
- build_reranker fail loud khi model_path local thiếu.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from legal.cli import build_parser, command_ir_repair_adapter
from legal.retrieval.rerank import build_reranker

RUNTIME = Path(__file__).resolve().parents[1] / "scripts" / "kaggle_runtime.py"


def _load_runtime() -> types.ModuleType:
    src = RUNTIME.read_text(encoding="utf-8")
    for placeholder in ("__B64_ZIP__", "__ARGS__"):
        src = src.replace(placeholder, "[]")
    for placeholder in ("__MOUNTS__", "__ENV_VARS__", "__PUSH_DATASETS__"):
        src = src.replace(placeholder, "[]")
    src = src.replace("__MODULE__", '"ir"')
    mod = types.ModuleType("legal_kaggle_runtime_layout")
    mod.__dict__["__file__"] = str(RUNTIME)
    sys.modules["legal_kaggle_runtime_layout"] = mod
    exec(compile(src, RUNTIME.name, "exec"), mod.__dict__)  # noqa: S102
    return mod


def _fake_adapter(root: Path, name: str = "reranker-v5") -> Path:
    adapter = root / name
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    (adapter / "adapter_model.safetensors").write_bytes(b"x")
    return adapter


def test_adapter_stage_theo_chuan_models_adapter(tmp_path, monkeypatch):
    rt = _load_runtime()
    out = tmp_path / "OUTPUT_DIR"
    (out / "artifacts" / "models" / "reranker-v5").mkdir(parents=True)
    monkeypatch.setattr(rt, "OUTPUT_DIR", out)
    assert rt.ADAPTER_DATASETS["out-reranker-v5"] == "reranker-v5"
    src, rel = rt._adapter_stage("out-reranker-v5")
    assert rel == "models/reranker-v5"
    assert src == out / "artifacts" / "models" / "reranker-v5"
    assert rt._adapter_stage("out-reranker-v5-missing-never") is None


def test_adapter_stage_champion_vao_map(tmp_path, monkeypatch):
    """out-reranker (champion) cũng 1-track-1 — không bundle cả models/ local."""
    rt = _load_runtime()
    out = tmp_path / "OUTPUT_DIR"
    (out / "artifacts" / "models" / "reranker-lora").mkdir(parents=True)
    (out / "artifacts" / "models" / "reranker-lora-micro").mkdir(parents=True)
    monkeypatch.setattr(rt, "OUTPUT_DIR", out)
    src, rel = rt._adapter_stage("out-reranker")
    assert rel == "models/reranker-lora"
    assert src == out / "artifacts" / "models" / "reranker-lora"


def test_adapter_stage_v6_vao_map(tmp_path, monkeypatch):
    rt = _load_runtime()
    out = tmp_path / "OUTPUT_DIR"
    (out / "artifacts" / "models" / "reranker-v6").mkdir(parents=True)
    monkeypatch.setattr(rt, "OUTPUT_DIR", out)
    src, rel = rt._adapter_stage("out-reranker-v6")
    assert rel == "models/reranker-v6"
    assert src == out / "artifacts" / "models" / "reranker-v6"


def test_adapter_stage_thieu_dir_tra_ve_none(tmp_path, monkeypatch):
    rt = _load_runtime()
    monkeypatch.setattr(rt, "OUTPUT_DIR", tmp_path / "empty")
    assert rt._adapter_stage("out-reranker-v5") is None


def test_stage_into_giu_layout_chuan_2_tang(tmp_path):
    """Bug eval-v5: stage <adapter>/... (1 tầng) bung sai chỗ — phải models/<adapter>/..."""
    rt = _load_runtime()
    src = _fake_adapter(tmp_path / "out" / "artifacts" / "models")
    staging = tmp_path / "staging"
    rt._stage_into(staging, [], [(src, "models/reranker-v5")])
    assert (staging / "models" / "reranker-v5" / "adapter_config.json").is_file()
    assert not (staging / "reranker-v5").exists()


def test_repair_dung_lai_layout_sai_tang(tmp_path, monkeypatch):
    """Dataset v1 bung thành wrong/reranker-v5/... → repair đặt về dst."""
    monkeypatch.chdir(tmp_path)
    _fake_adapter(tmp_path / "search" / "wrong")
    dst = tmp_path / "artifacts" / "models" / "reranker-v5"
    args = SimpleNamespace(
        config=None, override=[],
        dst=str(dst), search_root=str(tmp_path / "search"),
    )
    command_ir_repair_adapter(args)
    assert (dst / "adapter_config.json").is_file()


def test_repair_dung_san_thi_noop(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    dst = _fake_adapter(tmp_path / "artifacts" / "models")
    args = SimpleNamespace(
        config=None, override=[],
        dst=str(dst), search_root=str(tmp_path / "artifacts"),
    )
    command_ir_repair_adapter(args)
    assert (dst / "adapter_config.json").is_file()


def test_repair_thieu_marker_thi_exit(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "search").mkdir()
    args = SimpleNamespace(
        config=None, override=[],
        dst=str(tmp_path / "dst"), search_root=str(tmp_path / "search"),
    )
    with pytest.raises(SystemExit):
        command_ir_repair_adapter(args)


def test_build_reranker_thieu_local_fail_loud(tmp_path):
    """Đường local artifacts/... thiếu phải raise rõ — không rơi vào Hub."""
    with pytest.raises(FileNotFoundError, match="không tồn tại"):
        build_reranker(
            {"type": "transformer", "model_path": "artifacts/models/khong-co"},
            project_root=tmp_path,
        )


def test_parser_repair_adapter_wiring():
    args = build_parser().parse_args(
        ["--task", "ir", "repair-adapter-layout", "--dst", "artifacts/models/reranker-v5"]
    )
    assert args.func is command_ir_repair_adapter
    assert args.dst == "artifacts/models/reranker-v5"
