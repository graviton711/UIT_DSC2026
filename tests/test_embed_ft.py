"""Khóa flags scale-up của embed_ft_probe (e1-full) — parse-only, không GPU.

Bài học 21/09: probe ≠ full (encode batch-16, không save). Full cần --epochs +
--max-pairs 0 + --save-model; probe defaults phải giữ nguyên tuyệt đối.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load_probe():
    spec = importlib.util.spec_from_file_location(
        "embed_ft_probe_mod", SCRIPTS / "embed_ft_probe.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_probe_defaults_unchanged(monkeypatch) -> None:
    mod = _load_probe()
    monkeypatch.setattr(sys, "argv", ["embed-ft-probe"])
    args = mod.parse_args()
    assert (args.steps, args.epochs, args.max_pairs, args.save_model) == (
        600, None, 6000, None,
    )
    assert args.encode_batch == 64


def test_full_flags_parse(monkeypatch) -> None:
    mod = _load_probe()
    monkeypatch.setattr(sys, "argv", [
        "embed-ft-probe", "--max-pairs", "0", "--epochs", "2.0",
        "--lr", "2e-5", "--save-model", "artifacts/models/embed-e1",
    ])
    args = mod.parse_args()
    assert args.epochs == 2.0
    assert args.max_pairs == 0  # 0 = lấy hết train_rest
    assert args.save_model == "artifacts/models/embed-e1"
