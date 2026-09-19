"""Sidecar fingerprint candidates — eval fail loud khi file build sai config.

Bug 19/09: đổi chunk_selection mà quên retrieve lại → eval chấm chunk_text cũ,
đo số rác im lặng. retrieve ghi .meta.json cạnh file; eval assert khớp.
"""

from __future__ import annotations

import logging
import sys
import types
from pathlib import Path

import pytest

from legal.retrieval.ranking import candidates_fingerprint

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"

CFG = {
    "retrieval": {"dense": {"model": "m", "fusion": "rrf"}},
    "reranker": {"chunk_selection": "dense", "chunk_k": 5, "candidate_k": 40},
}


def _load_script(name: str) -> types.ModuleType:
    src = (SCRIPTS / name).read_text(encoding="utf-8")
    mod = types.ModuleType(f"legal_script_{Path(name).stem}")
    mod.__dict__["__file__"] = str(SCRIPTS / name)
    sys.modules[mod.__name__] = mod
    exec(compile(src, name, "exec"), mod.__dict__)  # noqa: S102
    return mod


def test_fingerprint_keys_on_dinh():
    fp = candidates_fingerprint(CFG)
    assert fp == {
        "chunk_selection": "dense",
        "chunk_k": 5,
        "candidate_k": 40,
        "dense_model": "m",
        "dense_fusion": "rrf",
    }


def test_roundtrip_ghi_roi_assert_pass(tmp_path):
    ret = _load_script("retrieve_candidates.py")
    out = tmp_path / "candidates_top40.jsonl"
    out.write_text("{}\n", encoding="utf-8")
    ret._write_candidates_meta(out, CFG, logging.getLogger("t"), 2)
    meta = out.with_suffix(".meta.json")
    assert meta.is_file()
    ev = _load_script("eval_candidates.py")
    ev._check_candidates_meta(out, CFG, logging.getLogger("t"))  # không raise


def test_mismatch_thi_exit(tmp_path):
    ret = _load_script("retrieve_candidates.py")
    out = tmp_path / "candidates_top40.jsonl"
    out.write_text("{}\n", encoding="utf-8")
    ret._write_candidates_meta(out, CFG, logging.getLogger("t"), 2)
    ev = _load_script("eval_candidates.py")
    other = {**CFG, "reranker": {**CFG["reranker"], "chunk_selection": "sparse"}}
    with pytest.raises(SystemExit, match="config khác"):
        ev._check_candidates_meta(out, other, logging.getLogger("t"))


def test_thieu_sidecar_chi_warn(tmp_path, caplog):
    ev = _load_script("eval_candidates.py")
    out = tmp_path / "candidates_top40.jsonl"
    out.write_text("{}\n", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        ev._check_candidates_meta(out, CFG, logging.getLogger("t"))  # file cũ: qua
    assert "sidecar" in caplog.text
