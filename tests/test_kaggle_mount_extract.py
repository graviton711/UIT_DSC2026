"""extract_dataset_dir bung nested zip — regression miss cache 15/09.

Push `--dir-mode zip` để lại `<dir>.zip` trong dataset mount; bản cũ
copytree copy nguyên file zip → chunks/lexical miss → fit lại TF-IDF
11 phút mỗi kernel. Fix: quét `*.zip` trong target sau copytree và bung
tại chỗ (chịu được cả 2 layout zip: giữ prefix `dense_cache/...` hoặc
file phẳng).
"""
from __future__ import annotations

import sys
import types
import zipfile
from pathlib import Path

RUNTIME = Path(__file__).resolve().parents[1] / "scripts" / "kaggle_runtime.py"


def _load_runtime() -> types.ModuleType:
    src = RUNTIME.read_text(encoding="utf-8")
    for placeholder in ("__B64_ZIP__", "__ARGS__"):
        src = src.replace(placeholder, "[]")
    for placeholder in ("__MOUNTS__", "__ENV_VARS__", "__PUSH_DATASETS__"):
        src = src.replace(placeholder, "[]")
    src = src.replace("__MODULE__", '"ir"')
    mod = types.ModuleType("legal_kaggle_runtime_extract")
    mod.__dict__["__file__"] = str(RUNTIME)
    sys.modules["legal_kaggle_runtime_extract"] = mod
    exec(compile(src, RUNTIME.name, "exec"), mod.__dict__)  # noqa: S102
    return mod


def _make_zip(path: Path, members: dict[str, str]) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        for name, text in members.items():
            zf.writestr(name, text)


def test_out_lexical_zip_phang(tmp_path):
    """target.name == stem (artifacts/dense_cache + dense_cache.zip phẳng)."""
    rt = _load_runtime()
    staged = tmp_path / "mount"
    staged.mkdir()
    _make_zip(staged / "dense_cache.zip", {
        "chunks_abc.jsonl": "{}\n",
        "lexical_abc.joblib": "x",
    })
    (staged / ".keep").write_text("keep", encoding="utf-8")
    target = tmp_path / "artifacts" / "dense_cache"
    rt.extract_dataset_dir(staged, target)
    assert (target / "chunks_abc.jsonl").is_file()
    assert (target / "lexical_abc.joblib").is_file()
    assert not (target / "dense_cache.zip").exists()


def test_out_lexical_zip_giu_prefix(tmp_path):
    """Zip giữ prefix dense_cache/... → gộp lên target, không lồng 2 tầng."""
    rt = _load_runtime()
    staged = tmp_path / "mount"
    staged.mkdir()
    _make_zip(staged / "dense_cache.zip", {
        "dense_cache/chunks_abc.jsonl": "{}\n",
        "dense_cache/lexical_abc.joblib": "x",
    })
    target = tmp_path / "artifacts" / "dense_cache"
    rt.extract_dataset_dir(staged, target)
    assert (target / "chunks_abc.jsonl").is_file()
    assert (target / "lexical_abc.joblib").is_file()
    assert not (target / "dense_cache").exists()


def test_out_index_hai_zip_rieng_biet(tmp_path):
    """target.name != stem (artifacts/ + dense_cache.zip/index.zip phẳng)."""
    rt = _load_runtime()
    staged = tmp_path / "mount"
    staged.mkdir()
    _make_zip(staged / "dense_cache.zip", {"lexical_abc.joblib": "x"})
    _make_zip(staged / "index.zip", {"chunks_abc.jsonl": "{}"})
    target = tmp_path / "artifacts"
    rt.extract_dataset_dir(staged, target)
    assert (target / "dense_cache" / "lexical_abc.joblib").is_file()
    assert (target / "index" / "chunks_abc.jsonl").is_file()


def test_out_index_zip_giu_prefix(tmp_path):
    rt = _load_runtime()
    staged = tmp_path / "mount"
    staged.mkdir()
    _make_zip(staged / "dense_cache.zip", {"dense_cache/lexical_abc.joblib": "x"})
    _make_zip(staged / "index.zip", {"index/chunks_abc.jsonl": "{}"})
    target = tmp_path / "artifacts"
    rt.extract_dataset_dir(staged, target)
    assert (target / "dense_cache" / "lexical_abc.joblib").is_file()
    assert (target / "index" / "chunks_abc.jsonl").is_file()


def test_dir_thuong_khong_zip_giu_nguyen(tmp_path):
    """Dataset file rời (out-pairs/out-candidates) — copy như cũ."""
    rt = _load_runtime()
    staged = tmp_path / "mount"
    staged.mkdir()
    (staged / "training_pairs_v3.jsonl").write_text("{}\n", encoding="utf-8")
    target = tmp_path / "artifacts"
    rt.extract_dataset_dir(staged, target)
    assert (target / "training_pairs_v3.jsonl").is_file()


def test_zip_doc_hai_bo_qua_path_traversal(tmp_path):
    rt = _load_runtime()
    staged = tmp_path / "mount"
    staged.mkdir()
    _make_zip(staged / "dense_cache.zip", {
        "lexical_ok.joblib": "x",
        "../evil.txt": "evil",
        "/abs.txt": "evil",
    })
    target = tmp_path / "artifacts" / "dense_cache"
    rt.extract_dataset_dir(staged, target)
    assert (target / "lexical_ok.joblib").is_file()
    assert not (tmp_path / "artifacts" / "evil.txt").exists()
    assert not (target / "evil.txt").exists()


def test_lexical_cache_sources_chon_file_lon_nhat(tmp_path, monkeypatch):
    """Mirror kaggle_cli._lexical_caches: joblib lớn nhất, bỏ chunks/junk."""
    rt = _load_runtime()
    cache_dir = tmp_path / "artifacts" / "dense_cache"
    cache_dir.mkdir(parents=True)
    (cache_dir / "chunks_abc.jsonl").write_text("{}\n", encoding="utf-8")
    (cache_dir / "lexical_smoke.joblib").write_bytes(b"x" * 10)
    (cache_dir / "lexical_prod.joblib").write_bytes(b"x" * 100)
    (cache_dir / "dense_abc.npz").write_bytes(b"x" * 50)
    monkeypatch.setattr(rt, "OUTPUT_DIR", tmp_path)
    assert rt._lexical_cache_sources() == [cache_dir / "lexical_prod.joblib"]


def test_lexical_cache_sources_thieu_dir_tra_ve_rong(tmp_path, monkeypatch):
    rt = _load_runtime()
    monkeypatch.setattr(rt, "OUTPUT_DIR", tmp_path)
    assert rt._lexical_cache_sources() == []
