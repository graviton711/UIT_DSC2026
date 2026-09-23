"""extract_dataset_dir bung nested zip — regression miss cache 15/09.

Push `--dir-mode zip` để lại `<dir>.zip` trong dataset mount; bản cũ
copytree copy nguyên file zip → chunks/lexical miss → fit lại TF-IDF
11 phút mỗi kernel. Fix: quét `*.zip` trong target sau copytree và bung
tại chỗ (chịu được cả 2 layout zip: giữ prefix `dense_cache/...` hoặc
file phẳng).
"""
from __future__ import annotations

import os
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


def _can_symlink(probe_dir: Path) -> bool:
    probe_dir.mkdir(parents=True, exist_ok=True)
    src = probe_dir / "probe_src"
    src.write_text("x", encoding="utf-8")
    dst = probe_dir / "probe_dst"
    try:
        os.symlink(src, dst)
    except OSError:
        return False
    return dst.is_symlink()


def test_linkable_mount_chi_folder_khong_archive(tmp_path):
    rt = _load_runtime()
    folder = tmp_path / "mount"
    folder.mkdir()
    (folder / "dense_cache").mkdir()
    (folder / "dense_cache" / "emb.npz").write_bytes(b"x")
    (folder / ".keep").write_text("keep", encoding="utf-8")
    assert rt._linkable_mount(folder) is True
    (folder / "dense_cache.zip").write_bytes(b"PK")
    assert rt._linkable_mount(folder) is False
    assert rt._linkable_mount(folder / "dense_cache" / "emb.npz") is False


def test_allow_readonly_link_gate_producer(tmp_path, monkeypatch):
    rt = _load_runtime()
    assert rt._allow_readonly_link("out-index") is True
    assert rt._allow_readonly_link("out-lexical") is True
    assert rt._allow_readonly_link("exp-v5f-retrieval") is True
    assert rt._allow_readonly_link("exp-v5f-pairs") is False
    assert rt._allow_readonly_link("data") is False
    monkeypatch.setattr(rt, "ARGS", ["index-lexical", "--config", "x"])
    assert rt._allow_readonly_link("out-lexical") is False
    assert rt._allow_readonly_link("out-index") is False
    monkeypatch.setattr(rt, "ARGS", ["index-dense", "--config", "x"])
    assert rt._allow_readonly_link("out-index") is False
    assert rt._allow_readonly_link("out-lexical") is True
    monkeypatch.setattr(rt, "ARGS", ["v5-freeze", "retrieval", "--config", "x"])
    assert rt._allow_readonly_link("exp-v5f-retrieval") is False
    monkeypatch.setattr(rt, "ARGS", ["v5-freeze", "mine-v5", "--config", "x"])
    assert rt._allow_readonly_link("exp-v5f-retrieval") is True


def test_mount_readonly_dir_symlink_khong_copy(tmp_path):
    rt = _load_runtime()
    if not _can_symlink(tmp_path / "probe"):
        import pytest as _pytest

        _pytest.skip("Windows thiếu quyền symlink")
    (tmp_path / "probe").mkdir()
    mount = tmp_path / "mount"
    (mount / "dense_cache").mkdir(parents=True)
    (mount / "dense_cache" / "emb.npz").write_bytes(b"e" * 100)
    (mount / ".keep").write_text("keep", encoding="utf-8")
    (mount / "dataset-metadata.json").write_text("{}", encoding="utf-8")
    target = tmp_path / "artifacts"
    mode = rt.mount_readonly_dir(mount, target, mount="out-index", label="out-index")
    assert mode == "symlink"
    linked = target / "dense_cache" / "emb.npz"
    assert linked.is_symlink()
    assert linked.read_bytes() == b"e" * 100
    assert not (target / ".keep").exists()
    assert not (target / "dataset-metadata.json").exists()
    # Mount nguồn không bị sửa (không file probe nào lọt vào).
    assert sorted(p.name for p in mount.rglob("*") if p.is_file()) == [
        ".keep", "dataset-metadata.json", "emb.npz",
    ]


def test_mount_readonly_dir_archive_fallback_copy(tmp_path):
    rt = _load_runtime()
    mount = tmp_path / "mount"
    mount.mkdir()
    _make_zip(mount / "dense_cache.zip", {"lexical_abc.joblib": "x"})
    (mount / "lexical_loose.joblib").write_text("y", encoding="utf-8")
    target = tmp_path / "artifacts" / "dense_cache"
    mode = rt.mount_readonly_dir(mount, target, mount="out-lexical", label="out-lexical")
    assert mode == "copy"
    assert (target / "lexical_abc.joblib").is_file()
    assert not (target / "lexical_abc.joblib").is_symlink()


def test_hai_mount_gop_chung_target(tmp_path):
    rt = _load_runtime()
    if not _can_symlink(tmp_path / "probe"):
        import pytest as _pytest

        _pytest.skip("Windows thiếu quyền symlink")
    (tmp_path / "probe").mkdir()
    idx = tmp_path / "idx"
    (idx / "dense_cache").mkdir(parents=True)
    (idx / "dense_cache" / "emb.npz").write_bytes(b"e")
    lex = tmp_path / "lex"
    lex.mkdir()
    (lex / "lexical_prod.joblib").write_bytes(b"l")
    target = tmp_path / "artifacts" / "dense_cache"
    assert rt.mount_readonly_dir(idx, tmp_path / "artifacts", mount="out-index",
                                 label="out-index") == "symlink"
    assert rt.mount_readonly_dir(lex, target, mount="out-lexical",
                                 label="out-lexical") == "symlink"
    assert (target / "emb.npz").is_symlink()
    assert (target / "lexical_prod.joblib").is_symlink()


def test_setup_layout_consumer_symlink_producer_copy(tmp_path, monkeypatch):
    rt = _load_runtime()
    if not _can_symlink(tmp_path / "probe"):
        import pytest as _pytest

        _pytest.skip("Windows thiếu quyền symlink")
    (tmp_path / "probe").mkdir()
    project = tmp_path / "proj"
    project.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(rt, "PROJECT_DIR", project)
    idx = tmp_path / "idx"
    (idx / "dense_cache").mkdir(parents=True)
    (idx / "dense_cache" / "emb.npz").write_bytes(b"e")

    def _find(slug):
        return {"legalir-out-index": idx}.get(slug)

    monkeypatch.setattr(rt, "find_input", _find)
    monkeypatch.setattr(rt, "MOUNTS", ["out-index"])
    monkeypatch.setattr(rt, "ARGS", ["mine-d1c-stream", "--config", "x"])
    rt.setup_layout()
    assert (project / "artifacts" / "dense_cache" / "emb.npz").is_symlink()

    project2 = tmp_path / "proj2"
    project2.mkdir()
    monkeypatch.setattr(rt, "PROJECT_DIR", project2)
    monkeypatch.setattr(rt, "ARGS", ["index-dense", "--config", "x"])
    rt.setup_layout()
    copied = project2 / "artifacts" / "dense_cache" / "emb.npz"
    assert copied.is_file() and not copied.is_symlink()
