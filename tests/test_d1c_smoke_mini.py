"""Preflight cho Kaggle D1-C mini smoke test (497 queries).

- Frozen mini: đúng 497 qids phân biệt, schema production (40 docs, doc_rank
  1..40, chunk_rank liên tục), subset giữ thứ tự source, không dính dev,
  manifest hashes khớp file thực tế.
- Step mine-d1c-mini: mirror mine-d1c-full (config/incumbent/parallel/policy),
  output riêng, push=None, group diagnostic, không vào chain production nào.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

MINI_DIR = (ROOT / "artifacts" / "experiments" / "d2_full_d1c_lce"
            / "smoke_d1c_497")
MINI_FILE = MINI_DIR / "candidates_mini497.jsonl"
MINI_MANIFEST = MINI_DIR / "mini_manifest.json"
FULL_FILE = (ROOT / "artifacts" / "experiments" / "d2_full_d1c_lce"
             / "run_kaggle" / "retrieval" / "train_candidates"
             / "candidates.jsonl")


def _load_cli():
    path = ROOT / "scripts" / "kaggle_cli.py"
    spec = importlib.util.spec_from_file_location("smoke_cli", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _iter_mini():
    with MINI_FILE.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def test_mini_manifest_hashes_match_files() -> None:
    manifest = json.loads(MINI_MANIFEST.read_text(encoding="utf-8"))
    assert manifest["n_queries"] == 497
    assert manifest["seed"] == 2026
    assert manifest["mini_sha256"] == _sha256(MINI_FILE)
    assert manifest["source_sha256"] == _sha256(FULL_FILE)
    assert manifest["mini_bytes"] == MINI_FILE.stat().st_size
    assert len(manifest["query_ids"]) == 497


def test_mini_schema_matches_production_contract() -> None:
    qids: list[str] = []
    for rec in _iter_mini():
        qids.append(str(rec.get("question_id", "")))
        docs = rec.get("docs") or []
        assert len(docs) == 40
        assert [int(d.get("doc_rank", -1)) for d in docs] == list(range(1, 41))
        assert len({str(d.get("document_id", "")) for d in docs}) == 40
        by_doc: dict[str, list] = {}
        for row in rec.get("candidates") or []:
            by_doc.setdefault(str(row.get("document_id", "")), []).append(row)
        assert len(by_doc) == 40
        for doc_id, rows in by_doc.items():
            ranks = sorted(int(r.get("chunk_rank_in_doc", -1)) for r in rows)
            assert ranks == list(range(1, len(rows) + 1)), (qids[-1], doc_id)
            assert len({int(r.get("chunk_index", -1)) for r in rows}) == len(rows)
    assert len(qids) == 497 and len(set(qids)) == 497


def test_mini_is_ordered_subset_without_dev_overlap() -> None:
    mini_qids = [str(rec.get("question_id", "")) for rec in _iter_mini()]
    full_qids: list[str] = []
    with FULL_FILE.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                full_qids.append(str(json.loads(line).get("question_id", "")))
    positions = {qid: index for index, qid in enumerate(full_qids)}
    assert all(qid in positions for qid in mini_qids)
    assert [positions[qid] for qid in mini_qids] == sorted(
        positions[qid] for qid in mini_qids)
    dev = json.loads((ROOT / "data" / "legalir" / "dev_500.json").read_text(
        encoding="utf-8"))
    assert not (set(mini_qids) & set(dev.keys()))


def test_mini_step_mirrors_production_without_push() -> None:
    cli = _load_cli()
    module, args, _timeout_h, use_gpu, mounts, push = cli.STEPS["mine-d1c-mini"]
    assert module == "ir" and use_gpu is True
    assert "--config configs/exp_d2_full_d1c_lce.yaml" in args
    assert ("--incumbent artifacts/experiments/d2_full_d1c_lce/run_kaggle/"
            "grouped_lce_v5/final" in args)
    assert "--parallel 2" in args
    assert "smoke_d1c_497/candidates_mini497.jsonl" in args
    assert "smoke_d1c_497/selected_pairs.jsonl" in args
    assert "run_kaggle/d1c_lce_incumbent" not in args
    assert push is None
    assert mounts == ["data", "out-index", "out-lexical", "exp-full-lce", "exp-d1c-mini"]
    assert cli.STEP_GROUPS["mine-d1c-mini"] == "diagnostic"
    slug, sources = cli.DATASETS["exp-d1c-mini"]
    assert slug == "legalir-exp-d1c-mini"
    assert sources == [MINI_DIR]
    assert all(p.exists() for p in sources)
    assert 6 <= len(cli.DATASET_TITLES["exp-d1c-mini"]) <= 50
    required = cli.REQUIRED_OUTPUTS["mine-d1c-mini"]
    assert required == (
        "artifacts/experiments/d2_full_d1c_lce/smoke_d1c_497/run_manifest.json",
        "artifacts/experiments/d2_full_d1c_lce/smoke_d1c_497/selected_pairs.jsonl",
    )
    for chain_name, steps in cli.CHAINS.items():
        assert "mine-d1c-mini" not in steps, chain_name


def test_multipart_smoke_step_isolated_with_part_size_120() -> None:
    cli = _load_cli()
    module, args, _timeout_h, use_gpu, mounts, push = cli.STEPS["mine-d1c-multipart-smoke"]
    assert module == "ir" and use_gpu is True
    assert "--config configs/exp_d2_full_d1c_lce.yaml" in args
    assert ("--incumbent artifacts/experiments/d2_full_d1c_lce/run_kaggle/"
            "grouped_lce_v5/final" in args)
    assert "--parallel 2" in args
    assert "--part-size-queries 120" in args
    assert "smoke_d1c_497/candidates_mini497.jsonl" in args
    assert "smoke_d1c_497_multipart_120/selected_pairs.jsonl" in args
    assert "smoke_d1c_497_multipart_120" in args
    # Không dùng output mini-run cũ, không đụng production d1c_lce_incumbent.
    assert "smoke_d1c_497/selected_pairs" not in args
    assert "run_kaggle/d1c_lce_incumbent" not in args
    assert "--policy" not in args and "--batch" not in args and "--max-length" not in args
    assert push is None
    assert mounts == ["data", "out-index", "out-lexical", "exp-full-lce", "exp-d1c-mini"]
    assert cli.STEP_GROUPS["mine-d1c-multipart-smoke"] == "diagnostic"
    required = cli.REQUIRED_OUTPUTS["mine-d1c-multipart-smoke"]
    assert required == (
        "artifacts/experiments/d2_full_d1c_lce/smoke_d1c_497_multipart_120/run_manifest.json",
        "artifacts/experiments/d2_full_d1c_lce/smoke_d1c_497_multipart_120/selected_pairs.jsonl",
    )
    for chain_name, steps in cli.CHAINS.items():
        assert "mine-d1c-multipart-smoke" not in steps, chain_name
    # Production default part size giữ nguyên 425.
    full_args = cli.STEPS["mine-d1c-full"][1]
    assert "--part-size-queries" not in full_args
