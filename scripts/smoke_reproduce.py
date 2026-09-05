"""Smoke end-to-end — chain reproduce Task 1 trên một phần NHỎ data thật.

Trích fixture từ data BTC (seed 2026): ~50 docs (gold của 60 câu train +
40 docs nền), 60 câu train → 40 train_rest + 20 dev, 20 câu test thật.
Sau đó chạy ĐÚNG 7 bước chain reproduce (split_dev → mine → index → train →
evaluate → LTR → predict + validate) — TẤT CẢ dùng chung configs/smoke.yaml,
mỗi bước đọc đúng section của mình; chỉ data + output path + max_steps 20
khác production. Mọi artifact vào artifacts/smoke*/ + submission_smoke.zip —
không đè gì của chain thật.

Chạy (GPU ~4GB, ~5-7' khi model/cache sẵn; lần đầu +~4.5GB download):
    uv run python scripts/smoke_reproduce.py
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "artifacts" / "smoke_data"
DOCS_SRC = ROOT / "data" / "legalir" / "selected_contexts" / "selected-contexts"
TRAIN_SRC = ROOT / "data" / "legalir" / "train.json"
TEST_SRC = ROOT / "data" / "legalir" / "public_test" / "public-official.json"

N_TRAIN = 60
N_BACKGROUND_DOCS = 40
DEV_SIZE = 20
N_TEST = 20
SEED = 2026

STEPS = [
    ("split-dev", [sys.executable, "scripts/split_dev.py",
                   "--train", "artifacts/smoke_data/train.json", "--dev-size", str(DEV_SIZE)]),
    ("mine-negatives", [sys.executable, "-m", "legal.cli", "--task", "ir",
                        "mine-negatives", "--config", "configs/smoke.yaml"]),
    ("index-dense", [sys.executable, "-m", "legal.cli", "--task", "ir",
                     "index-dense", "--config", "configs/smoke.yaml"]),
    ("train-transformer", [sys.executable, "-m", "legal.cli", "--task", "ir",
                           "train-transformer", "--config", "configs/smoke.yaml"]),
    ("evaluate", [sys.executable, "-m", "legal.cli", "--task", "ir",
                  "evaluate", "--config", "configs/smoke.yaml"]),
    ("train-ltr", [sys.executable, "scripts/train_ltr.py",
                   "--config", "configs/smoke.yaml"]),
    ("predict", [sys.executable, "-m", "legal.cli", "--task", "ir",
                 "predict", "--config", "configs/smoke.yaml"]),
    ("validate", [sys.executable, "-m", "legal.cli", "--task", "ir",
                  "validate", "--config", "configs/smoke.yaml"]),
]


def preflight() -> None:
    try:
        import torch

        if not torch.cuda.is_available():
            sys.exit("Smoke cần GPU (bước train LoRA không qua nổi trên CPU).")
        print(f"[preflight] GPU: {torch.cuda.get_device_name(0)}")
    except ImportError:
        sys.exit("Thiếu torch — cài: uv sync --extra ml")
    missing = [str(p) for p in (DOCS_SRC, TRAIN_SRC, TEST_SRC) if not p.exists()]
    if missing:
        sys.exit(f"Thiếu data BTC: {missing} — xem README mục 1.")


def build_fixture() -> None:
    if (SMOKE / "documents" / "documents.json").exists():
        print("[fixture] đã có — bỏ qua (xóa artifacts/smoke_data/ để build lại)")
        return
    train = json.loads(TRAIN_SRC.read_text(encoding="utf-8"))
    test = json.loads(TEST_SRC.read_text(encoding="utf-8"))
    rng = random.Random(SEED)

    keys = rng.sample(sorted(train), N_TRAIN)
    subset = {key: train[key] for key in keys}
    gold_ids = {doc for row in subset.values() for doc in row["answer"]}

    corpus_ids = sorted(path.stem.removeprefix("context_") for path in DOCS_SRC.glob("context_*.json"))
    background = [doc for doc in rng.sample(corpus_ids, N_BACKGROUND_DOCS + len(gold_ids))
                  if doc not in gold_ids][:N_BACKGROUND_DOCS]
    keep = gold_ids | set(background)

    docs_dir = SMOKE / "documents"
    docs_dir.mkdir(parents=True, exist_ok=True)
    payload = []
    for doc_id in sorted(keep):
        source = DOCS_SRC / f"context_{doc_id}.json"
        if not source.exists():
            raise SystemExit(f"Gold doc {doc_id} không có context file — data BTC thiếu?")
        payload.append(json.loads(source.read_text(encoding="utf-8")))
    (docs_dir / "documents.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )
    (SMOKE / "train.json").write_text(
        json.dumps(subset, ensure_ascii=False), encoding="utf-8"
    )
    test_keys = rng.sample(sorted(test), N_TEST)
    (SMOKE / "test.json").write_text(
        json.dumps({key: test[key] for key in test_keys}, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[fixture] {len(payload)} docs, {N_TRAIN} train, {N_TEST} test → {SMOKE.relative_to(ROOT)}")


def run_steps() -> None:
    for name, command in STEPS:
        started = time.perf_counter()
        print(f"\n=== [{name}] {' '.join(command[1:])}")
        result = subprocess.run(command, cwd=ROOT, check=False)
        if result.returncode != 0:
            sys.exit(f"\n[FAIL] bước '{name}' lỗi (exit {result.returncode}). "
                     f"Log phía trên có chi tiết.")
        print(f"=== [{name}] xong trong {time.perf_counter() - started:.0f}s")


def verify() -> None:
    import zipfile

    checks = {
        "pairs": ROOT / "artifacts/smoke/pairs.jsonl",
        "adapter": ROOT / "artifacts/smoke/reranker-lora/adapter_model.safetensors",
        "booster": ROOT / "artifacts/smoke/ltr_rerank.txt",
        "dump": ROOT / "artifacts/smoke/rankings_dev_full.json",
        "submission": ROOT / "submissions/ir/submission_smoke.zip",
    }
    missing = [name for name, path in checks.items() if not path.exists()]
    if missing:
        sys.exit(f"[FAIL] thiếu artifact: {missing}")

    dump = json.loads(checks["dump"].read_text(encoding="utf-8"))
    assert len(dump) == DEV_SIZE, f"dump {len(dump)} câu != {DEV_SIZE}"
    with zipfile.ZipFile(checks["submission"]) as archive:
        submission = json.loads(archive.read("submission.json"))
    assert len(submission) == N_TEST, f"submission {len(submission)} câu != {N_TEST}"
    assert all(1 <= len(docs) <= 5 for docs in submission.values())
    print("\n[VERIFY] OK — pairs/adapter/booster/dump/submission đầy đủ, "
          f"dump={DEV_SIZE} câu, submission={N_TEST} câu × ≤5 docs")
    print("Recall smoke (chỉ eyeball — corpus 40 docs nên recall cao tự nhiên):")
    dev = json.loads((SMOKE / "dev_20.json").read_text(encoding="utf-8"))
    hits = sum(
        1
        for key, row in dev.items()
        if key in dump
        and set(row["answer"]) & {r["document_id"] for r in dump[key]}
    )
    print(f"  dev hits@5: {hits}/{len(dump)}")


def main() -> None:
    preflight()
    build_fixture()
    overall = time.perf_counter()
    run_steps()
    verify()
    print(f"\n[SMOKE] HOÀN TẤT trong {time.perf_counter() - overall:.0f}s")


if __name__ == "__main__":
    main()
