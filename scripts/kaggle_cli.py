"""Controller local cho Kaggle kernels — mô hình HACKAITHON.

Chạy lệnh trên Kaggle VM T4 bằng `kaggle kernels push` (kernel_type=script):
- Source đóng zip → gzip → base64 nhúng vào `kaggle/kernel/kaggle_run.py`
  (generate từ scripts/kaggle_runtime.py, replace placeholder).
- Input gốc `data` được push từ local một lần. Trong distributed
  chain, kernel gom output, publish dataset trung gian, chờ version mới
  `ready`, rồi fire-and-forget step tiếp theo.
- Chế độ `run <step>` vẫn có thể poll/pull output về local để debug.

Ctrl+C: kernel vẫn chạy ngầm. State ở `kaggle/.run-state.json`; chạy lại
`run <step>` → poll tiếp (không push kernel mới), xóa state sau complete.

Chạy: `python scripts/kaggle_cli.py <cmd>` (Windows) hoặc `./scripts/kaggle.sh <cmd>`
cmd: run <step> [--push-only] | run-chain [--chain NAME] [--from X --to Y] | push-dataset <name> | pull-output | status | clear-state

Step chia nhóm theo `STEP_GROUPS` (chain chạy qua `run-chain`; qa/diagnostic
chạy tay `run <step>`). Production chain (data → submission, T4×2) là
v5 rerank-only của `main`. Challenger biệt lập dùng multi-positive v6
→ grouped LCE → D1-C self-mining → grouped LCE; LTR là nhánh tùy chọn
sau checkpoint reranker cuối.
Chi tiết: docs/kaggle_workflow.md.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from legal.utils.logging import get_logger, setup_logging

logger = get_logger("kaggle")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

KAGGLE_DIR = ROOT / "kaggle"
KERNEL_DIR = KAGGLE_DIR / "kernel"
OUTPUT_DIR = KAGGLE_DIR / "output"
STATE_FILE = KAGGLE_DIR / ".run-state.json"
ENV_FILE = ROOT / ".env"
RUNTIME = Path(__file__).resolve().parent / "kaggle_runtime.py"

KERNEL_SLUG_NAME = "legalir-runner"
GPU = os.getenv("KAGGLE_GPU", "NvidiaTeslaT4")
POLL_INTERVAL = 60
KERNEL_OUTPUT_TIMEOUT = 600

# Giới hạn source kernel Kaggle (~1 MiB cho code_file + metadata trong thư mục
# push). Vượt là SaveKernel HTTP 400 — 22/09 mine-pairs-v6 rớt với staged
# 1.070.927 bytes do payload base64 bị nhúng 2 lần (docstring nhắc lại
# __B64_ZIP__ + replace-all). Warn sớm ở 900KB để còn headroom cho source lớn dần.
KERNEL_SOURCE_LIMIT_BYTES = 1_048_576
KERNEL_SOURCE_WARN_BYTES = 900_000

# module, args, timeout_h, use_gpu, mounts, push_dataset_name — args chạy nguyên vẹn như local.
STEPS: dict[str, tuple[str, str, int, bool, list[str], str | None]] = {
    "index-lexical": (
        # Fit TF-IDF lexical index cho corpus. Bỏ qua nếu cache đã tồn tại.
        # Push out-lexical (cache TF-IDF) cho các step sau mount.
        "ir",
        "index-lexical --config configs/production.yaml",
        4,
        False,
        ["data"],
        "out-lexical",
    ),
    "index-dense": (
        # Section production (retrieval.dense) — model/maxlen/batch khớp bộ
        # override cũ; weight không tham gia fingerprint index (chỉ fusion-time).
        "ir",
        "index-dense --config configs/production.yaml",
        3,
        True,
        ["data", "out-lexical"],
        "out-index",
    ),
    "retrieve-candidates": (
        # Retrieve hybrid RRF top-40 docs × top-5 chunks (mirrors inference: rrf_fuse + MaxP chunk_k).
        # Window = đúng cửa sổ serve (40 docs × 5 chunk/doc → 200/câu) để zero-shot phơi điểm yếu reranker.
        # --parallel 2: shard câu hỏi 2 GPUs + batch dense-encode cross-question (deterministic-identical output).
        "ir",
        "retrieve-candidates --config configs/production.yaml --parallel 2",
        4,
        True,
        ["data", "out-index", "out-lexical"],
        "out-candidates",
    ),
    "mine-pairs-v3": (
        # Mine training pairs retrieval-based từ candidates — CPU.
        # Không cần reranker scores (score-zeroshot chỉ là diagnostic tùy chọn).
        "ir",
        "mine-pairs --config configs/production.yaml",
        4,
        False,
        ["data", "out-candidates"],
        "out-pairs-v3",
    ),
    "train-reranker": (
        # Hyperparams sống trong configs/production.yaml (dùng chung local) —
        # 2,351 steps = 1 epoch pairs v3 không dev; runtime 2.13h đo được.
        # Mount out-pairs-v3 do step `mine-pairs-v3` push.
        "ir",
        "train-transformer --config configs/production.yaml",
        10,
        True,
        ["data", "out-pairs-v3"],
        "out-reranker",
    ),
    "dump": (
        # Diagnostic chạy tay, KHÔNG vào chain (không step nào đọc dump sau khi
        # gỡ LTR): chấm dev 500 + dump 6 scores×40 candidates ra
        # rankings_dev_full.json. File về local qua pull-output (như eval_report);
        # không push dataset. Nguồn duy nhất cho margin/confuser analysis.
        "ir",
        (
            "evaluate --config configs/production.yaml "
            "--rankings-out artifacts/rankings_dev_full.json "
            "--parallel 2 "
            "--questions data/legalir/dev_500.json"
        ),
        3,
        True,
        # out-lexical: cache TF-IDF — skip fit ~10-12'/shard.
        # adopt v5 19/09: adapter production là reranker-v5.
        ["data", "out-index", "out-reranker-v5", "out-lexical"],
        None,
    ),
    "predict": (
        # Submission rerank-only (LTR gỡ 16/09).
        # Config production.yaml — dùng chung local (adopt v5 19/09: adapter
        # production là reranker-v5 → mount out-reranker-v5).
        # Vòng private (19/09): step này về diagnostic (chạy tay cho public);
        # chain chính dùng predict-private.
        "ir",
        "predict --config configs/production.yaml --parallel 2",
        8,
        True,
        ["data", "out-index", "out-lexical", "out-reranker-v5"],
        None,
    ),
    "predict-private": (
        # Submission vòng private (19/09): test_questions trong
        # production.yaml đã trỏ private_test/private-official.json (2080 câu).
        # Zip riêng — không đè submission.zip public. Mount y hệt predict.
        "ir",
        (
            "predict --config configs/production.yaml --parallel 2 "
            "--zip-output submissions/ir/submission_private.zip"
        ),
        8,
        True,
        ["data", "out-index", "out-lexical", "out-reranker-v5"],
        None,
    ),
    "prepare-sft": (
        # CPU — chuẩn bị SFT JSONL từ train.json cho LoRA generator.
        # Output: artifacts/task2/sft.jsonl (không push dataset, đủ cho
        # train-generator chạy tiếp trong cùng kernel hoặc step sau).
        "qa",
        "prepare-sft --config configs/qa.yaml",
        1,
        False,
        ["data"],
        None,
    ),
    "train-generator": (
        # T4 — fine-tune LoRA Qwen3-1.7B generator trên SFT JSONL.
        # Input: artifacts/task2/sft.jsonl (từ prepare-sft).
        # Output: artifacts/models/qa-lora/ → push out-qa-generator.
        "qa",
        "train-generator --config configs/qa.yaml",
        8,
        True,
        ["data"],
        "out-qa-generator",
    ),
    "predict-qa": (
        # T4 — predict Task 2, tạo submission.zip.
        # Input: data + model (từ out-qa-generator mount hoặc local).
        "qa",
        "predict --config configs/qa.yaml",
        8,
        True,
        ["data", "out-qa-generator"],
        None,
    ),
    "eval": (
        # Chấm lại reranker production (adopt v5 19/09 → mount out-reranker-v5)
        # trên candidate window có sẵn (KHÔNG retrieve lại) + quét retrieval_blend.
        # Diagnostic, không push dataset.
        # --parallel 2: shard questions[i::2], mỗi shard 1 GPU (như dump).
        "ir",
        "eval-rerank --config configs/production.yaml --sweep-blend --parallel 2",
        4,
        True,
        ["data", "out-candidates", "out-reranker-v5"],
        None,
    ),
    "mine-pairs-v5": (
        # Mine v5 (19/09): mirror ĐÚNG cửa sổ serve — top-40 doc RRF hybrid →
        # mỗi doc top-`chunk_k` chunk theo chunk_selection inference (dense).
        # Fix 2 mismatch đo được 17/09: (1) train negative chỉ phủ ~6 doc /
        # rank 2-5 (0% rank 21-40) vs inference 40 doc; (2) doc dense-only
        # bị đưa header chunk (sparse all-zero → 5 chunk đầu) mà train chưa
        # từng thấy. caps 1+5 champion (file 6.0 pairs/câu đúng chóc — KHÔNG
        # multi-pos như timeline từng ghi nhầm). Output riêng.
        "ir",
        (
            "mine-negatives --config configs/production.yaml "
            "--use-hybrid-candidates --inference-window "
            "--negatives 15 --random 0 "
            "--neg-min-rank 1 "
            "--out artifacts/training_pairs_v5.jsonl"
        ),
        4,
        False,
        ["data", "out-index"],
        "out-pairs-v5",
    ),
    "train-reranker-v5": (
        # Train trên pairs v5 (inference-window mining) — adapter riêng.
        # Gate: dev recall ≥ 0.9247 (+0.5 vs 0.9203 near-tie).
        "ir",
        (
            "train-transformer --config configs/production.yaml --loss bce "
            "--epochs 1.0 --max-steps=-1 "
            "--pairs artifacts/training_pairs_v5.jsonl "
            "--output artifacts/models/reranker-v5"
        ),
        10,
        True,
        ["data", "out-pairs-v5"],
        "out-reranker-v5",
    ),
    "eval-v5": (
        # Gate v5: chấm adapter v5 trên candidate window — như eval-bce-v4.
        "ir",
        (
            "eval-rerank --config configs/production.yaml --sweep-blend --parallel 2 "
            "--out artifacts/eval_report_v5.json "
            "--override reranker.model_path=artifacts/models/reranker-v5"
        ),
        4,
        True,
        ["data", "out-candidates", "out-reranker-v5"],
        None,
    ),
    "mine-pairs-v6": (
        # Mine v6 full-neg (KHÔNG cap): giữ hết pos + 15 neg/window (multi-pos),
        # neg mang hạng RRF doc (hardest-blocker) thay vì sparse chunk score.
        # Effort-not-issue track: mật độ neg dày như jina (25/câu) trên window đúng.
        "ir",
        (
            "mine-negatives --config configs/production.yaml "
            "--use-hybrid-candidates --inference-window "
            "--negatives 15 --random 0 "
            "--neg-min-rank 1 "
            "--out artifacts/training_pairs_v6.jsonl "
            "--override training.cap_pos=null --override training.cap_hard=null"
        ),
        4,
        False,
        ["data", "out-index"],
        "out-pairs-v6",
    ),
    "train-reranker-v6": (
        # Train full multi-pos + full 15 neg (~120k pairs, ~7.5k steps, ~4h):
        # caps null cả 2 tầng (mine đã giữ hết, train không cắt lại).
        # Cùng hyperparams v5/BCE (1 biến duy nhất = data) — gate ≥ 0.9457.
        "ir",
        (
            "train-transformer --config configs/production.yaml --loss bce "
            "--epochs 1.0 --max-steps=-1 "
            "--pairs artifacts/training_pairs_v6.jsonl "
            "--output artifacts/models/reranker-v6 "
            "--override training.pos_per_question=null "
            "--override training.neg_hard_per_question=null"
        ),
        10,
        True,
        ["data", "out-pairs-v6"],
        "out-reranker-v6",
    ),
    "eval-v6": (
        # Gate v6: chấm adapter v6 trên candidate window — như eval-v5.
        "ir",
        (
            "eval-rerank --config configs/production.yaml --sweep-blend --parallel 2 "
            "--out artifacts/eval_report_v6.json "
            "--override reranker.model_path=artifacts/models/reranker-v6"
        ),
        4,
        True,
        ["data", "out-candidates", "out-reranker-v6"],
        None,
    ),
    "predict-v6": (
        # Submission v6 (chạy sau khi eval-v6 pass gate): như predict-v5.
        "ir",
        (
            "predict --config configs/production.yaml --parallel 2 "
            "--override reranker.model_path=artifacts/models/reranker-v6 "
            "--zip-output submissions/ir/submission_v6.zip"
        ),
        8,
        True,
        ["data", "out-index", "out-lexical", "out-reranker-v6"],
        None,
    ),
    "train-lce-base": (
        # Full multi-positive/full-negative groups from main's v6 miner.
        "ir",
        (
            "train-grouped-lce --config configs/production.yaml "
            "--pairs artifacts/training_pairs_v6.jsonl "
            "--output artifacts/models/reranker-lce-base "
            "--manifest artifacts/lce_base_train_manifest.json"
        ),
        10,
        True,
        ["data", "out-pairs-v6"],
        "out-reranker-lce-base",
    ),
    "mine-d1c": (
        # Score the serving top-40 with the first LCE incumbent, uniformly
        # sample five safe documents from pre-LTR ranks 6--40, exact 1:5.
        "ir",
        (
            "mine-d1c --config configs/production.yaml "
            "--incumbent artifacts/models/reranker-lce-base "
            "--out artifacts/training_pairs_d1c.jsonl "
            "--manifest-dir artifacts/d1c_self_mining"
        ),
        10,
        True,
        ["data", "out-index", "out-lexical", "out-reranker-lce-base"],
        "out-pairs-d1c",
    ),
    "train-lce-d1c": (
        "ir",
        (
            "train-grouped-lce --config configs/production.yaml "
            "--pairs artifacts/training_pairs_d1c.jsonl "
            "--output artifacts/models/reranker-lce-d1c "
            "--manifest artifacts/lce_d1c_train_manifest.json"
        ),
        10,
        True,
        ["data", "out-pairs-d1c"],
        "out-reranker-lce-d1c",
    ),
    "eval-lce-d1c": (
        "ir",
        (
            "eval-rerank --config configs/production.yaml --parallel 2 "
            "--out artifacts/eval_report_lce_d1c.json "
            "--override reranker.model_path=artifacts/models/reranker-lce-d1c"
        ),
        4,
        True,
        ["data", "out-candidates", "out-reranker-lce-d1c"],
        None,
    ),
    "dump-lce-d1c": (
        "ir",
        (
            "evaluate --config configs/production.yaml "
            "--rankings-out artifacts/rankings_dev_full.json --parallel 2 "
            "--questions data/legalir/dev_500.json "
            "--override reranker.model_path=artifacts/models/reranker-lce-d1c"
        ),
        3,
        True,
        ["data", "out-index", "out-lexical", "out-reranker-lce-d1c"],
        "out-rankings-lce-d1c",
    ),
    "train-ltr-lce-d1c": (
        "ir",
        "train-ltr --config configs/production.yaml",
        3,
        False,
        ["data", "out-rankings-lce-d1c"],
        "out-rankings-lce-d1c",
    ),
    "predict-lce-d1c": (
        "ir",
        (
            "predict --config configs/production.yaml --parallel 2 "
            "--override reranker.model_path=artifacts/models/reranker-lce-d1c "
            "--zip-output submissions/ir/submission_lce_d1c.zip"
        ),
        8,
        True,
        ["data", "out-index", "out-lexical", "out-reranker-lce-d1c"],
        None,
    ),
    "predict-lce-d1c-ltr": (
        "ir",
        (
            "predict --config configs/production.yaml --parallel 2 "
            "--override reranker.model_path=artifacts/models/reranker-lce-d1c "
            "--override reranker.ltr_model=artifacts/ltr_rerank_cross_fullv3.txt "
            "--zip-output submissions/ir/submission_lce_d1c_ltr.zip"
        ),
        8,
        True,
        [
            "data",
            "out-index",
            "out-lexical",
            "out-reranker-lce-d1c",
            "out-rankings-lce-d1c",
        ],
        None,
    ),
    "score-zeroshot": (
        # Zero-shot bge-reranker-v2-m3 score on candidates — GPU T4.
        # Dùng DataParallel khi 2×T4 (tăng ~1.7× throughput với 200/câu).
        # Mount out-lexical để DataParallel engine không cần extra logic shard.
        "ir",
        "score-zeroshot --config configs/production.yaml",
        4,
        True,
        ["data", "out-candidates"],
        "out-scores",
    ),
    "d1-mini-train": (
        "ir",
        (
            "d1-mini-train --config configs/production.yaml "
            "--run-id v2-rc-safeband-mini --mini-train-queries 512 "
            "--shadow-queries 512 --max-steps 400"
        ),
        5,
        True,
        ["data", "out-index", "out-lexical"],
        None,
    ),
    "d1-semihard-mini": (
        "ir",
        (
            "d1-semihard-mini --config configs/production.yaml "
            "--run-id sh6-40-mini --mini-train-queries 512 "
            "--shadow-queries 256 --max-steps 0"
        ),
        5,
        True,
        ["data", "out-index", "out-lexical"],
        None,
    ),
    "d2-grouped-mini": (
        "ir",
        (
            "d2-grouped-mini --config configs/production.yaml "
            "--input-root artifacts/d2_inputs --run-id grouped-objective-mini"
        ),
        5,
        True,
        ["d1-c-v40"],
        None,
    ),
    "d1-pool80-score": (
        "ir",
        (
            "d1-pool80-score --config configs/production.yaml "
            "--run-id pool80-score --candidate-k 80"
        ),
        4,
        True,
        ["data", "out-index", "out-lexical", "d1-v36"],
        None,
    ),
    
    "audit-ir-dev": (
        # Re-audit dev 500 dưới ĐÚNG pipeline production (adapter full-v3,
        # LTR gỡ 16/09) — bản đồ miss còn lại (outside / rank_6_20 /
        # rank_21_40) để quyết định lever kế tiếp. Config production dùng chung.
        "ir",
        (
            "audit --config configs/production.yaml "
            "--questions data/legalir/dev_500.json "
            "--output artifacts/audit_ltr "
            "--sample-non-gold 30 --sample-gold-chunks 50"
        ),
        3,
        True,
        ["data", "out-index", "out-lexical", "out-reranker-v5"],
        None,
    ),
    "migrate-datasets": (
        # CPU kernel — không tốn quota GPU. Env MIGRATE_SOURCE_USERNAME/TOKEN
        # (acc nguồn) đặt trong .env local; env_vars_block() tự nhúng sang kernel.
        "ir",
        "migrate-datasets",
        3,
        False,
        [],
        None,
    ),
    # --- Isolated V5-full → grouped-BCE/LCE → D1-C LCE experiment (no overwrite) ---
    "freeze-v5-retrieval": (
        "ir",
        (
            "v5-freeze retrieval --config configs/exp_d2_full_d1c_lce.yaml "
            "--out-dir artifacts/experiments/d2_full_d1c_lce/run_kaggle/retrieval"
        ),
        2,
        False,
        ["data", "out-candidates"],
        "exp-v5f-retrieval",
    ),
    "mine-v5f": (
        "ir",
        (
            "v5-freeze mine-v5 --config configs/exp_d2_full_d1c_lce.yaml "
            "--out-dir artifacts/experiments/d2_full_d1c_lce/run_kaggle/v5_pairs"
        ),
        4,
        False,
        ["data", "out-index", "out-lexical", "exp-v5f-retrieval"],
        "exp-v5f-pairs",
    ),
    "train-full-bce": (
        "ir",
        (
            "train-full-grouped --config configs/exp_d2_full_d1c_lce.yaml "
            "--pairs artifacts/experiments/d2_full_d1c_lce/run_kaggle/v5_pairs/frozen_train_manifest.jsonl "
            "--output artifacts/experiments/d2_full_d1c_lce/run_kaggle/grouped_bce_v5 "
            "--manifest artifacts/experiments/d2_full_d1c_lce/run_kaggle/grouped_bce_v5/training_manifest.json "
            "--mode grouped_bce"
        ),
        10,
        True,
        ["data", "exp-v5f-pairs"],
        "exp-full-bce",
    ),
    "train-full-lce": (
        "ir",
        (
            "train-full-grouped --config configs/exp_d2_full_d1c_lce.yaml "
            "--pairs artifacts/experiments/d2_full_d1c_lce/run_kaggle/v5_pairs/frozen_train_manifest.jsonl "
            "--output artifacts/experiments/d2_full_d1c_lce/run_kaggle/grouped_lce_v5 "
            "--manifest artifacts/experiments/d2_full_d1c_lce/run_kaggle/grouped_lce_v5/training_manifest.json "
            "--mode grouped_lce"
        ),
        10,
        True,
        ["data", "exp-v5f-pairs"],
        "exp-full-lce",
    ),
    "mine-d1c-full": (
        "ir",
        (
            "mine-d1c-stream --config configs/exp_d2_full_d1c_lce.yaml "
            "--frozen-candidates artifacts/experiments/d2_full_d1c_lce/run_kaggle/retrieval/train_candidates/candidates.jsonl "
            "--incumbent artifacts/experiments/d2_full_d1c_lce/run_kaggle/grouped_lce_v5/final "
            "--out artifacts/experiments/d2_full_d1c_lce/run_kaggle/d1c_lce_incumbent/selected_pairs.jsonl "
            "--manifest-dir artifacts/experiments/d2_full_d1c_lce/run_kaggle/d1c_lce_incumbent "
            "--parallel 2"
        ),
        10,
        True,
        ["data", "out-index", "out-lexical", "exp-full-lce", "exp-v5f-retrieval"],
        "exp-d1c-lce",
    ),
    # Smoke test độc lập cho mine-d1c-stream hardened (497 queries, model thật,
    # batch production). Output riêng, KHÔNG push dataset production, KHÔNG
    # vào chain — chạy tay `run mine-d1c-mini` sau khi push `exp-d1c-mini`.
    "mine-d1c-mini": (
        "ir",
        (
            "mine-d1c-stream --config configs/exp_d2_full_d1c_lce.yaml "
            "--frozen-candidates artifacts/experiments/d2_full_d1c_lce/run_kaggle/smoke_d1c_497/candidates_mini497.jsonl "
            "--incumbent artifacts/experiments/d2_full_d1c_lce/run_kaggle/grouped_lce_v5/final "
            "--out artifacts/experiments/d2_full_d1c_lce/smoke_d1c_497/selected_pairs.jsonl "
            "--manifest-dir artifacts/experiments/d2_full_d1c_lce/smoke_d1c_497 "
            "--parallel 2"
        ),
        10,
        True,
        ["data", "out-index", "out-lexical", "exp-full-lce", "exp-d1c-mini"],
        None,
    ),
    # Bounded multi-part smoke: chính frozen mini 497 queries, ép rotation bằng
    # part_size 120 (249→120+120+9 / 248→120+120+8, 6 parts) để kiểm nghiệm
    # multi-part integration. Mọi thứ khác giữ nguyên mini-run (incumbent,
    # policy, seed, fusion, batch 64). Output riêng, KHÔNG push, KHÔNG vào chain.
    # Full-run sau này quay lại part_size 500 (default production).
    "mine-d1c-multipart-smoke": (
        "ir",
        (
            "mine-d1c-stream --config configs/exp_d2_full_d1c_lce.yaml "
            "--frozen-candidates artifacts/experiments/d2_full_d1c_lce/run_kaggle/smoke_d1c_497/candidates_mini497.jsonl "
            "--incumbent artifacts/experiments/d2_full_d1c_lce/run_kaggle/grouped_lce_v5/final "
            "--out artifacts/experiments/d2_full_d1c_lce/smoke_d1c_497_multipart_120/selected_pairs.jsonl "
            "--manifest-dir artifacts/experiments/d2_full_d1c_lce/smoke_d1c_497_multipart_120 "
            "--parallel 2 "
            "--part-size-queries 120"
        ),
        10,
        True,
        ["data", "out-index", "out-lexical", "exp-full-lce", "exp-d1c-mini"],
        None,
    ),
    "train-full-d1c": (
        "ir",
        (
            "train-full-grouped --config configs/exp_d2_full_d1c_lce.yaml "
            "--pairs artifacts/experiments/d2_full_d1c_lce/run_kaggle/d1c_lce_incumbent/selected_pairs.jsonl "
            "--output artifacts/experiments/d2_full_d1c_lce/run_kaggle/grouped_lce_d1c "
            "--manifest artifacts/experiments/d2_full_d1c_lce/run_kaggle/grouped_lce_d1c/training_manifest.json "
            "--mode grouped_lce"
        ),
        10,
        True,
        ["data", "exp-d1c-lce"],
        "exp-full-d1c",
    ),
    "eval-full-compare": (
        "ir",
        (
            "eval-full-compare --config configs/exp_d2_full_d1c_lce.yaml "
            "--run-dir artifacts/experiments/d2_full_d1c_lce/run_kaggle"
        ),
        4,
        True,
        ["data", "exp-v5f-retrieval", "exp-full-bce", "exp-full-lce", "exp-full-d1c"],
        None,
    ),
    # Eval lẻ từng checkpoint trên cùng frozen dev500 (chạy tay `run <step>`
    # lần lượt, không qua chain). Dùng đúng eval_frozen + file compare_full
    # mong đợi để sau này chỉ việc thêm eval_d1c.json.
    "eval-full-bce": (
        "ir",
        (
            "eval-frozen --config configs/exp_d2_full_d1c_lce.yaml "
            "--candidates artifacts/experiments/d2_full_d1c_lce/run_kaggle/retrieval/dev500_candidates/candidates.jsonl "
            "--out artifacts/experiments/d2_full_d1c_lce/run_kaggle/comparison/eval_bce.json "
            "--override reranker.model_path=artifacts/experiments/d2_full_d1c_lce/run_kaggle/grouped_bce_v5/final"
        ),
        4,
        True,
        ["data", "exp-v5f-retrieval", "exp-full-bce"],
        None,
    ),
    "eval-full-lce": (
        "ir",
        (
            "eval-frozen --config configs/exp_d2_full_d1c_lce.yaml "
            "--candidates artifacts/experiments/d2_full_d1c_lce/run_kaggle/retrieval/dev500_candidates/candidates.jsonl "
            "--out artifacts/experiments/d2_full_d1c_lce/run_kaggle/comparison/eval_lce.json "
            "--override reranker.model_path=artifacts/experiments/d2_full_d1c_lce/run_kaggle/grouped_lce_v5/final"
        ),
        4,
        True,
        ["data", "exp-v5f-retrieval", "exp-full-lce"],
        None,
    ),
}

# Vong doi tung step: chain = run-chain chay (best end-to-end hien tai);
# chain-v6 = track thi nghiem duy nhat; qa = Task 2; diagnostic = chay tay.
# Track chet (lambda/st/vn/no-rerank) da xoa 19/09 — muon chay lai moi tu history.
STEP_GROUPS: dict[str, str] = {
    "index-lexical": "chain",
    "index-dense": "chain",
    "retrieve-candidates": "chain",
    "mine-pairs-v5": "chain",
    "train-reranker-v5": "chain",
    "eval-v5": "chain",
    "predict-private": "chain",
    # v6 full-neg (KHÔNG cap): mine giữ hết pos + 15 neg (hardest-hybrid) →
    # train multi-pos full (~120k pairs, ~4h) → eval gate ≥ 0.9457.
    "mine-pairs-v6": "chain-v6",
    "train-reranker-v6": "chain-v6",
    "eval-v6": "chain-v6",
    "predict-v6": "chain-v6",
    "train-lce-base": "experiment",
    "mine-d1c": "experiment",
    "train-lce-d1c": "experiment",
    "eval-lce-d1c": "experiment",
    "dump-lce-d1c": "experiment",
    "train-ltr-lce-d1c": "experiment",
    "predict-lce-d1c": "experiment",
    "predict-lce-d1c-ltr": "experiment",
    "freeze-v5-retrieval": "experiment-v5full",
    "mine-v5f": "experiment-v5full",
    "train-full-bce": "experiment-v5full",
    "train-full-lce": "experiment-v5full",
    "mine-d1c-full": "experiment-v5full",
    "mine-d1c-mini": "diagnostic",
    "mine-d1c-multipart-smoke": "diagnostic",
    "train-full-d1c": "experiment-v5full",
    "eval-full-compare": "experiment-v5full",
    "eval-full-bce": "experiment-v5full",
    "eval-full-lce": "experiment-v5full",
    "prepare-sft": "qa",
    "train-generator": "qa",
    "predict-qa": "qa",
    # Track v3 ve diagnostic (giu code reproduce baseline cu, khong chay dinh ky).
    "mine-pairs-v3": "diagnostic",
    "train-reranker": "diagnostic",
    "dump": "diagnostic",
    "eval": "diagnostic",
    "predict": "diagnostic",
    "score-zeroshot": "diagnostic",
    "d1-mini-train": "diagnostic",
    "d1-semihard-mini": "diagnostic",
    "d2-grouped-mini": "diagnostic",
    "d1-pool80-score": "diagnostic",
    "audit-ir-dev": "diagnostic",
    "migrate-datasets": "diagnostic",
}

CHAINS: dict[str, list[str]] = {
    "chain": [
        "index-lexical",
        "index-dense",
        "retrieve-candidates",
        "mine-pairs-v5",
        "train-reranker-v5",
        "eval-v5",
        "predict-private",
    ],
    "chain-v6": [
        "mine-pairs-v6",
        "train-reranker-v6",
        "eval-v6",
        "predict-v6",
    ],
    "chain-lce-d1c": [
        "index-lexical",
        "index-dense",
        "retrieve-candidates",
        "mine-pairs-v6",
        "train-lce-base",
        "mine-d1c",
        "train-lce-d1c",
        "eval-lce-d1c",
        "predict-lce-d1c",
    ],
    "chain-lce-d1c-ltr": [
        "index-lexical",
        "index-dense",
        "retrieve-candidates",
        "mine-pairs-v6",
        "train-lce-base",
        "mine-d1c",
        "train-lce-d1c",
        "eval-lce-d1c",
        "dump-lce-d1c",
        "train-ltr-lce-d1c",
        "predict-lce-d1c-ltr",
    ],
    "chain-v5full-d1c": [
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
    ],
    # Alias theo tên gọi thử nghiệm V5-LCE-D1C (cùng stages với chain-v5full-d1c).
    "chain-v5-lce-d1c": [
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
    ],
    "d1-v2": ["index-lexical", "index-dense", "d1-mini-train"],
    "d1-semihard": ["index-lexical", "index-dense", "d1-semihard-mini"],
    "d2-grouped": ["d2-grouped-mini"],
}
CHAIN = CHAINS["chain"]
D1_CHAIN = CHAINS["d1-v2"]
D1_SEMIHARD_CHAIN = CHAINS["d1-semihard"]
D2_CHAIN = CHAINS["d2-grouped"]


def chain_steps(name: str = "chain") -> list[str]:
    """Steps của 1 chain theo tên group (mặc định chain chính)."""
    steps = CHAINS.get(name, [])
    if not steps:
        known = sorted(CHAINS)
        die(f"Chain '{name}' không tồn tại (có: {', '.join(known)})")
    return steps

# name → (slug, [thư mục nguồn local]) — nguồn được copy vào staging khi push.
def _lexical_caches() -> list[Path]:
    """Cache TF-IDF full corpus cho out-lexical — resolve bằng glob thay vì
    hardcode fingerprint (corpus đổi → fingerprint đổi). Chọn file LỚN NHẤT:
    cache production (~1.5GB) phân biệt rõ với cache smoke/subset (~33MB).
    Mirror: kaggle_runtime._lexical_cache_sources (kernel push cùng nội dung)."""
    caches = (ROOT / "artifacts" / "dense_cache").glob("lexical_*.joblib")
    ordered = sorted(caches, key=lambda path: path.stat().st_size, reverse=True)
    return ordered[:1]


DATASETS: dict[str, tuple[str, list[Path]]] = {
    "data": ("legalir-data", [ROOT / "data" / "legalir", ROOT / "data" / "legalqa"]),
    # Nguồn local = vị trí THẬT của artifact sau pull (trước đây trỏ data/out/*
    # đã bị dọn → push-dataset stage dataset rỗng). Layout khớp kernel push:
    # out-index (dense_cache + index), out-reranker (models/reranker-lora*).
    "out-index": (
        "legalir-out-index",
        [ROOT / "artifacts" / "dense_cache"],
    ),
    "out-pairs-v3": (
        "legalir-out-pairs-v3",
        [ROOT / "artifacts" / "training_pairs_v3.jsonl"],
    ),
    "out-reranker": ("legalir-out-reranker", [ROOT / "artifacts" / "models"]),
    # Mine v5 (inference-window): pairs v5 + adapter v5 — subdir riêng.
    "out-pairs-v5": (
        "legalir-out-pairs-v5",
        [ROOT / "artifacts" / "training_pairs_v5.jsonl"],
    ),
    "out-reranker-v5": (
        "legalir-out-reranker-v5",
        [ROOT / "artifacts" / "models" / "reranker-v5"],
    ),
    # v6 full-neg: pairs + adapter riêng như v5.
    "out-pairs-v6": (
        "legalir-out-pairs-v6",
        [ROOT / "artifacts" / "training_pairs_v6.jsonl"],
    ),
    "out-reranker-v6": (
        "legalir-out-reranker-v6",
        [ROOT / "artifacts" / "models" / "reranker-v6"],
    ),
    "out-reranker-lce-base": (
        "legalir-out-reranker-lce-base",
        [ROOT / "artifacts" / "models" / "reranker-lce-base"],
    ),
    "out-pairs-d1c": (
        "legalir-out-pairs-d1c",
        [
            ROOT / "artifacts" / "training_pairs_d1c.jsonl",
            ROOT / "artifacts" / "d1c_self_mining",
        ],
    ),
    "out-reranker-lce-d1c": (
        "legalir-out-reranker-lce-d1c",
        [ROOT / "artifacts" / "models" / "reranker-lce-d1c"],
    ),
    "out-rankings-lce-d1c": (
        "legalir-out-rankings-lce-d1c",
        [
            ROOT / "artifacts" / "rankings_dev_full.json",
            ROOT / "artifacts" / "ltr_rerank_cross_fullv3.txt",
            ROOT / "artifacts" / "ltr_oof_orders.json",
        ],
    ),
    "out-qa-generator": ("legalir-out-qa-generator", [ROOT / "artifacts" / "models"]),
    "out-lexical": ("legalir-out-lexical", _lexical_caches()),
    "out-candidates": (
        "legalir-out-candidates",
        [ROOT / "artifacts" / "candidates_top40.jsonl"],
    ),
    "out-scores": (
        "legalir-out-scores",
        [ROOT / "artifacts" / "reranker_scores.jsonl"],
    ),
    "d1-v36": (
        "legalir-d1-v36-calibration",
        [
            ROOT / "artifacts" / "challengers" / "d1-local-20260917-kaggle-mini"
            / "models" / "d0-local-smoke-incumbent",
            ROOT / "artifacts" / "challengers" / "d1-local-20260917-kaggle-mini"
            / "training_pairs_d0.jsonl",
            ROOT / "artifacts" / "challengers" / "d1-local-20260917-kaggle-mini"
            / "run_manifest.json",
            ROOT / "artifacts" / "challengers"
            / "d1-v2-rc-safeband-20260917-human-adjudicated-grid-20260918"
            / "risk_model.json",
            ROOT / "artifacts" / "challengers"
            / "d1-v2-rc-safeband-20260917-human-adjudicated-grid-20260918"
            / "threshold_grid.json",
            ROOT / "artifacts" / "challengers"
            / "d1-v2-rc-safeband-20260917-human-adjudicated-grid-20260918"
            / "calibration_adjudications.jsonl",
        ],
    ),
    "d1-c-v40": (
        "legalir-d1-c-v40-frozen",
        [
            ROOT / "artifacts" / "challengers"
            / "d1-c-semihard-6-40-20260918-sh6-40-mini" / name
            for name in (
                "training_pairs_d1.jsonl",
                "candidate_manifest_shadow.json",
                "scored_manifest_shadow_d1.json",
                "local_metrics.json",
                "run_manifest.json",
            )
        ],
    ),
    "exp-v5f-retrieval": (
        "legalir-exp-v5f-retrieval",
        [ROOT / "artifacts" / "experiments" / "d2_full_d1c_lce" / "run_kaggle" / "retrieval"],
    ),
    "exp-v5f-pairs": (
        "legalir-exp-v5f-pairs",
        [ROOT / "artifacts" / "experiments" / "d2_full_d1c_lce" / "run_kaggle" / "v5_pairs"],
    ),
    "exp-full-bce": (
        "legalir-exp-full-bce",
        [ROOT / "artifacts" / "experiments" / "d2_full_d1c_lce" / "run_kaggle" / "grouped_bce_v5"],
    ),
    "exp-full-lce": (
        "legalir-exp-full-lce",
        [ROOT / "artifacts" / "experiments" / "d2_full_d1c_lce" / "run_kaggle" / "grouped_lce_v5"],
    ),
    "exp-d1c-lce": (
        "legalir-exp-d1c-lce",
        [ROOT / "artifacts" / "experiments" / "d2_full_d1c_lce" / "run_kaggle" / "d1c_lce_incumbent"],
    ),
    "exp-d1c-mini": (
        "legalir-exp-d1c-mini",
        [ROOT / "artifacts" / "experiments" / "d2_full_d1c_lce" / "smoke_d1c_497"],
    ),
    "exp-full-d1c": (
        "legalir-exp-full-d1c",
        [ROOT / "artifacts" / "experiments" / "d2_full_d1c_lce" / "run_kaggle" / "grouped_lce_d1c"],
    ),
}


# Title chuẩn theo dataset — mirror kaggle_runtime.push_dataset (fix 14/09:
# local push trước đây title generic `LegalIR {name}`, lệch titles kernel).
# Guard 6-50 ký tự fail-sớm ở local thay vì server reject.
DATASET_TITLES: dict[str, str] = {
    "out-index": "LegalIR out-index (dense)",
    "out-pairs-v3": "LegalIR reranker training pairs v3",
    "out-reranker": "LegalIR reranker full-v3 (LoRA)",
    "out-pairs-v5": "LegalIR pairs v5 (inference-window)",
    "out-reranker-v5": "LegalIR reranker v5 (LoRA)",
    "out-pairs-v6": "LegalIR pairs v6 (full-neg)",
    "out-reranker-v6": "LegalIR reranker v6 (LoRA)",
    "out-reranker-lce-base": "LegalIR grouped LCE base reranker",
    "out-pairs-d1c": "LegalIR D1-C self-mined pairs",
    "out-reranker-lce-d1c": "LegalIR grouped LCE D1-C reranker",
    "out-rankings-lce-d1c": "LegalIR LCE D1-C rankings and LTR",
    "out-qa-generator": "LegalIR QA generator (LoRA Qwen3-1.7B)",
    "out-lexical": "LegalIR lexical cache",
    "out-candidates": "LegalIR candidates top-40",
    "out-scores": "LegalIR reranker zero-shot scores",
    "d1-v36": "LegalIR D1 v36 frozen calibration inputs",
    "d1-c-v40": "LegalIR D1-C v40 frozen D2 inputs",
    "exp-v5f-retrieval": "LegalIR exp V5F retrieval freeze",
    "exp-v5f-pairs": "LegalIR exp V5F frozen pairs",
    "exp-full-bce": "LegalIR exp full grouped BCE",
    "exp-full-lce": "LegalIR exp full grouped LCE",
    "exp-d1c-lce": "LegalIR exp D1-C LCE pairs",
    "exp-d1c-mini": "LegalIR exp D1-C mini 497",
    "exp-full-d1c": "LegalIR exp full LCE D1-C",
}

LOCAL_ADAPTER_DATASETS: dict[str, str] = {
    "out-reranker-v5": "reranker-v5",
    "out-reranker-v6": "reranker-v6",
    "out-reranker-lce-base": "reranker-lce-base",
    "out-reranker-lce-d1c": "reranker-lce-d1c",
}


# File sản phẩm bắt buộc theo step — finish_run assert sau pull để lỗi kiểu
# v14 (kernel exit 0 nhưng thiếu model do _MOUNT_SKIP) không lọt qua âm thầm.
# Adapter LoRA là thư mục — khóa bằng adapter_config.json (is_file) thay vì dir.
REQUIRED_OUTPUTS: dict[str, tuple[str, ...]] = {
    "mine-pairs-v3": ("artifacts/training_pairs_v3.jsonl",),
    "mine-pairs-v5": ("artifacts/training_pairs_v5.jsonl",),
    "mine-pairs-v6": ("artifacts/training_pairs_v6.jsonl",),
    "train-lce-base": (
        "artifacts/models/reranker-lce-base/adapter_config.json",
        "artifacts/lce_base_train_manifest.json",
    ),
    "mine-d1c": (
        "artifacts/training_pairs_d1c.jsonl",
        "artifacts/d1c_self_mining/run_manifest.json",
    ),
    "train-lce-d1c": (
        "artifacts/models/reranker-lce-d1c/adapter_config.json",
        "artifacts/lce_d1c_train_manifest.json",
    ),
    "eval-lce-d1c": ("artifacts/eval_report_lce_d1c.json",),
    "dump-lce-d1c": ("artifacts/rankings_dev_full.json",),
    "train-ltr-lce-d1c": ("artifacts/ltr_rerank_cross_fullv3.txt",),
    "train-reranker": ("artifacts/models/reranker-lora/adapter_config.json",),
    "dump": ("artifacts/rankings_dev_full.json",),
    "freeze-v5-retrieval": (
        "artifacts/experiments/d2_full_d1c_lce/run_kaggle/retrieval/retrieval_config.json",
        "artifacts/experiments/d2_full_d1c_lce/run_kaggle/retrieval/train_candidates/candidates.jsonl",
        "artifacts/experiments/d2_full_d1c_lce/run_kaggle/retrieval/dev500_candidates/candidates.jsonl",
    ),
    "mine-v5f": (
        "artifacts/experiments/d2_full_d1c_lce/run_kaggle/v5_pairs/dataset_manifest.json",
        "artifacts/experiments/d2_full_d1c_lce/run_kaggle/v5_pairs/frozen_train_manifest.jsonl",
    ),
    "train-full-bce": (
        "artifacts/experiments/d2_full_d1c_lce/run_kaggle/grouped_bce_v5/checkpoint_manifest.json",
        "artifacts/experiments/d2_full_d1c_lce/run_kaggle/grouped_bce_v5/final/adapter_config.json",
    ),
    "train-full-lce": (
        "artifacts/experiments/d2_full_d1c_lce/run_kaggle/grouped_lce_v5/checkpoint_manifest.json",
        "artifacts/experiments/d2_full_d1c_lce/run_kaggle/grouped_lce_v5/final/adapter_config.json",
    ),
    "mine-d1c-full": (
        "artifacts/experiments/d2_full_d1c_lce/run_kaggle/d1c_lce_incumbent/run_manifest.json",
        "artifacts/experiments/d2_full_d1c_lce/run_kaggle/d1c_lce_incumbent/selected_pairs.jsonl",
    ),
    "mine-d1c-mini": (
        "artifacts/experiments/d2_full_d1c_lce/smoke_d1c_497/run_manifest.json",
        "artifacts/experiments/d2_full_d1c_lce/smoke_d1c_497/selected_pairs.jsonl",
    ),
    "mine-d1c-multipart-smoke": (
        "artifacts/experiments/d2_full_d1c_lce/smoke_d1c_497_multipart_120/run_manifest.json",
        "artifacts/experiments/d2_full_d1c_lce/smoke_d1c_497_multipart_120/selected_pairs.jsonl",
    ),
    "train-full-d1c": (
        "artifacts/experiments/d2_full_d1c_lce/run_kaggle/grouped_lce_d1c/checkpoint_manifest.json",
        "artifacts/experiments/d2_full_d1c_lce/run_kaggle/grouped_lce_d1c/final/adapter_config.json",
    ),
    "eval-full-compare": (
        "artifacts/experiments/d2_full_d1c_lce/run_kaggle/comparison/paired_metrics.json",
    ),
    "eval-full-bce": (
        "artifacts/experiments/d2_full_d1c_lce/run_kaggle/comparison/eval_bce.json",
    ),
    "eval-full-lce": (
        "artifacts/experiments/d2_full_d1c_lce/run_kaggle/comparison/eval_lce.json",
    ),

    "retrieve-candidates": ("artifacts/candidates_top40.jsonl",),
    "score-zeroshot": ("artifacts/reranker_scores.jsonl",),
    "audit-ir-dev": ("artifacts/audit_ltr/report.json",),
    "d1-mini-train": (
        "artifacts/challengers/d1-v2-rc-safeband-20260917-v2-rc-safeband-mini/run_manifest.json",
    ),
    "d1-semihard-mini": (
        "artifacts/challengers/d1-c-semihard-6-40-20260918-sh6-40-mini/run_manifest.json",
    ),
    "d2-grouped-mini": (
        "artifacts/challengers/d2-grouped-lce-20260918-grouped-objective-mini/run_manifest.json",
    ),
    "d1-pool80-score": (
        "artifacts/challengers/d1-v3-pool80-score-20260918-pool80-score/run_manifest.json",
    ),
}


def die(message: str) -> None:
    logger.error(message)
    sys.exit(1)


def load_env() -> dict[str, str]:
    env: dict[str, str] = {}
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            env[key.strip()] = value.strip().strip('"').strip("'")
    return env


def _username_from_token(token: str) -> str:
    """Kaggle token mới dạng JWT — payload base64 chứa user info."""
    if not token.startswith("eyJ") or "." not in token:
        return ""
    try:
        payload_part = token.split(".")[1]
        payload_part += "=" * (-len(payload_part) % 4)
        payload = json.loads(base64.urlsafe_b64decode(payload_part))
    except (ValueError, IndexError):
        return ""
    if not isinstance(payload, dict):
        return ""
    for key in ("userName", "user_name", "username", "nickname", "preferred_username", "name"):
        value = payload.get(key)
        if isinstance(value, str) and value and "@" not in value:
            return value
    return ""


def _username_from_mine() -> str:
    """`datasets/kernels list --mine` trả ref `user/slug` → suy ra username.

    Chỉ hoạt động khi account đã có ít nhất 1 dataset/kernel."""
    for args in (
        ("datasets", "list", "--mine", "--format", "json"),
        ("kernels", "list", "--mine", "--format", "json"),
    ):
        result = kaggle(*args, check=False)
        if result.returncode != 0 or not result.stdout.strip():
            continue
        try:
            items = json.loads(result.stdout)
        except ValueError:
            continue
        if isinstance(items, dict):
            items = items.get("results") or []
        for item in items or []:
            ref = item.get("ref") if isinstance(item, dict) else None
            if isinstance(ref, str) and "/" in ref:
                return ref.split("/", 1)[0]
    return ""


_USERNAME_CACHE: str | None = None


def username() -> str:
    global _USERNAME_CACHE
    if _USERNAME_CACHE:
        return _USERNAME_CACHE
    env = load_env()
    user = env.get("KAGGLE_USERNAME") or os.environ.get("KAGGLE_USERNAME", "")
    if not user:
        token = env.get("KAGGLE_API_TOKEN") or os.environ.get("KAGGLE_API_TOKEN", "")
        user = _username_from_token(token) or _username_from_mine()
    if not user:
        die(
            "Không suy ra được Kaggle username từ token — đặt KAGGLE_USERNAME "
            "vào .env (tạo token ở kaggle.com/settings)"
        )
    _USERNAME_CACHE = user
    return user


def kaggle_env() -> dict[str, str]:
    """Env cho mọi subprocess kaggle — PYTHONIOENCODING chặn UnicodeEncodeError
    (child process in ra pipe với encoding mặc định cp1252 trên Windows)."""
    env = os.environ.copy()
    env.update(load_env())
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return env


def kaggle(
    *args: str, check: bool = True, capture: bool = True, timeout: int = 120
) -> subprocess.CompletedProcess[str]:
    kaggle_python = os.environ.get("LEGALIR_KAGGLE_PYTHON", "").strip()
    command = (
        [kaggle_python, "-m", "kaggle.cli", *args]
        if kaggle_python
        else ["kaggle", *args]
    )
    try:
        result = subprocess.run(
            command,
            env=kaggle_env(),
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=capture,
            check=False,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        die(f"`kaggle {args[0]}` timeout sau {timeout}s — mạng/Kaggle chập chờn, chạy lại lệnh")
    if check and result.returncode != 0:
        detail = ((result.stderr or "") + (result.stdout or "")).strip()
        if "not found" in detail.lower() or "Key" in detail:
            detail += (
                " — kiểm tra KAGGLE_USERNAME/KAGGLE_API_TOKEN trong .env "
                "(tạo token ở kaggle.com/settings → API → Create New Token)"
            )
        die(f"`kaggle {args[0]}` thất bại: {detail or f'exit {result.returncode}'}")
    return result


# ---------------------------------------------------------------------------
# Pack + generate
# ---------------------------------------------------------------------------


_PACK_SOURCE_CACHE: str | None = None
_PACK_SOURCE_MTIME: float = 0.0

_KEEP_TOPS = {"src", "configs", "scripts", "data", "pyproject.toml", "README.md"}
_EXCLUDE_DIRS = {
    ".venv",
    ".uv-cache",
    ".cache",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
    "kaggle",
}


def _source_files() -> list[Path]:
    """Mọi file thuộc bundle kernel, đã sort theo posix path (deterministic).

    Prune sớm thư mục loại trừ trong lúc walk — `ROOT.rglob("*")` quét cả
    `.venv` (GBs, chục nghìn file) mỗi lần pack/mtime-check.
    Tập file trả về đồng nhất với `_is_source_file` (vẫn là filter cuối).
    """
    collected: list[Path] = []
    stack = [ROOT]
    while stack:
        current = stack.pop()
        try:
            entries = sorted(current.iterdir(), key=lambda p: p.name)
        except OSError:
            continue
        for entry in entries:
            if entry.is_dir() and not entry.is_symlink():
                if entry.name in _EXCLUDE_DIRS:
                    continue
                stack.append(entry)
            elif _is_source_file(entry):
                collected.append(entry)
    return sorted(collected, key=lambda p: p.relative_to(ROOT).as_posix())


def _collect_source_mtime() -> float:
    """Trả về mtime lớn nhất của source files. 0.0 nếu không có file nào."""
    latest = 0.0
    for path in _source_files():
        try:
            latest = max(latest, path.stat().st_mtime)
        except OSError:
            continue
    return latest


def _is_source_file(path: Path) -> bool:
    """Kiểm tra path có phải source file cần pack không."""
    if not path.is_file():
        return False
    parts = path.relative_to(ROOT).parts
    if any(part in _EXCLUDE_DIRS for part in parts):
        return False
    if parts[0] == "data":
        return len(parts) >= 2 and parts[1] == "sample"
    return parts[0] in _KEEP_TOPS


def pack_source() -> str:
    """Zip source → gzip → base64. Cache nếu source không đổi."""
    global _PACK_SOURCE_CACHE, _PACK_SOURCE_MTIME
    # Check cache: nếu chưa có hoặc source đổi → rebuild
    if _PACK_SOURCE_CACHE is not None:
        latest_mtime = _collect_source_mtime()
        if latest_mtime <= _PACK_SOURCE_MTIME or latest_mtime == 0:
            return _PACK_SOURCE_CACHE
    buffer = io.BytesIO()
    # compresslevel=9 + gzip mtime=0: decoder-transparent (kernel giải bằng
    # gzip/zipfile chuẩn), thu payload text và cho artifact byte-ổn định
    # giữa các lần pack (tiện hash/version). Thứ tự file đã sort.
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in _source_files():
            archive.write(path, path.relative_to(ROOT).as_posix())
    result = base64.b64encode(
        gzip.compress(buffer.getvalue(), compresslevel=9, mtime=0)
    ).decode("ascii")
    _PACK_SOURCE_CACHE = result
    _PACK_SOURCE_MTIME = _collect_source_mtime()
    return result


CHAIN_STEPS_ENV = "LEGALIR_CHAIN_STEPS"
CHAIN_INDEX_ENV = "LEGALIR_CHAIN_INDEX"


def env_vars_block(extra: list[tuple[str, str]] | None = None) -> str:
    """Toàn bộ env từ .env cho kernel (gồm KAGGLE_* để kernel push dataset)."""
    pairs = [(key, value) for key, value in load_env().items() if value]
    pairs.extend(extra or [])
    return json.dumps(pairs)


def chain_env_extra(chain_steps: list[str] | None, chain_index: int | None) -> list[tuple[str, str]]:
    """Chain info nhúng qua ENV_VARS — kernel con đọc để push tiếp."""
    if not chain_steps or chain_index is None:
        return []
    return [(CHAIN_STEPS_ENV, json.dumps(chain_steps)), (CHAIN_INDEX_ENV, str(chain_index))]


def render_script(
    module: str,
    args: str,
    mounts: list[str],
    push_datasets: list[str] | None,
    chain_steps: list[str] | None = None,
    chain_index: int | None = None,
) -> str:
    source = RUNTIME.read_text(encoding="utf-8")
    replacements = {
        "__B64_ZIP__": json.dumps(pack_source()),
        "__MODULE__": json.dumps(module),
        "__ARGS__": json.dumps(args.split()),
        "__MOUNTS__": json.dumps(mounts),
        "__ENV_VARS__": env_vars_block(chain_env_extra(chain_steps, chain_index)),
        "__PUSH_DATASETS__": json.dumps(push_datasets or []),
    }
    for placeholder, value in replacements.items():
        if placeholder not in source:
            die(f"Thiếu placeholder {placeholder} trong {RUNTIME.name}")
        # Fail-fast đúng 1 occurrence: replace-all từng nhúng payload 512KB
        # 2 lần vì docstring nhắc lại __B64_ZIP__ (22/09: staged 1.070.927
        # bytes > giới hạn Kaggle → SaveKernel HTTP 400).
        if source.count(placeholder) != 1:
            die(
                f"Placeholder {placeholder} xuất hiện "
                f"{source.count(placeholder)} lần trong {RUNTIME.name} "
                f"(cần đúng 1) — xóa mọi đề cập trong comment/docstring trước"
            )
        source = source.replace(placeholder, value)
    return source


def write_metadata(use_gpu: bool, mounts: list[str]) -> None:
    dataset_sources = [f"{username()}/{DATASETS[name][0]}" for name in mounts]
    metadata = {
        "id": f"{username()}/{KERNEL_SLUG_NAME}",
        "title": "LegalIR Runner",
        "code_file": "kaggle_run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": use_gpu,
        "enable_internet": True,
        "machine_shape": GPU if use_gpu else "",
        "dataset_sources": dataset_sources,
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (KERNEL_DIR / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


def staged_kernel_size() -> int:
    """Tổng bytes mọi file trong KERNEL_DIR — đúng cái `kaggle kernels push` upload."""
    return sum(path.stat().st_size for path in KERNEL_DIR.rglob("*") if path.is_file())


def check_kernel_size() -> int:
    """Preflight kích thước source trước khi gọi Kaggle API.

    Trả về tổng bytes staged. Vượt KERNEL_SOURCE_LIMIT_BYTES thì die loud
    (thay vì nhận HTTP 400 mù mờ từ SaveKernel); vượt WARN thì warning.
    """
    size = staged_kernel_size()
    if size > KERNEL_SOURCE_LIMIT_BYTES:
        die(
            f"Kernel source {size:,} bytes vượt giới hạn Kaggle "
            f"{KERNEL_SOURCE_LIMIT_BYTES:,} bytes — push sẽ rớt SaveKernel "
            f"HTTP 400. Nguyên nhân thường: payload nhúng trùng "
            f"(placeholder xuất hiện >1 lần trong kaggle_runtime.py) hoặc "
            f"source phình. Kiểm tra: đếm occurrence placeholder, audit "
            f"pack_source (zip→gzip→base64), tách bớt file khỏi bundle."
        )
    if size > KERNEL_SOURCE_WARN_BYTES:
        logger.warning(
            "Kernel source %s bytes vượt ngưỡng cảnh báo %s bytes (giới hạn %s)",
            f"{size:,}",
            f"{KERNEL_SOURCE_WARN_BYTES:,}",
            f"{KERNEL_SOURCE_LIMIT_BYTES:,}",
        )
    else:
        logger.info(
            "Kernel source %s bytes (giới hạn %s)",
            f"{size:,}",
            f"{KERNEL_SOURCE_LIMIT_BYTES:,}",
        )
    return size


def push_kernel(
    module: str,
    args: str,
    use_gpu: bool,
    mounts: list[str],
    push_datasets: list[str] | None,
    chain_steps: list[str] | None = None,
    chain_index: int | None = None,
) -> None:
    KERNEL_DIR.mkdir(parents=True, exist_ok=True)
    (KERNEL_DIR / "kaggle_run.py").write_text(
        render_script(module, args, mounts, push_datasets, chain_steps, chain_index),
        encoding="utf-8",
    )
    write_metadata(use_gpu, mounts)
    check_kernel_size()
    logger.info(
        "→ Push kernel '%s/%s' (mounts: %s, gpu=%s)...",
        username(),
        KERNEL_SLUG_NAME,
        mounts,
        use_gpu,
    )
    kaggle("kernels", "push", "-p", str(KERNEL_DIR), capture=False, timeout=600)


def _chain_from_env() -> tuple[list[str] | None, int | None]:
    """Chain kế thừa từ env (kernel cha truyền) — index đã +1 cho kernel con."""
    raw_steps = os.environ.get(CHAIN_STEPS_ENV, "")
    raw_index = os.environ.get(CHAIN_INDEX_ENV, "")
    if not raw_steps or not raw_index:
        return None, None
    try:
        steps = json.loads(raw_steps)
        index = int(raw_index) + 1
    except (ValueError, TypeError):
        return None, None
    if not isinstance(steps, list) or index < 0:
        return None, None
    return steps, index


def _check_mounts(mounts: list[str], allow_missing: set[str] | None = None) -> set[str]:
    """Check datasets tồn tại song song (tiết kiệm network latency).

    allow_missing: dataset do chính step push mà mount chỉ để pass-through
    content cũ — chưa có thì step tạo version 1, không chặn.

    Trả về set tên mount KHÔNG mount được (để caller prune khỏi dataset_sources
    — Kaggle reject kernel push nếu source trỏ dataset không tồn tại).
    """
    allow_missing = allow_missing or set()
    if not mounts:
        return set()
    missing: set[str] = set()
    from concurrent.futures import ThreadPoolExecutor, TimeoutError, as_completed
    with ThreadPoolExecutor(max_workers=min(len(mounts), 5)) as pool:
        futures = {
            pool.submit(dataset_status_detail, DATASETS[name][0]): name
            for name in mounts
        }
        for future in as_completed(futures):
            name = futures[future]
            slug = DATASETS[name][0]
            try:
                status, _version, error = future.result(timeout=150)
            except TimeoutError:
                die(f"Kaggle API treo khi check dataset {slug} — chạy lại lệnh")
            if status is None:
                missing.add(name)
                if name in allow_missing:
                    logger.warning(
                        "Dataset %s chưa mount được — step này tự tạo version đầu", slug
                    )
                    continue
                if "403" in error or "Forbidden" in error:
                    die(
                        f"Dataset {slug} bị từ chối truy cập (403) — account hiện tại "
                        f"không phải owner. Kiểm tra KAGGLE_USERNAME/KAGGLE_API_TOKEN "
                        f"trong .env rồi chạy lại."
                    )
                die(
                    f"Dataset {slug} chưa tồn tại"
                    + (f" — {error}" if error else "")
                    + f" — chạy: python scripts/kaggle_cli.py push-dataset {name}"
                )
    return missing


def _push_step(
    step: str,
    chain_steps: list[str] | None = None,
    chain_index: int | None = None,
) -> tuple[str, str, bool]:
    """Check mounts + push kernel cho 1 step (dùng chung cho run và run-chain)."""
    module, args, _, use_gpu, mounts, push_dataset = STEPS[step]
    push_datasets = [push_dataset] if isinstance(push_dataset, str) else list(push_dataset) if push_dataset else None
    # Fail-fast title 6-50 (bug 19/09: title v5 dài 53 chars — mine xong 1.75h
    # rồi kernel mới rớt ở push_dataset, chain đứng luôn).
    for target in push_datasets or []:
        title = DATASET_TITLES.get(target, f"LegalIR {target}")
        if not 6 <= len(title) <= 50:
            die(
                f"Dataset title của '{target}' dài {len(title)} ký tự "
                f"(giới hạn 6-50): {title!r} — sửa DATASET_TITLES trước khi đốt GPU"
            )
    # Không ngoại lệ mount-missing (tách 16/09 gỡ _BOOTSTRAP_STEPS): producer
    # đầu (dump) không mount gì nó push; thiếu mount là thiếu input thật.
    missing = _check_mounts(mounts or [], set())
    active_mounts = [m for m in (mounts or []) if m not in missing]
    push_kernel(module, args, use_gpu, active_mounts, push_datasets, chain_steps, chain_index)
    return module, args, use_gpu


# ---------------------------------------------------------------------------
# Dataset (input thuần — push thủ công từ local)
# ---------------------------------------------------------------------------


def dataset_status_detail(slug: str) -> tuple[str | None, int | None, str]:
    """(status, version, error) — error = thông báo thật khi API fail.

    Phân biệt 403 (credentials/owner) với 404 (chưa tồn tại) thay vì gộp
    thành None rồi báo sai "dataset chưa tồn tại".
    """
    result = kaggle("datasets", "status", f"{username()}/{slug}", "--format", "json", check=False)
    if result.returncode != 0:
        return None, None, (result.stderr or "").strip()
    try:
        data = json.loads(result.stdout)
    except (json.JSONDecodeError, AttributeError):
        return None, None, f"JSON không parse được: {result.stdout[:200]!r}"
    # Kaggle API doi casing theo dataset (currentVersionNumber vs
    # current_version_number) — doc ca hai keo version luon None.
    version = data.get("current_version_number")
    if version is None:
        version = data.get("currentVersionNumber")
    return data.get("status"), version, ""


def dataset_status(slug: str) -> tuple[str | None, int | None]:
    """(status, current_version_number) — None khi dataset chưa tồn tại."""
    status, version, _error = dataset_status_detail(slug)
    return status, version


def wait_dataset_ready(slug: str, old_version: int | None, timeout_min: int = 15) -> None:
    """Poll tới khi version tăng và status ready (dataset mới push mới mount được)."""
    deadline = time.time() + timeout_min * 60
    while time.time() < deadline:
        status, version = dataset_status(slug)
        if version is not None and (old_version is None or version > old_version):
            if status == "ready":
                logger.info("Dataset %s sẵn sàng (v%d)", slug, version)
                return
            if status == "error":
                die(f"Kaggle xử lý dataset {slug} thất bại")
        time.sleep(15)
    die(f"Dataset {slug} chưa sẵn sàng sau {timeout_min} phút")


def cmd_push_dataset(name: str) -> None:
    if name not in DATASETS:
        die(f"Dataset không hợp lệ: {name} (có: {', '.join(DATASETS)})")
    slug, sources = DATASETS[name]
    staging = KAGGLE_DIR / "dataset-stage" / slug
    # Staging = đúng nội dung sources khai báo (bài học 30/08: file rác sót lại
    # trong staging từ lần push trước đi theo dataset vĩnh viễn).
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    staged = 0
    for source in sources:
        adapter_name = LOCAL_ADAPTER_DATASETS.get(name)
        target = (
            staging / "models" / adapter_name
            if adapter_name is not None
            else staging / source.name
        )
        if source.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                target.unlink()
            shutil.copy2(source, target)
            staged += 1
            continue
        if not source.is_dir():
            logger.warning("Bỏ qua %s (chưa tồn tại)", source)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(source, target)
        staged += 1
    if staged == 0:
        die(f"Không có nguồn nào tồn tại cho dataset {name}: {sources}")
    title = DATASET_TITLES.get(name, f"LegalIR {name}")
    if not 6 <= len(title) <= 50:
        die(f"Dataset title dài {len(title)} ký tự (giới hạn 6-50): {title!r}")
    (staging / ".keep").write_text("keep", encoding="utf-8")
    (staging / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "id": f"{username()}/{slug}",
                "title": title,
                "licenses": [{"name": "unknown"}],
            }
        ),
        encoding="utf-8",
    )
    _, old_version = dataset_status(slug)
    if old_version is None:
        logger.info("Dataset %s chưa tồn tại — tạo mới", slug)
        result = kaggle("datasets", "create", "-p", str(staging), "--dir-mode", "zip", check=False, timeout=600)
        if result.returncode != 0:
            die("Tạo dataset thất bại:\n" + (result.stderr or result.stdout or ""))
    else:
        logger.info("Dataset %s (v%d) — push version mới", slug, old_version)
        kaggle("datasets", "version", "-p", str(staging), "-m", "update", "--dir-mode", "zip", timeout=600)
    wait_dataset_ready(slug, old_version)


# ---------------------------------------------------------------------------
# Kernel status / output
# ---------------------------------------------------------------------------


def kernel_url() -> str:
    return f"https://www.kaggle.com/code/{username()}/{KERNEL_SLUG_NAME}"


def kernel_status() -> str:
    result = kaggle("kernels", "status", f"{username()}/{KERNEL_SLUG_NAME}", check=False)
    text = (result.stdout or "") + (result.stderr or "")
    if result.returncode != 0:
        die(f"Không đọc được status kernel:\n{text}\nXem web: {kernel_url()}")
    match = re.search(r"Status:\s*(\w+)", text) or re.search(
        r'has status "(?:KernelWorkerStatus\.)?(\w+)"', text
    )
    if not match:
        die(f"Không đọc được status kernel:\n{text}")
    return match.group(1).lower()


def poll_kernel() -> str:
    """Poll tới khi complete/error. In 1 dòng mỗi khi status đổi (không spam)."""
    logger.info("→ Kernel: %s", kernel_url())
    last = ""
    while True:
        status = kernel_status()
        if status != last:
            logger.info("→ %s", status)
            last = status
        if status in ("complete", "error"):
            return status
        time.sleep(POLL_INTERVAL)


def pull_output(out_dir: Path) -> None:
    """Tải output về out_dir (đã được cleanup kernel-side → chỉ còn output/ + logs)."""
    started = time.time()
    logger.info("→ Đang tải output về")
    for attempt in range(5):
        result = kaggle(
            "kernels",
            "output",
            f"{username()}/{KERNEL_SLUG_NAME}",
            "-p",
            str(out_dir),
            check=False,
            timeout=KERNEL_OUTPUT_TIMEOUT,
        )
        if result.returncode == 0:
            logger.info("→ Output sẵn sau %.0fs", time.time() - started)
            return
        if attempt < 4:
            time.sleep(15)
    die("Pull output thất bại sau 5 lần — mở web xem kernel: " + kernel_url())


def unpack_output(out_dir: Path) -> int:
    """Copy kết quả về local + in log tail."""
    results = out_dir / "output"
    if not results.is_dir():
        logger.warning("Không thấy output/ trong pull (%s)", out_dir)
        return 0
    count = 0
    for name in ("artifacts", "models", "submissions"):
        source = results / name
        if not source.is_dir():
            continue
        target = ROOT / name
        target.mkdir(parents=True, exist_ok=True)
        for path in source.rglob("*"):
            if path.is_file():
                relative = path.relative_to(source)
                destination = target / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, destination)
                count += 1
    log_path = results / "artifacts" / "logs" / "runtime.log"
    if log_path.exists():
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
        print("→ Log cuối (artifacts/logs/runtime.log):")
        for line in tail:
            print(f"  {line}")
    return count


# ---------------------------------------------------------------------------
# State (Ctrl+C resilience)
# ---------------------------------------------------------------------------


def load_state() -> dict | None:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            STATE_FILE.unlink(missing_ok=True)
    return None


def save_state(step: str) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(
        json.dumps(
            {
                "step": step,
                "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "kernel": f"{username()}/{KERNEL_SLUG_NAME}",
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def clear_state() -> None:
    STATE_FILE.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def print_log_tail(results: Path) -> None:
    """In 20 dòng cuối runtime.log từ output pull (kernel error)."""
    log_path = results / "artifacts" / "logs" / "runtime.log"
    if not log_path.exists():
        return
    tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]
    print("→ Log cuối (artifacts/logs/runtime.log):")
    for line in tail:
        print(f"  {line}")


def finish_run(step: str, status: str) -> None:
    """Pull kết quả (complete) hoặc log (error), rồi xóa state."""
    out_dir = OUTPUT_DIR / time.strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    pull_output(out_dir)
    results = out_dir / "output"
    if status == "complete":
        count = unpack_output(out_dir)
        clear_state()
        missing = [p for p in REQUIRED_OUTPUTS.get(step, ()) if not (ROOT / p).is_file()]
        if missing:
            logger.error(
                "Step '%s' thiếu sản phẩm bắt buộc: %s — xem log: %s",
                step,
                ", ".join(missing),
                kernel_url(),
            )
            sys.exit(1)
        logger.info("→ Step '%s' xong — %s files đã đồng bộ về local", step, count)
    else:
        print_log_tail(results)
        # Kernel error ≠ không có artifact: job chính có thể đã xong (vd train
        # save adapter vào output/) rồi chết ở bước sau (push_dataset KeyError
        # 19/09 → mất adapter 70'). Vẫn pull để cứu phần đã sinh.
        try:
            salvage = OUTPUT_DIR / time.strftime("%Y%m%d-%H%M%S-error")
            salvage.mkdir(parents=True, exist_ok=True)
            pull_output(salvage)
            salvaged = unpack_output(salvage)
            logger.info("→ Kernel error — đã cứu %s files vào local (raw: %s)", salvaged, salvage)
        except (OSError, subprocess.CalledProcessError) as exc:
            logger.warning("Không pull được output của kernel lỗi: %s", exc)
        clear_state()
        logger.info("→ Kernel error — xem log ở trên hoặc mở web: %s", kernel_url())
        sys.exit(1)


def cmd_run(step: str, *argv: str) -> None:
    if step not in STEPS:
        die(f"Step không hợp lệ: {step} (có: {', '.join(STEPS)})")
    push_only = "--push-only" in argv
    if not push_only:
        state = load_state()
        if state:
            logger.info(
                "→ Kernel đang chạy '%s' từ %s (không push kernel mới) — tiếp tục theo dõi...",
                state["step"],
                state["started_at"],
            )
            try:
                status = poll_kernel()
            except KeyboardInterrupt:
                logger.warning("Đã ngắt local. Kernel vẫn chạy — chạy lại `run <step>` để tiếp tục")
                sys.exit(130)
            finish_run(state["step"], status)
            return
    chain_steps, chain_index = _chain_from_env()
    module, args, _use_gpu = _push_step(step, chain_steps, chain_index)
    if push_only:
        logger.info("→ VM: python -m legal.cli --task %s %s (push-only — không theo dõi)", module, args)
        return
    save_state(step)
    logger.info("→ VM: python -m legal.cli --task %s %s", module, args)
    try:
        status = poll_kernel()
    except KeyboardInterrupt:
        logger.warning("Đã ngắt local. Kernel vẫn chạy — chạy lại `run <step>` để tiếp tục")
        sys.exit(130)
    finish_run(step, status)


def _print_chain_plan(chain_name: str, steps: list[str]) -> None:
    """In execution plan của chain mà không chạm tới Kaggle API/state.

    Mỗi dòng ghi rõ input datasets, output dataset, GPU và REQUIRED_OUTPUTS
    để kiểm chứng dependency graph trước khi chạy thật.
    """
    print(f"Chain '{chain_name}': {len(steps)} steps")
    for position, step in enumerate(steps, start=1):
        _module, args, _timeout_h, use_gpu, mounts, push_dataset = STEPS[step]
        push = push_dataset if push_dataset else "-"
        slug = DATASETS[push_dataset][0] if push_dataset and push_dataset in DATASETS else "-"
        required = REQUIRED_OUTPUTS.get(step, ())
        print(f"[{position}/{len(steps)}] {step}")
        print(f"  pseudo: {args.split()[0]} | gpu={'2xT4' if use_gpu else 'cpu'}")
        print(f"  mounts: {', '.join(mounts) if mounts else '-'}")
        print(f"  push: {push} (slug: {slug})")
        print(f"  required_outputs: {', '.join(required) if required else '-'}")
    print("Handoff: kernel N (collect outputs → push dataset, chờ ready) "
          "→ tự push kernel N+1 với mounts đã resolve. "
          "Chỉ cần `push-dataset data` một lần trước chain.")


def cmd_run_chain(*argv: str) -> None:
    """Chạy chain kernels — mỗi kernel tự push kernel tiếp theo sau khi xong.

    Usage: run-chain [--chain NAME] [--from STEP] [--to STEP] [--dry-run]
    --dry-run chỉ in execution plan (stages, mounts, push datasets, GPU,
    REQUIRED_OUTPUTS), không gọi Kaggle API, không push kernel, không ghi state.
    """
    chain_name = "chain"
    chain_from = None
    chain_to = None
    dry_run = False
    i = 0
    while i < len(argv):
        if argv[i] == "--chain" and i + 1 < len(argv):
            chain_name = argv[i + 1]
            i += 2
        elif argv[i] == "--from" and i + 1 < len(argv):
            chain_from = argv[i + 1]
            i += 2
        elif argv[i] == "--to" and i + 1 < len(argv):
            chain_to = argv[i + 1]
            i += 2
        elif argv[i] == "--dry-run":
            dry_run = True
            i += 1
        else:
            die(f"run-chain arg không hợp lệ: {argv[i]} (dùng --chain NAME --from STEP --to STEP [--dry-run])")
    chain = chain_steps(chain_name)
    start_name = chain_from or chain[0]
    end_name = chain_to or chain[-1]
    try:
        start_idx = chain.index(start_name)
    except ValueError:
        die(f"Step '{start_name}' không tồn tại trong chain (có: {', '.join(chain)})")
    try:
        end_idx = chain.index(end_name)
    except ValueError:
        die(f"Step '{end_name}' không tồn tại trong chain (có: {', '.join(chain)})")
    if start_idx > end_idx:
        die(f"Step '{start_name}' (idx={start_idx}) đứng sau '{end_name}' (idx={end_idx}) — --from phải đứng trước --to")
    steps = chain[start_idx:end_idx + 1]
    logger.info("Chain '%s': %d steps — %s", chain_name, len(steps), " → ".join(steps))

    if dry_run:
        _print_chain_plan(chain_name, steps)
        return

    # Push kernel đầu tiên (fire-and-forget) — mỗi step tự resolve mounts/push
    # của nó khi tới lượt, nên không dùng union mounts/push ở đây.
    first_step = steps[0]
    logger.info(
        "→ Chain: push kernel '%s/%s' cho step '%s' (chain: %s)...",
        username(),
        KERNEL_SLUG_NAME,
        first_step,
        " → ".join(steps),
    )
    module, args_str, _use_gpu = _push_step(first_step, steps, 0)
    logger.info("→ VM: python -m legal.cli --task %s %s", module, args_str)
    logger.info("→ Kernel sẽ tự push step tiếp theo sau khi xong — theo dõi tại kaggle.com/code/%s/%s",
                username(), KERNEL_SLUG_NAME)


def _run_d1_v2_preflight() -> None:
    run_id = "controller-preflight-" + time.strftime("%Y%m%d-%H%M%S")
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "d1_v2_phase_a.py"), "--run-id", run_id],
        cwd=ROOT,
        check=False,
    )
    if result.returncode != 0:
        die(f"D1-v2 preflight lỗi (exit={result.returncode}); Kaggle chưa được push")
    root = ROOT / "artifacts" / "challengers" / f"d1-v2-rc-safeband-20260917-{run_id}"
    gate_path = root / "phase_a_gate.json"
    if not gate_path.is_file():
        die(f"D1-v2 preflight thiếu gate artifact: {gate_path}")
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    if gate.get("status") != "PASS_PHASE_A":
        die(
            "D1-v2 dừng trước Kaggle/GPU theo research contract: "
            f"{gate.get('verdict') or gate.get('reason') or gate.get('status')}"
        )


def cmd_run_d1_chain(*argv: str) -> None:
    _run_d1_v2_preflight()
    cmd_run_chain("--chain", "d1-v2", *argv)


def _require_d1_semihard_audit() -> None:
    root = (
        ROOT / "artifacts" / "challengers"
        / "d1-c-semihard-6-40-20260918-policy-audit-002"
    )
    report_path = root / "audit_report.json"
    hashes_path = root / "hashes.json"
    if not report_path.is_file() or not hashes_path.is_file():
        die(f"Thiếu semi-hard audit artifact: {root}")
    hashes = json.loads(hashes_path.read_text(encoding="utf-8"))
    expected = hashes.get("audit_report.json", {}).get("sha256")
    if not expected or _sha256_file(report_path) != expected:
        die("Semi-hard audit report hash thiếu hoặc mismatch")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    required_gates = (
        "source_provenance_complete",
        "exact_1_to_5_coverage",
        "selected_only_from_serving_ranks_6_40",
        "byte_identical_replay",
        "trainer_preserves_pairs",
        "development_false_negative_point_at_most_5pct",
        "development_false_negative_ucb_at_most_10pct",
    )
    if report.get("policy_version") != "D1-C-SH6-40-v1":
        die("Semi-hard audit sai policy version")
    if report.get("status") != "READY_FOR_POLICY_REVIEW":
        die(f"Semi-hard audit chưa sẵn sàng: {report.get('status')}")
    if not all(report.get("gates", {}).get(name) is True for name in required_gates):
        die("Semi-hard audit thiếu core provenance/coverage/safety gate")


def cmd_run_d1_semihard_chain(*argv: str) -> None:
    _require_d1_semihard_audit()
    cmd_run_chain("--chain", "d1-semihard", *argv)


def _require_d2_frozen_inputs() -> None:
    from legal.training.grouped_reranker import load_locked_pair_groups

    sources = {path.name: path for path in DATASETS["d1-c-v40"][1]}
    expected = {
        "training_pairs_d1.jsonl": "d8b8bd6db6fef9575a31dc6e9d7c03d500e85fd16361b2fff2acf8e41be883ab",
        "candidate_manifest_shadow.json": "80d8326cbb1b2920e68aefcfd22d03c32a563ef0f2cb60370f690729e461e551",
        "scored_manifest_shadow_d1.json": "2af66d1595c523267d90335f314c13a58ce2e8681d3705ada3c46f0309cb6351",
        "local_metrics.json": "e7ad1482551d075e4f388ea094395bed203ce5d94809bc223966f359984cc72b",
        "run_manifest.json": "4f5aa3e1022dfaf42dbe247960b2cdfa8017fe381a60ffe36ff5e87c412b3d45",
    }
    for name, digest in expected.items():
        path = sources.get(name)
        if path is None or not path.is_file() or _sha256_file(path) != digest:
            die(f"Frozen D2 input thiếu hoặc hash mismatch: {name}")
    load_locked_pair_groups(
        sources["training_pairs_d1.jsonl"],
        expected_sha256=expected["training_pairs_d1.jsonl"],
        expected_groups=497,
    )


def cmd_run_d2_chain(*argv: str) -> None:
    _require_d2_frozen_inputs()
    cmd_run_chain("--chain", "d2-grouped", *argv)


def cmd_status() -> None:
    state = load_state()
    if state:
        logger.info("→ Job đang theo dõi: %s (từ %s)", state["step"], state["started_at"])
    else:
        logger.info("→ Không có job đang theo dõi")
    kaggle("kernels", "status", f"{username()}/{KERNEL_SLUG_NAME}", capture=False)


def cmd_pull_output() -> None:
    out_dir = OUTPUT_DIR / time.strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    pull_output(out_dir)
    count = unpack_output(out_dir)
    logger.info("→ Pull xong — %s files về local (raw tại %s)", count, out_dir)


def cmd_clear_state() -> None:
    state = load_state()
    step = state.get("step", "?") if state else "?"
    clear_state()
    logger.info("Đã xóa state job '%s' — lần chạy `run <step>` tới sẽ push kernel mới", step)


def main(argv: list[str]) -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")
    setup_logging()
    commands = {
        "run": cmd_run,
        "run-chain": cmd_run_chain,
        "run-d1-chain": cmd_run_d1_chain,
        "run-d1-semihard-chain": cmd_run_d1_semihard_chain,
        "run-d2-chain": cmd_run_d2_chain,
        "push-dataset": cmd_push_dataset,
        "pull-output": cmd_pull_output,
        "status": cmd_status,
        "clear-state": cmd_clear_state,
    }
    if not argv or argv[0] not in commands:
        die(f"Lệnh không hợp lệ. Có: {', '.join(commands)}")
    commands[argv[0]](*argv[1:])


if __name__ == "__main__":
    main(sys.argv[1:])
