"""Controller local cho Kaggle kernels — mô hình HACKAITHON.

Chạy lệnh trên Kaggle VM T4 bằng `kaggle kernels push` (kernel_type=script):
- Source đóng zip → gzip → base64 nhúng vào `kaggle/kernel/kaggle_run.py`
  (generate từ scripts/kaggle_runtime.py, replace placeholder).
- Dataset chỉ là INPUT (mount read-only), push thủ công từ local:
  `push-dataset <name>` — kernel KHÔNG push dataset (không cần secrets).
- Kết quả: kernel gom vào /kaggle/working/output/ rồi cleanup; local pull
  output sau complete → unpack về artifacts/models/submissions.

Ctrl+C: kernel vẫn chạy ngầm. State ở `kaggle/.run-state.json`; chạy lại
`run <step>` → poll tiếp (không push kernel mới), xóa state sau complete.

Chạy: `python scripts/kaggle_cli.py <cmd>` (Windows) hoặc `./scripts/kaggle.sh <cmd>`
cmd: run <step> [--push-only] | run-chain [--chain NAME] [--from X --to Y] | push-dataset <name> | pull-output | status | clear-state

Step chia nhóm theo `STEP_GROUPS` (chain chạy qua `run-chain`; qa/diagnostic
chạy tay `run <step>`). Chain chính thức (data → submission, T4×2):
index-lexical → index-dense → retrieve-candidates → mine-pairs-v3 → train-reranker →
predict-private. (vòng private 19/09; predict public về diagnostic;
rerank-only; dump/eval diagnostic chạy tay khi cần số/gate)
Chain Lambda riêng (thí nghiệm): train-reranker-lambda → eval-lambda → predict-lambda.
Chi tiết: docs/kaggle_workflow.md.
"""

from __future__ import annotations

import base64
import gzip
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

KAGGLE_DIR = ROOT / "kaggle"
KERNEL_DIR = KAGGLE_DIR / "kernel"
OUTPUT_DIR = KAGGLE_DIR / "output"
STATE_FILE = KAGGLE_DIR / ".run-state.json"
ENV_FILE = ROOT / ".env"
RUNTIME = Path(__file__).resolve().parent / "kaggle_runtime.py"

KERNEL_SLUG_NAME = "legalir-runner"
GPU = os.getenv("KAGGLE_GPU", "NvidiaTeslaT4")
POLL_INTERVAL = 60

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
        # Push kèm out-qembs (ma trận query embeddings — mine tái dùng, khỏi encode lại).
        "ir",
        "retrieve-candidates --config configs/production.yaml --parallel 2",
        4,
        True,
        ["data", "out-index", "out-lexical"],
        ["out-candidates", "out-qembs"],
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
        ["data", "out-index", "out-qembs"],
        ["out-pairs-v5", "out-qembs"],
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
        ["data", "out-index", "out-qembs"],
        ["out-pairs-v6", "out-qembs"],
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
    "train-reranker-v7": (
        # v7 = 1 biến duy nhất so với v6: pos sạch (best-chunk-per-gold-doc),
        # neg giữ nguyên 15. Tái dùng pairs v6 (không mine lại): train caps
        # pos_per_doc=1 + pos/neg_hard null. Multi-gold (553/7000 câu train,
        # 30/500 dev) lần đầu được học gold thứ 2+. Gate dev ≥ 0.9457.
        "ir",
        (
            "train-transformer --config configs/production.yaml --loss bce "
            "--epochs 1.0 --max-steps=-1 "
            "--pairs artifacts/training_pairs_v6.jsonl "
            "--output artifacts/models/reranker-v7 "
            "--pos-per-doc 1 "
            "--override training.pos_per_question=null "
            "--override training.neg_hard_per_question=null"
        ),
        10,
        True,
        ["data", "out-pairs-v6"],
        "out-reranker-v7",
    ),
    "eval-v7": (
        # Gate v7: chấm adapter v7 trên candidate window — như eval-v6.
        "ir",
        (
            "eval-rerank --config configs/production.yaml --sweep-blend --parallel 2 "
            "--out artifacts/eval_report_v7.json "
            "--override reranker.model_path=artifacts/models/reranker-v7"
        ),
        4,
        True,
        ["data", "out-candidates", "out-reranker-v7"],
        None,
    ),
    "predict-v7": (
        # Submission v7 (chạy sau khi eval-v7 pass gate): như predict-v6.
        "ir",
        (
            "predict --config configs/production.yaml --parallel 2 "
            "--override reranker.model_path=artifacts/models/reranker-v7 "
            "--zip-output submissions/ir/submission_v7.zip"
        ),
        8,
        True,
        ["data", "out-index", "out-lexical", "out-reranker-v7"],
        None,
    ),
    "train-reranker-v8": (
        # v8-B upsample multi-gold (RFS-style): 1 biến duy nhất so với v7 là
        # tần suất — lặp group câu multi-gold ×4 trong train (BCE giữ nguyên,
        # pos_per_doc=1 + pos/neg_hard null như v7, tái dùng pairs v6).
        # 553/7000 câu multi (7.9%) từ 0.6% → ~2.4% signal. Gate dev ≥ 0.943
        # (v5 + 0.3, qua noise) + fix multi-gold ròng > 0.
        "ir",
        (
            "train-transformer --config configs/production.yaml --loss bce "
            "--epochs 1.0 --max-steps=-1 "
            "--pairs artifacts/training_pairs_v6.jsonl "
            "--output artifacts/models/reranker-v8 "
            "--pos-per-doc 1 --upsample-multi 4 "
            "--override training.pos_per_question=null "
            "--override training.neg_hard_per_question=null"
        ),
        10,
        True,
        ["data", "out-pairs-v6"],
        "out-reranker-v8",
    ),
    "eval-v8": (
        # Gate v8: chấm adapter v8 trên candidate window — như eval-v7.
        "ir",
        (
            "eval-rerank --config configs/production.yaml --sweep-blend --parallel 2 "
            "--out artifacts/eval_report_v8.json "
            "--override reranker.model_path=artifacts/models/reranker-v8"
        ),
        4,
        True,
        ["data", "out-candidates", "out-reranker-v8"],
        None,
    ),
    "predict-v8": (
        # Submission v8 (chạy sau khi eval-v8 pass gate): như predict-v7.
        "ir",
        (
            "predict --config configs/production.yaml --parallel 2 "
            "--override reranker.model_path=artifacts/models/reranker-v8 "
            "--zip-output submissions/ir/submission_v8.zip"
        ),
        8,
        True,
        ["data", "out-index", "out-lexical", "out-reranker-v8"],
        None,
    ),
    "train-reranker-v9": (
        # v9 listwise LambdaNDCG: 1 biến duy nhất so với v7 là LOSS (BCE →
        # lambda, pairs v6 + pos_per_doc=1 + pos/neg_hard null giữ nguyên,
        # KHÔNG upsample — v8-B trượt gate nên tần suất không phải đáp án).
        # Trả món nợ 19/09: LambdaNDCG xây xong nhưng chết vì bug data 0-pos,
        # chưa bao giờ có số gate. Chọn lambda trước ListNet (quyết định 17/09).
        # Memory: group ~17 docs × batch 1/GPU + accum 2 + GC bật lại (GC đang
        # tắt toàn cục từ phase-1; listwise không có GC là OOM chắc chắn) +
        # save/eval 400 (1525 steps/epoch → đủ mịn cho best-checkpoint).
        # Gate: paired fix ≥10 & regress ≤3 + dev ≥ 0.9457 + multi ròng > 0.
        "ir",
        (
            "train-transformer --config configs/production.yaml --loss lambdaloss "
            "--epochs 1.0 --max-steps=-1 "
            "--pairs artifacts/training_pairs_v6.jsonl "
            "--output artifacts/models/reranker-v9 "
            "--pos-per-doc 1 --batch-size 1 --gradient-accumulation 2 "
            "--gradient-checkpointing --save-steps 400 "
            "--override training.pos_per_question=null "
            "--override training.neg_hard_per_question=null"
        ),
        10,
        True,
        ["data", "out-pairs-v6"],
        "out-reranker-v9",
    ),
    "eval-v9": (
        # Gate v9: chấm adapter v9 trên candidate window — như eval-v8.
        "ir",
        (
            "eval-rerank --config configs/production.yaml --sweep-blend --parallel 2 "
            "--out artifacts/eval_report_v9.json "
            "--override reranker.model_path=artifacts/models/reranker-v9"
        ),
        4,
        True,
        ["data", "out-candidates", "out-reranker-v9"],
        None,
    ),
    "predict-v9": (
        # Submission v9 (chỉ submit khi eval-v9 pass gate).
        "ir",
        (
            "predict --config configs/production.yaml --parallel 2 "
            "--override reranker.model_path=artifacts/models/reranker-v9 "
            "--zip-output submissions/ir/submission_v9.zip"
        ),
        8,
        True,
        ["data", "out-index", "out-lexical", "out-reranker-v9"],
        None,
    ),
    "train-reranker-v10": (
        # v10a doc-level LambdaNDCG + max-pool: 1 biến duy nhất so với v9 là
        # GRANULARITY NHÃN (chunk→doc) — regroup pairs v6 theo document_id
        # (KHÔNG mine mới, neg cũ, loss lambda = v9).
        # KHÔNG --pos-per-doc: v9 dùng =1 (best-chunk/gold-doc) nhưng v10a cần
        # GIỮ HẾT chunk gold-doc để max-pool tự chọn (dedup là giết thiết kế).
        # Custom DocLambdaLoss (ST không có pooling hook): forward chunk
        # micro-batch 32 → max-pool → math Lambda ST. Memory ≈ v9 (batch 1 +
        # accum 2 + GC + save/eval 400).
        # Gate như v9: paired fix ≥10 & regress ≤3 + dev ≥ 0.9457 + multi ròng > 0.
        "ir",
        (
            "train-transformer --config configs/production.yaml --loss lambdaloss --doc-level "
            "--epochs 1.0 --max-steps=-1 "
            "--pairs artifacts/training_pairs_v6.jsonl "
            "--output artifacts/models/reranker-v10 "
            "--batch-size 1 --gradient-accumulation 2 "
            "--gradient-checkpointing --save-steps 400 "
            "--override training.pos_per_question=null "
            "--override training.neg_hard_per_question=null"
        ),
        10,
        True,
        ["data", "out-pairs-v6"],
        "out-reranker-v10",
    ),
    "eval-v10": (
        # Gate v10: chấm adapter v10 trên candidate window — như eval-v9
        # (inference MaxP không đổi, không cần code eval mới).
        "ir",
        (
            "eval-rerank --config configs/production.yaml --sweep-blend --parallel 2 "
            "--out artifacts/eval_report_v10.json "
            "--override reranker.model_path=artifacts/models/reranker-v10"
        ),
        4,
        True,
        ["data", "out-candidates", "out-reranker-v10"],
        None,
    ),
    "predict-v10": (
        # Submission v10 (dormant tới khi eval-v10 qua gate).
        "ir",
        (
            "predict --config configs/production.yaml --parallel 2 "
            "--override reranker.model_path=artifacts/models/reranker-v10 "
            "--zip-output submissions/ir/submission_v10.zip"
        ),
        8,
        True,
        ["data", "out-index", "out-lexical", "out-reranker-v10"],
        None,
    ),
    "embed-train-full": (
        # e1-full pha 1: cùng recipe probe (CachedMNRL + LoRA r16 QKV, lr 2e-5,
        # chỉ train_rest) scale full 6.5k pairs (--max-pairs 0), 1 epoch
        # (21/09: probe 600 steps ≈ 0.74 epoch đã +15.2 — epoch 2 không bằng
        # chứng, thêm cost + nguy cơ overfit trên 6.5k), SAVE model merged
        # (verify reload drift ≤1e-3, die nếu lệch) → push out-embed-e1.
        # Vẫn chạy đo lift probe (report, regime production 1024 + shuffle) —
        # xác nhận trước khi đốt các pha sau. ~1-2h GPU.
        "ir",
        (
            "embed-ft-probe --max-pairs 0 --epochs 1.0 --lr 2e-5 "
            "--save-model artifacts/models/embed-e1"
        ),
        10,
        True,
        ["data", "out-index", "out-pairs-v5"],
        "out-embed-e1",
    ),
    "index-dense-e1": (
        # e1-full pha 2: re-encode 267k chunk bằng model merged, batch 64
        # đường production (KHÔNG đường encode batch-16 của probe — bài học
        # 21/09). Model load như thường qua override (merged plain, khỏi code
        # mới). Đo throughput 10' trước khi commit ngày GPU.
        "ir",
        (
            "index-dense --config configs/production.yaml "
            "--override retrieval.dense.model=artifacts/models/embed-e1"
        ),
        6,
        True,
        ["data", "out-lexical", "out-embed-e1"],
        "out-index-e1",
    ),
    "mine-pairs-e1": (
        # e1-full pha 3: mine inference-window (recipe v6: hybrid 15/0, caps
        # null) trên index MỚI → push out-pairs-e1. BẮT BUỘC override model
        # sang embed-e1 cho cả candidate lẫn qembs-encode (model base cũ đầu
        # độc mine). KHÔNG mount out-qembs cũ; encode fresh, không push đè
        # cache chung (push list chỉ out-pairs-e1).
        "ir",
        (
            "mine-negatives --config configs/production.yaml "
            "--use-hybrid-candidates --inference-window "
            "--negatives 15 --random 0 "
            "--neg-min-rank 1 "
            "--out artifacts/training_pairs_e1.jsonl "
            "--override training.cap_pos=null --override training.cap_hard=null "
            "--override retrieval.dense.model=artifacts/models/embed-e1"
        ),
        4,
        False,
        ["data", "out-index-e1", "out-embed-e1"],
        ["out-pairs-e1"],
    ),
    "train-reranker-e1": (
        # e1-full pha 4: retrain recipe v9 đã chứng minh (lambdaloss chunk +
        # pos_per_doc=1, batch 1 + accum 2 + GC + save 400) trên pairs MỚI —
        # KHÔNG v10a (đã KILL). Gate như v9.
        "ir",
        (
            "train-transformer --config configs/production.yaml --loss lambdaloss "
            "--epochs 1.0 --max-steps=-1 "
            "--pairs artifacts/training_pairs_e1.jsonl "
            "--output artifacts/models/reranker-e1 "
            "--pos-per-doc 1 --batch-size 1 --gradient-accumulation 2 "
            "--gradient-checkpointing --save-steps 400 "
            "--override training.pos_per_question=null "
            "--override training.neg_hard_per_question=null"
        ),
        10,
        True,
        ["data", "out-pairs-e1"],
        "out-reranker-e1",
    ),
    "retrieve-candidates-e1": (
        # e1-full pha 5: build window MỚI (query encode bằng embed-e1 —
        # override model, mount adapter — + lexical cũ, RRF k=60) → push
        # out-candidates-e1 (+sidecar fingerprint tự động, vá lỗ provenance
        # eval-v10). Không push out-qembs (qembs encoder mới, local only).
        "ir",
        (
            "retrieve-candidates --config configs/production.yaml --parallel 2 "
            "--out artifacts/candidates_top40_e1.jsonl "
            "--override retrieval.dense.model=artifacts/models/embed-e1"
        ),
        4,
        True,
        ["data", "out-index-e1", "out-lexical", "out-embed-e1"],
        ["out-candidates-e1"],
    ),
    "eval-e1": (
        # e1-full pha 6 (diagnostic): gate end-to-end dev ≥ 0.9457 trên window
        # mới → eval_report_e1.json (không push). Fail → KILL e1.
        "ir",
        (
            "eval-rerank --config configs/production.yaml --sweep-blend --parallel 2 "
            "--out artifacts/eval_report_e1.json "
            "--candidates artifacts/candidates_top40_e1.jsonl "
            "--override reranker.model_path=artifacts/models/reranker-e1"
        ),
        4,
        True,
        ["data", "out-candidates-e1", "out-reranker-e1"],
        None,
    ),
    "mine-pairs-v10c": (
        # v10c rewrite offline (CPU): pos giữ nguyên pairs v6, neg thay bằng
        # chunk docs RRF trên gold (union, top-3/doc, cap 15, fallback cũ).
        # Đọc pairs v6 (359MB) + candidates (3.7GB, stream) — cấm push local.
        "ir",
        (
            "build-v10c-pairs --pairs artifacts/training_pairs_v6.jsonl "
            "--candidates artifacts/candidates_top40.jsonl "
            "--out artifacts/training_pairs_v10c.jsonl"
        ),
        4,
        False,
        ["out-pairs-v6", "out-candidates"],
        ["out-pairs-v10c"],
    ),
    "train-reranker-v10c": (
        # v10c: lệnh train Y HỆT v9 (lambdaloss + pos_per_doc=1, batch 1 +
        # accum 2 + GC + save 400, caps null) — chỉ đổi pairs/output. Pos
        # train ≡ v9 từng chunk (cùng rows + cùng flag); 1 biến duy nhất =
        # phân phối neg. Gate như v9, kỳ vọng +0.2–0.4 (§7o).
        "ir",
        (
            "train-transformer --config configs/production.yaml --loss lambdaloss "
            "--epochs 1.0 --max-steps=-1 "
            "--pairs artifacts/training_pairs_v10c.jsonl "
            "--output artifacts/models/reranker-v10c "
            "--pos-per-doc 1 --batch-size 1 --gradient-accumulation 2 "
            "--gradient-checkpointing --save-steps 400 "
            "--override training.pos_per_question=null "
            "--override training.neg_hard_per_question=null"
        ),
        10,
        True,
        ["data", "out-pairs-v10c"],
        "out-reranker-v10c",
    ),
    "eval-v10c": (
        # Gate v10c như v9 — như eval-v9 (inference MaxP không đổi).
        "ir",
        (
            "eval-rerank --config configs/production.yaml --sweep-blend --parallel 2 "
            "--out artifacts/eval_report_v10c.json "
            "--override reranker.model_path=artifacts/models/reranker-v10c"
        ),
        4,
        True,
        ["data", "out-candidates", "out-reranker-v10c"],
        None,
    ),
    "predict-v10c": (
        # Submission v10c (dormant tới khi eval-v10c qua gate).
        "ir",
        (
            "predict --config configs/production.yaml --parallel 2 "
            "--override reranker.model_path=artifacts/models/reranker-v10c "
            "--zip-output submissions/ir/submission_v10c.zip"
        ),
        8,
        True,
        ["data", "out-index", "out-lexical", "out-reranker-v10c"],
        None,
    ),
    "train-reranker-v10ln": (
        # v10ln ListNet retry 1 phát (blocker-negs + recipe SOTA listwise):
        # IDENTICAL v10c, chỉ đổi loss lambda→listnet (skew pathology SL@K)
        # + LR 5e-5 (giữa SOTA 2e-5 và data ít) + accum 8 (= batch 16, khớp
        # SOTA + rank gradient ≤16) + save/eval 100 (bắt buộc: ~380
        # steps/epoch < 400 — giữ 400 là mù cả epoch). Head giữ nguyên
        # (tiền lệ v9), max_grad_norm giữ default (batch↑+LR↓ tự hết cắn).
        # Gate như v9, kỳ vọng +0.2–0.4. Fail thì đóng vĩnh viễn dòng v10.
        "ir",
        (
            "train-transformer --config configs/production.yaml --loss listnet "
            "--epochs 1.0 --max-steps=-1 "
            "--pairs artifacts/training_pairs_v10c.jsonl "
            "--output artifacts/models/reranker-v10ln "
            "--pos-per-doc 1 --batch-size 1 --gradient-accumulation 8 "
            "--gradient-checkpointing --save-steps 100 "
            "--learning-rate 0.00005 "
            "--override training.pos_per_question=null "
            "--override training.neg_hard_per_question=null"
        ),
        10,
        True,
        ["data", "out-pairs-v10c"],
        "out-reranker-v10ln",
    ),
    "eval-v10ln": (
        # Gate v10ln như v9 — như eval-v10c (inference MaxP không đổi).
        "ir",
        (
            "eval-rerank --config configs/production.yaml --sweep-blend --parallel 2 "
            "--out artifacts/eval_report_v10ln.json "
            "--override reranker.model_path=artifacts/models/reranker-v10ln"
        ),
        4,
        True,
        ["data", "out-candidates", "out-reranker-v10ln"],
        None,
    ),
    "predict-v10ln": (
        # Submission v10ln (dormant tới khi eval-v10ln qua gate).
        "ir",
        (
            "predict --config configs/production.yaml --parallel 2 "
            "--override reranker.model_path=artifacts/models/reranker-v10ln "
            "--zip-output submissions/ir/submission_v10ln.zip"
        ),
        8,
        True,
        ["data", "out-index", "out-lexical", "out-reranker-v10ln"],
        None,
    ),
    "train-reranker-vn": (
        # vn base-model swap: pairs v6 + pos_per_doc=1 + caps null + lambdaloss
        # (pipeline data đã chứng minh qua v9) + RECIPE SOTA (LR 5e-5, batch 16,
        # save/eval 100 — như v10ln, KHÔNG recipe cũ 2e-4/batch 4 của v9).
        # Lý do (21/09): LR-sensitivity khác nhau theo base — test base mới
        # bằng LR cũ có nguy cơ false negative (recipe phá base này, đổ oan
        # cho base). Recipe SOTA nhẹ nhàng hơn nên công bằng cross-base hơn,
        # và là hằng số chung cho mọi track mới (so sánh sau này sạch).
        # Đánh đổi thừa nhận: vn-vs-v9 thành 2 biến (base + recipe) — residual
        # nhỏ hơn false-negative của giữ recipe cũ. Base AITeamVN/
        # Vietnamese_Reranker (XLM-R seqcls đã verify tương thích).
        # Gate như v9.
        "ir",
        (
            "train-transformer --config configs/production.yaml --loss lambdaloss "
            "--epochs 1.0 --max-steps=-1 "
            "--pairs artifacts/training_pairs_v6.jsonl "
            "--output artifacts/models/reranker-vn "
            "--base-model AITeamVN/Vietnamese_Reranker "
            "--pos-per-doc 1 --batch-size 1 --gradient-accumulation 8 "
            "--gradient-checkpointing --save-steps 100 "
            "--learning-rate 0.00005 "
            "--override training.pos_per_question=null "
            "--override training.neg_hard_per_question=null"
        ),
        10,
        True,
        ["data", "out-pairs-v6"],
        "out-reranker-vn",
    ),
    "eval-vn": (
        # Gate vn như v9 — như eval-v9 (inference MaxP không đổi).
        "ir",
        (
            "eval-rerank --config configs/production.yaml --sweep-blend --parallel 2 "
            "--out artifacts/eval_report_vn.json "
            "--override reranker.model_path=artifacts/models/reranker-vn"
        ),
        4,
        True,
        ["data", "out-candidates", "out-reranker-vn"],
        None,
    ),
    "predict-vn": (
        # Submission vn (dormant tới khi eval-vn qua gate).
        "ir",
        (
            "predict --config configs/production.yaml --parallel 2 "
            "--override reranker.model_path=artifacts/models/reranker-vn "
            "--zip-output submissions/ir/submission_vn.zip"
        ),
        8,
        True,
        ["data", "out-index", "out-lexical", "out-reranker-vn"],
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
    "measure-window": (
        # Đo first-stage sâu cho dev-500 (window-depth, CPU — không tranh GPU
        # với train đang chạy): recall@40/60/80/150/250 + dump top-150 doc ids
        # để đọc hạng chính xác của gold ngoài-window (9 câu). Tắt reranker
        # (đo first-stage thuần). Không push — pull output về đọc local.
        # Quyết định track window: golds gom 41-80 → mở window; 100+ → kill.
        "ir",
        (
            "evaluate-candidates --config configs/production.yaml "
            "--questions data/legalir/dev_500.json "
            "--cutoffs 40,60,80,150,250 --ranks-out artifacts/window_ranks_dev.json "
            "--override reranker.type=none"
        ),
        3,
        False,
        ["data", "out-index", "out-lexical"],
        None,
    ),
    "measure-window-bm25": (
        # Variant lever 6 (20/09): đo first-stage với word channel = BM25
        # (chuẩn hoá độ dài dl/avgdl) thay TF-IDF — nhắm vào 7 gold ngoài 250
        # có cue đầy đủ nhưng bị doc dài lấn át. Cùng window/serve, chỉ đổi
        # retrieval.word_scoring. Kết quả so với baseline measure-window 20/09:
        # 0.9723/0.9740/0.9780/0.9847/0.9857. GO nếu recall@40 ≥ 0.9763.
        "ir",
        (
            "evaluate-candidates --config configs/production.yaml "
            "--questions data/legalir/dev_500.json "
            "--cutoffs 40,60,80,150,250 --ranks-out artifacts/window_ranks_dev_bm25.json "
            "--override reranker.type=none --override retrieval.word_scoring=bm25"
        ),
        3,
        False,
        ["data", "out-index", "out-lexical"],
        None,
    ),
    "embed-ft-probe": (
        # e1 (20/09): đo xem fine-tune bi-encoder in-domain có nâng TRẦN truy hồi
        # (window_recall@40/@5 dev, metric BTC-correct) không — trần hiện tại
        # 0.9723 là của embedder off-the-shelf, chưa bao giờ train. Protocol
        # capped 3 chunk/doc: so zero-shot vs fine-tuned trên cùng tập chunk.
        # GO (làm e1-full: re-encode + re-mine + retrain) nếu lift@40 ≥ +1.0.
        "ir",
        (
            "embed-ft-probe --chunks-per-doc 3 --steps 600 --max-pairs 6000 "
            "--lr 2e-5"
        ),
        2,
        True,
        ["data", "out-index", "out-pairs-v5"],
        None,
    ),
}

# Vong doi tung step: chain = run-chain chay (best end-to-end hien tai);
# chain-v6 = track full-neg (KILL 19/09: pos-noise); chain-v7 = pos sach
# (HOA 20/09 = v5); chain-v8 = upsample multi-gold (FAIL gate 20/09);
# chain-v9 = track hien tai (listwise LambdaNDCG);
# qa = Task 2; diagnostic = chay tay.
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
    # v7: tái dùng pairs v6 (không mine) — train pos-sạch + multi-gold.
    "train-reranker-v7": "chain-v7",
    "eval-v7": "chain-v7",
    "predict-v7": "chain-v7",
    # v8-B: upsample multi-gold ×4 (RFS-style) — 1 biến tần suất so với v7.
    "train-reranker-v8": "chain-v8",
    "eval-v8": "chain-v8",
    "predict-v8": "chain-v8",
    # v9: listwise LambdaNDCG — 1 biến loss so với v7 (trả nợ 19/09).
    "train-reranker-v9": "chain-v9",
    "eval-v9": "chain-v9",
    "predict-v9": "chain-v9",
    # v10a: doc-level LambdaNDCG + max-pool — 1 biến granularity nhãn so với
    # v9 (regroup pairs v6, không mine; v10b mine mới để sau).
    "train-reranker-v10": "chain-v10",
    "eval-v10": "chain-v10",
    "predict-v10": "chain-v10",
    # v10c: blocker-negs — 1 biến phân phối neg so với v9 (pos nguyên).
    "mine-pairs-v10c": "chain-v10c",
    "train-reranker-v10c": "chain-v10c",
    "eval-v10c": "chain-v10c",
    "predict-v10c": "chain-v10c",
    # v10ln: ListNet retry 1 phát (IDENTICAL v10c, chỉ đổi loss + recipe SOTA).
    "train-reranker-v10ln": "chain-v10ln",
    "eval-v10ln": "chain-v10ln",
    "predict-v10ln": "chain-v10ln",
    # vn: base-model swap — 1 biến base model so với v9.
    "train-reranker-vn": "chain-vn",
    "eval-vn": "chain-vn",
    "predict-vn": "chain-vn",
    # e1-full: embedder fine-tune full-cycle (train → re-encode → mine →
    # retrain → retrieve → eval trên window mới).
    "embed-train-full": "chain-e1",
    "index-dense-e1": "chain-e1",
    "mine-pairs-e1": "chain-e1",
    "train-reranker-e1": "chain-e1",
    "retrieve-candidates-e1": "chain-e1",
    "eval-e1": "chain-e1",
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
    "audit-ir-dev": "diagnostic",
    "migrate-datasets": "diagnostic",
    "measure-window": "diagnostic",
    "measure-window-bm25": "diagnostic",
    "embed-ft-probe": "diagnostic",
}

CHAIN = [name for name, group in STEP_GROUPS.items() if group == "chain"]


def chain_steps(name: str = "chain") -> list[str]:
    """Steps của 1 chain theo tên group (mặc định chain chính)."""
    steps = [step for step, group in STEP_GROUPS.items() if group == name]
    if not steps:
        known = sorted({group for group in STEP_GROUPS.values()})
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
    "out-reranker-v7": (
        "legalir-out-reranker-v7",
        [ROOT / "artifacts" / "models" / "reranker-v7"],
    ),
    "out-reranker-v8": (
        "legalir-out-reranker-v8",
        [ROOT / "artifacts" / "models" / "reranker-v8"],
    ),
    "out-reranker-v9": (
        "legalir-out-reranker-v9",
        [ROOT / "artifacts" / "models" / "reranker-v9"],
    ),
    "out-reranker-v10": (
        "legalir-out-reranker-v10",
        [ROOT / "artifacts" / "models" / "reranker-v10"],
    ),
    "out-reranker-vn": (
        "legalir-out-reranker-vn",
        [ROOT / "artifacts" / "models" / "reranker-vn"],
    ),
    "out-reranker-v10ln": (
        "legalir-out-reranker-v10ln",
        [ROOT / "artifacts" / "models" / "reranker-v10ln"],
    ),
    # v10c: blocker-negs (pos ≡ v9, rewrite offline từ pairs v6 + candidates).
    "out-pairs-v10c": (
        "legalir-out-pairs-v10c",
        [ROOT / "artifacts" / "training_pairs_v10c.jsonl"],
    ),
    "out-reranker-v10c": (
        "legalir-out-reranker-v10c",
        [ROOT / "artifacts" / "models" / "reranker-v10c"],
    ),
    # e1-full: embedder + index/pairs/reranker/candidates trên window mới.
    "out-embed-e1": (
        "legalir-out-embed-e1",
        [ROOT / "artifacts" / "models" / "embed-e1"],
    ),
    "out-index-e1": (
        "legalir-out-index-e1",
        [ROOT / "artifacts" / "dense_cache"],
    ),
    "out-pairs-e1": (
        "legalir-out-pairs-e1",
        [ROOT / "artifacts" / "training_pairs_e1.jsonl"],
    ),
    "out-reranker-e1": (
        "legalir-out-reranker-e1",
        [ROOT / "artifacts" / "models" / "reranker-e1"],
    ),
    "out-candidates-e1": (
        "legalir-out-candidates-e1",
        [
            ROOT / "artifacts" / "candidates_top40_e1.jsonl",
            ROOT / "artifacts" / "candidates_top40_e1.meta.json",
        ],
    ),
    "out-qa-generator": ("legalir-out-qa-generator", [ROOT / "artifacts" / "models"]),
    "out-lexical": ("legalir-out-lexical", _lexical_caches()),
    "out-candidates": (
        "legalir-out-candidates",
        [
            ROOT / "artifacts" / "candidates_top40.jsonl",
            ROOT / "artifacts" / "candidates_top40.meta.json",
        ],
    ),
    "out-qembs": (
        # Ma trận query embeddings train (28MB) — mine tái dùng, khỏi encode
        # lại ~1000s CPU. Chung question set + model với retrieve (khớp ids).
        "legalir-out-qembs",
        [ROOT / "artifacts" / "qembs_train.npz"],
    ),
    "out-scores": (
        "legalir-out-scores",
        [ROOT / "artifacts" / "reranker_scores.jsonl"],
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
    "out-reranker-v7": "LegalIR reranker v7 (LoRA)",
    "out-reranker-v8": "LegalIR reranker v8 (LoRA)",
    "out-reranker-v9": "LegalIR reranker v9 (LoRA)",
    "out-reranker-v10": "LegalIR reranker v10 (LoRA)",
    "out-reranker-vn": "LegalIR reranker vn (LoRA)",
    "out-reranker-v10ln": "LegalIR reranker v10ln (LoRA)",
    "out-pairs-v10c": "LegalIR pairs v10c (blockers)",
    "out-reranker-v10c": "LegalIR reranker v10c (LoRA)",
    "out-embed-e1": "LegalIR embedder e1 (merged)",
    "out-index-e1": "LegalIR out-index e1 (dense)",
    "out-pairs-e1": "LegalIR pairs e1 (new window)",
    "out-reranker-e1": "LegalIR reranker e1 (LoRA)",
    "out-candidates-e1": "LegalIR candidates e1 top-40",
    "out-qa-generator": "LegalIR QA generator (LoRA Qwen3-1.7B)",
    "out-lexical": "LegalIR lexical cache",
    "out-candidates": "LegalIR candidates top-40",
    "out-qembs": "LegalIR query embeddings (train)",
    "out-scores": "LegalIR reranker zero-shot scores",
}


# File sản phẩm bắt buộc theo step — finish_run assert sau pull để lỗi kiểu
# v14 (kernel exit 0 nhưng thiếu model do _MOUNT_SKIP) không lọt qua âm thầm.
# Adapter LoRA là thư mục — khóa bằng adapter_config.json (is_file) thay vì dir.
REQUIRED_OUTPUTS: dict[str, tuple[str, ...]] = {
    "mine-pairs-v3": ("artifacts/training_pairs_v3.jsonl",),
    "mine-pairs-v5": ("artifacts/training_pairs_v5.jsonl",),
    "mine-pairs-v6": ("artifacts/training_pairs_v6.jsonl",),
    "train-reranker": ("artifacts/models/reranker-lora/adapter_config.json",),
    "dump": ("artifacts/rankings_dev_full.json",),

    "retrieve-candidates": ("artifacts/candidates_top40.jsonl",),
    "score-zeroshot": ("artifacts/reranker_scores.jsonl",),
    "audit-ir-dev": ("artifacts/audit_ltr/report.json",),
    "measure-window": ("artifacts/window_ranks_dev.json",),
    "measure-window-bm25": ("artifacts/window_ranks_dev_bm25.json",),
    "embed-ft-probe": ("artifacts/e1_report.json",),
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
    try:
        result = subprocess.run(
            ["kaggle", *args],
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


def _collect_source_mtime() -> float:
    """Trả về mtime lớn nhất của source files. 0.0 nếu không có file nào."""
    latest = 0.0
    for path in ROOT.rglob("*"):
        if not _is_source_file(path):
            continue
        latest = max(latest, path.stat().st_mtime)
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
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for path in sorted(ROOT.rglob("*")):
            if not _is_source_file(path):
                continue
            archive.write(path, path.relative_to(ROOT).as_posix())
    result = base64.b64encode(gzip.compress(buffer.getvalue(), compresslevel=1)).decode("ascii")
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
    if not mounts:
        # Step không mount gì (vd migrate-datasets chạy notebook độc lập) —
        # ThreadPoolExecutor(0) crash, trong khi không có gì để check.
        return set()
    allow_missing = allow_missing or set()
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
                        f"Dataset {slug} bị từ chối truy cập (403) — hoặc account "
                        f"hiện tại không phải owner (kiểm tra KAGGLE_USERNAME / "
                        f"KAGGLE_API_TOKEN trong .env), hoặc dataset CHƯA TỪNG "
                        f"được push (API báo 403 thay vì 404 cho dataset mới) — "
                        f"trường hợp sau: chạy step producer của nó trước."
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
    # Ngoại lệ duy nhất: cache tối ưu (hiện chỉ out-qembs) — chưa có thì step
    # tự tạo (mine encode + push), không chặn (bug 19/09: dataset mới bị API
    # báo 403 thay vì 404, die nhầm là sai credentials).
    # Danh sách cache tối ưu được phép vắng mặt (không phải correctness).
    optional_mounts = {"out-qembs"}
    missing = _check_mounts(mounts or [], optional_mounts & set(mounts or []))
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
        if source.is_file():
            target = staging / source.name
            if target.exists():
                target.unlink()
            shutil.copy2(source, target)
            staged += 1
            continue
        if not source.is_dir():
            logger.warning("Bỏ qua %s (chưa tồn tại)", source)
            continue
        target = staging / source.name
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
            "kernels", "output", f"{username()}/{KERNEL_SLUG_NAME}", "-p", str(out_dir), check=False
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


def cmd_run_chain(*argv: str) -> None:
    """Chạy chain kernels — mỗi kernel tự push kernel tiếp theo sau khi xong.

    Usage: run-chain [--chain NAME] [--from STEP] [--to STEP]
    """
    chain_name = "chain"
    chain_from = None
    chain_to = None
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
        else:
            die(f"run-chain arg không hợp lệ: {argv[i]} (dùng --chain NAME --from STEP --to STEP)")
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
