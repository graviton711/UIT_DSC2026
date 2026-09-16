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

Chain tự động từ reranker:
`run-chain train-reranker --delay-seconds 30|60 [--run-id ID]`.
Lệnh này chỉ gọi lại các step hiện có theo đúng thứ tự; các lệnh `run <step>`
đơn lẻ không thay đổi.

Chạy: `python scripts/kaggle_cli.py <cmd>` (Windows) hoặc `./scripts/kaggle.sh <cmd>`
cmd: run <step> | resume | push-dataset <name> | pull-output | status | clear-state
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
CANCELLED_KERNEL_STATUSES = ("cancel_acknowledged", "cancelled", "canceled")

# module, args, timeout_h, use_gpu, mounts, push_dataset_name — args chạy nguyên vẹn như local.
STEPS: dict[str, tuple[str, str, int, bool, list[str], str | None]] = {
    "evaluate-sparse": (
        "ir",
        "evaluate --config configs/legacy_sparse.yaml --override reranker.type=none",
        3,
        False,
        ["data"],
        None,
    ),
    "evaluate-sparse-candidates": (
        "ir",
        (
            "evaluate-candidates --config configs/legacy_sparse.yaml "
            "--override reranker.type=none "
            "--cutoffs 5,10,20,30,40,50,60,80,100,150,250"
        ),
        3,
        False,
        ["data"],
        None,
    ),
    "eval-candidates-dev": (
        # Đo candidate Recall@K dev 500 — sparse-only vs hybrid RRF trong 1
        # process (lexical/dense nạp 1 lần, script eval_candidates_dev.py).
        # Trả lời: sparse-only @40 dev thật; trần cứu first-stage = 1-hybrid@40;
        # vạch mục tiêu hybrid@80 (chỉ để so — không nâng candidate_k).
        "ir",
        "eval-candidates-dev --questions data/legalir/dev_500.json",
        2,
        True,
        ["data", "out-index", "out-lexical"],
        None,
    ),
    "mine-reranker-pairs": (
        "ir",
        "mine-negatives --config configs/legacy_sparse.yaml --output artifacts/training_pairs.jsonl",
        4,
        False,
        ["data"],
        "out-pairs",
    ),
    "sweep-chunk-n": (
        "ir",
        "mine-negatives --config configs/legacy_sparse.yaml --sweep --max-questions 1000",
        1,
        False,
        ["data"],
        None,
    ),
    "benchmark-reranker": (
        "ir",
        (
            "train-transformer --pairs artifacts/training_pairs.jsonl "
            "--output artifacts/benchmarks/reranker-2048-b8 "
            "--epochs 1 --max-length 2048 --batch-size 8 "
            "--gradient-accumulation 2 --max-train-samples 1024 "
            "--gradient-checkpointing --max-steps 30 --save-total-limit 1"
        ),
        1,
        True,
        ["out-pairs"],
        None,
    ),
    "benchmark-reranker-b16": (
        "ir",
        (
            "train-transformer --pairs artifacts/training_pairs.jsonl "
            "--output artifacts/benchmarks/reranker-2048-b16 "
            "--epochs 1 --max-length 2048 --batch-size 16 "
            "--gradient-accumulation 1 --max-train-samples 1024 "
            "--gradient-checkpointing --max-steps 30 --save-total-limit 1"
        ),
        1,
        True,
        ["out-pairs"],
        None,
    ),
    "llm-fixer-smoke": (
        # Smoke LLM fixer: 3 câu miss (157372 vintage / 50608 sibling /
        # 115494 khung-con) + 2 control, Qwen3-1.7B thinking, 2 lượt đảo
        # thứ tự — quyết định sống/chết lever trước khi chi tier-1 (~1h).
        # out-rankings cung cấp dump + oof orders (champion 0.9343).
        "ir",
        "llm-fixer-smoke --k 20",
        2,
        True,
        ["data", "out-rankings"],
        None,
    ),
    "index-dense": (
        # Section production (retrieval.dense) — model/maxlen/batch khớp bộ
        # override cũ; weight không tham gia fingerprint index (chỉ fusion-time).
        "ir",
        "index-dense --config configs/production.yaml",
        3,
        True,
        ["data"],
        "out-index",
    ),
    "index-dense-smoke": (
        "ir",
        (
            "index-dense --config configs/legacy_sparse.yaml "
            "--override retrieval.dense.enabled=true "
            "--override retrieval.dense.model=AITeamVN/Vietnamese_Embedding_v2 "
            "--override retrieval.dense.weight=0.7 "
            "--override retrieval.dense.max_length=512 "
            "--override retrieval.dense.batch_size=64 "
            "--limit 5000 --skip-store"
        ),
        3,
        True,
        ["data"],
        None,
    ),
    "benchmark-reranker-b16-prod": (
        "ir",
        (
            "train-transformer --pairs artifacts/training_pairs_v3.jsonl "
            "--output artifacts/benchmarks/reranker-b16-prod "
            "--epochs 1 --max-length 2048 --batch-size 16 "
            "--gradient-accumulation 1 --max-train-samples 1024 "
            "--gradient-checkpointing --group-by-length --max-steps 30 "
            "--save-total-limit 1"
        ),
        1,
        True,
        ["data", "out-pairs-v3"],
        None,
    ),
    "train-reranker": (
        # Hyperparams sống trong configs/production.yaml (dùng chung local) —
        # 2,351 steps = 1 epoch pairs v3 không dev; runtime 2.13h đo được.
        "ir",
        "train-transformer --config configs/production.yaml",
        10,
        True,
        ["data", "out-pairs-v3"],
        "out-reranker",
    ),
    "train-reranker-micro": (
        "ir",
        (
            "train-transformer --pairs artifacts/training_pairs_v3.jsonl "
            "--output artifacts/models/reranker-lora-micro --max-length 2048 "
            "--gradient-checkpointing --max-steps 844 --batch-size 16 "
            "--gradient-accumulation 1 --save-steps 400 "
            "--pos-per-question 1 --neg-hard-per-question 5 --neg-random-per-question 0"
        ),
        8,
        True,
        ["data", "out-pairs-v3"],
        "out-reranker-micro",
    ),
    "eval-ir-reranker-dev": (
        "ir",
        (
            "evaluate --config configs/legacy_sparse.yaml "
            "--override reranker.type=transformer "
            "--override reranker.model_path=artifacts/models/reranker-lora-micro "
            "--override reranker.candidate_k=40 "
            "--override reranker.batch_size=4 "
            "--override reranker.max_length=2048 "
            "--override reranker.retrieval_blend=0.25 "
            "--questions data/legalir/dev_500.json"
        ),
        3,
        True,
        ["data", "out-reranker-micro"],
        None,
    ),
    "eval-ir-reranker-dev-maxp": (
        "ir",
        (
            "evaluate --config configs/legacy_sparse.yaml "
            "--override reranker.type=transformer "
            "--override reranker.model_path=artifacts/models/reranker-lora-micro "
            "--override reranker.candidate_k=40 "
            "--override reranker.batch_size=4 "
            "--override reranker.max_length=2048 "
            "--override reranker.retrieval_blend=0.25 "
            "--override reranker.chunk_k=3 "
            "--questions data/legalir/dev_500.json"
        ),
        3,
        True,
        ["data", "out-reranker-micro"],
        None,
    ),
    "eval-ir-reranker-dev-maxp-hybrid": (
        "ir",
        (
            "evaluate --config configs/legacy_hybrid.yaml "
            "--override reranker.type=transformer "
            "--override reranker.model_path=artifacts/models/reranker-lora-micro "
            "--override reranker.candidate_k=40 "
            "--override reranker.batch_size=16 "
            "--override reranker.max_length=2048 "
            "--override reranker.retrieval_blend=0.25 "
            "--override reranker.chunk_k=3 "
            "--override retrieval.dense.enabled=true "
            "--override retrieval.dense.model=AITeamVN/Vietnamese_Embedding_v2 "
            "--override retrieval.dense.fusion=rrf "
            "--override retrieval.dense.max_length=512 "
            "--parallel 2 "
            "--questions data/legalir/dev_500.json"
        ),
        3,
        True,
        ["data", "out-index", "out-lexical", "out-reranker-micro"],
        None,
    ),
    "eval-ir-reranker-dev-maxp-hybrid-smoke": (
        "ir",
        (
            "evaluate --config configs/legacy_hybrid.yaml "
            "--override reranker.type=transformer "
            "--override reranker.model_path=artifacts/models/reranker-lora-micro "
            "--override reranker.candidate_k=40 "
            "--override reranker.batch_size=16 "
            "--override reranker.max_length=2048 "
            "--override reranker.retrieval_blend=0.25 "
            "--override reranker.chunk_k=3 "
            "--override retrieval.dense.enabled=true "
            "--override retrieval.dense.model=AITeamVN/Vietnamese_Embedding_v2 "
            "--override retrieval.dense.fusion=rrf "
            "--override retrieval.dense.max_length=512 "
            "--parallel 2 --max-questions 8 "
            "--questions data/legalir/dev_500.json"
        ),
        3,
        True,
        ["data", "out-index", "out-lexical", "out-reranker-micro"],
        None,
    ),
    "debug-dense-fusion": (
        "ir",
        (
            "debug-dense-fusion --config configs/legacy_sparse.yaml "
            "--override reranker.type=transformer "
            "--override reranker.model_path=artifacts/models/reranker-lora-micro "
            "--override reranker.candidate_k=40 "
            "--override reranker.batch_size=16 "
            "--override reranker.max_length=2048 "
            "--override reranker.retrieval_blend=0.25 "
            "--override reranker.chunk_k=3 "
            "--override retrieval.dense.enabled=true "
            "--override retrieval.dense.model=AITeamVN/Vietnamese_Embedding_v2 "
            "--override retrieval.dense.weight=0.7 "
            "--override retrieval.dense.max_length=512 "
            "--questions data/legalir/dev_500.json "
            "--num-questions 200 "
            "--output artifacts/debug_dense_fusion.txt"
        ),
        3,
        True,
        ["data", "out-index", "out-lexical", "out-reranker-micro"],
        None,
    ),
    "audit-ir-dev": (
        "ir",
        (
            "audit --config configs/legacy_sparse.yaml "
            "--override reranker.type=transformer "
            "--override reranker.model_path=artifacts/models/reranker-lora-micro "
            "--override reranker.candidate_k=40 "
            "--override reranker.batch_size=4 "
            "--override reranker.max_length=2048 "
            "--override reranker.retrieval_blend=0.25 "
            "--questions data/legalir/dev_500.json "
            "--output artifacts/audit "
            "--sample-non-gold 30 --sample-gold-chunks 50"
        ),
        3,
        True,
        ["data", "out-reranker-micro"],
        None,
    ),
    "audit-ir-reranker-dev-maxp-hybrid": (
        "ir",
        (
            "audit --config configs/legacy_hybrid.yaml "
            "--override reranker.type=transformer "
            "--override reranker.model_path=artifacts/models/reranker-lora-micro "
            "--override reranker.candidate_k=40 "
            "--override reranker.batch_size=16 "
            "--override reranker.max_length=2048 "
            "--override reranker.retrieval_blend=0.25 "
            "--override reranker.chunk_k=3 "
            "--override retrieval.dense.enabled=true "
            "--override retrieval.dense.model=AITeamVN/Vietnamese_Embedding_v2 "
            "--override retrieval.dense.fusion=rrf "
            "--override retrieval.dense.max_length=512 "
            "--questions data/legalir/dev_500.json "
            "--output artifacts/audit_maxp_hybrid "
            "--sample-non-gold 30 --sample-gold-chunks 50"
        ),
        3,
        True,
        ["data", "out-index", "out-lexical", "out-reranker-micro"],
        None,
    ),
    "audit-ir-dev-ltr": (
        # Re-audit dev 500 dưới ĐÚNG config submission 0.9277 (chunk_k=5 + LTR)
        # — bản đồ miss còn lại (outside / rank_6_20 / rank_21_40) thay số
        # pre-LTR 26/08 đã stale, quyết định lever kế (scorer vs candidates).
        "ir",
        (
            "audit --config configs/legacy_hybrid.yaml "
            "--override reranker.type=transformer "
            "--override reranker.model_path=artifacts/models/reranker-lora-micro "
            "--override reranker.candidate_k=40 "
            "--override reranker.batch_size=16 "
            "--override reranker.max_length=2048 "
            "--override reranker.retrieval_blend=0.25 "
            "--override reranker.chunk_k=5 "
            "--override reranker.ltr_model=artifacts/ltr_rerank.txt "
            "--override retrieval.dense.enabled=true "
            "--override retrieval.dense.model=AITeamVN/Vietnamese_Embedding_v2 "
            "--override retrieval.dense.fusion=rrf "
            "--override retrieval.dense.max_length=512 "
            "--questions data/legalir/dev_500.json "
            "--output artifacts/audit_ltr "
            "--sample-non-gold 30 --sample-gold-chunks 50"
        ),
        3,
        True,
        ["data", "out-index", "out-lexical", "out-reranker-micro", "out-rankings"],
        None,
    ),
    "bench-dense-pool": (
        "ir",
        (
            "bench-dense-pool --config configs/legacy_sparse.yaml "
            "--questions data/legalir/dev_500.json "
            "--model AITeamVN/Vietnamese_Embedding_v2 "
            "--top-chunks 200 --batch-size 64 --max-seq 512 "
            "--output artifacts/bench_dense.json"
        ),
        3,
        True,
        ["data"],
        None,
    ),
    "predict-ir-sparse": (
        "ir",
        "predict --config configs/legacy_sparse.yaml --override reranker.type=none",
        3,
        False,
        ["data"],
        None,
    ),
    "predict-ir": (
        "ir",
        "predict --config configs/legacy_hybrid.yaml --override reranker.type=none",
        8,
        True,
        ["data", "out-index", "out-lexical"],
        None,
    ),
    "predict-ir-rerank": (
        "ir",
        (
            "predict --config configs/legacy_sparse.yaml "
            "--override reranker.type=transformer "
            "--override reranker.model_path=artifacts/models/reranker-lora "
            "--override reranker.candidate_k=40 "
            "--override reranker.batch_size=4 "
            "--override reranker.max_length=2048 "
            "--override reranker.retrieval_blend=0.25"
        ),
        8,
        True,
        ["data", "out-reranker"],
        None,
    ),
    "predict-ir-rerank-micro": (
        "ir",
        (
            "predict --config configs/legacy_sparse.yaml "
            "--override reranker.type=transformer "
            "--override reranker.model_path=artifacts/models/reranker-lora-micro "
            "--override reranker.candidate_k=40 "
            "--override reranker.batch_size=4 "
            "--override reranker.max_length=2048 "
            "--override reranker.retrieval_blend=0.25"
        ),
        8,
        True,
        ["data", "out-reranker-micro"],
        None,
    ),
    "predict-ir-rerank-micro-maxp": (
        "ir",
        (
            "predict --config configs/legacy_sparse.yaml "
            "--override reranker.type=transformer "
            "--override reranker.model_path=artifacts/models/reranker-lora-micro "
            "--override reranker.candidate_k=40 "
            "--override reranker.batch_size=16 "
            "--override reranker.max_length=2048 "
            "--override reranker.retrieval_blend=0.25 "
            "--override reranker.chunk_k=3 "
            "--parallel 2"
        ),
        8,
        True,
        ["data", "out-index", "out-lexical", "out-reranker-micro"],
        None,
    ),
    "predict-ir-rerank-micro-maxp-chunkk5": (
        "ir",
        (
            "predict --config configs/legacy_sparse.yaml "
            "--override reranker.type=transformer "
            "--override reranker.model_path=artifacts/models/reranker-lora-micro "
            "--override reranker.candidate_k=40 "
            "--override reranker.batch_size=16 "
            "--override reranker.max_length=2048 "
            "--override reranker.retrieval_blend=0.25 "
            "--override reranker.chunk_k=5 "
            "--parallel 2"
        ),
        8,
        True,
        ["data", "out-index", "out-lexical", "out-reranker-micro"],
        None,
    ),
    "eval-ir-reranker-dev-maxp-hybrid-chunkk5": (
        "ir",
        (
            "evaluate --config configs/legacy_hybrid.yaml "
            "--override reranker.type=transformer "
            "--override reranker.model_path=artifacts/models/reranker-lora-micro "
            "--override reranker.candidate_k=40 "
            "--override reranker.batch_size=16 "
            "--override reranker.max_length=2048 "
            "--override reranker.retrieval_blend=0.25 "
            "--override reranker.chunk_k=5 "
            "--override retrieval.dense.enabled=true "
            "--override retrieval.dense.model=AITeamVN/Vietnamese_Embedding_v2 "
            "--override retrieval.dense.fusion=rrf "
            "--override retrieval.dense.max_length=512 "
            "--parallel 2 "
            "--questions data/legalir/dev_500.json"
        ),
        3,
        True,
        ["data", "out-index", "out-lexical", "out-reranker-micro"],
        None,
    ),
    "eval-ir-reranker-dev-maxp-hybrid-chunkk5-full": (
        # Gate 1 cho full-v3-sạch (2,351 steps = 1 epoch): config production (reranker)
        # (adapter reranker-lora + chunk_k=5 + dense rrf — mirrors mốc 0.9067).
        # --rankings-out ghi dump 6 scores×40 candidates cùng kernel (bài học
        # 02/09: đừng sót kernel dump riêng) — tên file RIÊNG, không đè
        # rankings_dev_full.json (dump champion v3) nếu gate FAIL.
        "ir",
        (
            "evaluate --config configs/production.yaml "
            "--rankings-out artifacts/rankings_dev_full_v3full.json "
            "--parallel 2 "
            "--questions data/legalir/dev_500.json"
        ),
        3,
        True,
        ["data", "out-index", "out-lexical", "out-reranker"],
        None,
    ),
    "dump-rankings-dev": (
        # Dump rankings ĐẦY ĐỦ 6 scores/doc cho 500 câu dev (config tốt nhất
        # chunk_k=5) → push out-rankings — đầu vào cho step train-ltr.
        "ir",
        (
            "evaluate --config configs/legacy_hybrid.yaml "
            "--override reranker.type=transformer "
            "--override reranker.model_path=artifacts/models/reranker-lora-micro "
            "--override reranker.candidate_k=40 "
            "--override reranker.batch_size=16 "
            "--override reranker.max_length=2048 "
            "--override reranker.retrieval_blend=0.25 "
            "--override reranker.chunk_k=5 "
            "--override retrieval.dense.enabled=true "
            "--override retrieval.dense.model=AITeamVN/Vietnamese_Embedding_v2 "
            "--override retrieval.dense.fusion=rrf "
            "--override retrieval.dense.max_length=512 "
            "--parallel 2 "
            "--rankings-out artifacts/rankings_dev_full.json "
            "--questions data/legalir/dev_500.json"
        ),
        3,
        True,
        ["data", "out-index", "out-lexical", "out-reranker-micro"],
        "out-rankings",
    ),
    "dump-rankings-dev-chunk-dense": (
        # Dump rankings 500 câu dev dưới chunk_selection=dense (eval ĐẠT gate
        # +0.6: 0.9127 vs 0.9067) — đầu vào train LTR v2 (booster mới).
        # KHÔNG push out-rankings: dataset đó do local push-dataset quản —
        # kernel thiếu ltr_rerank.txt (booster train local SAU dump).
        # KHÔNG --max-questions (dump phải đủ 500 — v35 Smoke dump 8 câu đè
        # production dump local, restore từ backup *_sparse).
        "ir",
        (
            "evaluate --config configs/legacy_hybrid.yaml "
            "--override reranker.type=transformer "
            "--override reranker.model_path=artifacts/models/reranker-lora-micro "
            "--override reranker.candidate_k=40 "
            "--override reranker.batch_size=16 "
            "--override reranker.max_length=2048 "
            "--override reranker.retrieval_blend=0.25 "
            "--override reranker.chunk_k=5 "
            "--override reranker.chunk_selection=dense "
            "--override retrieval.dense.enabled=true "
            "--override retrieval.dense.model=AITeamVN/Vietnamese_Embedding_v2 "
            "--override retrieval.dense.fusion=rrf "
            "--override retrieval.dense.max_length=512 "
            "--parallel 2 "
            "--rankings-out artifacts/rankings_dev_full.json "
            "--questions data/legalir/dev_500.json"
        ),
        3,
        True,
        ["data", "out-index", "out-lexical", "out-reranker-micro"],
        None,
    ),
    "train-ltr": (
        # LTR combiner - LightGBM OOF 5-fold tr�n rankings dump (CPU kernel,
        # kh�ng t?n quota GPU). In gain paired vs baseline ngay cu?i log.
        # Params trong configs/production.yaml (dùng chung local).
        "ir",
        "train-ltr --config configs/production.yaml",
        3,
        False,
        ["data", "out-rankings"],
        None,
    ),
    "eval-ir-reranker-dev-maxp-chunkk5-ltr-smoke": (
        # Smoke LTR: 8 câu, không push — kiểm chứng nạp booster + rescore
        # head-40 chạy trơn trước khi chi 3h kernel eval full.
        "ir",
        (
            "evaluate --config configs/legacy_hybrid.yaml "
            "--override reranker.type=transformer "
            "--override reranker.model_path=artifacts/models/reranker-lora-micro "
            "--override reranker.candidate_k=40 "
            "--override reranker.batch_size=16 "
            "--override reranker.max_length=2048 "
            "--override reranker.retrieval_blend=0.25 "
            "--override reranker.chunk_k=5 "
            "--override reranker.ltr_model=artifacts/ltr_rerank.txt "
            "--override retrieval.dense.enabled=true "
            "--override retrieval.dense.model=AITeamVN/Vietnamese_Embedding_v2 "
            "--override retrieval.dense.fusion=rrf "
            "--override retrieval.dense.max_length=512 "
            "--parallel 2 "
            "--max-questions 8 "
            "--questions data/legalir/dev_500.json"
        ),
        3,
        True,
        ["data", "out-index", "out-lexical", "out-reranker-micro", "out-rankings"],
        None,
    ),
    "eval-ir-reranker-dev-maxp-chunkk5-ltr": (
        # Eval dev 500 câu với LTR combiner — so paired với eval chunkk5
        # (0.9067) cùng config dump (dense rrf bật, reranker-lora-micro).
        "ir",
        (
            "evaluate --config configs/legacy_hybrid.yaml "
            "--override reranker.type=transformer "
            "--override reranker.model_path=artifacts/models/reranker-lora-micro "
            "--override reranker.candidate_k=40 "
            "--override reranker.batch_size=16 "
            "--override reranker.max_length=2048 "
            "--override reranker.retrieval_blend=0.25 "
            "--override reranker.chunk_k=5 "
            "--override reranker.ltr_model=artifacts/ltr_rerank.txt "
            "--override retrieval.dense.enabled=true "
            "--override retrieval.dense.model=AITeamVN/Vietnamese_Embedding_v2 "
            "--override retrieval.dense.fusion=rrf "
            "--override retrieval.dense.max_length=512 "
            "--parallel 2 "
            "--questions data/legalir/dev_500.json"
        ),
        3,
        True,
        ["data", "out-index", "out-lexical", "out-reranker-micro", "out-rankings"],
        None,
    ),
    "eval-ir-chunk-dense": (
        # MaxP chọn top-k passage/doc theo DENSE thay vì sparse
        # (reranker.chunk_selection=dense) — đánh bucket C (chunk-selection
        # failure ~30% blockers). Dense chunks trùng khớp 1:1 lexical chunks
        # (production dense thừa kế chunking lexical) → mapping identity.
        # Mirror eval chunkk5 (0.9067) — paired, KHÔNG LTR.
        "ir",
        (
            "evaluate --config configs/legacy_hybrid.yaml "
            "--override reranker.type=transformer "
            "--override reranker.model_path=artifacts/models/reranker-lora-micro "
            "--override reranker.candidate_k=40 "
            "--override reranker.batch_size=16 "
            "--override reranker.max_length=2048 "
            "--override reranker.retrieval_blend=0.25 "
            "--override reranker.chunk_k=5 "
            "--override reranker.chunk_selection=dense "
            "--override retrieval.dense.enabled=true "
            "--override retrieval.dense.model=AITeamVN/Vietnamese_Embedding_v2 "
            "--override retrieval.dense.fusion=rrf "
            "--override retrieval.dense.max_length=512 "
            "--parallel 2 "
            "--questions data/legalir/dev_500.json"
        ),
        3,
        True,
        ["data", "out-index", "out-lexical", "out-reranker-micro"],
        None,
    ),
    "predict-ir-rerank-micro-maxp-chunkk5-ltr": (
        # Predict test với LTR combiner — bật dense rrf để ĐÚNG phân phối lúc
        # train (dense_score phải biến thiên như trong rankings dump, nếu tắt
        # dense thì dense_score all-zero → model rơi nhầm nhánh "dense thấp").
        "ir",
        (
            "predict --config configs/legacy_hybrid.yaml "
            "--override reranker.type=transformer "
            "--override reranker.model_path=artifacts/models/reranker-lora-micro "
            "--override reranker.candidate_k=40 "
            "--override reranker.batch_size=16 "
            "--override reranker.max_length=2048 "
            "--override reranker.retrieval_blend=0.25 "
            "--override reranker.chunk_k=5 "
            "--override reranker.ltr_model=artifacts/ltr_rerank.txt "
            "--override retrieval.dense.enabled=true "
            "--override retrieval.dense.model=AITeamVN/Vietnamese_Embedding_v2 "
            "--override retrieval.dense.fusion=rrf "
            "--override retrieval.dense.max_length=512 "
            "--parallel 2"
        ),
        8,
        True,
        ["data", "out-index", "out-lexical", "out-reranker-micro", "out-rankings"],
        None,
    ),
    "predict-ir-chunk-sparse-ltr-cross": (
        # Predict test với booster v3 (6 cross-candidate hierarchy features,
        # OOF 0.9477 dev — +0.71 vs v1) — pipeline giữ nguyên sparse-selection,
        # chỉ đổi booster. out-rankings mới phải chứa ltr_rerank_cross_sparse.txt.
        "ir",
        (
            "predict --config configs/legacy_hybrid.yaml "
            "--override reranker.type=transformer "
            "--override reranker.model_path=artifacts/models/reranker-lora-micro "
            "--override reranker.candidate_k=40 "
            "--override reranker.batch_size=16 "
            "--override reranker.max_length=2048 "
            "--override reranker.retrieval_blend=0.25 "
            "--override reranker.chunk_k=5 "
            "--override reranker.ltr_model=artifacts/ltr_rerank_cross_sparse.txt "
            "--override retrieval.dense.enabled=true "
            "--override retrieval.dense.model=AITeamVN/Vietnamese_Embedding_v2 "
            "--override retrieval.dense.fusion=rrf "
            "--override retrieval.dense.max_length=512 "
            "--parallel 2"
        ),
        8,
        True,
        ["data", "out-index", "out-lexical", "out-reranker-micro", "out-rankings"],
        None,
    ),
    "predict-ir-chunk-sparse-ltr-cross-full": (
        # Submission full-v3-sạch: adapter reranker-lora (1 epoch, dev pre-LTR
        # 0.9177 vs 0.9067) + booster LTR trên dump mới (OOF 0.9518 vs 0.9477).
        # Gate 2 PASS 02/09. out-rankings mới phải chứa ltr_rerank_cross_fullv3.txt.
        # Config production.yaml (reranker + ltr_model) — dùng chung local.
        "ir",
        "predict --config configs/production.yaml --parallel 2",
        8,
        True,
        ["data", "out-index", "out-lexical", "out-reranker", "out-rankings"],
        None,
    ),
    "predict-qa": (
        "qa",
        "predict --config configs/qa.yaml",
        8,
        True,
        ["data"],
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
}

# name → (slug, [thư mục nguồn local]) — nguồn được copy vào staging khi push.
DATASETS: dict[str, tuple[str, list[Path]]] = {
    "data": ("legalir-data", [ROOT / "data" / "legalir", ROOT / "data" / "legalqa"]),
    "out-index": ("legalir-out-index", [ROOT / "data" / "out" / "index"]),
    "out-pairs": ("legalir-out-pairs", [ROOT / "data" / "out" / "pairs"]),
    "out-pairs-v3": (
        "legalir-out-pairs-v3",
        [
            ROOT / "data" / "out" / "pairs-v3" / "training_pairs_v3.jsonl",
            ROOT / "data" / "out" / "pairs-v3" / "training_pairs_v3_full.jsonl",
        ],
    ),
    "out-reranker": ("legalir-out-reranker", [ROOT / "data" / "out" / "reranker"]),
    "out-reranker-micro": (
        "legalir-out-reranker-micro",
        [ROOT / "data" / "out" / "reranker-micro"],
    ),
    "out-lexical": (
        "legalir-out-lexical",
        [ROOT / "artifacts" / "dense_cache" / "lexical_71156fdaa93cd68f3bfc.joblib"],
    ),
    "out-rankings": (
        "legalir-out-rankings",
        [
            ROOT / "artifacts" / "rankings_dev_full.json",
            ROOT / "artifacts" / "ltr_rerank.txt",
            ROOT / "artifacts" / "ltr_rerank_cross_sparse.txt",
            ROOT / "artifacts" / "ltr_rerank_cross_fullv3.txt",
            ROOT / "artifacts" / "ltr_oof_orders.json",
        ],
    ),
}


# File sản phẩm bắt buộc theo step — finish_run assert sau pull để lỗi kiểu
# v14 (kernel exit 0 nhưng thiếu model do _MOUNT_SKIP) không lọt qua âm thầm.
REQUIRED_OUTPUTS: dict[str, tuple[str, ...]] = {
    "dump-rankings-dev": ("artifacts/rankings_dev_full.json",),
    "dump-rankings-dev-chunk-dense": ("artifacts/rankings_dev_full.json",),
    "dump-rankings-dev-smoke": ("artifacts/rankings_dev_full.json",),
    "train-ltr": ("artifacts/ltr_rerank.txt",),
    "eval-candidates-dev": ("artifacts/candidates_dev.json",),
    "audit-ir-dev-ltr": ("artifacts/audit_ltr/report.json",),
}


# Chain orchestration chỉ kiểm tra các sản phẩm local sau khi `cmd_run` đã
# pull output. Không thêm các output này vào REQUIRED_OUTPUTS để giữ nguyên
# hành vi của các lệnh `run <step>` đơn lẻ.
CHAIN_STEPS: dict[str, tuple[str, ...]] = {
    "train-reranker": (
        "train-reranker",
        "eval-ir-reranker-dev-maxp-hybrid-chunkk5-full",
        "train-ltr",
        "predict-ir-chunk-sparse-ltr-cross-full",
    ),
}

CHAIN_LOCAL_OUTPUTS: dict[str, tuple[str, ...]] = {
    "train-reranker": ("artifacts/models/reranker-lora/adapter_model.safetensors",),
    "eval-ir-reranker-dev-maxp-hybrid-chunkk5-full": (
        "artifacts/rankings_dev_full.json",
    ),
    "train-ltr": ("artifacts/ltr_rerank_cross_fullv3.txt",),
    "predict-ir-chunk-sparse-ltr-cross-full": (
        "submissions/ir/submission.json",
        "submissions/ir/submission.zip",
    ),
}

# Các step này tự publish output trong kernel; train-ltr là ngoại lệ và được
# push local bằng cmd_push_dataset sau khi output đã được pull/kiểm tra.
CHAIN_DATASET_OUTPUTS: dict[str, str] = {
    "train-reranker": "out-reranker",
    "eval-ir-reranker-dev-maxp-hybrid-chunkk5-full": "out-rankings",
    "train-ltr": "out-rankings",
}


def die(message: str) -> None:
    logger.error(message)
    sys.exit(1)


def load_env() -> dict[str, str]:
    env: dict[str, str] = {}
    if ENV_FILE.exists():
        # Windows tools may save `.env` as UTF-16 (often with a BOM). Read
        # the BOM explicitly so the CLI remains compatible with either format.
        raw = ENV_FILE.read_bytes()
        if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
            encoding = "utf-16"
        else:
            encoding = "utf-8-sig"
        for line in raw.decode(encoding).splitlines():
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


def username() -> str:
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
    *args: str, check: bool = True, capture: bool = True
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        ["kaggle", *args],
        env=kaggle_env(),
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=capture,
        check=False,
    )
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


def pack_source() -> str:
    """Zip source (src/configs/scripts/data-sample + pyproject + README) → gzip → base64.

    KHÔNG nhúng .env (kernel không push dataset nên không cần secrets).
    """
    keep_tops = {"src", "configs", "scripts", "data", "pyproject.toml", "README.md"}
    exclude_dirs = {
        ".venv",
        ".uv-cache",
        ".cache",
        ".pytest_cache",
        ".ruff_cache",
        "__pycache__",
        "kaggle",
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for path in sorted(ROOT.rglob("*")):
            if not path.is_file():
                continue
            parts = path.relative_to(ROOT).parts
            if any(part in exclude_dirs for part in path.parts):
                continue
            if parts[0] == "data":
                if len(parts) < 2 or parts[1] != "sample":
                    continue
            elif parts[0] not in keep_tops:
                continue
            archive.write(path, path.relative_to(ROOT).as_posix())
    return base64.b64encode(gzip.compress(buffer.getvalue(), compresslevel=9)).decode("ascii")


def env_vars_block() -> str:
    """Toàn bộ env từ .env cho kernel (gồm KAGGLE_* để kernel push dataset)."""
    return json.dumps(
        [(key, value) for key, value in load_env().items() if value]
    )


def render_script(module: str, args: str, mounts: list[str], push_dataset: str | None) -> str:
    source = RUNTIME.read_text(encoding="utf-8")
    replacements = {
        "__B64_ZIP__": json.dumps(pack_source()),
        "__MODULE__": json.dumps(module),
        "__ARGS__": json.dumps(args.split()),
        "__MOUNTS__": json.dumps(mounts),
        "__ENV_VARS__": env_vars_block(),
        "__PUSH_DATASET__": json.dumps(push_dataset) if push_dataset else "None",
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


def push_kernel(module: str, args: str, use_gpu: bool, mounts: list[str], push_dataset: str | None) -> None:
    KERNEL_DIR.mkdir(parents=True, exist_ok=True)
    (KERNEL_DIR / "kaggle_run.py").write_text(
        render_script(module, args, mounts, push_dataset), encoding="utf-8"
    )
    write_metadata(use_gpu, mounts)
    logger.info(
        "→ Push kernel '%s/%s' (mounts: %s, gpu=%s)...",
        username(),
        KERNEL_SLUG_NAME,
        mounts,
        use_gpu,
    )
    kaggle("kernels", "push", "-p", str(KERNEL_DIR), capture=False)


# ---------------------------------------------------------------------------
# Dataset (input thuần — push thủ công từ local)
# ---------------------------------------------------------------------------


def dataset_status(slug: str) -> tuple[str | None, int | None]:
    """(status, current_version_number) — None khi dataset chưa tồn tại."""
    result = kaggle("datasets", "status", f"{username()}/{slug}", "--format", "json", check=False)
    if result.returncode != 0:
        return None, None
    try:
        data = json.loads(result.stdout)
        return data.get("status"), data.get("current_version_number")
    except (json.JSONDecodeError, AttributeError):
        return None, None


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
    staging.mkdir(parents=True, exist_ok=True)
    for source in sources:
        if source.is_file():
            target = staging / source.name
            if target.exists():
                target.unlink()
            shutil.copy2(source, target)
            continue
        if not source.is_dir():
            logger.warning("Bỏ qua %s (chưa tồn tại)", source)
            continue
        target = staging / source.name
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(source, target)
    (staging / ".keep").write_text("keep", encoding="utf-8")
    (staging / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "id": f"{username()}/{slug}",
                "title": f"LegalIR {name}",
                "licenses": [{"name": "unknown"}],
            }
        ),
        encoding="utf-8",
    )
    _, old_version = dataset_status(slug)
    if old_version is None:
        logger.info("Dataset %s chưa tồn tại — tạo mới", slug)
        result = kaggle("datasets", "create", "-p", str(staging), "--dir-mode", "zip", check=False)
        if result.returncode != 0:
            die("Tạo dataset thất bại:\n" + (result.stderr or result.stdout or ""))
    else:
        logger.info("Dataset %s (v%d) — push version mới", slug, old_version)
        kaggle("datasets", "version", "-p", str(staging), "-m", "update", "--dir-mode", "zip")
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
        # Kaggle reports cancellation as a terminal state too.  Without this
        # branch the local watcher keeps polling forever after the remote
        # kernel has already stopped.
        if status in ("complete", "error", *CANCELLED_KERNEL_STATUSES):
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
    if status in CANCELLED_KERNEL_STATUSES:
        clear_state()
        logger.info("→ Kernel đã bị hủy trên Kaggle — đã xóa local run-state")
        return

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
        clear_state()
        logger.info("→ Kernel error — xem log ở trên hoặc mở web: %s", kernel_url())
        sys.exit(1)


def _parse_run_overrides(raw_args: tuple[str, ...]) -> list[str]:
    """Parse the optional config overrides accepted after ``run <step>``.

    The local controller has its own small command dispatcher, while the
    command executed inside Kaggle uses the regular ``legal`` parser.  Keep
    the boundary explicit here so ``run step --override key=value`` is
    forwarded as two arguments instead of being passed to ``cmd_run`` as
    unexpected positional parameters.
    """
    if not raw_args:
        return []
    if len(raw_args) % 2:
        die("`run` override phải có dạng: --override KEY=VALUE")
    overrides: list[str] = []
    for index in range(0, len(raw_args), 2):
        flag, value = raw_args[index : index + 2]
        if flag != "--override" or "=" not in value:
            die("`run` override phải có dạng: --override KEY=VALUE")
        overrides.append(value)
    return overrides


def cmd_run(step: str, *raw_args: str) -> None:
    if step not in STEPS:
        die(f"Step không hợp lệ: {step} (có: {', '.join(STEPS)})")
    module, args, _, use_gpu, mounts, push_dataset = STEPS[step]
    overrides = _parse_run_overrides(raw_args)
    if overrides:
        args = f"{args} " + " ".join(f"--override {override}" for override in overrides)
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
    for name in mounts:
        slug = DATASETS[name][0]
        if dataset_status(slug)[0] is None:
            die(
                f"Dataset {slug} chưa tồn tại — chạy: python scripts/kaggle_cli.py push-dataset {name}"
            )
    push_kernel(module, args, use_gpu, mounts, push_dataset)
    save_state(step)
    logger.info("→ VM: python -m legal.cli --task %s %s", module, args)
    try:
        status = poll_kernel()
    except KeyboardInterrupt:
        logger.warning("Đã ngắt local. Kernel vẫn chạy — chạy lại `run <step>` để tiếp tục")
        sys.exit(130)
    finish_run(step, status)


def _parse_chain_args(raw_args: tuple[str, ...]) -> tuple[str, int, str]:
    """Parse the small, controller-only interface for ``run-chain``."""
    if not raw_args or raw_args[0] not in CHAIN_STEPS:
        allowed = ", ".join(CHAIN_STEPS)
        die(f"Chain bắt đầu không hợp lệ. Dùng: run-chain <start-step>; có: {allowed}")
    start_step = raw_args[0]
    delay_seconds = 30
    run_id: str | None = None
    index = 1
    while index < len(raw_args):
        flag = raw_args[index]
        if flag in ("--delay", "--delay-seconds"):
            if index + 1 >= len(raw_args):
                die(f"{flag} cần giá trị 30 hoặc 60")
            try:
                delay_seconds = int(raw_args[index + 1])
            except ValueError:
                die(f"{flag} cần giá trị 30 hoặc 60")
            if delay_seconds not in (30, 60):
                die("Delay chỉ được là 30 hoặc 60 giây")
            index += 2
            continue
        if flag == "--run-id":
            if index + 1 >= len(raw_args):
                die("--run-id cần một giá trị")
            run_id = raw_args[index + 1]
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", run_id):
                die("--run-id chỉ được chứa chữ, số, '.', '_' hoặc '-'")
            index += 2
            continue
        die(
            "Tham số chain không hợp lệ. Dùng: "
            "run-chain train-reranker --delay-seconds 30|60 [--run-id ID]"
        )
    if run_id is None:
        # Timestamp + suffix để hai lần khởi chạy trong cùng một giây vẫn khác
        # nhau. Đây cũng là tên thư mục marker để resume chain có chủ đích.
        run_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{time.time_ns() % 1_000_000:06d}"
    return start_step, delay_seconds, run_id


def _chain_marker_path(run_dir: Path, step: str) -> Path:
    return run_dir / f"{step}.complete.json"


def _chain_has_valid_marker(run_dir: Path, step: str) -> bool:
    marker = _chain_marker_path(run_dir, step)
    if not marker.is_file():
        return False
    try:
        payload = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if payload.get("status") != "complete":
        return False
    return all((ROOT / path).is_file() for path in CHAIN_LOCAL_OUTPUTS[step])


def _write_chain_marker(run_dir: Path, run_id: str, step: str) -> None:
    outputs: dict[str, dict[str, int]] = {}
    for relative in CHAIN_LOCAL_OUTPUTS[step]:
        path = ROOT / relative
        stat = path.stat()
        outputs[relative] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    marker = _chain_marker_path(run_dir, step)
    marker.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "step": step,
                "status": "complete",
                "completed_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
                "outputs": outputs,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _assert_chain_local_outputs(step: str) -> None:
    missing = [
        relative
        for relative in CHAIN_LOCAL_OUTPUTS[step]
        if not (ROOT / relative).is_file()
    ]
    if missing:
        die(
            f"Chain dừng: step '{step}' đã báo complete nhưng thiếu output local: "
            + ", ".join(missing)
        )


def _snapshot_chain_outputs(step: str) -> dict[str, tuple[int, int, int] | None]:
    """Capture local file metadata so an old output cannot satisfy a new step."""
    snapshot: dict[str, tuple[int, int, int] | None] = {}
    for relative in CHAIN_LOCAL_OUTPUTS[step]:
        path = ROOT / relative
        if not path.is_file():
            snapshot[relative] = None
            continue
        stat = path.stat()
        snapshot[relative] = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    return snapshot


def _assert_chain_outputs_fresh(
    step: str, before: dict[str, tuple[int, int, int] | None]
) -> None:
    unchanged: list[str] = []
    for relative in CHAIN_LOCAL_OUTPUTS[step]:
        path = ROOT / relative
        stat = path.stat()
        after = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if before.get(relative) is not None and before[relative] == after:
            unchanged.append(relative)
    if unchanged:
        die(
            f"Chain dừng: step '{step}' có output local không thay đổi sau khi pull: "
            + ", ".join(unchanged)
        )


def _dataset_version(name: str) -> tuple[str | None, int | None]:
    slug = DATASETS[name][0]
    return dataset_status(slug)


def _assert_chain_dataset_published(
    name: str, previous_version: int | None, step: str
) -> None:
    status, version = _dataset_version(name)
    if status != "ready" or version is None:
        die(
            f"Chain dừng: output dataset {name} của step '{step}' "
            f"chưa ready (status={status!r}, version={version!r})"
        )
    if previous_version is not None and version <= previous_version:
        die(
            f"Chain dừng: dataset {name} chưa lên version mới "
            f"(cũ={previous_version}, hiện tại={version})"
        )
    logger.info("→ Chain xác nhận %s ready (v%d) sau step '%s'", name, version, step)


def cmd_run_chain(*raw_args: str) -> None:
    """Run the existing production steps sequentially from a selected step."""
    start_step, delay_seconds, run_id = _parse_chain_args(raw_args)
    steps = CHAIN_STEPS[start_step]
    first_index = steps.index(start_step)
    run_dir = KAGGLE_DIR / "chain-runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    logger.info(
        "→ Chain %s bắt đầu từ '%s' (delay sau mỗi step: %ds)",
        run_id,
        start_step,
        delay_seconds,
    )

    for offset, step in enumerate(steps[first_index:], start=first_index):
        dataset_name = CHAIN_DATASET_OUTPUTS.get(step)
        if _chain_has_valid_marker(run_dir, step):
            logger.info("→ Chain %s: bỏ qua '%s' (marker local đã complete)", run_id, step)
            if dataset_name:
                status, version = _dataset_version(dataset_name)
                if status != "ready" or version is None:
                    die(
                        f"Chain dừng: dataset {dataset_name} của marker '{step}' "
                        f"không ready (status={status!r}, version={version!r})"
                    )
            continue

        state = load_state()
        if state and state.get("step") != step:
            die(
                f"Đang có job khác trong {STATE_FILE}: '{state.get('step')}'. "
                "Hãy theo dõi/xử lý job đó trước khi chạy chain."
            )
        before_outputs = _snapshot_chain_outputs(step)
        _, previous_version = _dataset_version(dataset_name) if dataset_name else (None, None)

        logger.info("→ Chain %s: chạy step %d/%d '%s'", run_id, offset + 1, len(steps), step)
        cmd_run(step)
        _assert_chain_local_outputs(step)
        _assert_chain_outputs_fresh(step, before_outputs)

        # train-ltr không tự publish dataset. Push sau khi output đã được
        # pull và kiểm tra local; các step khác tự push trong Kaggle runtime.
        if step == "train-ltr":
            logger.info("→ Chain %s: push out-rankings sau khi train-ltr local complete", run_id)
            cmd_push_dataset("out-rankings")
        if dataset_name:
            _assert_chain_dataset_published(dataset_name, previous_version, step)

        _write_chain_marker(run_dir, run_id, step)
        logger.info("→ Chain %s: marker complete cho '%s'", run_id, step)
        if offset < len(steps) - 1:
            logger.info(
                "→ Chain %s: đợi %ds trước step kế tiếp", run_id, delay_seconds
            )
            time.sleep(delay_seconds)

    logger.info("→ Chain %s hoàn tất toàn bộ từ '%s'", run_id, start_step)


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
