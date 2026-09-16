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
cmd: run <step> [--push-only] | run-chain [--fast] [--from X --to Y] | push-dataset <name> | pull-output | status | clear-state

Chain chính thức (data → submission, T4×2): index-lexical → index-dense →
retrieve-candidates → score-zeroshot → mine-pairs-v3 → train-reranker →
eval-...-full (gate 1 + dump) → train-ltr → predict-ir-chunk-sparse-ltr-cross-full. Chi tiết:
docs/kaggle_workflow.md.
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
    "mine-pairs-v3-legacy": (
        # Chain step — mine pairs đúng champion protocol 17/08 (1 pos + 5 hard,
        # KHÔNG dev). Mount out-lexical để skip fit TF-IDF.
        # Push chỉ out-pairs-v3 (bỏ out-lexical — dùng index-lexical step riêng).
        # ⚠️ LEGACY — dùng mine-pairs-v3 mới (split retrieve/score/mine).
        "ir",
        "mine-negatives --config configs/production.yaml",
        4,
        False,
        ["data", "out-lexical"],
        "out-pairs-v3",
    ),
    "mine-pairs-v3-hybrid": (
        # Stage-aware mining: cửa sổ candidate = chunks trong top-40 docs RRF
        # hybrid. Yêu cầu out-index + out-lexical. Push chỉ out-pairs-hybrid.
        "ir",
        "mine-negatives --config configs/production.yaml --use-hybrid-candidates",
        4,
        False,
        ["data", "out-lexical", "out-index"],
        "out-pairs-hybrid",
    ),
    "mine-pairs-v2-reranker": (
        # Reranker mining: zero-shot bge-reranker-v2-m3 score cho positive
        # selection (max reranker score) + negative filtering (PercPos 0.95).
        # Yêu cầu out-lexical + out-reranker (stock bge-reranker-v2-m3).
        "ir",
        (
            "mine-negatives --config configs/production.yaml"
            " --mine-score-source reranker --perc-pos 0.95"
        ),
        4,
        False,
        ["data", "out-lexical", "out-reranker"],
        "out-pairs-v2",
    ),
    "retrieve-candidates": (
        # Retrieve hybrid RRF top-40 docs × top-5 chunks (mirrors inference: rrf_fuse + MaxP chunk_k).
        # Window = đúng cửa sổ serve (40 docs × 5 chunk/doc → 200/câu) để zero-shot phơi điểm yếu reranker.
        "ir",
        "retrieve-candidates --config configs/production.yaml",
        4,
        True,
        ["data", "out-index", "out-lexical"],
        "out-candidates",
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
    "mine-pairs-v3": (
        # Mine training pairs từ candidates + reranker scores — CPU.
        # Paradigm mới: mine trên điểm yếu reranker (positive = max reranker score
        # trong gold chunks; negatives = reranker-ranked hard negatives dưới PercPos).
        "ir",
        "mine-pairs --config configs/production.yaml",
        4,
        False,
        ["data", "out-candidates", "out-scores"],
        "out-pairs-v3",
    ),
    "sweep-chunk-n": (
        "ir",
        "mine-negatives --config configs/legacy_sparse.yaml --sweep --max-questions 1000",
        1,
        False,
        ["data"],
        None,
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
    "train-reranker": (
        # Hyperparams sống trong configs/production.yaml (dùng chung local) —
        # 2,351 steps = 1 epoch pairs v3 không dev; runtime 2.13h đo được.
        "ir",
        "train-transformer --config configs/production.yaml",
        10,
        True,
        ["data", "out-pairs-v2"],
        "out-reranker",
    ),
    "train-reranker-micro": (
        "ir",
        (
            "train-transformer --pairs artifacts/training_pairs_v3.jsonl "
            "--output artifacts/models/reranker-lora-micro --max-length 2048 "
            "--gradient-checkpointing --max-steps 844 --batch-size 16 "
            "--gradient-accumulation 1 --save-steps 400 --seed 2026 "
            "--pos-per-question 1 --neg-hard-per-question 5 --neg-random-per-question 0"
        ),
        8,
        True,
        ["data", "out-pairs-v3"],
        "out-reranker-micro",
    ),
    "train-reranker-micro-hybrid": (
        # A/B data (fix mismatch 13/09): cùng config micro, base BGE,
        # pairs từ mine-pairs-v3-hybrid (stage-aware window).
        # eval-micro-hybrid k3: 0.9033 vs sparse-k3 0.9017 (+0.16, dưới gate
        # +0.5 — xem timeline 14/09).
        "ir",
        (
            "train-transformer --pairs artifacts/training_pairs_v3.jsonl "
            "--output artifacts/models/reranker-lora-micro-hybrid --max-length 2048 "
            "--gradient-checkpointing --max-steps 844 --batch-size 8 "
            "--gradient-accumulation 1 --save-steps 400 --seed 2026 "
            "--pos-per-question 1 --neg-hard-per-question 5 --neg-random-per-question 0"
        ),
        8,
        True,
        ["data", "out-pairs-hybrid"],
        "out-reranker-micro-hybrid",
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
    "eval-micro-hybrid": (
        # Eval A/B data (fix mismatch 13/09): micro-LoRA train trên pairs
        # stage-aware (từ train-reranker-micro-hybrid), CÙNG config eval
        # micro. Gate: +0.5 vs sparse-k3 0.9017 (cần ≥0.9062) — thực tế
        # 0.9033 (+0.16, dưới gate — xem timeline 14/09).
        "ir",
        (
            "evaluate --config configs/legacy_hybrid.yaml "
            "--override reranker.type=transformer "
            "--override reranker.model_path=artifacts/models/reranker-lora-micro-hybrid "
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
        ["data", "out-index", "out-lexical", "out-reranker-micro-hybrid"],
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
        # Gate 1 + dump champion trong cùng kernel (config production = adapter
        # full-v3): eval dev 500 pre-LTR + dump 6 scores×40 candidates với TÊN
        # CHUẨN rankings_dev_full.json — dump luôn sinh bởi adapter full-v3,
        # khớp phân phối predict (bài học 02/09: dump micro + predict full là
        # lệch phân phối). Tự push out-rankings cho train-ltr.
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
        # out-rankings: mount để push pass-through full content (fix 14/09 —
        # không mount thì push version mới LÀM RƠI booster/oof của train-ltr).
        ["data", "out-index", "out-reranker", "out-lexical", "out-rankings"],
        "out-rankings",
    ),
    "dump-rankings-dev": (
        # Dump rankings ĐẦY ĐỦ 6 scores/doc cho 500 câu dev (config tốt nhất
        # chunk_k=5). push=None — KHÔNG push (fix comment 14/09: trước đây ghi
        # "push out-rankings" nhưng code là None).
        # ⚠️ LEGACY (biên bản booster micro): dump phân phối ADAPTER MICRO —
        # KHÔNG dùng làm dump cho chain fullv3 (dump hiện hành do gate-1
        # eval-...-full sinh với adapter full-v3). Chạy local sẽ ĐÈ
        # artifacts/rankings_dev_full.json — backup trước khi chạy.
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
        None,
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
        # LTR combiner - LightGBM OOF 5-fold trên rankings dump (CPU kernel,
        # không tốn quota GPU). Push out-rankings (bao gồm booster mới)
        # để predict-ir-chunk-sparse-ltr-cross-full mount.
        "ir",
        "train-ltr --config configs/production.yaml",
        3,
        False,
        ["data", "out-rankings"],
        "out-rankings",
    ),
    "train-ltr-tune": (
        # One-shot tune + final (CPU): random search 60 trials hyperparams
        # (objective/rounds/lr/leaves/min_data/fractions/reg) trên OOF-honest,
        # adopt gate +0.3 & lost<=6. Fail → giữ booster cũ, chỉ ghi tune report.
        # Đậu → drop-in booster + fold models ensemble (dormant) + params json.
        "ir",
        "tune-ltr --config configs/production.yaml --trials 60",
        3,
        False,
        ["data", "out-rankings"],
        "out-rankings",
    ),
    "check-ensemble-oof": (
        # Kiểm chứng ensemble (CPU, push None — chỉ đọc): repeated-CV seeds
        # mới với best params + fold-agreement trên folds đã ship. Chạy sau
        # clear-state để không tranh tracking (predict manual pull).
        "ir",
        "check-ensemble-oof --config configs/production.yaml",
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

# Chain definitions — run-chain dùng
# score-zeroshot là diagnostic (đo confusion/re-rerank) — không chặn train
# khi mine retrieval-based. Giữ step để chạy tay `run score-zeroshot` khi cần.
CHAIN = [
    "index-lexical",
    "index-dense",
    "retrieve-candidates",
    "mine-pairs-v3",
    "train-reranker",
    "eval-ir-reranker-dev-maxp-hybrid-chunkk5-full",
    "train-ltr",
    "predict-ir-chunk-sparse-ltr-cross-full",
]
FAST_CHAIN = [
    "index-lexical",
    "index-dense",
    "retrieve-candidates",
    "mine-pairs-v3",
    "train-reranker-micro",
    "predict-ir-rerank-micro-maxp-chunkk5",
]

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
        [ROOT / "artifacts" / "dense_cache", ROOT / "artifacts" / "index"],
    ),
    "out-pairs-v3": (
        "legalir-out-pairs-v3",
        [ROOT / "artifacts" / "training_pairs_v3.jsonl"],
    ),
    "out-pairs-hybrid": (
        "legalir-out-pairs-hybrid",
        [ROOT / "artifacts" / "training_pairs_v3.jsonl"],
    ),
    "out-pairs-v2": (
        "legalir-out-pairs-v2",
        [ROOT / "artifacts" / "training_pairs_v3.jsonl"],
    ),
    "out-reranker": ("legalir-out-reranker", [ROOT / "artifacts" / "models"]),
    "out-reranker-micro": ("legalir-out-reranker-micro", [ROOT / "artifacts" / "models"]),
    "out-reranker-micro-hybrid": ("legalir-out-reranker-micro-hybrid", [ROOT / "artifacts" / "models"]),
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
    "out-rankings": (
        "legalir-out-rankings",
        [
            ROOT / "artifacts" / "rankings_dev_full.json",
            ROOT / "artifacts" / "ltr_rerank_cross_fullv3.txt",
            ROOT / "artifacts" / "ltr_tune_report.json",
            ROOT / "artifacts" / "ltr_tune_best.json",
            ROOT / "artifacts" / "ltr_ensemble_fullv3",
        ],
    ),
}


# Title chuẩn theo dataset — mirror kaggle_runtime.push_dataset (fix 14/09:
# local push trước đây title generic `LegalIR {name}`, lệch titles kernel).
# Guard 6-50 ký tự fail-sớm ở local thay vì server reject.
DATASET_TITLES: dict[str, str] = {
    "out-index": "LegalIR out-index (vector db)",
    "out-rankings": "LegalIR out-rankings",
    "out-pairs-v3": "LegalIR reranker training pairs v3",
    "out-pairs-hybrid": "LegalIR pairs (hybrid candidates)",
    "out-pairs-v2": "LegalIR reranker-mined pairs v2",
    "out-reranker": "LegalIR reranker full-v3 (LoRA)",
    "out-reranker-micro": "LegalIR reranker micro sparse (LoRA)",
    "out-reranker-micro-hybrid": "LegalIR reranker micro hybrid (LoRA)",
    "out-qa-generator": "LegalIR QA generator (LoRA Qwen3-1.7B)",
    "out-candidates": "LegalIR candidates top-40",
    "out-scores": "LegalIR reranker zero-shot scores",
}


# File sản phẩm bắt buộc theo step — finish_run assert sau pull để lỗi kiểu
# v14 (kernel exit 0 nhưng thiếu model do _MOUNT_SKIP) không lọt qua âm thầm.
REQUIRED_OUTPUTS: dict[str, tuple[str, ...]] = {
    "mine-pairs-v3-legacy": ("artifacts/training_pairs_v3.jsonl",),
    "mine-pairs-v3": ("artifacts/training_pairs_v3.jsonl",),
    "mine-pairs-v3-hybrid": ("artifacts/training_pairs_v3.jsonl",),
    "mine-pairs-v2-reranker": ("artifacts/training_pairs_v3.jsonl",),
    "eval-ir-reranker-dev-maxp-hybrid-chunkk5-full": ("artifacts/rankings_dev_full.json",),
    "dump-rankings-dev": ("artifacts/rankings_dev_full.json",),
    "dump-rankings-dev-chunk-dense": ("artifacts/rankings_dev_full.json",),
    # production.yaml ltr.save_model — booster champion fullv3 (không phải ltr_rerank.txt cũ)
    "train-ltr": ("artifacts/ltr_rerank_cross_fullv3.txt",),
    "train-ltr-tune": ("artifacts/ltr_tune_report.json",),
    "check-ensemble-oof": ("artifacts/ensemble_check_report.json",),
    "eval-candidates-dev": ("artifacts/candidates_dev.json",),
    "retrieve-candidates": ("artifacts/candidates_top40.jsonl",),
    "score-zeroshot": ("artifacts/reranker_scores.jsonl",),
    "audit-ir-dev-ltr": ("artifacts/audit_ltr/report.json",),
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


def _check_mounts(mounts: list[str]) -> None:
    """Check datasets tồn tại song song (tiết kiệm network latency)."""
    from concurrent.futures import ThreadPoolExecutor, TimeoutError, as_completed
    with ThreadPoolExecutor(max_workers=min(len(mounts), 5)) as pool:
        futures = {
            pool.submit(dataset_status, DATASETS[name][0]): name
            for name in mounts
        }
        for future in as_completed(futures):
            name = futures[future]
            slug = DATASETS[name][0]
            try:
                status, _version = future.result(timeout=150)
            except TimeoutError:
                die(f"Kaggle API treo khi check dataset {slug} — chạy lại lệnh")
            if status is None:
                die(
                    f"Dataset {slug} chưa tồn tại — chạy: python scripts/kaggle_cli.py push-dataset {name}"
                )


def _push_step(
    step: str,
    chain_steps: list[str] | None = None,
    chain_index: int | None = None,
) -> tuple[str, str, bool]:
    """Check mounts + push kernel cho 1 step (dùng chung cho run và run-chain)."""
    module, args, _, use_gpu, mounts, push_dataset = STEPS[step]
    push_datasets = [push_dataset] if isinstance(push_dataset, str) else list(push_dataset) if push_dataset else None
    _check_mounts(mounts or [])
    push_kernel(module, args, use_gpu, mounts or [], push_datasets, chain_steps, chain_index)
    return module, args, use_gpu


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

    Usage: run-chain [--fast] [--from STEP] [--to STEP]
    """
    fast = False
    chain_from = None
    chain_to = None
    i = 0
    while i < len(argv):
        if argv[i] == "--fast":
            fast = True
            i += 1
        elif argv[i] == "--from" and i + 1 < len(argv):
            chain_from = argv[i + 1]
            i += 2
        elif argv[i] == "--to" and i + 1 < len(argv):
            chain_to = argv[i + 1]
            i += 2
        else:
            die(f"run-chain arg không hợp lệ: {argv[i]} (dùng --fast, --from STEP, --to STEP)")
    chain = FAST_CHAIN if fast else CHAIN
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
    logger.info("Chain: %d steps — %s", len(steps), " → ".join(steps))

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
