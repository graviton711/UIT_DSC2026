# UIT Data Science Challenge 2026 — LegalIR & LegalQA

Pipeline dùng chung ~8.500 văn bản pháp luật:

- **Task 1 — LegalIR:** truy xuất tối đa 5 `document_id`/câu hỏi; chấm **Recall** (chính) + Precision (phụ).
- **Task 2 — LegalQA:** sinh câu trả lời tiếng Việt; chấm METEOR + ROUGE-L.

Submission tốt nhất: **Task 1 public Recall 0.9343** (02/09, chain champion — KHÔNG còn reproduce được từ data hiện tại: corpus drift 17–26/08, xem timeline 14/09). Baseline reproduce được hiện tại: **public ≈0.930** (chain bên dưới).

## 1. Chuẩn bị dữ liệu

Kéo dữ liệu BTC vào đúng cấu trúc (chi tiết: [data/README.md](data/README.md), [docs/legalir.md](docs/legalir.md), [docs/legalqa.md](docs/legalqa.md)):

```text
data/legalir/train.json                                # 7.000 câu hỏi train (BTC)
data/legalir/public_test/public-official.json          # 1.000 câu public test (BTC)
data/legalir/selected_contexts/selected-contexts/      # corpus ~8.500 văn bản — giải nén
data/legalqa/                                          # task 2, cấu trúc tương tự
  (selected_contexts/ là thư mục giải nén từ selected-contexts.zip,
   có cấp con selected-contexts/ chứa các file context_*.json)
```

`dev_500.json` (500 câu dev có nhãn dùng trong chain bên dưới) đã có sẵn trong
repo — tách từ `train.json` seed 2026. **Dùng nguyên file này**, không tách lại,
mọi số kỳ vọng bên dưới mới khớp. Kiểm tra dữ liệu trước khi chạy:

```powershell
uv run legal --task ir inspect --config configs/legacy_sparse.yaml
uv run legal --task qa inspect --config configs/qa_extractive.yaml
```

## 2. Cài đặt

Cài [uv](https://docs.astral.sh/uv/), rồi:

```powershell
uv sync --extra ml   # core + torch CUDA (group dev: pytest/ruff tự include)
```

- RTX 50 series nếu torch báo "no kernel image":
  `uv pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu128`
- **GPU:** T4-class 16GB đã đo. 2 GPU nhanh hơn (index/train DDP); mọi bước chạy được trên 1 GPU (runtime ~2x).

### Smoke end-to-end — 1 lệnh, <10'

Kiểm tra toàn bộ chain reproduce chạy được trên máy local (GPU ≥4GB), trên
một phần nhỏ **data thật** (fixture seed 2026: ~104 docs, 60 train, 20 test):

```powershell
uv run python scripts/smoke_reproduce.py
```

Trích fixture → chạy đúng 7 bước chain (split → mine → index → train LoRA 20
steps → evaluate → LTR → predict + validate) — tất cả dùng chung
`configs/smoke.yaml`, mỗi bước đọc đúng section của mình; cùng hyperparams
semantic với production, chỉ đổi data + max_steps + rerank batch/length (GPU
4GB). Mọi artifact vào `artifacts/smoke*/` + `submissions/ir/submission_smoke.zip`
— **không đè gì của chain thật**. Cuối chạy in checklist verify + recall eyeball
(trên 20 câu dev fixture). Lần đầu +~4.5GB download model (dense + reranker).

## 3. Reproduce Task 1 — từ data đến submission.zip

Chain đầy đủ **chỉ từ data BTC**, khớp submission baseline hiện tại (public ≈0.930). Tổng ~8-9h trên T4×2.

### Bước 0 — Tách dev set (CPU, vài giây)

```powershell
uv run python scripts/split_dev.py
```

Sinh `data/legalir/dev_500.json` (500 câu — đo gate, đầu vào LTR, và
`training.exclude_dev` của mine) — shuffle seed 2026, deterministic.

### Bước 1 — Mine training pairs (CPU, ~10')

```powershell
uv run legal --task ir mine-negatives --config configs/production.yaml
```

Kỳ vọng: **37.619 pairs / 6.272 câu** ghi vào `artifacts/training_pairs_v3.jsonl`
— champion protocol 17/08 (đọc từ `production.yaml`): mine trên **train.json
7.000 câu thứ tự gốc**, cap **1 positive + 5 hard negative** mỗi câu theo thứ tự
sample, **loại 500 câu dev** (`training.exclude_dev` — chống leak). Mine in
SHA256 — tham chiếu bản reproduce được hiện tại
`79e7912f...19e972266` (deterministic: mine lại ra SHA hệt).
File champion `1666c3b1...41ba5d6f` (17/08) KHÔNG tái tạo được từ data hiện tại
(corpus drift) — giữ làm reference, không dùng train.

### Bước 2 — Dense index (GPU, ~2-2.5h trên T4×2)

```powershell
uv run legal --task ir index-dense --config configs/production.yaml
```

Kỳ vọng: dense cache + FAISS index trong `artifacts/`.

### Bước 3 — Train reranker (GPU, 2.1h trên T4×2; ~4h trên 1 GPU)

```powershell
uv run legal --task ir train-transformer --config configs/production.yaml
```

2 GPU: chạy qua `accelerate launch -m legal.cli --task ir train-transformer --config configs/production.yaml` (DDP effective batch 16).

### Bước 4 — Gate 1 + dump rankings (GPU, ~1h)

```powershell
uv run legal --task ir evaluate --config configs/production.yaml
```

Kỳ vọng: **dev pre-LTR Recall@5 ≈ 0.9197** (chain champion cũ 0.9177 — xem timeline 14/09); dump `rankings_dev_full.json` tự ghi theo config — đầu vào LTR.

### Bước 5 — Train LTR combiner (CPU, ~15')

```powershell
uv run python scripts/train_ltr.py --config configs/production.yaml
```

Kỳ vọng: **OOF subset ≈ 0.9457 (honest ≈ 0.9287)** (in ra cuối log; booster ghi `ltr_rerank_cross_fullv3.txt` theo config; lần đầu có feature cache ~11'). Số champion cũ OOF 0.9518 không còn đạt được từ data hiện tại.

### Bước 6 — Predict + validate (GPU, ~1.5-2h)

```powershell
uv run legal --task ir predict --config configs/production.yaml
uv run legal --task ir validate --config configs/production.yaml
```

Kỳ vọng: `submissions/ir/submission.zip` khớp **public Recall ≈ 0.930** (đo 0.9307 bản tune 14/09; chain incumbent tương đương ± noise — xem [docs/benchmark.md](docs/benchmark.md)). Schema + cảnh báo chấm 0: [docs/submission_guide.md](docs/submission_guide.md).

## 4. Reproduce Task 2 — LegalQA

```powershell
# Đường extractive (CPU, chạy ngay):
uv run legal --task qa predict --config configs/qa_extractive.yaml

# Đường generator (GPU): train SFT LoRA trước
uv run legal --task qa prepare-sft --config configs/qa.yaml
uv run legal --task qa train-generator --config configs/qa.yaml
uv run legal --task qa predict --config configs/qa.yaml

# Kiểm tra bài nộp
uv run legal --task qa validate --config configs/qa.yaml
```

## 5. Kiểm tra trước khi nộp

```powershell
uv run pytest -q
uv run ruff check src tests scripts
```

## Cấu trúc

```text
configs/                 production.yaml + smoke.yaml (chain 1), qa_*.yaml (chain 2),
                         legacy_*.yaml (biên bản phép thử — vai trò từng file: configs/README.md)
data/legalir, legalqa/   Dữ liệu chính thức; sample/ là fixture smoke test
src/legal/
  chunking/              Chunk + metadata
  indexing/              Sparse (TF-IDF), dense (FAISS)
  retrieval/             Retrieve + rerank + LTR + IR metrics/submission
  generation/            LLM answer + QA metrics/submission
  prompts/               Prompt YAML
  training/              Mining pairs + train reranker + SFT generator
  utils/                 Config, logging, data, io, text
submissions/ir, qa/      Bài nộp
scripts/                 split_dev.py, train_ltr.py, smoke_reproduce.py, tune_ltr.py,
                         check_ensemble_oof.py, mine_pairs.py, retrieve_candidates.py,
                         score_zeroshot.py,
                         kaggle_cli.py + kaggle_runtime.py + kaggle_migrate.py (Kaggle — dev nội bộ)
                         archive/ (code đóng sổ: LLM fixer/probe, bench dense, eval candidates)
tests/                   Unit tests
```

## Tài liệu

- [Kiến trúc hệ thống](docs/system_architecture.md) — pipeline, module, constraint
- [Benchmark](docs/benchmark.md) — toàn bộ phép thử + số đo đã đóng sổ
- [Hướng dẫn submission](docs/submission_guide.md) — schema + checklist nộp bài
- [Quy trình Kaggle](docs/kaggle_workflow.md) — step chi tiết, dataset, migration
