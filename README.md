# UIT Data Science Challenge 2026 — LegalIR & LegalQA

Một pipeline dùng chung kho khoảng 8.500 văn bản pháp luật, chạy theo task:

- **Task 1 — LegalIR:** truy xuất tối đa 5 `document_id` cho mỗi câu hỏi; chấm Recall (chính) và Precision (phụ).
- **Task 2 — LegalQA:** sinh câu trả lời tiếng Việt; chấm METEOR và ROUGE-L.

## Cài đặt

Cài [uv](https://docs.astral.sh/uv/), sau đó trong thư mục project:

```powershell
uv sync --extra dev
```

- `--extra dev` thêm pytest và ruff; chạy pipeline cơ bản chỉ cần `uv sync`.
- Dense retrieval, transformer reranker hoặc generator LoRA cần ML và torch CUDA
  (bản PyPI trên Windows đã kèm CUDA):

```powershell
uv sync --extra ml --extra dev
```

- Máy RTX 50 series nếu torch báo "no kernel image": `uv pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu128`.

Smoke test end-to-end trên fixture nhỏ (không tải model lớn):

```powershell
uv run python scripts/smoke.py
```

Dữ liệu chính thức đặt vào `data/legalir/` và `data/legalqa/` (checklist trong
[docs/legalir.md](docs/legalir.md) / [docs/legalqa.md](docs/legalqa.md)); kiểm tra
những gì đang có bằng:

```powershell
uv run python scripts/audit_data.py
```

## Cách chạy

CLI chung `legal` với `--task ir|qa`:

```powershell
legal --task ir <command> --config <yaml>
legal --task qa <command> --config <yaml>
```

Cấu hình: `configs/ir_baseline.yaml` (offline), `configs/ir_competitive.yaml`
(dense + reranker), `configs/qa_baseline.yaml` (extractive), `configs/qa_competitive.yaml`
(dense + reranker + generator), `configs/*_smoke.yaml` (fixture).

Mọi lệnh log tiến trình ra **stderr** và ghi append vào
`artifacts/logs/runtime.log` (mức log: `logging.level` trong config, mặc định
INFO). Kết quả JSON luôn in ở stdout — script `> out.json` vẫn parse được.
`Ctrl+C` dừng an toàn (exit code 130), cache không bị corrupt.

### Task 1 — LegalIR

```powershell
# Kiểm tra corpus, câu hỏi và nhãn
legal --task ir inspect --config configs/ir_baseline.yaml

# Baseline có feature reranker: train trước khi predict
legal --task ir train-feature --config configs/ir_baseline.yaml
legal --task ir evaluate --config configs/ir_baseline.yaml

# So sánh trade-off Recall/Precision ở top_k 3, 4 và 5
legal --task ir evaluate --config configs/ir_baseline.yaml --top-k 3
legal --task ir evaluate --config configs/ir_baseline.yaml --top-k 4
legal --task ir evaluate --config configs/ir_baseline.yaml --top-k 5

# Tạo và kiểm tra bài nộp
legal --task ir predict --config configs/ir_baseline.yaml
legal --task ir validate --config configs/ir_baseline.yaml `
  --submission submissions/ir/submission.zip
```

### Task 2 — LegalQA

```powershell
# Kiểm tra dữ liệu
legal --task qa inspect --config configs/qa_baseline.yaml

# Đánh giá local trên train có answer tham chiếu
legal --task qa evaluate --config configs/qa_baseline.yaml

# Tạo và kiểm tra bài nộp
legal --task qa predict --config configs/qa_baseline.yaml
legal --task qa validate --config configs/qa_baseline.yaml `
  --submission submissions/qa/submission.zip

# Fine-tune generator LoRA (tùy chọn)
legal --task qa prepare-sft --config configs/qa_competitive.yaml
legal --task qa train-generator --config configs/qa_competitive.yaml `
  --base-model Qwen/Qwen3-1.7B
```

### Ghi chú

- Mọi lệnh nhận `--config` đều hỗ trợ `--override KEY=VALUE` để ghi đè config không cần
  sửa file YAML (key lồng nhau cách bởi dấu chấm), ví dụ
  `--override reranker.model_path=artifacts/bge-reranker-legalir-lora`.
- Recall là metric chính của Task 1: ưu tiên Recall cao nhất, bằng nhau mới xét
  Precision; chọn `top_k` bằng `legal --task ir cross-validate`.
- Điểm đánh giá local (METEOR/ROUGE) chỉ để chọn mô hình; điểm chính thức do hệ thống BTC quyết định.

## Kiểm tra trước khi nộp

```powershell
uv run pytest -q
uv run ruff check src tests scripts
uv run python scripts/smoke.py
```

Schema `submission.json`, checklist hợp lệ và cảnh báo bị chấm 0 khi vượt quá 5 ID:
xem [docs/submission_guide.md](docs/submission_guide.md).

## Cấu trúc

```text
configs/                 Cấu hình Task 1 (ir_*) và Task 2 (qa_*)
data/legalir, legalqa/   Dữ liệu chính thức; sample/ là fixture smoke test
src/legal/
  chunking/              Chunk + metadata
  indexing/              Sparse (TF-IDF), dense (FAISS), chunk store (DuckDB)
  retrieval/             Retrieve + rerank + IR metrics/submission
  generation/            LLM answer + QA metrics/submission
  prompts/               Prompt YAML (RAG, instruction, rewrite query)
  training/              Train reranker + SFT generator
  utils/                 Config, logging, graceful exit, models, data, io, text
submissions/ir, qa/      Bài nộp
scripts/                 kaggle_cli.py (push kernel), kaggle_runtime.py (kernel script)
tests/                   Unit tests
```

## Tài liệu

- [Kiến trúc hệ thống](docs/system_architecture.md) — pipeline, module, dependency
- [Hướng dẫn submission](docs/submission_guide.md) — schema + checklist nộp bài
- [Dữ liệu Task 1](docs/legalir.md) / [Dữ liệu Task 2](docs/legalqa.md)
- [Quy trình Kaggle](docs/kaggle_workflow.md) — chạy nặng trên GPU T4
