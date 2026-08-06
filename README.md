# UIT Data Science Challenge 2026 — LegalIR & LegalQA

Hai pipeline độc lập dùng chung kho khoảng 8.500 văn bản pháp luật:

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

Dữ liệu chính thức đặt vào `data/legalir/` và `data/legalqa/` theo checklist trong
[docs/project-workflow.md](docs/project-workflow.md); kiểm tra những gì đang có bằng:

```powershell
uv run python scripts/audit_data.py
```

## Cách chạy

### Task 1 — LegalIR (`legalir`)

Cấu hình: `configs/ir_baseline.yaml` (offline), `configs/ir_competitive.yaml`
(dense + reranker), `configs/ir_smoke.yaml` (fixture).

```powershell
# Kiểm tra corpus, câu hỏi và nhãn
legalir inspect --config configs/ir_baseline.yaml

# Baseline có feature reranker: train trước khi predict
legalir train-feature --config configs/ir_baseline.yaml
legalir evaluate --config configs/ir_baseline.yaml

# So sánh trade-off Recall/Precision ở top_k 3, 4 và 5
legalir evaluate --config configs/ir_baseline.yaml --top-k 3
legalir evaluate --config configs/ir_baseline.yaml --top-k 4
legalir evaluate --config configs/ir_baseline.yaml --top-k 5

# Tạo và kiểm tra bài nộp
legalir predict --config configs/ir_baseline.yaml
legalir validate --config configs/ir_baseline.yaml `
  --submission submissions/ir/submission.zip
```

### Task 2 — LegalQA (`legalqa`)

Cấu hình: `configs/qa_baseline.yaml` (TF-IDF + trích xuất điều/khoản, chạy offline),
`configs/qa_competitive.yaml` (dense + reranker + generator instruction model),
`configs/qa_smoke.yaml` (fixture).

```powershell
# Kiểm tra dữ liệu
legalqa inspect --config configs/qa_baseline.yaml

# Đánh giá local trên train có answer tham chiếu
legalqa evaluate --config configs/qa_baseline.yaml

# Tạo và kiểm tra bài nộp
legalqa predict --config configs/qa_baseline.yaml
legalqa validate --config configs/qa_baseline.yaml `
  --submission submissions/qa/submission.zip

# Fine-tune generator LoRA (tùy chọn)
legalqa prepare-sft --config configs/qa_competitive.yaml
legalqa train-generator --config configs/qa_competitive.yaml `
  --base-model Qwen/Qwen3-1.7B
```

### Ghi chú

- Mọi lệnh nhận `--config` đều hỗ trợ `--override KEY=VALUE` để ghi đè config không cần
  sửa file YAML (key lồng nhau cách bởi dấu chấm), ví dụ
  `--override reranker.model_path=artifacts/bge-reranker-legalir-lora`.
- Recall là metric chính của Task 1: ưu tiên Recall cao nhất, bằng nhau mới xét
  Precision; cách chọn `top_k` chi tiết trong [docs/project-workflow.md](docs/project-workflow.md).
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
src/legal/core/          Engine dùng chung (config, text, io, retrieval, rerank)
src/legal/ir/            Pipeline Task 1
src/legal/qa/            Pipeline Task 2
submissions/ir, qa/      Bài nộp
scripts/                 audit_data.py, smoke.py
tests/                   Unit tests
```

## Tài liệu

- [Quy trình làm việc](docs/project-workflow.md) — môi trường, dữ liệu, lệnh đầy đủ
- [Kiến trúc hệ thống](docs/system-architecture.md) — tổ chức module
- [Hướng dẫn submission](docs/submission_guide.md) — schema + checklist nộp bài
- [Dữ liệu Task 1](docs/legalir.md) / [Dữ liệu Task 2](docs/legalqa.md)
