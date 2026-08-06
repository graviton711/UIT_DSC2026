# Quy trình làm việc

Ngày cập nhật: 06/08/2026.

## 1. Chuẩn bị môi trường

```powershell
uv sync --extra dev
```

- Dense retrieval / transformer reranker / generator LoRA cần ML và torch CUDA:
  `uv sync --extra ml --extra dev` (bản PyPI trên Windows đã kèm CUDA).
- Máy RTX 50 series nếu torch báo "no kernel image", cài lại bản CUDA 12.8:
  `uv pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu128`.
- Kiểm tra dữ liệu đang có: `uv run python scripts/audit_data.py`.

Mọi thứ nặng đều nằm gọn trong project (không ghi vào ổ C):

| Vị trí | Nội dung |
|---|---|
| `.venv/` | Thư viện Python (uv cài tại chỗ) |
| `.cache/huggingface/` | Model tải từ Hugging Face (`HF_HOME`, set tự động khi import `legal.*`) |
| `.uv-cache/` | Cache tải package của uv (`uv.toml` set `cache-dir`) |
| `artifacts/` | Model đã train, dense cache, SFT records |

Override nếu cần: đặt biến môi trường `HF_HOME` (hoặc `UV_CACHE_DIR`) trước khi chạy;
code dùng `setdefault` nên giá trị bạn đặt luôn thắng.
Lưu ý `cache-dir` của uv là relative theo thư mục chạy lệnh — luôn chạy `uv` từ project root.

## 2. Dữ liệu chính thức (checklist)

Đặt theo đúng cấu trúc sau (hoặc sửa đường dẫn trong YAML):

```text
data/legalir/train.json
data/legalir/public_test/public-official.json
data/legalir/private-official.json      # khi BTC phát hành
data/legalir/selected_contexts/         # kho văn bản (context_*.json)
data/legalqa/train.json
data/legalqa/public_test/public-official.json
data/legalqa/private-official.json      # khi BTC phát hành
data/legalqa/selected_contexts/         # kho văn bản (context_*.json)
```

Chưa có dữ liệu BTC thì không thể index/train thật; điểm trên `data/sample/`
chỉ chứng minh pipeline chạy đúng, không phải điểm cuộc thi.

## 3. Task 1 — LegalIR

```text
inspect ──▶ train-feature (hoặc mine-negatives + train-transformer)
    └─────▶ cross-validate ──▶ evaluate ──▶ predict ──▶ validate ──▶ nộp submission.zip
```

```powershell
legalir inspect --config configs/ir_baseline.yaml
legalir train-feature --config configs/ir_baseline.yaml
legalir cross-validate --config configs/ir_baseline.yaml --folds 5
legalir evaluate --config configs/ir_baseline.yaml --top-k 5
legalir predict --config configs/ir_baseline.yaml
legalir validate --config configs/ir_baseline.yaml --submission submissions/ir/submission.zip
```

Mọi lệnh nhận `--config` đều hỗ trợ `--override KEY=VALUE` để ghi đè config không cần
sửa file YAML (key lồng nhau cách bởi dấu chấm), ví dụ:
`--override reranker.model_path=artifacts/bge-reranker-legalir-lora`.

Quy ước:

- Chọn `top_k` theo thứ tự ưu tiên: **Recall cao nhất trước, bằng nhau mới xét
  Precision**; `cross-validate` báo đồng thời K=3/4/5 và đề xuất.
- Submission hợp lệ: JSON Object `question_id -> {"answer": [doc_id, ...]}`,
  **3 đến tối đa 5** document, không trùng; hơn 5 → BTC chấm 0 cả Recall lẫn
  Precision.

## 4. Task 2 — LegalQA

```text
inspect ──▶ prepare-sft ──▶ train-generator ──▶ evaluate ──▶ predict ──▶ validate ──▶ nộp
```

```powershell
legalqa inspect --config configs/qa_baseline.yaml
legalqa prepare-sft --config configs/qa_competitive.yaml
legalqa train-generator --config configs/qa_competitive.yaml --base-model Qwen/Qwen3-1.7B
legalqa evaluate --config configs/qa_baseline.yaml
legalqa predict --config configs/qa_baseline.yaml
legalqa validate --config configs/qa_baseline.yaml --submission submissions/qa/submission.zip
```

Quy ước:

- **Giới hạn BTC: tổng số tham số mọi model trong pipeline < 4 tỷ (< 4B)** — tính cả
  embedding, reranker, generator, không riêng LLM. Hiện tại:

  | Model | Vai trò | Params |
  |---|---|---|
  | `Qwen/Qwen3-1.7B` | Generator | 1.7B |
  | `Qwen/Qwen3-Embedding-0.6B` | Dense retrieval | ~0.6B |
  | `BAAI/bge-reranker-v2-m3` | Reranker | 0.568B |
  | **Tổng** | | **~2.87B** < 4B ✓ |

  Còn dư ~1.1B. LLM 3B trở lên sẽ vượt giới hạn nếu giữ đủ 3 tầng; muốn đổi model
  phải cộng lại tổng params trước khi train.
- Đánh giá local bằng METEOR exact-token tiếng Việt + ROUGE-L tự cài; điểm
  chính thức do hệ thống BTC quyết định (chưa công bố tokenizer).
- Không dùng answer tham chiếu của tập đang đánh giá làm answer memory
  (`legalqa.cli` đã chặn việc này).
- Submission hợp lệ: `question_id -> {"answer": "..."}`, answer không rỗng,
  ZIP chỉ chứa `submission.json` ở thư mục gốc.

## 5. Kiểm tra trước khi nộp

```powershell
uv run pytest -q
uv run ruff check src tests scripts
uv run python scripts/smoke.py
```

## 6. Smoke test dữ liệu mẫu

`configs/ir_smoke.yaml` + `configs/qa_smoke.yaml` dùng fixture trong
`data/sample/`, không tải model lớn; chạy toàn bộ pipeline end-to-end.
