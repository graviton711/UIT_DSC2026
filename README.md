# UIT Data Science Challenge 2026 — LegalIR & LegalQA

Workspace này chứa **hai pipeline độc lập** dùng chung kho khoảng 8.500 văn bản pháp luật:

- **Task 1 — LegalIR:** truy xuất tối đa 5 `document_id`; chấm Recall (chính),
  Precision (phụ để phân hạng khi Recall bằng nhau).
- **Task 2 — LegalQA:** sinh câu trả lời tiếng Việt; chấm bằng METEOR và ROUGE-L.

## Trạng thái

- Cả hai task đã có pipeline, CLI, cấu hình, validator và smoke test end-to-end.
- Hai định dạng `submission.json` đã được tách riêng và bám đúng hướng dẫn nộp bài.
- Bộ đọc corpus nhận JSON, JSONL, thư mục `context_*.json` và trực tiếp
  `selected-contexts.zip` (không cần giải nén).
- Dữ liệu chính thức và kho văn bản **chưa có trong workspace**. Chỉ có hai file warm-up
  500 câu hỏi/task và bộ sample nhỏ để kiểm tra chương trình.

Không xem điểm trên `data/sample/` là điểm cuộc thi.

## Cấu trúc

```text
configs/                 Cấu hình Task 1 và Task 2
data/
  shared/                Đặt selected-contexts.zip tại đây
  task1/                 warmup/train/public/private của LegalIR
  task2/                 warmup/train/public/private của LegalQA
  sample/                Fixture nhỏ cho smoke test
docs/                    Mô tả dữ liệu và định dạng nộp bài
src/legalir/             Pipeline Task 1
src/legalqa/             Pipeline Task 2
submissions/task1/       Bài nộp Task 1
submissions/task2/       Bài nộp Task 2
tests/                   Unit tests cho cả hai task
```

## Chuẩn bị môi trường Windows

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -U pip wheel setuptools
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

Chạy toàn bộ smoke test không tải model lớn:

```powershell
.\scripts\run_sample.ps1
```

Nếu dùng dense retrieval, transformer reranker hoặc generator LoRA, chạy
`scripts/setup_windows_gpu.ps1` để cài extra ML và PyTorch CUDA phù hợp.

## Dữ liệu chính thức

Đặt file theo đúng tên sau (hoặc sửa đường dẫn trong YAML):

```text
data/shared/selected-contexts.zip
data/task1/train.json
data/task1/public-official.json
data/task1/private-official.json
data/task2/train.json
data/task2/public-official.json
data/task2/private-official.json
```

Kiểm tra nhanh những gì đang có:

```powershell
.\.venv\Scripts\python.exe scripts\audit_data.py
```

## Task 1 — LegalIR

Các cấu hình `baseline.yaml`, `competitive.yaml`, `finetuned.yaml` dành cho Task 1;
`smoke.yaml` dùng fixture.

```powershell
# Kiểm tra corpus, câu hỏi và nhãn
legalir inspect --config configs/baseline.yaml

# Baseline có feature reranker: train trước khi predict
legalir train-feature --config configs/baseline.yaml
legalir evaluate --config configs/baseline.yaml

# So sánh trade-off Recall/Precision ở số answer hợp lệ 3, 4 và 5
legalir evaluate --config configs/baseline.yaml --top-k 3
legalir evaluate --config configs/baseline.yaml --top-k 4
legalir evaluate --config configs/baseline.yaml --top-k 5

# Tạo và kiểm tra bài nộp
legalir predict --config configs/baseline.yaml
legalir validate --config configs/baseline.yaml `
  --submission submissions/task1/submission.zip
```

`competitive.yaml` bật dense retrieval và transformer reranker. `finetuned.yaml` dùng
adapter do lệnh `mine-negatives` + `train-transformer` tạo ra.

Schema Task 1:

```json
{
  "q_000001": {
    "answer": ["doc_123", "doc_456", "doc_789"]
  }
}
```

Validator bắt buộc JSON Object, đủ question ID, từ 3 đến tối đa 5 document ID hợp lệ,
không trùng trong một câu và ZIP chỉ chứa `submission.json` ở thư mục gốc. Nếu bất kỳ
câu nào có hơn 5 answer, BTC sẽ chấm toàn submission bằng 0 cho cả Recall và Precision.

Task 1 hiện đánh giá mỗi câu theo tập kết quả dự đoán:

```text
Recall    = số văn bản đúng được tìm thấy / tổng số văn bản đúng
Precision = số văn bản đúng được tìm thấy / số văn bản đã trả về
```

Vì Recall là metric chính, các cấu hình dữ liệu thật mặc định trả 5 candidate tốt nhất
để tăng cơ hội bao phủ; không được trả toàn bộ corpus. Khi chọn `top_k`, so sánh
validation theo thứ tự ưu tiên: Recall cao nhất trước, nếu Recall bằng nhau mới chọn
Precision cao hơn. `smoke.yaml` dùng Top-3 vì fixture có Recall hòa ở K=3/4/5.

## Task 2 — LegalQA

- `task2_baseline.yaml`: hybrid TF-IDF + trích xuất điều/khoản; chạy offline.
- `task2_competitive.yaml`: dense retrieval + reranker + generator instruction model.
- `task2_finetuned.yaml`: dùng generator LoRA đã fine-tune.
- `task2_smoke.yaml`: fixture nhỏ, không tải model.

```powershell
# Kiểm tra dữ liệu
legalqa inspect --config configs/task2_baseline.yaml

# Đánh giá local trên validation có answer tham chiếu
legalqa evaluate --config configs/task2_baseline.yaml

# Tạo và kiểm tra bài nộp
legalqa predict --config configs/task2_baseline.yaml
legalqa validate --config configs/task2_baseline.yaml `
  --submission submissions/task2/submission.zip

# Chuẩn bị dữ liệu và fine-tune generator LoRA (tùy chọn)
legalqa prepare-sft --config configs/task2_competitive.yaml
legalqa train-generator --config configs/task2_competitive.yaml `
  --base-model Qwen/Qwen2.5-3B-Instruct
```

Schema Task 2:

```json
{
  "147194": {
    "answer": "Câu trả lời bằng tiếng Việt..."
  }
}
```

METEOR local dùng tokenizer tiếng Việt và exact-token alignment để không phụ thuộc
WordNet tiếng Anh. Đây là phép đo tái lập để chọn mô hình; điểm chính thức vẫn do hệ
thống BTC quyết định vì BTC chưa công bố tokenizer/cấu hình METEOR chi tiết.

## Lưu ý dữ liệu warm-up

- `data/task1/warmup.json`: 500 câu, 37 câu có từ 2 đến 4 document ID. Loader và metric
  Recall/Precision local giữ toàn bộ tập nhãn đúng.
- `data/task2/warmup.json`: 500 câu, tất cả `answer` đều là chuỗi.
- Hai tập question ID không trùng nhau.

Xem [hướng dẫn submission](docs/SUBMISSION_GUIDE.md) và
[trạng thái bàn giao](PROJECT_STATUS.md) để biết checklist đầy đủ.
