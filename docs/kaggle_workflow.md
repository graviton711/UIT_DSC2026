# Kaggle Workflow — LegalIR trên T4

Chạy pipeline y hệt local trên Kaggle kernel. Source nhúng base64(gzip(zip)) vào
kernel script. Kết quả gom vào `/kaggle/working/output/` — kernel tự push dataset
khi cần, local pull về debug + submission.

## Kiến thức nền

Pipeline IR có 2 loại index:
- **Sparse** (TF-IDF word+char): fit tự động mỗi lần chạy predict/evaluate —
  nhanh, không cần bước riêng. Dùng chunks dài (~3500 chars) cho context đủ.
- **Dense** (Qwen embedding): encode chunks mịn (~500 chars) riêng biệt —
  dual-level chunking giúp dense encode nhanh hơn 10-20x (O(n²) attention),
  dense retrieval chính xác hơn (ít noise, chunk fact-based). Bước `index-dense`
  chạy ~2-4 giờ T4, lưu vector db vào `out-index` dataset.

## Bước chuẩn bị (1 lần)

```bash
# 1. Tạo .env
echo KAGGLE_USERNAME=<user> > .env
echo KAGGLE_API_TOKEN=<token> >> .env

# 2. Push data lên Kaggle
python scripts/kaggle_cli.py push-dataset data
```

## Luồng chạy

```
push-dataset data → run verify → run index-dense → run train-reranker → run predict-ir
                        ↑              ↑                   ↑
                   CPU smoke      T4 encode           T4 train lora
                                  kernel push         kernel push
                                  out-index           out-reranker
```

### Lệnh cụ thể

```bash
python scripts/kaggle_cli.py run verify           # smoke CPU (5 docs)
python scripts/kaggle_cli.py run verify-gpu       # smoke T4 (dense enabled)
python scripts/kaggle_cli.py run evaluate-sparse  # benchmark full sparse-only trên train
python scripts/kaggle_cli.py run cross-validate-reranker  # 5-fold sparse + feature reranker
python scripts/kaggle_cli.py run index-dense      # encode dense (~2-4h T4)
python scripts/kaggle_cli.py run train-reranker   # train lora (~8h)
python scripts/kaggle_cli.py run predict-ir-sparse  # submission sparse-only
python scripts/kaggle_cli.py run predict-ir       # submission (không rerank)
python scripts/kaggle_cli.py run predict-ir-rerank  # submission (có rerank)
python scripts/kaggle_cli.py run predict-qa       # submission QA

python scripts/kaggle_cli.py pull-output          # pull kết quả về debug
python scripts/kaggle_cli.py status               # xem state
python scripts/kaggle_cli.py clear-state          # xóa state cũ
```

### Flow kernel

Mỗi lần `run <step>`:
1. Check dataset mount tồn tại.
2. Generate kernel script (source nhúng base64).
3. `kaggle kernels push` → poll status → complete → pull output → unpack → clear state.

Step `index-dense` tự push `out-index` sau khi xong.
Step `train-reranker` tự push `out-reranker` sau khi xong.

## Các step

| Step | GPU | Mounts | Output |
|---|---|---|---|
| `verify` | CPU | data | metrics |
| `verify-gpu` | T4 | data | metrics |
| `evaluate-sparse` | CPU | data | Recall/Precision sparse-only trên train |
| `cross-validate-reranker` | CPU | data | OOF Recall/Precision@3/@4/@5 + top-k đề xuất |
| `index-dense` | T4 | data | → push `out-index` |
| `train-reranker` | T4 | data, out-index | → push `out-reranker` |
| `predict-ir-sparse` | CPU | data | submission sparse-only |
| `predict-ir` | T4 | data, out-index | submission |
| `predict-ir-rerank` | T4 | data, out-index, out-reranker | submission |
| `predict-qa` | T4 | data | submission |

## Dataset

| Dataset | Nội dung | Push từ | Dùng cho |
|---|---|---|---|
| `legalir-data` | data (legalir + legalqa) | local `push-dataset data` | tất cả |
| `legalir-out-index` | vector db (dense_cache + index) | kernel (index-dense) | train, predict |
| `legalir-out-reranker` | `models/reranker-lora/` (LoRA adapter) | kernel (train-reranker) | predict-ir-rerank |

`evaluate-sparse` và `predict-ir-sparse` dùng `ir_baseline.yaml` với
`reranker.type=none`. Dense retrieval đã tắt trong config baseline nên hai step
không mount `legalir-out-index` và không thể tự encode embedding.

`cross-validate-reranker` cũng dùng `ir_baseline.yaml`, nhưng train feature
reranker trong từng fold và chỉ chấm các câu hỏi ngoài fold train. Kết quả là
out-of-fold metrics ở top-k 3/4/5, không phải điểm train/evaluate trên cùng dữ
liệu.

### Contract artifact reranker

`train-reranker` luôn ghi adapter vào `artifacts/models/reranker-lora/` trong
kernel. Khi đóng dataset, thư mục này được lưu với layout
`models/reranker-lora/`; khi mount ở kernel predict, layout được khôi phục về
`artifacts/models/reranker-lora/`. Vì vậy step `predict-ir-rerank` luôn dùng
đúng `reranker.model_path=artifacts/models/reranker-lora`.

## Ctrl+C / Resume

- Kernel vẫn chạy trên Kaggle khi Ctrl+C local.
- Chạy lại `run <step>` → thấy state → poll tiếp (không push kernel mới).
- `clear-state` khi kernel đã chết.

## Lỗi thường gặp

| Triệu chứng | Xử lý |
|---|---|
| Dataset chưa tồn tại | `push-dataset data` trước |
| Kernel `queued` lâu | Kaggle bận — chờ |
| Kernel `error` | `pull-output` → xem `artifacts/logs/runtime.log` |
| `kaggle ... 403` | Kiểm tra `.env` |

## Hạn chế

- Log realtime không stream về local — poll status; xem log đầy đủ trên web.
- Quota GPU free ~30h/tuần (reset Chủ nhật UTC), session tối đa 12h.
