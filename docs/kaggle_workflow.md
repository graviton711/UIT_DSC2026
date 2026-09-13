# Kaggle Workflow — LegalIR trên T4

Chạy pipeline y hệt local trên Kaggle kernel. Source nhúng base64(gzip(zip)) vào
kernel script. Kết quả gom vào `/kaggle/working/output/` — kernel tự push dataset
khi cần, local pull về debug + submission.

## Kiến thức nền

Pipeline IR có 2 loại index:
- **Sparse** (TF-IDF word+char): fit tự động mỗi lần chạy predict/evaluate —
  nhanh, không cần bước riêng. Dùng chunks dài (~3500 chars) cho context đủ.
- **Dense** (AITeamVN/Vietnamese_Embedding_v2): encode toàn corpus **chunking dùng
  chung lexical (3500/250)**, max_length 512, fp16 2 GPU — cache `out-index`.
  Fusion với sparse bằng **RRF** (weighted-sum đã thử: ròng -2 câu).

## Bước chuẩn bị (1 lần)

```bash
# 1. Tạo .env — CHỈ cần token; username tự suy ra từ token (JWT decode
#    hoặc datasets/kernels list --mine, xem username() trong kaggle_cli.py)
echo KAGGLE_API_TOKEN=<token> > .env

# 2. Push data lên Kaggle
python scripts/kaggle_cli.py push-dataset data
```

## Luồng chạy hiện tại

Submission tốt nhất hiện tại: `predict-ir-chunk-sparse-ltr-cross-full` = **public 0.9343 / 0.2010** (2026-09-02). Kaggle là **hạ tầng dev nội bộ** — pipeline chạy y hệt local, chỉ GPU host khác; README chính chỉ chứa luồng local.

### Chain chính thức data → submission (self-contained, T4×2)

```bash
# 1 lần: .env + sinh dev set LOCAL trước khi push (dev_500/train_rest theo data)
echo KAGGLE_API_TOKEN=<token> > .env
uv run python scripts/split_dev.py
python scripts/kaggle_cli.py push-dataset data

# Chain — mỗi step tự push sản phẩm của mình thành dataset
python scripts/kaggle_cli.py run mine-pairs-v3           # CPU — pairs v3 (0 dev leak) → out-pairs-v3
python scripts/kaggle_cli.py run index-dense             # T4×2 — dense index + DuckDB → out-index
python scripts/kaggle_cli.py run train-reranker          # T4×2 — LoRA full-v3 1 epoch → out-reranker
python scripts/kaggle_cli.py run eval-ir-reranker-dev-maxp-hybrid-chunkk5-full
                                                         # gate 1 (dev pre-LTR) + dump champion
                                                         # rankings_dev_full.json → out-rankings
python scripts/kaggle_cli.py run train-ltr               # CPU — booster fullv3 → push out-rankings
python scripts/kaggle_cli.py run predict-ir-chunk-sparse-ltr-cross-full  # T4×2 — submission.zip
python scripts/kaggle_cli.py pull-output                 # đồng bộ artifacts + submissions về local
```

**Notes:**
- `mine-pairs-v3` tự push `out-pairs-v3` + `out-lexical` sau khi xong.
- `index-dense` mount `out-lexical` cho cache hit. Kernel thiếu thì tự fit TF-IDF (~10-12'/shard).
- `train-reranker` tự push `out-reranker` sau khi xong.
- `eval-ir-reranker-dev-maxp-hybrid-chunkk5-full` tự push `out-rankings` (dump champion) sau khi xong.
- `train-ltr` tự push `out-rankings` (booster + dump) sau khi xong.
- Dump champion luôn sinh bởi adapter full-v3 trong kernel gate-1 — không có đường dump micro nào còn nằm trong chain.

### Flow kernel

Mỗi lần `run <step>`:
1. Check dataset mount tồn tại.
2. Generate kernel script (source nhúng base64).
3. `kaggle kernels push` → poll status → complete → pull output → unpack → clear state.

### Các chain steps

| Step | GPU | Mounts | Output |
|---|---|---|---|
| `mine-pairs-v3` | CPU | data, out-lexical | Champion protocol 17/08 — mine trên train.json 7.000 câu, cap 1 pos + 5 hard, loại 500 dev → push `out-pairs-v3` + `out-lexical` |
| `mine-pairs-v3-dense` | CPU | data, out-lexical, out-index | Dense consensus positive selection (ViDRILL) — giữ chunk positive điểm dense cao nhất thay vì chunk đầu sparse → push `out-pairs-dense` + `out-lexical` |
| `index-dense` | T4×2 | data, out-lexical | Encode full corpus Vietnamese_Embedding_v2 fp16 2 GPU + DuckDB store → push `out-index` |
| `train-reranker` | T4×2 | data, out-pairs-v3 | LoRA bge-reranker-v2-m3, 1 epoch (2-epoch overfit 13/09), batch 16, gradient checkpointing, group-by-length → push `out-reranker` |
| `eval-ir-reranker-dev-maxp-hybrid-chunkk5-full` | T4×2 | data, out-index, out-reranker | Gate 1 + dump champion (config production.yaml, chunk_k=5, dense rrf) → push `out-rankings` |
| `train-ltr` | CPU | data, out-rankings | LightGBM lambdarank OOF 5-fold, 23 features → push `out-rankings` (booster + dump) |
| `predict-ir-chunk-sparse-ltr-cross-full` | T4×2 | data, out-index, out-lexical, out-reranker, out-rankings | Submission full-v3-sạch (adapter full-v3 + booster cross_fullv3) |

> Benchmark/audit steps không thuộc chain reproduce — xem `kaggle_cli.py STEPS`
> và `docs/benchmark.md` để biết đầy đủ.

### Config map

Config đã gom: ir_baseline → legacy_sparse.yaml, ir_competitive →
legacy_hybrid.yaml, bộ 6 ir_mine/index/train/preltr/ltr/champion →
configs/production.yaml (1 file, mỗi bước đọc section của mình), bộ 6
ir_smoke_* → configs/smoke.yaml. Chi tiết: [configs/README.md](../configs/README.md).

## Lệnh tiện ích

```bash
python scripts/kaggle_cli.py run predict-qa       # submission QA (Task 2 — on hold)
python scripts/kaggle_cli.py run migrate-datasets  # đồng bộ datasets acc cũ → acc mới (CPU, ~30-45')

python scripts/kaggle_cli.py pull-output          # pull kết quả về debug (run <step> tự pull khi complete)
python scripts/kaggle_cli.py status               # xem state
python scripts/kaggle_cli.py clear-state          # xóa state cũ
```

## Datasets

| Dataset | Nội dung | Push từ | Dùng cho |
|---|---|---|---|
| `legalir-data` | data (legalir + legalqa) | local `push-dataset data` | tất cả |
| `legalir-out-lexical` | lexical cache (`dense_cache/lexical_<fingerprint>.joblib`) | kernel (mine-pairs-v3) | **Tối ưu tốc độ** — mount được thì bỏ fit TF-IDF (~10-12'/shard) |
| `legalir-out-index` | vector db (dense_cache + index) | kernel (index-dense) | eval/predict hybrid |
| `legalir-out-pairs-v3` | `training_pairs_v3.jsonl` (37.619 pairs / 6.272 câu, 0 dev leak) | kernel (mine-pairs-v3) | train-reranker |
| `legalir-out-pairs-dense` | `training_pairs_v3.jsonl` (dense consensus — chunk pos cao nhất, 0 dev leak) | kernel (mine-pairs-v3-dense) | train-reranker micro test |
| `legalir-out-reranker` | `models/reranker-lora/` (LoRA adapter full-v3) | kernel (train-reranker) | predict chain |
| `legalir-out-reranker-micro` | `models/reranker-lora-micro/` (LoRA adapter micro) | kernel (train-reranker-micro) | benchmark steps |
| `legalir-out-reranker-micro-vn` | `models/reranker-lora-micro-vn/` (LoRA micro, base AITeamVN/Vietnamese_Reranker) | kernel (train-reranker-micro-vn) | eval `-vn` — A/B base vs bge (gate full-train ≥ 0.8827) |
| `legalir-out-pairs-hybrid` | `training_pairs_v3.jsonl` (stage-aware — window top-40 docs RRF) | kernel (mine-pairs-v3-hybrid) | train-reranker-micro-hybrid |
| `legalir-out-reranker-micro-hybrid` | `models/reranker-lora-micro-hybrid/` (LoRA micro, pairs stage-aware) | kernel (train-reranker-micro-hybrid) | eval-micro-hybrid (gate ≥ 0.8777 vs 0.8727) |
| `legalir-out-rankings` | `rankings_dev_full.json` + `ltr_rerank_cross_fullv3.txt` | kernel (gate-1 + train-ltr) | train-ltr, predict |

⚠️ **Bài học:** local `push-dataset` ghi ĐÈ version hiện tại. Chỉ push khi file local chắc chắn mới hơn kernel.

## Contract artifact pairs

`mine-pairs-v3` tạo `training_pairs_v3.jsonl` bằng **chunk-level mining**
(N=100 từ `sweep-chunk-n`): top-100 chunk theo sparse, chunk thuộc doc
answer → positive, chunk sai → negative (skip 5 hạng đầu — chống false
negative; dedup 2 chunk/doc). Cap `cap_pos=1` + `cap_hard=5` theo thứ
tự sample (champion protocol 17/08). Loại 500 dev ở tầng ghi
(`exclude_dev: true`). Output 37.619 pairs / 6.272 câu, 8 câu không
có positive bị skip.

`mine-pairs-v3-dense` dùng cùng protocol nhưng **dense consensus positive
selection**: thay vì chunk đầu theo thứ tự sparse, giữ chunk positive
có cosine(query, chunk) cao nhất (AITeamVN embeddings). Yêu cầu mount
`out-index` (dense npz). File output cùng tên `training_pairs_v3.jsonl`
nhưng nội dung khác — push dataset riêng `out-pairs-dense`.

## Contract artifact reranker

`train-reranker` ghi adapter vào `artifacts/models/reranker-lora/` trong
kernel. Khi đóng dataset, layout `models/reranker-lora/` được lưu;
khi mount ở kernel predict, layout được khôi phục → step predict luôn
dùng đúng `reranker.model_path=artifacts/models/reranker-lora`.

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
| `torchao 0.10.0` incompatible | Runtime tự gỡ `torchao` trước khi cài PEFT. Dependency tùy chọn |

## Hạn chế

- Log realtime không stream về local — poll status; xem log đầy đủ trên web.
- Quota GPU free ~30h/tuần (reset Chủ nhật UTC), session tối đa 12h.
