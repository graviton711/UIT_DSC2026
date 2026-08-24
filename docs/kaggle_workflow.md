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
push-dataset data → run mine-reranker-pairs → run train-reranker → run predict-ir-rerank
                           ↑                         ↑
                    CPU sparse mine            T4 train LoRA
                    kernel push                 kernel push
                    out-pairs                   out-reranker
```

### Lệnh cụ thể

```bash
python scripts/kaggle_cli.py run verify           # smoke CPU (5 docs)
python scripts/kaggle_cli.py run verify-gpu       # smoke T4 (dense enabled)
python scripts/kaggle_cli.py run evaluate-sparse  # benchmark full sparse-only trên train
python scripts/kaggle_cli.py run evaluate-sparse-candidates  # Recall@5..@250 sparse (mốc: 5,10,20,30,40,50,60,80,100,150,250)
python scripts/kaggle_cli.py run evaluate-qwen-reranker       # Qwen reranker zero-shot, context dài
python scripts/kaggle_cli.py run cross-validate-reranker  # 5-fold sparse + feature reranker
python scripts/kaggle_cli.py run mine-reranker-pairs  # mine positive + hard-negative pairs
python scripts/kaggle_cli.py run sweep-chunk-n         # khảo sát N chunk candidate (chunk-level mining)
python scripts/kaggle_cli.py run benchmark-reranker    # batch 8/GPU + gradient checkpointing, 30 steps: đo throughput/OOM, không push model
python scripts/kaggle_cli.py run benchmark-reranker-b16  # batch 16/GPU: chỉ chạy nếu benchmark-reranker không OOM
python scripts/kaggle_cli.py run index-dense      # encode dense (~2-4h T4)
python scripts/kaggle_cli.py run train-reranker   # train lora 844 steps (1 pos + 1 hard neg/câu = 13.5K pairs, b16, ~4.4h T4)
python scripts/kaggle_cli.py run train-reranker-micro  # smoke v3: train 844 steps trên pairs v3 (1 pos + 5 hard = 37.6K pairs), push out-reranker-micro
python scripts/kaggle_cli.py run eval-ir-reranker-dev  # evaluate adapter micro trên 500 câu dev (so với sparse-dev anchor ~0.815)
python scripts/kaggle_cli.py run predict-ir-sparse  # submission sparse-only
python scripts/kaggle_cli.py run predict-ir-qwen     # submission sparse + Qwen reranker zero-shot (~4-7h T4)
python scripts/kaggle_cli.py run predict-ir-bge       # submission sparse + BGE-reranker-v2-m3 zero-shot (~2h T4)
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
Step `mine-reranker-pairs` tự push `out-pairs` sau khi xong.
Step `train-reranker` tự push `out-reranker` sau khi xong.

## Các step

| Step | GPU | Mounts | Output |
|---|---|---|---|
| `verify` | CPU | data | metrics |
| `verify-gpu` | T4 | data | metrics |
| `evaluate-sparse` | CPU | data | Recall/Precision sparse-only trên train |
| `evaluate-sparse-candidates` | CPU | data | Candidate Recall@5..@250 sparse-only (mốc 5,10,20,30,40,50,60,80,100,150,250) — chốt `candidate_k` cho reranker |
| `evaluate-qwen-reranker` | T4 | data | Sparse candidates + Qwen3-Reranker-0.6B zero-shot, 2048 tokens |
| `cross-validate-reranker` | CPU | data | OOF Recall/Precision@3/@4/@5 + top-k đề xuất |
| `mine-reranker-pairs` | CPU | data | → push `out-pairs` |
| `sweep-chunk-n` | CPU | data | khảo sát N ∈ {20,40,60,100,200,400,1000} trên 1,000 câu sample: % câu có ≥1 positive chunk, median positives/câu, median rank negative (skip 5 hạng đầu, dedup 2 chunk/doc, cap 14) → `artifacts/sweep_chunk_n.json`; chốt N trước khi đổi mining sang chunk-level |
| `benchmark-reranker` | T4 | out-pairs | 1,024 pairs + 30 steps, max_length=2048 (khớp chunk), batch=8/GPU, **gradient checkpointing ON** (lần chạy đầu không bật → OOM 14.34/14.56 GiB ngay step 0); log tokenize/train riêng, không push adapter |
| `benchmark-reranker-b16` | T4 | out-pairs | như trên với batch=16/GPU, grad-acc=1, gradient checkpointing ON; chạy khi b8 không OOM |
| `index-dense` | T4 | data | → push `out-index` |
| `train-reranker` | T4 | data, out-pairs-v3 | LoRA q/k/v r=16, batch 16 + grad-acc 1 (effective 16), **1 pos + 5 hard/câu đã sort theo retrieval_score** (`--pos-per-question 1 --neg-hard-per-question 5 --neg-random-per-question 0` → 40,475 pairs = 6,748 pos + 33,727 hard từ 6,748 câu, coverage 99.9%), max_length=2048, gradient checkpointing, `--save-steps 400` (fallback resume), **`--max-steps 2530` = đúng 1 lượt data, ~9-10h**; → push `out-reranker`. ⚠️ transformers 5.x nuốt `--epochs` (trainer ghi `epoch: 2.0` nhưng chạy đúng 1 lượt) — không dùng `--epochs`, dùng `--max-steps` |
| `train-reranker-micro` | T4 | out-pairs-v3 | smoke v3: **844 steps trên pairs v3** (1 pos + 5 hard = 37,619 pairs từ 6,272 câu, loại 500 câu dev), cùng config train-reranker, `--output artifacts/models/reranker-lora-micro`; → push `out-reranker-micro`. So sánh với v2 (844 steps, 1 hard) để đo tác động hard negatives |
| `train-reranker-micro-v4` | T4 | out-pairs-v4 | micro v4: **1,045 steps (= 1/3 lượt 3,136)** trên pairs v4 (**2 pos + 5 hard + 1 random = ~50K pairs** từ 6,272 câu, loại dev), batch 16, `--output artifacts/models/reranker-lora-micro-v4`, ≈ 4h; → push `out-reranker-micro-v4`. Random negs sinh MỚI local (`build_pairs_v4.py`) vì rows cũ hỏng do bug chunk |
| `eval-ir-reranker-dev` | T4 | out-reranker-micro | `evaluate --questions data/legalir/dev_500.json` với transformer reranker (adapter micro, candidate_k 40, batch 4, max_length 2048, blend 0.25) → Recall@5 trên 500 câu dev, so với anchor sparse-dev = **0.815 / 0.1696** (chạy local CPU) |
| `eval-ir-reranker-dev-maxp` | T4 | out-reranker-micro | như eval-ir-reranker-dev + `--override reranker.chunk_k=3` — mỗi doc chấm 3 đoạn hay nhất theo sparse, lấy max (MaxP, ranking.py chunk path). Kiểm chứng giả thuyết single-chunk bottleneck: nếu recall tăng rõ so mốc **0.8727** → đáng train mining v4 pos 2-3; không tăng → bỏ hướng. Chi phí ~2-2.5h (3×40 passages/câu) |
| `eval-ir-reranker-dev-maxp-v4` | T4 | out-reranker-micro-v4 | eval dev MaxP với adapter micro-v4: chunk_k=3, candidate_k 40, **batch 8**, blend 0.25 → so mốc micro-v3 MaxP = **0.9017**. Tiêu chí: ≥ 0.908 → train full v4; < 0.905 → giữ submission public 0.9157 |
| `audit-ir-dev` | T4 | out-reranker-micro | `audit --questions data/legalir/dev_500.json` cùng override như eval-ir-reranker-dev → `artifacts/audit/`: `report.json` (phân loại miss: outside_candidates / rank_6_20 / rank_21_40 + mean rerank score gold vs non-gold), `misses.jsonl`, `sample_top5_non_gold.jsonl` (30 mẫu review tay giả thuyết non-gold-relevant), `sample_gold_chunks.jsonl` (50 mẫu đo label noise single-chunk). Chạy 1 lần trước khi thiết kế mining v4 |
| `predict-ir-sparse` | CPU | data | submission sparse-only |
| `predict-ir-qwen` | T4 | data | submission sparse + Qwen3-Reranker-0.6B zero-shot (80 candidate, 2048 tokens, passage 4500 chars, content cap 1MB, không cần train/index) |
| `predict-ir-bge` | T4 | data | submission sparse + BGE-reranker-v2-m3 zero-shot (40 candidate theo benchmark, 2048 tokens, blend 0.25) |
| `predict-ir` | T4 | data, out-index | submission |
| `predict-ir-rerank` | T4 | data, out-reranker | sparse + LoRA fine-tuned (ir_baseline.yaml, dense tắt, candidate_k=40, batch 4, max_length 2048, blend 0.25) |
| `predict-ir-rerank-micro` | T4 | data, out-reranker-micro | như predict-ir-rerank nhưng dùng adapter `artifacts/models/reranker-lora-micro` — submission thử micro post-fix (dev 0.8727) trước khi quyết định full v3 |
| `predict-ir-rerank-micro-maxp` | T4 | data, out-reranker-micro | submission micro + MaxP: thêm `--override reranker.chunk_k=3` và `batch_size=8` (rút ~9h xuống ~5h). Dev đo được **0.9017** (chunk_k=3, 2026-08-23) — kỳ vọng public ~0.89-0.91; ghi đè submissions/ir/ |
| `predict-qa` | T4 | data | submission |

## Dataset

| Dataset | Nội dung | Push từ | Dùng cho |
|---|---|---|---|
| `legalir-data` | data (legalir + legalqa) | local `push-dataset data` | tất cả |
| `legalir-out-index` | vector db (dense_cache + index) | kernel (index-dense) | predict dense |
| `legalir-out-pairs` | `training_pairs.jsonl` | kernel (mine-reranker-pairs) | train-reranker |
| `legalir-out-pairs-v3` | `training_pairs_v3.jsonl` (1 pos + 5 hard, 37,619 pairs, loại 500 câu dev — cho train-reranker-micro) + `training_pairs_v3_full.jsonl` (1 pos + 5 hard đã sort theo retrieval_score, 40,475 pairs = 6,748 câu × 6, coverage 99.9% — cho full v3) | local `push-dataset out-pairs-v3` (data/out/pairs-v3) | train-reranker-micro, train-reranker (full v3) |
| `legalir-out-pairs-v4` | `training_pairs_v4.jsonl` (2 pos + 5 hard + 1 random/câu sinh MỚI local vì random cũ hỏng do bug chunk; ~50K pairs từ 6,272 câu loại dev) | local `build_pairs_v4.py` + `push-dataset out-pairs-v4` (data/out/pairs-v4) | train-reranker-micro-v4 |
| `legalir-out-reranker` | `models/reranker-lora/` (LoRA adapter) | kernel (train-reranker) | predict-ir-rerank |
| `legalir-out-reranker-micro` | `models/reranker-lora-micro/` (LoRA adapter) | kernel (train-reranker-micro) | eval-ir-reranker-dev |
| `legalir-out-reranker-micro-v4` | `models/reranker-lora-micro-v4/` (LoRA adapter) | kernel (train-reranker-micro-v4) | eval-ir-reranker-dev-maxp-v4 |

`evaluate-sparse` và `predict-ir-sparse` dùng `ir_baseline.yaml` với
`reranker.type=none`. Dense retrieval đã tắt trong config baseline nên hai step
không mount `legalir-out-index` và không thể tự encode embedding.

`predict-ir-qwen` cũng dùng `ir_baseline.yaml` (sparse-only), nhưng xếp lại 80
candidate đầu bằng `Qwen/Qwen3-Reranker-0.6B` zero-shot từ HuggingFace — không
cần out-index, không cần adapter. Prompt Qwen có instruction tiếng Anh cho
truy hồi luật Việt; passage dài tối đa 4500 ký tự (đo tokenizer Qwen ≈ 1550
token, dưới mức cắt 2048 tokens — trước đây passage 10000 ký tự ≈ 3400 token
bị cắt về 2048, tốn compute vô ích), nội dung doc được cap 1MB trước khi trích
passage vì 5 doc >1MB (max 7,9MB) làm `best_passage` mất tới 5s/call; điểm
cuối = 75% Qwen score + 25% sparse. Đây là đường nộp nhanh nhất khi chưa
có model fine-tune; `predict-ir-rerank` dành cho submission sau khi train LoRA.

`predict-ir-qwen` đã chứng minh thất bại trên public test (Recall@5 0.7698 vs
sparse 0.8153) — xem `docs/benchmark.md`. `predict-ir-bge` là đường thay thế:
vẫn sparse-only nhưng xếp lại 40 candidate đầu (chốt từ benchmark candidate
recall, xem `docs/benchmark.md`) bằng `BAAI/bge-reranker-v2-m3` zero-shot
(transformer classifier, 2048 tokens, blend 0.25) — ~2h T4. Cũng thất bại trên
public test (0.7923, xem `docs/benchmark.md`): hơn Qwen nhưng vẫn thua sparse.
Kết luận: zero-shot không đi được — đích còn lại là fine-tune BGE với
hard-negative pairs (`train-reranker` → `predict-ir-rerank`).

`evaluate-qwen-reranker` cũng dùng sparse-only retrieval, nhưng xếp lại 80
candidate đầu bằng `Qwen/Qwen3-Reranker-0.6B` zero-shot. Prompt của Qwen có
instruction tiếng Anh cho truy hồi luật Việt; passage được phép dài đến 4500
ký tự (≈ 1550 token, dưới mức cắt 2048) và input được cắt ở 2048 tokens. Step
này là control trước fine-tune:
chỉ khi nó hoặc một adapter đánh giá trên dev tăng điểm thì mới tạo submission
rerank.

`cross-validate-reranker` cũng dùng `ir_baseline.yaml`, nhưng train feature
reranker trong từng fold và chỉ chấm các câu hỏi ngoài fold train. Kết quả là
out-of-fold metrics ở top-k 3/4/5, không phải điểm train/evaluate trên cùng dữ
liệu.

### Contract artifact pairs

`mine-reranker-pairs` tạo `artifacts/training_pairs.jsonl` bằng **chunk-level
mining** (chốt N=100 từ step `sweep-chunk-n`): với mỗi câu hỏi lấy top-100
chunk theo điểm sparse (`score_chunks`), chunk thuộc doc trong answer →
positive (giữ mọi chunk, không dedup — dạy max-pool), chunk sai → negative
(skip 5 chunk hạng đầu — `chunk_neg_min_rank`, tránh false negative
near-duplicate theo recipe FlagEmbedding/DRILL; dedup 2 chunk/doc; random
sample 14 trong window, seed từ config); câu không có chunk positive nào trong
top-100 bị skip (không fabricate). `retrieval_score` = điểm word+char raw của
chunk. Dataset `out-pairs` lưu file ở root; khi mount vào kernel train, file
được khôi phục tại `artifacts/training_pairs.jsonl`, đúng path của
`train-reranker`.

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
| `torchao 0.10.0` incompatible khi `train-reranker` | Runtime tự gỡ `torchao` có sẵn trong image trước khi cài PEFT. Đây là dependency tùy chọn, không dùng trong LoRA training. |
| Train 0.6s/pair (568M cross-encoder, T4) | Gradient checkpointing mặc định **OFF** ở batch ≤ 16/GPU (không memory-bound → phí 20-35% throughput). Chỉ bật bằng `--gradient-checkpointing` khi cần batch lớn hơn. |

## Hạn chế

- Log realtime không stream về local — poll status; xem log đầy đủ trên web.
- Quota GPU free ~30h/tuần (reset Chủ nhật UTC), session tối đa 12h.
