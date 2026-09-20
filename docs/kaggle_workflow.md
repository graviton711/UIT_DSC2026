# Kaggle Workflow

Chạy pipeline reproducible trên Kaggle kernel (T4×2). Source nhúng base64 vào kernel script. Kết quả gom vào `/kaggle/working/output/`, kernel tự push dataset khi cần.

## Kiến thức nền

Pipeline IR có 2 loại index:
- **Sparse** (TF-IDF word+char): fit qua `index-lexical`, push `out-lexical`.
- **Dense** (AITeamVN/Vietnamese_Embedding_v2, max_length 1024): encode qua `index-dense`, push `out-index`. Fusion sparse bằng **RRF**.

## Chuẩn bị (1 lần)

```bash
echo KAGGLE_API_TOKEN=<token> > .env
python scripts/kaggle_cli.py push-dataset data
```

## Chain chính thức (best end-to-end hiện tại)

```bash
# Cách 1: chạy từng bước
python scripts/kaggle_cli.py run index-lexical
python scripts/kaggle_cli.py run index-dense
python scripts/kaggle_cli.py run retrieve-candidates
python scripts/kaggle_cli.py run mine-pairs-v5
python scripts/kaggle_cli.py run train-reranker-v5
python scripts/kaggle_cli.py run eval-v5
python scripts/kaggle_cli.py run predict-private   # private 2080 câu → submission_private.zip

# Diagnostic tùy chọn (không chặn chain):
python scripts/kaggle_cli.py run dump              # gate end-to-end + dump 6 scores/câu cho margin/confuser (file về qua pull-output, không push)
python scripts/kaggle_cli.py run eval              # chấm adapter production trên candidates có sẵn + quét blend
python scripts/kaggle_cli.py run score-zeroshot    # đo confusion/re-rerank trên window 200/câu

# Cách 2: chain tự động (fire-and-forget)
python scripts/kaggle_cli.py run-chain
python scripts/kaggle_cli.py run-chain --from retrieve-candidates --to predict-private
```

## Các track thí nghiệm

Full-neg + hardest-hybrid (mine giữ hết pos + 15 neg, train multi-pos full ~4h):

```bash
python scripts/kaggle_cli.py run-chain --chain chain-v6
```

Gate: `eval-v6` dev recall ≥ **0.9457** (+0.5 vs v5 0.9407). Pass → merge thành chain chính (như v5 đã merge 19/09), fail → kill.

### Grouped LCE → D1-C → grouped LCE

Chain mới giữ nguyên toàn bộ index/retrieval và lần mine multi-positive v6 của
`main`; phần khác biệt chỉ bắt đầu ở objective train reranker:

```text
index/retrieve (main)
  → mine-pairs-v6 (main: multi-positive + full hard negatives)
  → train-lce-base (grouped multi-positive LCE)
  → mine-d1c (incumbent-aware self-mining bằng adapter vừa train)
  → train-lce-d1c (grouped LCE lần hai)
  → eval-lce-d1c
  → predict-lce-d1c
```

```bash
# Đường mặc định: dừng ở checkpoint reranker rồi predict trực tiếp, không LTR.
python scripts/kaggle_cli.py run-chain --chain chain-lce-d1c

# Nhánh tùy chọn: dump ranking → LTR OOF 5-fold → predict bằng LTR.
python scripts/kaggle_cli.py run-chain --chain chain-lce-d1c-ltr
```

`out-reranker-lce-d1c` là checkpoint biên rõ ràng: có thể chạy lại
`predict-lce-d1c` trực tiếp hoặc rẽ sang `dump-lce-d1c` /
`train-ltr-lce-d1c`. Hai đường dùng output/submission riêng và không thay
adapter production v5. Hợp đồng, gate và điều kiện dừng nằm tại
[`research/lce-d1c-full-chain-contract-2026-09-19.md`](research/lce-d1c-full-chain-contract-2026-09-19.md).

Các chain D1/D2 mini cũ của `minhphu` vẫn được giữ để replay/diagnostic qua
`run-d1-chain`, `run-d1-semihard-chain`, `run-d2-chain`; chúng không thuộc
production và không được dùng để tự động promote model.

## Track đã chết (giữ trong git history, moi lại khi cần)

- `chain-lambda`/`chain-st` (mine-v4/train-lambda/eval-lambda/predict-lambda/train-bce-v4/eval-bce-v4): train crash / 0-pos, chưa từng ra số gate — cắt 19/09.
- `eval-vn`/`predict-vn`: kill 13/09 (VN zero-shot 0.8153 < bge 0.8453).
- `eval-no-rerank`/`predict-no-rerank`: số drift đã đóng sổ vào benchmark.
- Muốn chạy lại: `git log -S '<tên step>' -- scripts/kaggle_cli.py` lấy code cũ.

## Lệnh tiện ích

```bash
python scripts/kaggle_cli.py run predict-qa             # submission QA (Task 2 — on hold)
python scripts/kaggle_cli.py run migrate-datasets       # đồng bộ datasets acc cũ → acc mới
python scripts/kaggle_cli.py pull-output                # pull kết quả về debug
python scripts/kaggle_cli.py status                     # xem state
python scripts/kaggle_cli.py clear-state                # xóa state cũ
```

### Flow kernel

Mỗi lần `run <step>`:
1. Check mount datasets tồn tại (+ fail-fast title 6-50 ký tự trước khi đốt GPU).
2. Generate kernel script (source nhúng base64).
3. `kaggle kernels push` → poll → complete → pull output → unpack → clear state.

`run <step> --push-only` (chain dùng): push kernel rồi thoát ngay, không poll.

### Chain steps

| Step | GPU | Mounts | Mô tả |
|---|---|---|---|
| `index-lexical` | CPU | data | Fit TF-IDF lexical index → push `out-lexical` |
| `index-dense` | T4×2 | data, out-lexical | Encode corpus Vietnamese_Embedding_v2 max_length 1024 → push `out-index` |
| `retrieve-candidates` | T4×2 | data, out-index, out-lexical | Retrieve **hybrid RRF** top-40 docs × top-5 chunks (mirrors serve: 40 docs × 5 chunk/doc → 200/câu, MaxP), `--parallel 2` shard câu hỏi + batch dense-encode cross-question, window_hit_rate/window_recall @40/@5 + lát cắt dev + lưu doc-level `docs` (combined/lexical/dense/reference/metadata) cho tầng sau → push `out-candidates` |
| `score-zeroshot` | T4×2 | data, out-candidates | *(diagnostic)* Zero-shot bge-reranker-v2-m3 (DataParallel) trên 200/câu |
| `mine-pairs-v3` | CPU | data, out-candidates | *(diagnostic — reproduce baseline cũ)* Mine sparse top-100 chunk, caps 1+5 → push `out-pairs-v3` |
| `train-reranker` | T4×2 | data, out-pairs-v3 | *(diagnostic — reproduce baseline cũ)* LoRA bge-reranker-v2-m3 qua ST `CrossEncoderTrainer` (pin `sentence-transformers==5.6.1`), 1 epoch → push `out-reranker` |
| `eval` | T4×2 | data, out-candidates, out-reranker-v5 | *(diagnostic)* Chấm lại adapter production trên candidate window có sẵn (**KHÔNG retrieve lại**) + quét `retrieval_blend` → `artifacts/eval_report.json` (không push) |
| `mine-pairs-v5` | CPU | data, out-index | *(inference-window)* Mirror đúng cửa sổ serve: top-40 doc RRF → mỗi doc top-`chunk_k` chunk theo chunk_selection inference → push `out-pairs-v5` (caps 1+5, file 6.0 pairs/câu). Fix 2 mismatch train/inference 17/09 |
| `train-reranker-v5` | T4×2 | data, out-pairs-v5 | Train BCE trên pairs v5 → push `out-reranker-v5` (output riêng). Đã pass gate, adapter production hiện tại |
| `eval-v5` | T4×2 | data, out-candidates, out-reranker-v5 | *(diagnostic)* Gate v5 → `eval_report_v5.json` (không push) |
| `mine-pairs-v6` | CPU | data, out-index | *(full-neg)* Giữ hết pos + 15 neg/window (multi-pos, neg mang hạng RRF) → push `out-pairs-v6` (~115k pairs) |
| `train-reranker-v6` | T4×2 | data, out-pairs-v6 | *(full)* Train BCE multi-pos full (~7.5k steps, ~4h) → push `out-reranker-v6`. Gate ≥ 0.9457 |
| `eval-v6` | T4×2 | data, out-candidates, out-reranker-v6 | *(diagnostic)* Gate v6 → `eval_report_v6.json` (không push) |
| `predict-v6` | T4×2 | data, out-index, out-lexical, out-reranker-v6 | Submission v6 → `submissions/ir/submission_v6.zip` (không đè v5) |
| `train-lce-base` | T4×2 | data, out-pairs-v6 | Train grouped multi-positive LCE trên pairs v6 → `out-reranker-lce-base` |
| `mine-d1c` | T4×2 | data, out-index, out-lexical, out-reranker-lce-base | Chấm cửa sổ serve bằng incumbent, chọn D1-C exact 1:5 → `out-pairs-d1c` |
| `train-lce-d1c` | T4×2 | data, out-pairs-d1c | Retrain grouped LCE từ base model sạch, output checkpoint `out-reranker-lce-d1c` |
| `eval-lce-d1c` | T4×2 | data, out-candidates, out-reranker-lce-d1c | Gate challenger trên dev, không thay production |
| `dump-lce-d1c` | T4×2 | data, out-index, out-lexical, out-reranker-lce-d1c | Dump ranking cho nhánh LTR → `out-rankings-lce-d1c` |
| `train-ltr-lce-d1c` | CPU | data, out-rankings-lce-d1c | Train LightGBM OOF 5-fold tùy chọn, update dataset ranking |
| `predict-lce-d1c` | T4×2 | data, out-index, out-lexical, out-reranker-lce-d1c | Predict trực tiếp từ checkpoint reranker |
| `predict-lce-d1c-ltr` | T4×2 | data, out-index, out-lexical, out-reranker-lce-d1c, out-rankings-lce-d1c | Predict bằng nhánh LTR tùy chọn |
| `dump` | T4×2 | data, out-index, out-reranker-v5, out-lexical | *(diagnostic)* Gate end-to-end + dump 6 scores×40/câu → `rankings_dev_full.json` (về qua pull-output, không push) |
| `predict` | T4×2 | data, out-index, out-lexical, out-reranker-v5 | *(diagnostic)* Submission bằng adapter production (`submission.zip`) |
| `predict-private` | T4×2 | data, out-index, out-lexical, out-reranker-v5 | *(chain chính)* Submission vòng private → `submissions/ir/submission_private.zip` |

Mỗi step đều log recall nếu có — tra `docs/metric-conventions.md` (nguồn duy
nhất: công thức, tập câu, số nào so được với số nào) trước khi so sánh:
- `retrieve-candidates`: window_hit_rate/window_recall @40/@5 doc-window hybrid + lát cắt dev, candidates/câu
- `score-zeroshot`: Recall@40 reranked + confusion rate
- `mine-pairs-v5/v6`: Mining recall (% câu có ≥1 positive mined) + window giữ gold
- `train-reranker-v5/v6`: Training loss + eval_loss held-out
- `eval`: Recall@5 + đường cong `retrieval_blend` (0.00–0.50)
- `dump`: Recall@5 dev

### Mining pipeline — inference-window, tối đa Recall@5

```
retrieve-candidates (hybrid RRF 40 docs × 5 chunk/doc → 200/câu, MaxP window)
  → mine-negatives --use-hybrid-candidates --inference-window (chunk theo đúng scorer serve)
  → train-reranker (BCE pointwise, 1 epoch, caps theo track)
```

`score-zeroshot` giữ làm **diagnostic tùy chọn** (`run score-zeroshot` riêng, không chặn chain chính) — đo confusion/re-rerank, không bắt buộc cho mine.

Mine chunk-level: mỗi doc top-`chunk_k` chunk theo chunk_selection inference, pos = chunk thuộc gold doc (giữ hết khi cap null, 1 đầu khi cap 1), hard = chunk sai doc (dedup 2/doc, `neg_min_rank` bỏ hạng đầu tránh false negative), v6 neg mang hạng RRF doc để train giữ hardest-blocker.

Mỗi step produce intermediate artifact riêng, fault domain tách rõ:
- Retrieve sai → rrf/index problem (sai window 40 doc).
- Mining sai → logic chọn hard doc (caps/dedup/rank).

## Datasets

| Dataset | Nội dung | Push từ |
|---|---|---|
| `legalir-data` | data (legalir + legalqa) | local `push-dataset data` |
| `legalir-out-lexical` | lexical TF-IDF joblib production (local + kernel push cùng nội dung) | kernel `index-lexical` |
| `legalir-out-index` | dense cache (FAISS npz) | kernel `index-dense` |
| `legalir-out-candidates` | `candidates_top40.jsonl` (per câu: `docs` doc-level scores + `candidates` 40 doc × 5 chunk/doc → 200/câu, MaxP window) | kernel `retrieve-candidates` |
| `legalir-out-scores` | `reranker_scores.jsonl` (diagnostic 200/câu, DataParallel) — không chặn chain | `run score-zeroshot` riêng |
| `legalir-out-pairs-v3` | `training_pairs_v3.jsonl` (1 pos +5 hard) | kernel `mine-pairs-v3` |
| `legalir-out-pairs-v5` | `training_pairs_v5.jsonl` (inference-window, caps 1+5) | kernel `mine-pairs-v5` |
| `legalir-out-pairs-v6` | `training_pairs_v6.jsonl` (full-neg multi-pos + hardest-hybrid) | kernel `mine-pairs-v6` |
| `legalir-out-reranker` | `models/reranker-lora/` (LoRA adapter baseline cũ — rollback) | kernel `train-reranker` |
| `legalir-out-reranker-v5` | `models/reranker-v5/` (LoRA adapter production) | kernel `train-reranker-v5` |
| `legalir-out-reranker-v6` | `models/reranker-v6/` (LoRA adapter thí nghiệm) | kernel `train-reranker-v6` |
| `legalir-out-reranker-lce-base` | `models/reranker-lce-base/` (checkpoint grouped LCE lần 1) | kernel `train-lce-base` |
| `legalir-out-pairs-d1c` | pairs D1-C exact 1:5 + manifest/audit provenance | kernel `mine-d1c` |
| `legalir-out-reranker-lce-d1c` | `models/reranker-lce-d1c/` (checkpoint cuối, trước nhánh LTR) | kernel `train-lce-d1c` |
| `legalir-out-rankings-lce-d1c` | ranking dump + booster LTR tùy chọn | kernel `dump-lce-d1c`, `train-ltr-lce-d1c` |

### Layout dataset adapter (bug 19/09)

- Mọi dataset adapter stage theo **chuẩn duy nhất `models/<adapter>/...`**
  (`ADAPTER_DATASETS` + `_stage_into`, test khóa) — mount vào `artifacts/`
  khôi phục đúng CLI path. Không push cả `models/` (bundle track khác).
- Sau extract, thiếu `adapter_config.json` ở đúng chỗ là lỗi ngay
  (trước đây bung sai im lặng → eval crash Hub error 200 dòng).
- `build_reranker` fail-fast khi `model_path` local thiếu (không rơi vào Hub).
- Pool chunk→doc luôn dùng `lexical.chunk_document_indices` (int position);
  `document_id` là str, không đưa vào `np.maximum.at` (IndexError).

### ENOSPC khi collect (18–19/09, đã fix)

- `out-index` dataset chứa `index/legal.duckdb` (doc-store legacy, không code
  nào đọc) + `dense_cache/` — collect copy toàn bộ vào `output/` → nhân đôi
  GB-scale → ENOSPC → **push dataset không chạy** (mất output cả job).
- Fix: `_MOUNT_SKIP` bỏ qua subdir mount (producer có clear-skip riêng).

## Ctrl+C / Resume

- Kernel vẫn chạy trên Kaggle khi Ctrl+C local.
- Chạy lại `run <step>` → thấy state → poll tiếp (không push kernel mới).
- `clear-state` khi kernel đã chết.

## Lỗi thường gặp

| Triệu chứng | Xử lý |
|---|---|
| Dataset chưa tồn tại | `push-dataset data` trước |
| Kernel `queued` lâu | Kaggle bận — chờ |
| Kernel `error` | `pull-output` → xem log |
| `kaggle ... 403` | Kiểm tra `.env` |
| `FileNotFoundError: reranker.model_path` | Adapter mount sai dataset — kiểm tra mounts của step |

## Hạn chế

- Log realtime không stream về local — xem trên web.
- Quota GPU free ~30h/tuần (reset Chủ nhật UTC), session tối đa 12h.
