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

## Chain chính thức

```bash
# Cách 1: chạy từng bước (chain chính — không qua score-zeroshot)
python scripts/kaggle_cli.py run index-lexical
python scripts/kaggle_cli.py run index-dense
python scripts/kaggle_cli.py run retrieve-candidates
python scripts/kaggle_cli.py run mine-pairs-v3
python scripts/kaggle_cli.py run train-reranker
python scripts/kaggle_cli.py run predict-private   # vòng private (19/09) — test_questions = private-official.json, zip riêng

# Diagnostic tùy chọn (không chặn chain):
python scripts/kaggle_cli.py run eval              # chấm reranker trên candidates có sẵn + quét blend
python scripts/kaggle_cli.py run dump              # gate end-to-end + dump 6 scores/câu cho margin/confuser (file về qua pull-output, không push)
python scripts/kaggle_cli.py run score-zeroshot    # đo confusion/re-rerank trên window 200/câu

# Cách 2: chain tự động (fire-and-forget)
python scripts/kaggle_cli.py run-chain
python scripts/kaggle_cli.py run-chain --from retrieve-candidates --to predict-private
```

## Track Lambda (thí nghiệm — chưa vào chain chính)

Adapter champion (BCE, `out-reranker`) vẫn là mainline cho tới khi gate pass.
Track mới chạy riêng, không đụng chain. (Track ListNet nghỉ 17/09 trước khi
chạy xong — chuyển thẳng LambdaNDCG mạnh hơn, cùng data shape.)

```bash
python scripts/kaggle_cli.py run-chain --chain chain-lambda  
python scripts/kaggle_cli.py run mine-pairs-v4           # CPU → push out-pairs-v4 (multi-pos)
python scripts/kaggle_cli.py run train-reranker-lambda   # GPU → push out-reranker-lambda
python scripts/kaggle_cli.py run eval-lambda             # GPU ~25' → eval_report_lambda.json
```

Adopt ⇔ `eval-lambda` dev recall ≥ **0.9177** (baseline BCE 0.9127). Pass thì
đổi `predict` sang adapter Lambda; fail thì vứt, champion không sứt mẻ.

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
1. Check mount datasets tồn tại.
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
| `mine-pairs-v3` | CPU | data, out-candidates | Mine **doc-level retrieval-based semi-hard** (pos=gold doc max sparse; hard doc=non-gold `doc_rank>5` + `sparse<=0.95*pos`, random) → push `out-pairs-v3` |
| `train-reranker` | T4×2 | data, out-pairs-v3 | LoRA bge-reranker-v2-m3 qua ST `CrossEncoderTrainer` (pin `sentence-transformers==5.6.1`), 1 epoch → push `out-reranker` |
| `eval` | T4×2 | data, out-candidates, out-reranker | *(diagnostic)* Chấm lại reranker production trên candidate window có sẵn (**KHÔNG retrieve lại**) + quét `retrieval_blend` → `artifacts/eval_report.json` (không push) |
| `mine-pairs-v4` | CPU | data, out-candidates | *(diagnostic, thí nghiệm)* Như v3 nhưng giữ TẤT CẢ golds/window làm pos (multi-pos, BTC đòi full set) → push `out-pairs-v4` (v3 của champion không đụng) |
| `train-reranker-lambda` | T4×2 | data, out-pairs-v4 | *(diagnostic, thí nghiệm)* LambdaNDCG listwise trên pairs v4 qua ST `CrossEncoderTrainer` (`--loss lambdaloss`, `--epochs 1.0 --max-steps=-1` = 1 joint-epoch, DDP tự shard), output riêng → push `out-reranker-lambda` (không đè champion) |
| `train-bce-v4` | T4×2 | data, out-pairs-v4 | *(gate parity ST)* BCE trên pairs v4 multi-pos qua ST `CrossEncoderTrainer` (chỉ đổi trainer vs champion), 1 epoch → push `out-reranker-st-bce` (output riêng) |
| `eval-bce-v4` | T4×2 | data, out-candidates, out-reranker-st-bce | *(diagnostic)* Gate parity: chấm adapter BCE-v4 trên candidate window → `eval_report_st_bce.json` (không push). Đích ≈ 0.9127 |
| `mine-pairs-v5` | CPU | data, out-index | *(inference-window)* Mirror đúng cửa sổ serve: top-40 doc RRF → mỗi doc top-`chunk_k` chunk theo chunk_selection inference → push `out-pairs-v5` (15 neg/câu, multi-pos). Fix 2 mismatch train/inference 17/09 |
| `train-reranker-v5` | T4×2 | data, out-pairs-v5 | *(gate)* Train BCE trên pairs v5 → push `out-reranker-v5` (output riêng). Gate ≥ 0.9247 (+0.5 vs 0.9203) |
| `eval-v5` | T4×2 | data, out-candidates, out-reranker-v5 | *(diagnostic)* Gate v5 → `eval_report_v5.json` (không push) |
| `predict-v5` | T4×2 | data, out-index, out-lexical, out-reranker-v5 | Submission v5 (chạy sau khi eval pass gate) → `submissions/ir/submission_v5.zip` (không đè bản private champion) |
| `mine-pairs-v6` | CPU | data, out-index | *(full-neg)* Giữ hết pos + 15 neg/window (multi-pos, neg mang hạng RRF) → push `out-pairs-v6` (~115k pairs) |
| `train-reranker-v6` | T4×2 | data, out-pairs-v6 | *(full)* Train BCE multi-pos full (~7.5k steps, ~4h) → push `out-reranker-v6`. Gate ≥ 0.9457 |
| `eval-v6` | T4×2 | data, out-candidates, out-reranker-v6 | *(diagnostic)* Gate v6 → `eval_report_v6.json` (không push) |
| `predict-v6` | T4×2 | data, out-index, out-lexical, out-reranker-v6 | Submission v6 → `submissions/ir/submission_v6.zip` (không đè v5) |
| `eval-lambda` | T4×2 | data, out-candidates, out-reranker-lambda | *(diagnostic)* Gate Lambda như `eval` nhưng trỏ adapter Lambda → `artifacts/eval_report_lambda.json` (không push). Adopt ⇔ recall ≥ 0.9177 |
| `dump` | T4×2 | data, out-index, out-reranker, out-lexical | *(diagnostic)* Gate end-to-end + dump 6 scores×40/câu → `rankings_dev_full.json` (về qua pull-output, không push) |
| `predict` | T4×2 | data, out-index, out-lexical, out-reranker | *(diagnostic từ 19/09 — chạy tay cho public)* Submission rerank-only (LTR gỡ 16/09) |
| `predict-private` | T4×2 | data, out-index, out-lexical, out-reranker | *(chain chính từ 19/09)* Submission vòng private → `submissions/ir/submission_private.zip` (không đè bản public) |
| `predict-lambda` | T4×2 | data, out-index, out-lexical, out-reranker-lambda | Submission Lambda → `submissions/ir/submission_lambda.zip` (không đè champion) |
| `eval-vn` | T4×2 | data, out-candidates | *(diagnostic)* Chấm zero-shot `AITeamVN/Vietnamese_Reranker` (seq-cls chuẩn, tải từ Hub) → `artifacts/eval_report_vn.json` |
| `predict-vn` | T4×2 | data, out-index, out-lexical | Submission VN → `submissions/ir/submission_vn.zip` (chỉ khi eval-vn hứa hẹn) |

Mỗi step đều log recall nếu có — tra `docs/metric-conventions.md` (nguồn duy
nhất: công thức, tập câu, số nào so được với số nào) trước khi so sánh:
- `retrieve-candidates`: window_hit_rate/window_recall @40/@5 doc-window hybrid + lát cắt dev, candidates/câu
- `score-zeroshot`: Recall@40 reranked + confusion rate
- `mine-pairs-v3`: Mining recall (% câu có ≥1 positive mined)
- `train-reranker`: Training loss
- `eval`: Recall@5 + đường cong `retrieval_blend` (0.00–0.50)
- `dump`: Recall@5 dev

### Mining pipeline — retrieval-based doc-level, tối đa Recall@5

```
retrieve-candidates (hybrid RRF 40 docs × 5 chunk/doc → 200/câu, MaxP window)
  → mine-pairs-v3 (CPU, mine hard DOC mà retriever đưa lên — retrieval-based semi-hard)
  → train-reranker (doc-level MaxP: 1 pos doc +5 hard doc, mỗi doc max 5 chunk)
```

`score-zeroshot` giữ làm **diagnostic tùy chọn** (`run score-zeroshot` riêng, không chặn chain chính) — đo confusion/re-rerank, không bắt buộc cho mine.

Mine doc-level: mỗi doc 5 chunk, `doc_score = max(5 chunk sparse)`, pos = gold doc có max sparse cao nhất, hard docs = non-gold trong window `doc_rank>neg_min_rank` và `sparse <= perc_pos*pos` (guard false-negative), `dedup 2/doc`, random semi-hard.

Mỗi step produce intermediate artifact riêng, fault domain tách rõ:
- Retrieve sai → rrf/index problem (sai window 40 doc).
- Mining sai → logic chọn hard doc (PercPos/dedup/rank).

## Datasets

| Dataset | Nội dung | Push từ |
|---|---|---|
| `legalir-data` | data (legalir + legalqa) | local `push-dataset data` |
| `legalir-out-lexical` | lexical TF-IDF joblib production (local + kernel push cùng nội dung) | kernel `index-lexical` |
| `legalir-out-index` | dense cache (FAISS npz) | kernel `index-dense` |
| `legalir-out-candidates` | `candidates_top40.jsonl` (per câu: `docs` doc-level scores + `candidates` 40 doc × 5 chunk/doc → 200/câu, MaxP window) | kernel `retrieve-candidates` |
| `legalir-out-scores` | `reranker_scores.jsonl` (diagnostic 200/câu, DataParallel) — không chặn chain | `run score-zeroshot` riêng |
| `legalir-out-pairs-v3` | `training_pairs_v3.jsonl` (doc-level 1 pos +5 hard) | kernel `mine-pairs-v3` |
| `legalir-out-pairs-v4` | `training_pairs_v4.jsonl` (doc-level multi-pos +5 hard) | kernel `mine-pairs-v4` |
| `legalir-out-pairs-v5` | `training_pairs_v5.jsonl` (inference-window: top-40 doc RRF → per-doc top-`chunk_k`, 15 neg/câu) | kernel `mine-pairs-v5` |
| `legalir-out-reranker` | `models/reranker-lora/` (LoRA adapter champion) | kernel `train-reranker` |
| `legalir-out-reranker-v5` | `models/reranker-v5/` (LoRA adapter v5) | kernel `train-reranker-v5` |
| `legalir-out-reranker-lambda` | `models/reranker-lambda/` (LoRA adapter Lambda thí nghiệm) | kernel `train-reranker-lambda` |

### Lưu ý mount (bug 15/09)

- Push dùng `--dir-mode zip` → dataset mount chứa `<dir>.zip`.
  `extract_dataset_dir` tự bung nested zip (chịu cả 2 layout: giữ prefix
  `dense_cache/...` hoặc file phẳng). Không bung tay trên kernel.
- Pool chunk→doc luôn dùng `lexical.chunk_document_indices` (int position);
  `document_id` là str, không đưa vào `np.maximum.at` (IndexError).

### ENOSPC khi collect (18–19/09)

- `out-index` dataset chứa `index/legal.duckdb` (doc-store legacy, không code
  nào đọc) + `dense_cache/` — collect copy toàn bộ vào `output/` → nhân đôi
  GB-scale → ENOSPC → **push dataset không chạy** (mất output cả job).
- Fix: `_MOUNT_SKIP["out-index"] = ("dense_cache", "index")` — collect bỏ
  qua 2 subdir này (producer của out-index có clear-skip riêng). Kernel chạy
  code cũ trong chain sẽ tái diễn lỗi — sau khi fix, push lại từ local.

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

## Hạn chế

- Log realtime không stream về local — xem trên web.
- Quota GPU free ~30h/tuần (reset Chủ nhật UTC), session tối đa 12h.
