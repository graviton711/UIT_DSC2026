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
python scripts/kaggle_cli.py run dump
python scripts/kaggle_cli.py run predict

# Diagnostic tùy chọn (không chặn chain):
python scripts/kaggle_cli.py run eval              # chấm reranker trên candidates có sẵn + quét blend
python scripts/kaggle_cli.py run score-zeroshot    # đo confusion/re-rerank trên window 200/câu

# Cách 2: chain tự động (fire-and-forget)
python scripts/kaggle_cli.py run-chain
python scripts/kaggle_cli.py run-chain --from retrieve-candidates --to predict
```

## Track ListNet (thí nghiệm — chưa vào chain chính)

Adapter champion (BCE, `out-reranker`) vẫn là mainline cho tới khi gate pass.
Track mới chạy riêng, không đụng chain:

```bash
python scripts/kaggle_cli.py run train-reranker-listnet   # GPU ~3.5h → push out-reranker-listnet
python scripts/kaggle_cli.py run eval-listnet             # GPU ~25' → eval_report_listnet.json
```

Adopt ⇔ `eval-listnet` dev recall ≥ **0.9177** (baseline BCE 0.9127). Pass thì
đổi `predict` sang adapter ListNet; fail thì vứt, champion không sứt mẻ.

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
| `retrieve-candidates` | T4×2 | data, out-index, out-lexical | Retrieve **hybrid RRF** top-40 docs × top-5 chunks (mirrors serve: 40 docs × 5 chunk/doc → 200/câu, MaxP), Recall@40 doc-window + lưu doc-level `docs` (combined/lexical/dense/reference/metadata) cho tầng sau → push `out-candidates` |
| `score-zeroshot` | T4×2 | data, out-candidates | *(diagnostic)* Zero-shot bge-reranker-v2-m3 (DataParallel) trên 200/câu |
| `mine-pairs-v3` | CPU | data, out-candidates | Mine **doc-level retrieval-based semi-hard** (pos=gold doc max sparse; hard doc=non-gold `doc_rank>5` + `sparse<=0.95*pos`, random) → push `out-pairs-v3` |
| `train-reranker` | T4×2 | data, out-pairs-v3 | LoRA bge-reranker-v2-m3, 1 epoch → push `out-reranker` |
| `eval` | T4×2 | data, out-candidates, out-reranker | *(diagnostic)* Chấm lại reranker production trên candidate window có sẵn (**KHÔNG retrieve lại**) + quét `retrieval_blend` → `artifacts/eval_report.json` (không push) |
| `train-reranker-listnet` | T4×2 | data, out-pairs-v3 | *(diagnostic, thí nghiệm)* ListNet listwise, cùng pairs v3, output riêng → push `out-reranker-listnet` (không đè champion) |
| `eval-listnet` | T4×2 | data, out-candidates, out-reranker-listnet | *(diagnostic)* Gate ListNet như `eval` nhưng trỏ adapter ListNet → `artifacts/eval_report_listnet.json` (không push). Adopt ⇔ recall ≥ 0.9177 |
| `dump` | T4×2 | data, out-index, out-reranker, out-lexical | Gate + dump rankings dev 500 → push `out-rankings` (producer duy nhất, không self-mount) |
| `predict` | T4×2 | data, out-index, out-lexical, out-reranker | Submission rerank-only (LTR gỡ 16/09) |

Mỗi step đều log recall nếu có:
- `retrieve-candidates`: Recall@40 doc-window hybrid (đúng candidate set 40 docs, không phải pool toàn corpus) + Recall@5 doc-window, candidates/câu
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
| `legalir-out-reranker` | `models/reranker-lora/` (LoRA adapter champion) | kernel `train-reranker` |
| `legalir-out-reranker-listnet` | `models/reranker-listnet/` (LoRA adapter ListNet thí nghiệm) | kernel `train-reranker-listnet` |
| `legalir-out-rankings` | `rankings_dev_full.json` (dump) | kernel `dump` (producer duy nhất) |

### Lưu ý mount (bug 15/09)

- Push dùng `--dir-mode zip` → dataset mount chứa `<dir>.zip`.
  `extract_dataset_dir` tự bung nested zip (chịu cả 2 layout: giữ prefix
  `dense_cache/...` hoặc file phẳng). Không bung tay trên kernel.
- Pool chunk→doc luôn dùng `lexical.chunk_document_indices` (int position);
  `document_id` là str, không đưa vào `np.maximum.at` (IndexError).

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
