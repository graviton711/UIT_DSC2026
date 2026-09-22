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
python scripts/kaggle_cli.py run measure-window    # first-stage window-depth dev-500 (@40…@250, 0 GPU) — 20/09: widening KILL
python scripts/kaggle_cli.py run measure-window-bm25   # biến thể retrieval.word_scoring=bm25 — 20/09: FAIL (gate @40 ≥ 0.9763)

# Cách 2: chain tự động (fire-and-forget)
python scripts/kaggle_cli.py run-chain
python scripts/kaggle_cli.py run-chain --from retrieve-candidates --to predict-private
```

## Trạng thái track (20/09)

Không có train track nào đang chạy. Chain chính = adapter production `reranker-v5` + RRF fusion; baseline private **0.9311**.

| Track | Trạng thái |
|---|---|
| v5 | **ADOPT** (dev 0.9407 → private 0.9311) — adapter production |
| v6 full-neg multi-pos | KILL 19/09 (dev 0.9357, private 0.9322 ≈ ngang; root cause pos-noise) |
| v7 pos-sạch (`pos_per_doc=1`) | HÒA v5 tuyệt đối (0.9407) — không submit |
| v8-B upsample multi-gold ×4 | FAIL gate (0.9397) — `predict-v8` cancel |
| Lever #6 BM25 (first-stage, không phải track) | FAIL 20/09 — đóng lever (benchmark §1b-ter) |
| **v9-LTR doc-level (local, KHÁC chain-v9)** | **KILL 20/09** (kiểm chứng local XONG, gate 0.9550 không đạt — max deploy +0.16; benchmark §7k) |
| **v9 listwise LambdaNDCG (chain-v9, GPU)** | dev **0.9437** (+0.3, fix 6/regress 3, multi +1.5) — trượt gate dev sít sao nhưng **private 0.9324 (+0.13 vs v5) = CHAMPION mới 21/09**, transfer thật |
| **v10a doc-level LambdaNDCG+max-pool (chain-v10, GPU)** | dev **0.9427** (−0.1 vs v9) — **FAIL gate → KILL 21/09 cả dòng "sửa tầng chấm" (kèm v10b)** |
| **v10c blocker-negs chunk-level (chain-v10c, GPU)** | mảnh cuối spec v10 (blocker-negs chưa từng chạy riêng): pos ≡ v9, neg = chunk docs RRF trên gold, rewrite offline, gate cũ, kỳ vọng +0.2–0.4 |
| **v10ln ListNet retry (chain-v10ln, GPU)** | STOP giữa train ~epoch 0.55 (loss plateau 2.5, P(gold)≈0.08) — KHÔNG số gate, giả thuyết quay về chưa-test. Dồn quota cho vn |
| **vn base-model swap (chain-vn, GPU)** | dev **0.9437/0.9447 (tie-flip)** — **FAIL gate → KILL 22/09.** Đổi 2 lấy 2 trong ~8 câu swing, multi lùi; ensemble v9+vn thua solo. Base không phải đòn bẩy |
| **e1-full fine-tune embedder (chain-e1, GPU)** | post-mortem v10a §7n xong — đường duy nhất còn lại: train LoRA 2 epochs → re-encode 267k (batch 64) → window mới → retrain v9-recipe. Gate end-to-end dev ≥ 0.9457 |

Step `measure-window-bm25` đã chạy xong (artifact `window_ranks_dev_bm25.json` về local); nếu máy còn báo state cũ thì `clear-state`.

## Track đã chết (giữ trong git history, moi lại khi cần)

- `chain-lambda`/`chain-st` (mine-v4/train-lambda/eval-lambda/predict-lambda/train-bce-v4/eval-bce-v4): train crash / 0-pos, chưa từng ra số gate — cắt 19/09.
- `chain-v6` (mine-pairs-v6/train-reranker-v6/eval-v6/predict-v6): KILL 19/09 (dev 0.9357 < v5, private 0.9322 ≈ ngang; root cause pos-noise 20/09). Steps giữ lại để reproduce, không nằm trong chain chính.
- v7/v8/v9 đều có chain group riêng (`chain-v7/v8/v9` trong registry): chạy `run-chain --chain chain-vX` hoặc từng step `run <step>` — xem bảng "Trạng thái track".
- `eval-vn`/`predict-vn` (13/09, diagnostic zero-shot — ĐÃ XÓA khỏi registry 19/09): kill (VN zero-shot 0.8153 < bge 0.8453). Tên được TÁI DÙNG cho chain-vn 21/09 (fine-tune, xem bảng steps) — hai track khác nhau hoàn toàn.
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
| `mine-pairs-v6` | CPU | data, out-index | *(full-neg — KILL: pos-noise)* Giữ hết pos + 15 neg/window (multi-pos, neg mang hạng RRF) → push `out-pairs-v6` (130.837 pairs / 6.424 câu). Dev 0.9357 < v5, root cause 20/09 |
| `train-reranker-v6` | T4×2 | data, out-pairs-v6 | *(full — KILL cùng track)* Train BCE multi-pos full (7771 steps, ~4h) → push `out-reranker-v6`. Trượt gate 0.9457 |
| `eval-v6` | T4×2 | data, out-candidates, out-reranker-v6 | *(diagnostic)* Gate v6 trượt (0.9357) → `eval_report_v6.json` (không push) |
| `predict-v6` | T4×2 | data, out-index, out-lexical, out-reranker-v6 | Submission v6 → `submissions/ir/submission_v6.zip` (private 0.9322 ≈ v5, không adopt) |
| `train-reranker-v7` | T4×2 | data, out-pairs-v6 | *(pos sạch — HÒA v5)* 1 biến vs v6: `pos_per_doc=1` (best-chunk-mỗi-gold-doc), tái dùng pairs v6, BCE 6132 steps ~2.5h (phase-1) → push `out-reranker-v7`. Dev 0.9407 = v5, không submit |
| `eval-v7` | T4×2 | data, out-candidates, out-reranker-v7 | *(diagnostic)* Gate v7 (≥ 0.9457) trượt → `eval_report_v7.json` (không push) |
| `predict-v7` | T4×2 | data, out-index, out-lexical, out-reranker-v7 | *(không chạy submit — trùng v5)* → `submissions/ir/submission_v7.zip` |
| `train-reranker-v8` | T4×2 | data, out-pairs-v6 | *(upsample multi-gold ×4, RFS-style — FAIL gate)* v7 + 1 biến tần suất, BCE → push `out-reranker-v8`. Dev 0.9397 < 0.943 |
| `eval-v8` | T4×2 | data, out-candidates, out-reranker-v8 | *(diagnostic)* Gate v8 trượt → `eval_report_v8.json` (không push) |
| `predict-v8` | T4×2 | data, out-index, out-lexical, out-reranker-v8 | Submission v8 → `submissions/ir/submission_v8.zip` (cancel, không submit) |
| `train-reranker-v9` | T4×2 | data, out-pairs-v6 | *(listwise LambdaNDCG — 1 biến loss so với v7, KHÔNG upsample)* Trả nợ 19/09 (loss chưa từng có số gate): batch 1/GPU + accum 2 + GC bật lại + save/eval 400 → push `out-reranker-v9`. Dev **0.9437** (+0.3, fix 6/regress 3, multi +1.5), trượt gate 0.9457 sít sao |
| `eval-v9` | T4×2 | data, out-candidates, out-reranker-v9 | *(diagnostic)* Gate v9 → `eval_report_v9.json` (không push) |
| `predict-v9` | T4×2 | data, out-index, out-lexical, out-reranker-v9 | Submission v9: (1) `v9` private 0.9324; (2) `v9_1` (Pool 100 + Adaptive Chunking, ID 939234) private 0.9321 (FAIL); (3) `v9_2` (Reranker Dominance w_cb=0.3, k=40, gate=1, ID 939239) **private 0.9339 = CHAMPION MỚI** |
| `train-reranker-v10` | T4×2 | data, out-pairs-v6 | *(doc-level LambdaNDCG + max-pool — FAIL gate, KILL 21/09)* 1 biến granularity nhãn so với v9, regroup pairs v6 (KHÔNG mine), custom `compute_loss`, train chunk/doc cap 3 → push `out-reranker-v10`. Dev **0.9427** (−0.1 vs v9): giả thuyết MIL bị bác bỏ |
| `eval-v10` | T4×2 | data, out-candidates, out-reranker-v10 | *(diagnostic)* Gate v10 → `eval_report_v10.json` (không push) |
| `predict-v10` | T4×2 | data, out-index, out-lexical, out-reranker-v10 | Submission v10 → `submissions/ir/submission_v10.zip` (chain tự push nhưng **cancel submit** — dev thua v9) |
| `mine-pairs-v10c` | CPU | out-pairs-v6, out-candidates | *(chain-v10c)* Rewrite offline pairs v6: giữ nguyên rows pos, thay negs bằng chunk docs RRF trên gold (union, top-3/doc, cap 15, fallback negs cũ) → push `out-pairs-v10c`. Chạy kernel CPU (file 3.7GB, cấm push local) |
| `train-reranker-v10c` | T4×2 | data, out-pairs-v10c | *(chain-v10c)* Lệnh train Y HỆT v9 (lambdaloss + pos_per_doc=1, batch 1 + accum 2 + GC + save 400), chỉ đổi pairs/output → push `out-reranker-v10c` (~4h) |
| `eval-v10c` | T4×2 | data, out-candidates, out-reranker-v10c | *(diagnostic)* Gate như v9 (dev ≥ 0.9457 + fix ≥10/regress ≤3 + multi ròng >0) → `eval_report_v10c.json` (không push) |
| `predict-v10c` | T4×2 | data, out-index, out-lexical, out-reranker-v10c | Submission v10c → `submissions/ir/submission_v10c.zip` (dormant tới khi qua gate) |
| `train-reranker-v10ln` | T4×2 | data, out-pairs-v10c | *(chain-v10ln)* Y hệt v10c, chỉ đổi `--loss listnet` + LR 5e-5 + accum 8 + save/eval 100 (recipe SOTA listwise) → push `out-reranker-v10ln` (~4h) |
| `eval-v10ln` | T4×2 | data, out-candidates, out-reranker-v10ln | *(diagnostic)* Gate như v9 → `eval_report_v10ln.json` (không push) |
| `predict-v10ln` | T4×2 | data, out-index, out-lexical, out-reranker-v10ln | Submission v10ln → `submissions/ir/submission_v10ln.zip` (dormant tới khi qua gate) |
| `train-reranker-vn` | T4×2 | data, out-pairs-v6 | *(chain-vn)* Base VN + recipe SOTA (lambdaloss + pos_per_doc=1, LR 5e-5, batch 16, save/eval 100 — như v10ln; data pipeline v9) → push `out-reranker-vn` (~4h). Fail thì chỉ còn đổ lỗi cho base (recipe đã chuẩn) |
| `eval-vn` | T4×2 | data, out-candidates, out-reranker-vn | *(diagnostic, chain-vn — KHÁC track zero-shot 13/09 đã xóa)* Gate như v9 → `eval_report_vn.json` (không push). **KQ 22/09: dev 0.9437/0.9447 — FAIL** |
| `predict-vn` | T4×2 | data, out-index, out-lexical, out-reranker-vn | Submission vn → `submissions/ir/submission_vn.zip` (chain tự push nhưng **cancel submit** — dev ≡ v9 ± nhiễu) |
| `measure-window` | CPU | data, out-index, out-lexical | *(diagnostic, 0 GPU)* Đo first-stage sâu dev-500: recall@40/60/80/150/250 + dump top-250 ids → `artifacts/window_ranks_dev.json` (không push, pull về đọc). Quyết track window: golds 41-80 → mở; 100+ → kill. **Kết quả 20/09: window widening KILL** |
| `measure-window-bm25` | CPU | data, out-index, out-lexical | *(diagnostic, 0 GPU)* Cùng lệnh `measure-window` + `--override retrieval.word_scoring=bm25` → `artifacts/window_ranks_dev_bm25.json`. **Chạy xong 20/09: @40 0.9713 vs TF-IDF 0.9723 < gate 0.9763 → FAIL** (benchmark §1b-ter) |
| `embed-ft-probe` | T4×2 | data, out-index, out-pairs-v5 | *(diagnostic, e1 track truy hồi — CHẠY XONG 21/09)* Fine-tune bi-encoder in-domain rồi đo `window_recall@40/@5` zero-shot vs fine-tuned → `artifacts/e1_report.json` (không push). **KQ: lift@40 +15.2 (+20.7 @5) nhưng transfer sang hybrid production chỉ +0.3** (offline simulation 0 GPU) → chưa GO full-cycle, chờ stack sau listwise |
| `embed-train-full` | T4×2 | data, out-index, out-pairs-v5 | *(chain-e1)* Cùng recipe probe scale full 6.5k pairs `train_rest`, 1 epoch, lr 2e-5, LoRA r16 + **save model merged** (verify reload drift ≤1e-3) → push `out-embed-e1` (~1–2h GPU). Encode đo lift batch 64 + heartbeat, regime 1024 |
| `index-dense-e1` | T4×2 | data, out-lexical, out-embed-e1 | *(chain-e1)* Re-encode 267k chunk bằng model merged, batch 64 đường production (KHÔNG đường encode batch-16 của probe) → push `out-index-e1`. Đo throughput 10' trước khi commit |
| `mine-pairs-e1` | T4×2 | data, out-index-e1, out-embed-e1 | *(chain-e1)* Mine inference-window trên index mới (override model sang embed-e1 cho cả candidate lẫn qembs) → push `out-pairs-e1`. KHÔNG mount `out-qembs` cũ (encoder cũ đầu độc mine); encode fresh, không push đè cache chung |
| `train-reranker-e1` | T4×2 | data, out-pairs-e1 | *(chain-e1)* Retrain recipe v9 (lambdaloss chunk-level + pos_per_doc=1, batch 1 + accum 2 + GC + save 400) trên pairs mới → push `out-reranker-e1` (~3–4h) |
| `retrieve-candidates-e1` | T4×2 | data, out-index-e1, out-lexical, out-embed-e1 | *(chain-e1)* Build candidate window mới (query encode bằng embed-e1 + lexical cũ, RRF k=60) → push `out-candidates-e1` |
| `eval-e1` | T4×2 | data, out-candidates-e1, out-reranker-e1 | *(diagnostic)* Gate end-to-end dev ≥ 0.9457 → `eval_report_e1.json` (không push). Fail → KILL e1 |
| `dump` | T4×2 | data, out-index, out-reranker-v5, out-lexical | *(diagnostic)* Gate end-to-end + dump 6 scores×40/câu → `rankings_dev_full.json` (về qua pull-output, không push) |
| `predict` | T4×2 | data, out-index, out-lexical, out-reranker-v5 | *(diagnostic)* Submission bằng adapter production (`submission.zip`) |
| `predict-private` | T4×2 | data, out-index, out-lexical, out-reranker-v5 | *(chain chính)* Submission vòng private → `submissions/ir/submission_private.zip` |

Mỗi step đều log recall nếu có — tra `docs/metric-conventions.md` (nguồn duy
nhất: công thức, tập câu, số nào so được với số nào) trước khi so sánh:
- `retrieve-candidates`: window_hit_rate/window_recall @40/@5 doc-window hybrid + lát cắt dev, candidates/câu
- `score-zeroshot`: Recall@40 reranked + confusion rate
- `mine-pairs-v5/v6`: Mining recall (% câu có ≥1 positive mined) + window giữ gold
- `train-reranker-v5/v6/v7/v8`: Training loss + eval_loss held-out (+ dòng Upsample khi bật)
- `eval`: Recall@5 + đường cong `retrieval_blend` (0.00–0.50)
- `dump`: Recall@5 dev

### Mining pipeline — inference-window, tối đa Recall@5

```
retrieve-candidates (hybrid RRF 40 docs × 5 chunk/doc → 200/câu, MaxP window)
  → mine-negatives --use-hybrid-candidates --inference-window (chunk theo đúng scorer serve)
  → train-reranker (BCE pointwise, 1 epoch, caps theo track)
```

`score-zeroshot` giữ làm **diagnostic tùy chọn** (`run score-zeroshot` riêng, không chặn chain chính) — đo confusion/re-rerank, không bắt buộc cho mine.

Mine chunk-level: mỗi doc top-`chunk_k` chunk theo chunk_selection inference, pos = chunk thuộc gold doc (giữ hết khi cap null, 1 đầu khi cap 1, best-mỗi-doc khi `pos_per_doc=1` từ v7), hard = chunk sai doc (dedup 2/doc, `neg_min_rank` bỏ hạng đầu tránh false negative), v6 neg mang hạng RRF doc để train giữ hardest-blocker. Train có thể lặp group multi-gold (`upsample_multi`, RFS-style từ v8, train-only).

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
| `legalir-out-qembs` | `qembs_train.npz` (ma trận query embeddings + ids + model + dim, 28MB) — mine tự bootstrap lần đầu (encode) rồi push kèm pairs; lần sau mount tái dùng, khỏi encode lại ~1000s CPU | kernel `mine-pairs-*` (push kèm) |
| `legalir-out-scores` | `reranker_scores.jsonl` (diagnostic 200/câu, DataParallel) — không chặn chain | `run score-zeroshot` riêng |
| `legalir-out-pairs-v3` | `training_pairs_v3.jsonl` (1 pos +5 hard) | kernel `mine-pairs-v3` |
| `legalir-out-pairs-v5` | `training_pairs_v5.jsonl` (inference-window, caps 1+5) | kernel `mine-pairs-v5` |
| `legalir-out-pairs-v6` | `training_pairs_v6.jsonl` (full-neg multi-pos + hardest-hybrid) | kernel `mine-pairs-v6` |
| `legalir-out-reranker` | `models/reranker-lora/` (LoRA adapter baseline cũ — rollback) | kernel `train-reranker` |
| `legalir-out-reranker-v5` | `models/reranker-v5/` (LoRA adapter production) | kernel `train-reranker-v5` |
| `legalir-out-reranker-v6` | `models/reranker-v6/` (LoRA adapter thí nghiệm — KILL, dev 0.9357) | kernel `train-reranker-v6` |
| `legalir-out-reranker-v7` | `models/reranker-v7/` (LoRA adapter pos-sạch — HÒA v5 0.9407, không submit) | kernel `train-reranker-v7` |
| `legalir-out-reranker-v8` | `models/reranker-v8/` (LoRA adapter upsample — FAIL gate 0.9397, không submit) | kernel `train-reranker-v8` |
| `legalir-out-reranker-v9` | `models/reranker-v9/` (LoRA adapter listwise LambdaNDCG — dev 0.9437, chưa quyết submit) | kernel `train-reranker-v9` |
| `legalir-out-reranker-v10` | `models/reranker-v10/` (LoRA adapter doc-level LambdaNDCG + max-pool — dev 0.9427, FAIL gate, KILL) | kernel `train-reranker-v10` |
| `legalir-out-pairs-v10c` | `training_pairs_v10c.jsonl` (pos ≡ v9 + blocker-negs, rewrite offline) | kernel `mine-pairs-v10c` |
| `legalir-out-reranker-v10c` | `models/reranker-v10c/` (LoRA adapter lambda + blocker-negs — train bị stop, không số) | kernel `train-reranker-v10c` |
| `legalir-out-reranker-v10ln` | `models/reranker-v10ln/` (LoRA adapter ListNet + blocker-negs + recipe SOTA — chờ train) | kernel `train-reranker-v10ln` |
| `legalir-out-reranker-vn` | `models/reranker-vn/` (LoRA adapter lambda trên base VN — dev 0.9437/0.9447, FAIL gate, KILL) | kernel `train-reranker-vn` |
| `legalir-out-embed-e1` | `models/embed-e1/` (LoRA adapter bi-encoder fine-tune in-domain — chờ train) | kernel `embed-train-full` |
| `legalir-out-index-e1` | `dense_cache/dense_*` re-encode bằng embed-e1 (267k chunk, batch 64) | kernel `index-dense-e1` |
| `legalir-out-pairs-e1` | `training_pairs_e1.jsonl` (mine trên window mới) | kernel `mine-pairs-e1` |
| `legalir-out-reranker-e1` | `models/reranker-e1/` (LoRA adapter retrain recipe v9 trên pairs mới) | kernel `train-reranker-e1` |
| `legalir-out-candidates-e1` | `candidates_top40_e1.jsonl` + sidecar (window mới) | kernel `retrieve-candidates-e1` |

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
