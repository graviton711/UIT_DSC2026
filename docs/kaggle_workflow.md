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

### Chuyển account Kaggle (migration server-side)

Khi hết quota GPU ở acc này sang acc khác — không upload lại qua mạng nhà:
kernel **CPU** trên acc đích (không tốn quota GPU) tải dataset từ acc cũ rồi tạo
lại dưới tên acc đích. Script: `scripts/kaggle_migrate.py`, tích hợp vào pipeline.

**ĐÃ CHẠY XONG 2026-08-26 (dungroi → snphanfghfgh): 4/4 slugs đầy đủ.**
Bài học đã đóng vào script: phải dùng `--dir-mode zip` (recipe `push_dataset()`
— thiếu cờ này, CLI tạo dataset rỗng chỉ có `.keep`); verify marker file cụ thể
trước push và sau `ready` (file index Kaggle cập nhật CHẬM hơn status — retry
5×30s trong `wait_marker`).

1. `.env` local (acc ĐÍCH) thêm 1 dòng token acc NGUỒN:
   ```
   KAGGLE_API_TOKEN=<token-acc-dich>
   MIGRATE_SOURCE_TOKEN=<token-acc-cu>
   ```
   Username 2 bên tự suy qua `datasets list --mine` (account cần ít nhất 1
   dataset/kernel để suy ra). Alias cũ `KAGGLE_API_TOKEN_OLD` vẫn được nhận.
2. Chạy:
   ```
   python scripts/kaggle_cli.py run migrate-datasets
   ```
   ~30-45 phút: 4 slugs (`legalir-data`, `legalir-out-index`, `legalir-out-lexical`,
   `legalir-out-reranker-micro`) được tải nội bộ Kaggle rồi create dưới acc đích.

   **Chống dataset rỗng:** script tải zip thô rồi tự unzip (`zipfile`), verify
   marker file cụ thể (vd `legalir/dev_500.json`) ngay sau unzip và sau khi
   `create + ready` — thiếu là `die` ngay, không tạo/báo XONG với rác.
   Slug đích chưa đầy đủ (cả bản rác từ lần chạy hỏng) sẽ bị đè version mới.
   Idempotent — slug đã đầy đủ thì bỏ qua.
3. ⚠️ Credentials acc nguồn nằm plaintext trong kernel private (.env nhúng qua
   ENV_VARS) — đừng public kernel. Multi-account là vùng xám ToS của Kaggle.

<<<<<<< Updated upstream
## Luồng chạy (hiện tại — LTR-v3 cross integrated, OOF 0.9477; submission tốt nhất public 0.9277; judge + sparse/rerankers bench đã đóng sổ & dọn)
=======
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
python scripts/kaggle_cli.py run train-reranker          # T4×2 — LoRA full-v3 3 epochs → out-reranker
python scripts/kaggle_cli.py run eval-ir-reranker-dev-maxp-hybrid-chunkk5-full
                                                         # gate 1 (dev pre-LTR 0.9177) + dump champion
                                                         # SINH BỞI ADAPTER FULL-V3, tên chuẩn
                                                         # rankings_dev_full.json → out-rankings
python scripts/kaggle_cli.py run train-ltr               # CPU — booster fullv3 (OOF 0.9518) → pull về local
python scripts/kaggle_cli.py push-dataset out-rankings   # booster + dump local → dataset (đè version)
python scripts/kaggle_cli.py run predict-ir-chunk-sparse-ltr-cross-full  # T4×2 — submission.zip
python scripts/kaggle_cli.py pull-output                 # đồng bộ artifacts + submissions về local
```

### Chain tự động từ bước train reranker

Các lệnh `run <step>` cũ vẫn giữ nguyên. Nếu muốn chạy liên tục từ reranker,
controller sẽ gọi tuần tự đúng các step production và chỉ chuyển bước sau khi
output đã được pull, kiểm tra tại local và dataset đầu ra đã ở trạng thái ready:

```bash
python scripts/kaggle_cli.py run-chain train-reranker --delay-seconds 30
```

Dùng `--delay-seconds 60` để chờ 1 phút. Mỗi lần chạy tự sinh `run-id` theo
timestamp và ghi marker vào `kaggle/chain-runs/<run-id>/`; có thể truyền lại
`--run-id` để resume một chain đã bị ngắt. Chain tự push `out-rankings` sau
`train-ltr`, vì vậy không cần gọi `push-dataset` thủ công.

- **Dump champion luôn sinh bởi adapter full-v3** trong kernel gate-1 — không có
  đường dump micro nào còn nằm trong chain (bài học: dump phân phối khác adapter
  predict = lệch phân phối booster).
- `push-dataset out-rankings` **đè version dataset** — chỉ push khi dump +
  booster local chắc chắn mới hơn dataset (bài học 30/08: v2 đè dump tốt của v1).
- `out-lexical` không thuộc chain: kernel tự fit TF-IDF (~10-12'/shard); push nó
  chỉ để tốc độ.
- Mỗi `run <step>` tự pull output về local khi complete (state machine).

### Benchmark steps (biên bản — KHÔNG thuộc chain reproduce)

Các step còn sống nhưng chỉ dùng cho phép thử/audit: `dump-rankings-dev`
(⚠️ dump phân phối **adapter micro** — chỉ phục vụ booster cũ 0.9295; auto-push
out-rankings đè version dataset), `audit-ir-dev-ltr`, `eval-candidates-dev`,
`mine-reranker-pairs`, `sweep-chunk-n`, `eval-ir-chunk-dense`,
`dump-rankings-dev-chunk-dense`, `bench-dense-pool`, `benchmark-reranker*`,
`llm-fixer-smoke` (MCQ fixer — ĐÃ KILL, giữ làm negative result), `llm-score-probe`.
Các step đã loại bỏ: xem benchmark.md §5-§6. Chi tiết từng step ở bảng dưới.

### Biên bản vòng lặp (history 08/08 → 02/09)
>>>>>>> Stashed changes

```
push-dataset data → bench-dense-pool (xong ✓) → index-dense (xong ✓) → eval hybrid RRF (xong: 0.9027)
                                                                        ↓ (fusion không phải đòn bẩy)
G1 (negatives đa nguồn v4/v5): train 0.8957 / 0.8967 — FAIL gate → đóng sổ (evidence: benchmark §5)
Vòng rà lại: audit-ir-reranker-dev-maxp-hybrid (xong: 45 rank_6_20 / 9 outside — bệnh phân biệt reranker)
             → eval chunk_k=5 (xong: dev 0.9067, +2 câu ròng)
             → migrate datasets sang acc mới (xong: 4/4 marker OK, self-contained)
              → predict-ir-rerank-micro-maxp-chunkk5 (xong: submit public 0.9222 / 0.1990)
              → LTR combiner: dump-rankings-dev → train-ltr (gate OOF +1.73 ĐẠT) → push-dataset out-rankings v2
              → predict-ir-rerank-micro-maxp-chunkk5-ltr (xong: submit public 0.9277 / 0.1994 — TỐT NHẤT)
              → eval-candidates-dev (xong: hybrid @40 0.9723 — dư địa 6.86 điểm @5→@40 thuộc tầng chấm)
              → đóng sổ: LLM judge (val -29.4), v4/v5, fusion, sparse/rerankers zero-shot bench
              → root-cause 21 miss tuyệt đối → LTR-v3 cross-candidate features (02/09: OOF 0.9477 ĐẠT)
              → push-dataset out-rankings v3 → predict-ir-chunk-sparse-ltr-cross (02/09: public 0.9295 / 0.2000)
              → full-v3-sạch 1 epoch (underfitting fix: dev pre-LTR 0.9177, train 2.13h đo được — group-by-length 2.05x)
              → LTR trên dump mới (OOF 0.9518) → predict-ir-chunk-sparse-ltr-cross-full (02/09: public 0.9343 / 0.2010 — best mới)
```

Submission tốt nhất hiện tại: `predict-ir-chunk-sparse-ltr-cross-full` = **public 0.9343 / 0.2010** (2026-09-02; trước đó 0.9295 / 0.1994 — LTR-v3 cross trên dump micro, cùng ngày).

### Lệnh cụ thể

```bash
python scripts/kaggle_cli.py run verify           # smoke CPU (5 docs)
python scripts/kaggle_cli.py run verify-gpu       # smoke T4 (dense enabled)
python scripts/kaggle_cli.py run evaluate-sparse  # benchmark full sparse-only trên train
python scripts/kaggle_cli.py run evaluate-sparse-candidates  # Recall@5..@250 sparse (mốc: 5,10,20,30,40,50,60,80,100,150,250)
python scripts/kaggle_cli.py run pyvi-tokenize  # Pyvi word-seg toàn corpus (multiproc, ~30-60') + eval paired dev 500 sparse-only vs regex baseline — 1 kernel CPU; push out-pyvi. XONG 2 runs — PARKED: delta @10-@80 đảo dấu giữa 2 kernel (nhiễu run-to-run), gain không tái lập; dataset out-pyvi giữ để tái sử dụng
python scripts/kaggle_cli.py run eval-candidates-dev  # đo candidate recall dev 500 — sparse-only vs hybrid RRF cùng 1 kernel (~25 phút T4): sparse @40 thật + trần cứu first-stage (1-hybrid@40) + vạch mục tiêu hybrid@80
python scripts/kaggle_cli.py run mine-reranker-pairs  # mine positive + hard-negative pairs
python scripts/kaggle_cli.py run sweep-chunk-n         # khảo sát N chunk candidate (chunk-level mining)
python scripts/kaggle_cli.py run audit-ir-dev          # audit 500 câu dev: phân loại miss + samples review tay
python scripts/kaggle_cli.py run audit-ir-reranker-dev-maxp-hybrid  # audit dưới config pre-LTR (MaxP chunk_k=3 + RRF, adapter v3) — bản đồ miss 26/08 (đã stale sau LTR)
python scripts/kaggle_cli.py run audit-ir-dev-ltr  # re-audit dev 500 dưới ĐÚNG config 0.9277 (chunk_k=5 + LTR) — XONG 01/09: recall 0.9723 = in-sample leaky (khớp dự đoán), chỉ outside=9 tin được; bản đồ honest = OOF local ltr_oof_orders.json (booster v3, 02/09: 35/500 = 9/24/2)
python scripts/kaggle_cli.py run eval-ir-chunk-dense  # XONG 02/09: pre-LTR 0.9127 vs 0.9067 (+0.6 ĐẠT gate) nhưng LTR-v2 tổng 0.9396 < 0.9406 → đóng sổ; step giữ làm tài liệu
python scripts/kaggle_cli.py run dump-rankings-dev-chunk-dense  # XONG 02/09: dump dense 500 câu về local (đừng push out-rankings); đầu vào LTR-v2 đã đóng sổ như trên
python scripts/kaggle_cli.py run bench-dense-pool      # phép thử dense trong pool top-200 sparse (XONG: hybrid_30 0.9713 vs sparse 0.9236)
python scripts/kaggle_cli.py run index-dense-smoke     # smoke encode 5K chunks fp16 2 GPU (~10 phút) trước khi full
python scripts/kaggle_cli.py run index-dense      # encode full corpus dense (Vietnamese_Embedding_v2, fp16, 2 GPU, ~2-2.5h — ĐÃ ĐO, index-dense đã chạy) → push out-index
python scripts/kaggle_cli.py run benchmark-reranker    # batch 8/GPU + gradient checkpointing, 30 steps: đo throughput/OOM, không push model
python scripts/kaggle_cli.py run benchmark-reranker-b16  # batch 16/GPU: chỉ chạy nếu benchmark-reranker không OOM
python scripts/kaggle_cli.py run benchmark-reranker-b16-prod  # đo s/step đúng config production (batch 16, maxlen 2048, ckpt ON, **group-by-length ON**) — 30 steps ~10', không push; so với run 01/09 ~17s/step để đo gain group_by_length
python scripts/kaggle_cli.py run train-reranker  # train full-v3-SẠCH: pairs v3 (37,619, không dev) 2,351 steps = 1 epoch — phép thử underfitting (micro chỉ thấy 36%); gate: dev pre-LTR vs 0.9067; runtime đo từ benchmark
python scripts/kaggle_cli.py run train-reranker-micro  # micro v3: 844 steps trên pairs v3 (37.6K pairs), push out-reranker-micro — 844×16 = 13.5K samples = 36% data, CHƯA HỘI TỤ; train trên account cũ 23/08, runtime không lưu
python scripts/kaggle_cli.py run eval-ir-reranker-dev  # evaluate adapter micro trên 500 câu dev (so với sparse-dev anchor ~0.815)
python scripts/kaggle_cli.py run eval-ir-reranker-dev-maxp  # eval dev MaxP chunk_k=3 — XONG: 0.9017 (mốc hiện tại)
python scripts/kaggle_cli.py run eval-ir-reranker-dev-maxp-hybrid  # eval MaxP candidates hybrid RRF (adapter v3) — XONG: 0.9027 (fusion không phải đòn bẩy!)
python scripts/kaggle_cli.py run eval-ir-reranker-dev-maxp-hybrid-chunkk5  # phép thử bucket C: chunk_k=5 thay vì 3, adapter v3 RRF (~52 phút) → so paired với mốc 0.9027
python scripts/kaggle_cli.py run eval-ir-reranker-dev-maxp-hybrid-chunkk5-full  # gate 1 full-v3-sạch: dev pre-LTR vs 0.9067 — kèm --rankings-out dump 6 scores (tên riêng rankings_dev_full_v3full.json, không đè dump champion) trong cùng kernel
python scripts/kaggle_cli.py run predict-ir-sparse  # submission sparse-only
python scripts/kaggle_cli.py run predict-ir-rerank-micro-maxp  # submission micro + MaxP — ĐÃ SUBMIT: public 0.9157 (từng là tốt nhất)
python scripts/kaggle_cli.py run migrate-datasets  # đồng bộ 4 datasets acc cũ → acc mới (CPU, không tốn quota GPU, ~6-10 phút) — XONG 2026-08-26: 4/4 marker OK
python scripts/kaggle_cli.py run dump-rankings-dev  # dump 6 scores/doc cho 500 câu dev (config chunk_k=5) → push out-rankings — ~45 phút
python scripts/kaggle_cli.py run train-ltr  # LTR combiner LightGBM OOF 5-fold trên dump (CPU, vài phút) — XONG 2026-08-30: gate ĐẠT +1.73 ròng OOF (0.9233→0.9406, rescued 18/lost 9)
python scripts/kaggle_cli.py push-dataset out-rankings  # push dump + booster từ LOCAL — ⚠️ chỉ push khi file local chắc chắn mới hơn dataset (v2 2026-08-30 stage file hỏng từ 27/8 đè bản tốt)
python scripts/kaggle_cli.py run eval-ir-reranker-dev-maxp-chunkk5-ltr-smoke  # smoke LTR 8 câu — kiểm chứng nạp booster trước khi chi kernel full
python scripts/kaggle_cli.py run eval-ir-reranker-dev-maxp-chunkk5-ltr  # eval dev 500 + LTR head-40 (dense rrf ON khớp train) — XONG 2026-08-30: 0.9723 nhưng IN-SAMPLE (booster train trên chính dev) — chỉ có giá trị smoke
python scripts/kaggle_cli.py run predict-ir-rerank-micro-maxp-chunkk5-ltr  # submission LTR — ĐÃ SUBMIT 2026-08-30: public 0.9277 / 0.1994 (tốt nhất)
python scripts/kaggle_cli.py run predict-ir-chunk-sparse-ltr-cross  # submission LTR-v3 cross — ĐÃ SUBMIT 2026-09-02: public 0.9295 / 0.2000 (best mới)
python scripts/kaggle_cli.py push-dataset out-rankings  # sau gate 2: dump full-v3 + 3 booster — ĐÃ PUSH 02/09
python scripts/kaggle_cli.py run predict-ir-chunk-sparse-ltr-cross-full  # submission full-v3-sạch — ĐÃ SUBMIT 2026-09-02: public 0.9343 / 0.2010 (best mới; +0.48)
python scripts/kaggle_cli.py run predict-ir-rerank-micro-maxp-chunkk5  # submission micro + MaxP chunk_k=5 — ĐÃ SUBMIT 2026-08-26: public 0.9222 / 0.1990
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
| `eval-candidates-dev` | T4 | data, out-index, out-lexical | Đo candidate Recall@K dev 500 — sparse-only vs hybrid RRF **cùng 1 process** (`scripts/eval_candidates_dev.py`: pipeline production reranker-none + chấm sparse song song từ cùng lexical; lexical/dense cache hit từ out-lexical/out-index). In bảng Recall@K + số câu có ≥1 gold ngoài từng mốc; dump `artifacts/candidates_dev.json` (assert). ~25 phút. **XONG 2026-08-31: sparse @40 0.9517 / hybrid @40 0.9723 / hybrid @5 raw 0.9037 — 6.86 điểm dư địa thuộc tầng chấm** |
| `mine-reranker-pairs` | CPU | data | → push `out-pairs` |
| `sweep-chunk-n` | CPU | data | khảo sát N ∈ {20,40,60,100,200,400,1000} trên 1,000 câu sample: % câu có ≥1 positive chunk, median positives/câu, median rank negative (skip 5 hạng đầu, dedup 2 chunk/doc, cap 14) → `artifacts/sweep_chunk_n.json`; chốt N trước khi đổi mining sang chunk-level |
| `benchmark-reranker` | T4 | out-pairs | 1,024 pairs + 30 steps, max_length=2048 (khớp chunk), batch=8/GPU, **gradient checkpointing ON** (lần chạy đầu không bật → OOM 14.34/14.56 GiB ngay step 0); log tokenize/train riêng, không push adapter |
| `benchmark-reranker-b16` | T4 | out-pairs | như trên với batch=16/GPU, grad-acc=1, gradient checkpointing ON; chạy khi b8 không OOM |
| `index-dense` | T4x2 | data | Encode full corpus bằng **AITeamVN/Vietnamese_Embedding_v2** (fine-tune BGE-M3 legal VN), max_length=512, batch 64, **fp16 (`model.half()` trước start pool — workers kế thừa) + encode_multi_process (2 GPUs)** ≈ 2-2.5h; chunking dùng chung lexical 3500/250; kèm build ChunkStore DuckDB ~22 phút (chỉ bước này dùng); → push `out-index` |
| `index-dense-smoke` | T4x2 | data | smoke trước index-dense: `--limit 5000 --skip-store` — encode 5K chunks đầu fp16 2 GPU (~5-10 phút), bỏ cache write + faiss + store + push. Đọc time/chunk: ngoại suy full ≤ ~2.7h → chạy index-dense; lỗi DDP/half → báo fix |
| `eval-ir-reranker-dev-maxp-hybrid` | T4x2 | data, out-index, out-lexical, out-reranker-micro | eval dev MaxP trên candidates **hybrid RRF**: dense.enabled=true + `fusion=rrf` (Reciprocal Rank Fusion 1/(60+rank) — debug 200 câu: weighted-sum 30/70 ròng -2 câu, overlap 2 retriever chỉ 22.7/40 → RRF giữ gold từ cả 2 phía), adapter micro-v3, chunk_k=3, **batch 16 fp16**, `--parallel 2` → **XONG 2026-08-25: 0.9027** (sparse 0.9017 — +0.1, trong nhiễu) |
| `eval-ir-reranker-dev-maxp-hybrid-chunkk5` | T4x2 | data, out-index, out-lexical, out-reranker-micro | phép thử bucket C (chunk-selection failure — 9/30 blockers audit là chấm nhầm chunk): giống eval-maxp-hybrid (adapter micro-v3, RRF) nhưng **chunk_k=5** thay vì 3 → mỗi doc chấm 200 passages thay vì 120 (~9.5s/câu). Eval deterministic → paired diff vs mốc 0.9027 cho SAVED/LOST từng câu. Ròng dương → nâng cấp dense-chunk-selection; ≈ 0/âm → bucket C đóng sổ. ~52 phút |
| `eval-ir-reranker-dev-maxp-hybrid-smoke` | T4x2 | data, out-index, out-lexical, out-reranker-micro | như trên + `--max-questions 8` — smoke sharding/fp16 (~5-8 phút) trước khi chạy full |
| `debug-dense-fusion` | T4 | data, out-index, out-lexical, out-reranker-micro | So candidates **hybrid vs sparse** per-question trên 5 câu dev đầu: overlap@40, top-5 + matches cạnh nhau → phân biệt "fusion dense vô hiệu (rankings identical)" vs "fusion hoạt động nhưng tổng matches trùng" (eval hybrid ra **0.9017 giống hệt sparse** đến 1e-16 — đáng ngờ). Output `artifacts/debug_dense_fusion.txt` |
| `train-reranker` | T4x2 | data, out-pairs-v3 | **Full-v3-SẠCH (02/09 re-point):** `--pairs training_pairs_v3.jsonl` (37,619 pairs, KHÔNG dev), **2,351 steps = đúng 1 epoch** (micro production chỉ thấy 36% — đây là phép thử underfitting), **batch 8/GPU × DDP 2 GPU = effective 16** (đúng protocol micro-v3), gradient checkpointing, max_length 2048, **`--group-by-length`** (đo 01/09: 17 → **8.3s/step** @ effective 32 — gain **2.05x**, răng cưa 3.6-10.3s theo chu kỳ megabatch; samples/epoch không đổi), `--save-steps 400`; → push `out-reranker`. Kỳ vọng runtime ~2.5-3.5h (từ số đo, không estimate). Lịch sử: bước trước trỏ `v3_full.jsonl` (lộ 476 câu dev, batch 16/GPU sẽ thành 2 epochs + 11h > timeout) và **chưa từng chạy**. Gate sau train: dev pre-LTR (config chunkk5-hybrid) vs **0.9067** |
| `train-reranker-micro` | T4 | out-pairs-v3 | micro v3: **844 steps trên pairs v3** (1 pos + 5 hard = 37,619 pairs từ 6,272 câu, loại 500 câu dev), cùng config train-reranker, `--output artifacts/models/reranker-lora-micro`; → push `out-reranker-micro`. **Đây là adapter production của submission 0.9295.** ⚠️ 844×16 = 13,504 samples = **36% data — CHƯA HỘI TỤ**; kết luận "capacity 570M trần" (v4/v5 fail) thiếu căn cứ vì chưa train hết 1 epoch. Train trên account cũ 23/08, **runtime không lưu** |
| `train-reranker-micro-v4` | T4x2 | out-pairs-v4 | **ĐÃ LOẠI** (dev 0.8957, FAIL gate) — evidence benchmark §5 |
| `eval-ir-reranker-dev` | T4 | out-reranker-micro | `evaluate --questions data/legalir/dev_500.json` với transformer reranker (adapter micro, candidate_k 40, batch 4, max_length 2048, blend 0.25) → Recall@5 trên 500 câu dev, so với anchor sparse-dev = **0.815 / 0.1696** (chạy local CPU) |
| `eval-ir-reranker-dev-maxp` | T4 | out-reranker-micro | như eval-ir-reranker-dev + `--override reranker.chunk_k=3` — mỗi doc chấm 3 đoạn hay nhất theo sparse, lấy max (MaxP, ranking.py chunk path). Kiểm chứng giả thuyết single-chunk bottleneck: nếu recall tăng rõ so mốc **0.8727** → đáng train mining v4 pos 2-3; không tăng → bỏ hướng. Chi phí ~2-2.5h (3×40 passages/câu) |
| `eval-ir-reranker-dev-maxp-v4` | T4 | out-reranker-micro-v4 | **ĐÃ LOẠI** (0.8957, FAIL gate) |
| `audit-ir-dev` | T4 | out-reranker-micro | `audit --questions data/legalir/dev_500.json` cùng override như eval-ir-reranker-dev → `artifacts/audit/`: `report.json` (phân loại miss: outside_candidates / rank_6_20 / rank_21_40 + mean rerank score gold vs non-gold), `misses.jsonl`, `sample_top5_non_gold.jsonl` (30 mẫu review tay giả thuyết non-gold-relevant), `sample_gold_chunks.jsonl` (50 mẫu đo label noise single-chunk). Chạy 1 lần trước khi thiết kế mining v4 |
| `audit-ir-reranker-dev-maxp-hybrid` | T4 | data, out-index, out-lexical, out-reranker-micro | audit đi qua `pipeline.predict()` ĐẦY ĐỦ config pre-LTR tốt nhất: MaxP chunk_k=3 + RRF hybrid + adapter micro-v3, batch 16 fp16, **single-process** (run_audit cần rankings 500 câu trong 1 process để classify — không sharded) → `artifacts/audit_maxp_hybrid/`. **XONG 2026-08-26: 55 miss = 45 rank_6_20 / 1 rank_21_40 / 9 outside — ĐÃ STALE sau LTR** |
| `audit-ir-dev-ltr` | T4 | data, out-index, out-lexical, out-reranker-micro, out-rankings | re-audit dev 500 dưới ĐÚNG config submission 0.9277: chunk_k=5 + `ltr_model=artifacts/ltr_rerank.txt` + dense rrf + adapter micro-v3, single-process → `artifacts/audit_ltr/` (`report.json` phân loại miss mới + samples review tay). Mount `out-rankings` = booster + dump. **XONG 01/09 (~1.8h): recall 0.9723 = in-sample leaky (booster final học dev, khớp dự đoán); chỉ outside_candidates=9 tin được — bản đồ miss honest lấy từ OOF local `artifacts/ltr_oof_orders.json` (booster v3 cross, 02/09): 35/500 = outside 9 / rank_6_20 24 / rank_21_40 2** |
| `bench-dense-pool` | T4 | data | Phép thử quyết định hướng dense (**~1.6h thực tế** — encode pool fp32 chậm hơn dự báo): chỉ encode **pool = union top-200 chunks sparse** của 500 câu dev (67,587 chunks unique thay vì full corpus 267K chunks ~8h fp32) bằng `AITeamVN/Vietnamese_Embedding_v2`, so Recall@40/80/100 trong pool: sparse-only vs dense-only vs hybrid 70/50/30. **Kết quả (2026-08-24): dense 0.9682 / hybrid_30 0.9713 @40 vs sparse 0.9236 → dense xứng đáng**. Output `artifacts/bench_dense.json` |
| `predict-ir-sparse` | CPU | data | submission sparse-only |
| `predict-ir-qwen` | T4 | data | **ĐÃ LOẠI** (zero-shot Qwen 0.7698 < sparse 0.8153) |
| `predict-ir-bge` | T4 | data | **ĐÃ LOẠI** (zero-shot BGE 0.7923 < sparse 0.8153) |
| `predict-ir` | T4 | data, out-index, out-lexical | submission production first-stage (dense RRF) không reranker — diagnostic; LTR không áp (step không có ltr_model) |
| `predict-ir-rerank` | T4 | data, out-reranker | sparse + LoRA fine-tuned (legacy_sparse.yaml, dense tắt, candidate_k=40, batch 4, max_length 2048, blend 0.25) |
| `predict-ir-rerank-micro` | T4 | data, out-reranker-micro | như predict-ir-rerank nhưng dùng adapter `artifacts/models/reranker-lora-micro` — submission thử micro post-fix (dev 0.8727) trước khi quyết định full v3 |
| `predict-ir-rerank-micro-maxp` | T4x2 | data, out-reranker-micro | submission micro + MaxP: `chunk_k=3`, **batch 16 fp16**, **`--parallel 2` sharding** → kỳ vọng ~1-1.3h. **Bản 1 GPU đã submit 2026-08-23: public 0.9157 / 0.1974** (dev 0.9017) — từng là tốt nhất (trước chunkk5); ghi đè submissions/ir/ |
| `predict-ir-rerank-micro-maxp-chunkk5` | T4x2 | data, out-index, out-lexical, out-reranker-micro | như trên nhưng `chunk_k=5`: dev **0.9067** (+0.4, paired diff — bucket C thật). **ĐÃ SUBMIT 2026-08-26: public 0.9222 / 0.1990 — tốt nhất trước LTR** (dev +0.4 → public +0.65, tương quan giữ tốt) |
| `dump-rankings-dev` | T4x2 | data, out-index, out-lexical, out-reranker-micro | như eval-maxp-hybrid-chunkk5 nhưng `--rankings-out artifacts/rankings_dev_full.json` — dump **6 scores/doc** (`score/lexical/dense/reference/metadata/reranker`) cho 40 candidates × 500 câu → push `out-rankings`. Đầu vào LTR combiner. ~45 phút |
| `train-ltr` | CPU | data, out-rankings | LTR combiner: LightGBM lambdarank, features = 6 scores dump + 11 features `pair_features()` (document_number_exact, year_overlap... — tầng TransformerReranker bỏ hoang), **OOF 5-fold** (mỗi câu xếp bởi model không thấy nó) → recall@5 paired vs dump order + số rescued/lost. **XONG 2026-08-30: gate ĐẠT — OOF 0.9233 → 0.9406 (+1.73 ròng, rescued 18/lost 9, 491 câu)**; `--save-model artifacts/ltr_rerank.txt` (flat) → booster cho các step `*-ltr` (dataset `out-rankings` được cập nhật bằng local `push-dataset`, không phải bởi step này) |
| `eval-ir-reranker-dev-maxp-chunkk5-ltr-smoke` | T4x2 | data, out-index, out-lexical, out-reranker-micro, out-rankings | như eval-ltr + `--max-questions 8` — smoke nạp booster + LTR rescore (~10 phút) trước khi chi kernel full |
| `eval-ir-reranker-dev-maxp-chunkk5-ltr` | T4x2 | data, out-index, out-lexical, out-reranker-micro, out-rankings | eval dev 500 với LTR combiner: giống config dump (dense rrf ON, adapter micro-v3, chunk_k=5, candidate_k 40, batch 16 fp16, `--parallel 2`) + `reranker.ltr_model=artifacts/ltr_rerank.txt` → `HybridRanker` reorder head-40 (chỉ đổi thứ tự, không đổi score). **XONG 2026-08-30: 0.9723 — IN-SAMPLE** (booster final train trên chính 491 câu dev nên recall thổi phồng; chỉ dùng làm smoke full-pipeline — ước lượng trung thực = OOF gate +1.73). Mount `out-rankings` extract toàn bộ file trong dataset (booster tự vào artifacts/) |
| `predict-ir-rerank-micro-maxp-chunkk5-ltr` | T4x2 | data, out-index, out-lexical, out-reranker-micro, out-rankings | submission chunk_k=5 + LTR — **bật dense rrf** để khớp phân phối lúc train (tắt dense → dense_score all-zero, model rơi nhánh sai). Test 1000 câu, mỗi shard 500, ~2h. **ĐÃ SUBMIT 2026-08-30: public 0.9277 / 0.1994 — submission tốt nhất** (OOF +1.73 → public +0.55) |
| `predict-ir-chunk-sparse-ltr-cross` | T4x2 | data, out-index, out-lexical, out-reranker-micro, out-rankings | như predict-ir-rerank-micro-maxp-chunkk5-ltr nhưng `ltr_model=artifacts/ltr_rerank_cross_sparse.txt` — booster LTR-v3 (6 cross-candidate hierarchy features, OOF 0.9477 / rescued 18 / lost 6, miss 9/24/2). **ĐÃ SUBMIT 2026-09-02: public 0.9295 / 0.2000 — best mới** |
| `predict-ir-chunk-sparse-ltr-cross-full` | T4x2 | data, out-index, out-lexical, out-reranker, out-rankings | submission full-v3-sạch: adapter `reranker-lora` (2,351 steps = 1 epoch, dev pre-LTR **0.9177** vs 0.9067 — underfitting hypothesis ĐẠT, runtime 2.13h đo được) + booster `ltr_rerank_cross_fullv3.txt` trên dump mới (OOF **0.9518** vs 0.9477 — gate 2 ĐẠT, miss 34/500 = 9/22/3, rescued 15/lost 7). Mount `out-reranker` (không micro). **ĐÃ SUBMIT 2026-09-02: public 0.9343 / 0.2010 — best mới (+0.48; transfer >100% — gain pre-LTR structural)** |
| `predict-qa` | T4 | data | submission |

## Config map (05/09)

Config đã gom: ir_baseline → legacy_sparse.yaml, ir_competitive →
legacy_hybrid.yaml, bộ 6 ir_mine/index/train/preltr/ltr/champion →
configs/production.yaml (1 file, mỗi bước đọc section của mình), bộ 6
ir_smoke_* → configs/smoke.yaml. Vai trò từng file: [configs/README.md](../configs/README.md).

## Dataset

| Dataset | Nội dung | Push từ | Dùng cho |
|---|---|---|---|
| `legalir-data` | data (legalir + legalqa) | local `push-dataset data` | tất cả |
| `legalir-out-lexical` | lexical cache (`dense_cache/lexical_<fingerprint>.joblib` — TF-IDF word+char matrices + reference/metadata index) | local `push-dataset out-lexical` | **TỐI ƯU TỐC ĐỘ — không bắt buộc**: mount được thì bỏ fit TF-IDF (~10-12'/shard); thiếu → warning + fit lại từ đầu, pipeline vẫn chạy đúng. Fingerprint theo corpus — corpus đổi là cache miss tự nhiên |
| `legalir-out-index` | vector db (dense_cache + index) | kernel (index-dense) | eval-ir-reranker-dev-maxp-hybrid, predict-ir |
| `legalir-out-pairs` | `training_pairs.jsonl` | kernel (mine-reranker-pairs) | train-reranker |
| `legalir-out-pairs-v3` | `training_pairs_v3.jsonl` (1 pos + 5 hard, 37,619 pairs, loại 500 câu dev — cho train-reranker-micro) + `training_pairs_v3_full.jsonl` (1 pos + 5 hard đã sort theo retrieval_score, 40,475 pairs = 6,748 câu × 6, coverage 99.9% — cho full v3) | local `push-dataset out-pairs-v3` (data/out/pairs-v3) | train-reranker-micro, train-reranker (full v3) |
| `legalir-out-pairs-v4` | `training_pairs_v4.jsonl` (~50K pairs) | local `build_pairs_v4.py` | **ĐÃ LOẠI** — v4 FAIL gate |
| `legalir-out-pairs-v5` | `training_pairs_v5.jsonl` (37,627 pairs, sparse-hard 3 + dense-hard 2) | kernel (mine-dense-pairs-v5) | **ĐÃ LOẠI** — v5 FAIL gate |
| `legalir-out-reranker` | `models/reranker-lora/` (LoRA adapter) | kernel (train-reranker) | predict-ir-rerank |
| `legalir-out-reranker-micro` | `models/reranker-lora-micro/` (LoRA adapter) | kernel (train-reranker-micro) | eval-ir-reranker-dev |
| `legalir-out-reranker-micro-v4` | `models/reranker-lora-micro-v4/` | kernel (train-reranker-micro-v4) | **ĐÃ LOẠI** — v4 FAIL gate |
| `legalir-out-reranker-micro-v5` | `models/reranker-lora-micro-v5/` | kernel (train-reranker-micro-v5) | **ĐÃ LOẠI** — v5 FAIL gate |
| `legalir-out-rankings` | `rankings_dev_full.json` (dump: champion hiện hành — **full-v3 từ 02/09**, backup cũ `*_sparse`/`_champ_backup` local) + `ltr_rerank.txt` (booster v1, OOF 0.9406) + `ltr_rerank_cross_sparse.txt` (booster v3 cross, OOF 0.9477) + `ltr_rerank_cross_fullv3.txt` (booster v3 trên dump full-v3, OOF 0.9518) | kernel (dump-rankings-dev tự push) + local `push-dataset out-rankings` | train-ltr, eval/predict `*-ltr` |

⚠️ **Bài học 2026-08-30:** local `push-dataset` ghi ĐÈ version hiện tại của
dataset — v2 đã stage file dump hỏng (8×8532 từ smoke 27/8, code lúc đó chưa
truncate) đè dump tốt của v1. Chỉ push local khi file local chắc chắn mới hơn
kernel; dataset mount ở kernel luôn gắn version mới nhất, không pin được.

`evaluate-sparse` và `predict-ir-sparse` dùng `legacy_sparse.yaml` với
`reranker.type=none`. Dense retrieval đã tắt trong config legacy_sparse nên hai step
không mount `legalir-out-index` và không thể tự encode embedding.

**Steps đã loại bỏ (để khỏi nhầm với chuỗi sống):** zero-shot submission
`predict-ir-qwen` (0.7698) / `predict-ir-bge` (0.7923) đều thua sparse 0.8153
→ fine-tune mới là đích; `evaluate-qwen-reranker` (control zero-shot),
`cross-validate-reranker` (feature reranker CV — tầng bỏ hoang), nhánh
negatives đa nguồn **v4/v5** (mine/train/eval: 0.8957 / 0.8967 — FAIL gate,
evidence chi tiết ở `docs/benchmark.md` §5). Config/step vẫn còn trong
`kaggle_cli.py` nhưng không thuộc chuỗi production.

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
