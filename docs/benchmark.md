# Benchmark — LegalIR

> Bản rút gọn 2026-08-31: giữ số liệu + kết luận dùng cho báo cáo/paper; narrative
> triển khai chi tiết xem git history. **Cảnh báo duy nhất:** mọi số đo trước
> 2026-08-17 (zero-shot Qwen 0.7698, BGE 0.7923, LoRA v1 0.1209, v2 0.8091,
> micro 0.818) chạy trên input chunks rác — bug `best_chunk_texts` map nhầm
> chunks của corpus[0..39] cho MỌI candidate khi `chunk_k > 0` (đã fix 1 dòng
> 2026-08-17; training không dính vì pairs lấy chunk theo global index). Số tin
> cậy bắt đầu từ: sparse 0.8153 (public), micro 0.8727 (dev), 0.8782 (public).

## 1. Candidate recall sparse + chốt candidate_k

`evaluate-sparse-candidates` (7,000 câu train, CPU, 2026-08-09):

| K | Recall@K | Thêm |
|---|---|---|
| @5 | 0.8289 | — (metric chính thức) |
| @10 | 0.8930 | +6.41 |
| @20 | 0.9343 | +4.13 |
| @30 | 0.9516 | +1.73 |
| **@40** | **0.9597** | **+0.81** |
| @50 | 0.9642 | +0.45 |
| @80 | 0.9743 | +0.60 |
| @150 | 0.9816 | +0.45 |
| @250 | 0.9860 | +0.44 |

**Chốt `candidate_k = 40` cho mọi step:** 40→80 chỉ +1.46 điểm với chi phí
rerank gấp đôi. Reranker xếp lại trong top-40, không nới candidate.

### 1b. Candidate recall sparse vs hybrid (dev 500, `eval-candidates-dev`, 2026-08-31)

Config production (hybrid RRF sparse+dense `Vietnamese_Embedding_v2`), full
corpus, macro per-question recall — đo trên dev 500 nên số khác bảng train
7,000 ở trên (tập câu hỏi khác, không mâu thuẫn):

| Luồng | @5 | @10 | @20 | @40 | @50 | @80 | @250 |
|---|---|---|---|---|---|---|---|
| sparse-only | 0.8150 | 0.8930 | 0.9240 | 0.9517 | 0.9577 | 0.9647 | 0.9803 |
| **hybrid (production)** | **0.9037** | 0.9487 | 0.9637 | **0.9723** | 0.9723 | 0.9773 | 0.9877 |
| câu ≥1 gold ngoài mốc (sparse / hybrid) | 100 / 55 | 60 / 32 | 43 / 23 | 29 / 18 | 26 / 18 | 23 / 14 | 13 / 8 |

Kết luận: (1) trần first-stage = **hybrid @40 0.9723** — mọi cải tiến tầng lấy
candidates (tokenization, cap, kênh mới) chỉ dịch được phần còn lại (~2.77);
(2) candidate_k 40→80 chỉ +0.5 (4 câu) — khẳng định chốt 40; (3) **hybrid @5
raw 0.9037 ≈ production pre-LTR 0.9067** → dư địa @5→@40 = **6.86 điểm nằm ở
tầng chấm** (reranker + LTR đang gặt ~2.0 của 6.86). Dense-only full-corpus
chưa đo từng mốc (ước lượng pool 0.9682 — mục 5); thêm được 1 luồng vào
`eval_candidates_dev.py` nếu cần.

## 2. Dev protocol + tương quan dev↔public

Dev 500 câu tách khỏi train (seed 2026) — không đo trên train (memorize vô
nghĩa). Tương quan dev→public giữ tốt qua 4 mốc liên tiếp:

| Setup | Dev Recall@5 | Public Recall@5 |
|---|---|---|
| sparse-only anchor | 0.815 | 0.8153 |
| micro LoRA (844 steps, 1 pos + 5 hard) | 0.8727 | 0.8782 |
| micro + MaxP chunk_k=3 | 0.9017 | 0.9157 |
| micro + MaxP chunk_k=5 | 0.9067 | 0.9222 |
| + LTR combiner | (OOF 0.9406*) | 0.9277 |
| + LTR-v3 cross features | (OOF 0.9477) | 0.9295 |

*dev eval LTR = in-sample (booster final train trên chính 491 câu dev) — chỉ
dùng làm smoke pipeline; ước lượng trung thực = OOF gate.

## 3. Submission public test

| Submission | Ngày | Recall@5 | Precision@5 |
|---|---|---|---|
| sparse-only | 2026-08-08 | 0.8153 | 0.174 |
| micro + MaxP chunk_k=3 | 2026-08-23 | 0.9157 | 0.1974 |
| micro + MaxP chunk_k=5 | 2026-08-26 | 0.9222 | 0.1990 |
| **micro + MaxP chunk_k=5 + LTR combiner** | **2026-08-30** | **0.9277** | **0.1994** |
| **+ LTR-v3 cross-candidate features** | **2026-09-02** | **0.9295** | **0.2000** |
| **full-v3-sạch (1 epoch) + LTR-v3 trên dump mới** | **2026-09-02** | **0.9343** | **0.2010** |

## 4. Audit miss + label noise (phân tích lỗi)

- Audit micro (2026-08-22): 71 miss = **51 rank_6_20** / 1 rank_21_40 / 19 outside.
- Re-audit MaxP+RRF chunk_k=3 (2026-08-26): 55 miss = **45 rank_6_20 (82%)** /
  1 rank_21_40 / **9 outside (1.8%)** — MaxP đã cứu gần hết phần retrieval.
  ⚠️ Pre-LTR. Bản đồ dưới config 0.9277: audit kernel `audit-ir-dev-ltr` cho
  0.9723 = in-sample leaky (khớp dự đoán); bản đồ **honest = OOF local**
  (`artifacts/ltr_oof_orders.json`, booster v3 cross 02/09): **35/500 = outside 9
  / rank_6_20 24 / rank_21_40 2** — bucket scorer 26 câu (74%).
- Gold bị miss có rerank score TB **0.428** vs blocker top-5 **0.623** → bệnh là
  năng lực phân biệt tầng chấm, không phải retrieval.
- Blockers top-5 (30 mẫu review tay): **A ~27%** label noise BTC (blocker thực
  sự trả lời được câu hỏi nhưng không được đánh gold — trần thật của metric) /
  **B ~23%** wrong vintage/instrument (`year_overlap`,
  `document_number_exact` ăn được → LTR) / **C ~30%** chunk-selection failure
  (MaxP + chunk_k ăn một phần → dense-chunk-selection) / **D ~20%** nhầm thật,
  score thấp (LLM judge / backbone lớn).
- Label noise có thật ở tầng gold chunk: một phần miss là câu nhiều gold
  (hit 1/2) hoặc passage gold không chứa evidence.

## 5. Các phép thử chính

| Thử | Số liệu | Kết luận |
|---|---|---|
| Dense-pool (pool top-200 sparse, 67,587 chunks, Vietnamese_Embedding_v2, 2026-08-24) | pool @40: **dense 0.9682 / sparse 0.9236 / hybrid 30-70 0.9713** | dense xứng đáng → encode full corpus |
| Fusion end-to-end (267,532 chunks fp16 2×T4, 2026-08-25) | weighted 0.9017 / RRF 0.9027 vs sparse 0.9017 | fusion KHÔNG gain (SAVED 3 / LOST 4; overlap 2 retriever 22.7/40) — docs dense-retrieved bị reranker chấm thấp: **bottleneck là distribution shift của reranker**, không phải cách gộp candidates |
| v4 training (2 pos + 5 hard + 1 random, DDP 1,045 steps) | 0.8957 | FAIL — thua mốc 0.9017 |
| v5 training (sparse-hard 3 + dense-hard 2, margin 95%, 37,627 pairs) | 0.8967 | FAIL — negatives đa nguồn không cứu capacity 570M |
| MaxP chunk_k=5 (chỉ đổi config) | 0.9067 (+0.4) | bucket C thật → public +0.65 |
| Chunk-selection dense (`eval-ir-chunk-dense`) | pre-LTR **0.9127 vs 0.9067 (+0.6 — ĐẠT gate)**; LTR-v2 trên dump dense: 0.9294 + 1.02 = **0.9396 < 0.9406** | bucket C có meat nhưng **LTR nuốt phần gain** — tổng không hơn production → đóng sổ dạng này (union còn mở, risk cao) |
| Cross-candidate hierarchy features (LTR-v3, title: số hiệu nhắc chéo + flag hướng dẫn/sửa đổi + year delta) | sparse dump: 0.9233 + 2.44 = **0.9477 (+0.71 vs v1 — ĐẠT)**; dense dump 0.9467; v4 +contained_by/family = v3.1 +title_jaccard_head1 = 0.9437 (và cả 2 chạy với vòng lặp mất guard — số vô nghĩa, xem §6 02/09) | root-cause 21 miss tuyệt đối ≈ 1 bệnh "chọn nhầm văn bản trong họ" — lever đầu tiên vượt gate sau 5 thất bại → **integrate, submission** |
| LTR combiner (head-40, 17 features) | OOF +1.73 (0.9233→0.9406, rescued 18/lost 9) | ĐẠT gate +0.3 → public +0.55 |
| Full-v3-sạch 1 epoch (underfitting phép thử) | dev pre-LTR **0.9177 vs 0.9067 (+1.1 — ĐẠT)**; LTR tổng **OOF 0.9518 vs 0.9477 (ĐẠT)**; runtime 2.13h đo được | **underfitting XÁC NHẬN — capacity 570M trần là kết luận sai** (chưa từng train đủ 1 epoch); submission `*-cross-full` |
| LLM judge Qwen3-1.7B (zero-shot, top-20 post-LTR-OOF) | val **-29.4** (judge recall 0.64 vs LTR 0.935) | KHÔNG ĐẠT — lever đóng sổ |

Bài học xuyên suốt: gain đa đoạn nằm ở **tầng inference (MaxP)**, không phải
tầng data (v4/v5 fail); fusion first-stage không phải đòn bẩy vì reranker
distribution shift — lever phải tác động vào tầng chấm.

⚠️ **Bài học số liệu (02/09):** mọi runtime train reranker từng ghi trong docs
("9-10h" full, "~2.2h" v5) là **ước lượng, chưa từng đo** — full-v3 chưa chạy
(chết tại check pairs), micro train trên account cũ 23/08 không lưu log, v4/v5
train trên account cũ trước migration. Mọi phép ngoại suy chi phí train phải
dựng trên số đo từ `benchmark-reranker` trên account hiện tại, không phải
estimate. Bài học thêm: micro production (844 steps = 36% data) chưa hội tụ —
kết luận "capacity 570M là trần" (v4/v5 fail) thiếu căn cứ.

## 6. Timeline thử-sai

Trình tự giả thuyết → kết quả → quyết định (chi tiết số liệu ở các mục trên):

- **08/08** sparse-only: public 0.8153. Candidate recall cho trần top-40 = 0.9597 → hướng: **rerank trong top-40**, không nới candidate.
- **09/08** zero-shot Qwen/BGE: 0.7698/0.7923 — thua sparse → bỏ zero-shot, sang fine-tune. (Sau này biết thêm: đo trên input chunks rác.)
- **16/08** LoRA v1: **0.1209 ≈ random** — 2 fatal bug: load adapter không truyền `num_labels=1` (head sai), cap pairs cắt HẾT hard negatives (loss 7.9e-6 — học vẹt). Bài học: kiểm tra loss khởi đầu + head shape.
- **17/08** fix 2 bug + phát hiện bug `best_chunk_texts` (inference dùng chunks rác cố định → mọi số trước đó vô nghĩa). v2: 0.8091 vẫn thua sparse — nhưng micro post-fix **0.8727 dev / 0.8782 public (+6.29)** → xác nhận fine-tune hard-negatives đúng.
- **22-23/08** audit: 71 miss, 51 ở rank_6_20 → single-chunk bottleneck. **MaxP chunk_k=3 (không retrain): 0.9017 dev / 0.9157 public (+3.75)** — gain nằm ở tầng inference.
- **24/08** v4 (thêm pos 2 + random negs, giả thuyết data-side còn dư địa): **0.8957 FAIL** — MaxP đã chiếm phần gain đa đoạn. Cùng ngày: bench dense-pool (dense 0.9682 vs sparse 0.9236) → encode full corpus.
- **25/08** fusion end-to-end (weighted/RRF): **0 gain** — reranker chấm thấp docs dense-retrieved (distribution shift). v5 (dense-hard negatives, giả thuyết đa nguồn cứu capacity): **0.8967 FAIL** → G1 đóng sổ: capacity 570M là trần của training-side.
- **26/08** re-audit dưới config tốt nhất: 82% miss ở rank_6_20, 9 outside → **chunk_k=5 chỉ đổi config: +0.4 dev / +0.65 public**. Blockers phân loại A-D → chỉ định lever kế.
- **30/08** LTR combiner (dump 6 scores + feature cấu trúc, OOF gate +1.73 ĐẠT) → **public 0.9277**. Eval dev 0.9723 = in-sample → bài học: model train trên dev thì eval dev vô nghĩa; mọi gate sau này phải OOF/val held-out (chuyển sang LLM judge).
- **30/08 (tối)** Gate LLM judge (Qwen3-1.7B zero-shot, text-only, top-20 post-LTR-OOF):
  **KHÔNG ĐẠT — judge recall 0.64, thấp hơn cả dump baseline (0.915); val
  -29.4 điểm (77 lost / 3 rescued)**. Zero-shot 1.7B quá nhiễu + p_yes thuần
  thay thế tín hiệu LTR bằng nhiễu → lever đóng sổ (blend vô ích khi judge tệ
  hơn baseline; 4B vượt budget; fine-tune = in-sample). Bài học thêm: LTR order
  cho gate phải OOF — booster final in-sample khiến band giả tạo (491/500 gold
  "top-5", cửa sổ rỗng — bắt lỗi kịp trước khi chi judge).
- **31/08** `eval-candidates-dev` (dev 500, full corpus): sparse @40 **0.9517** /
  hybrid @40 **0.9723** / hybrid @5 raw **0.9037** — trần first-stage chốt,
  6.86 điểm @5→@40 thuộc tầng chấm; candidate_k 80 chỉ +0.5 → loại. Cùng ngày:
  bench swap-reranker zero-shot (5/6 model fail load; bge zero-shot 0.8453 <<
  fine-tuned 0.9067) → đóng sổ nhánh swap-model; dọn docs + implement Pyvi
  (`pyvi-tokenize`) + audit-ltr step.
- **01/09** `audit-ir-dev-ltr` kernel xong: recall 0.9723 = đúng số in-sample
  leaky (booster final học dev) — khớp dự đoán; bucket outside=9 tin được
  (first-stage, LTR không ảnh hưởng). Bản đồ miss **honest** thay bằng OOF
  local (`train_ltr.py` mở rộng dump `ltr_oof_orders.json`; booster v1 — số
  này sau đó được booster v3 thay ở 02/09, xem mục 4): **39/500 = outside
  9 / rank_6_20 26 / rank_21_40 4** — bucket scorer 30 câu (77%); feature
  importance booster: token_jaccard > dense_score > retrieval_score >
  lexical_score, reranker_score chỉ 224. Check pairs: **full-v3 (2530 steps)
  đã học 476/500 câu dev** (`training_pairs_v3_full.jsonl` giao dev = 476,
  micro = 0) → eval dev vô nghĩa, nhánh full-v3 chết. Pyvi 2 kernel runs:
  delta @10-@80 đảo dấu giữa 2 kernel (baseline tự lệch 0.3917/0.3927 @40,
  0.7887/0.7567 @80) → gain không tái lập, **park**. Tối ưu `pair_features`
  (cache doc static theo document_id) — cắt ~40% thời gian features; pha
  features vẫn ~11-12 phút do tokenize toàn văn 20K rows (chi phí cố định).
- **01/09 (tối)** Rank-features LTR (12 features rank/rr per score channel,
  NOWJ1-style): OOF **0.9365 < 0.9406** (-0.41 ròng; rank_6_20 26→31, model bé
  overfit) → **revert + restore booster/miss map chuẩn** (deterministic seed
  2026, khớp từng con số). Cơ chế loại-dev verified: v3-micro/v4/v5 **sạch**
  (0 giao dev), mine gốc lộ 476 dev (full-v3 chết bẩm sinh). Research
  literature (ALQAC 2021-25, Zalo 2021, SoICT 2024, Springer 2026): 4 gap —
  **dense bi-encoder chưa fine-tune** (gap lớn nhất, paper 0.867→0.976),
  BM25 backbone chưa thử, chunk-selection, query rewrite (thấp).
- **02/09** `eval-ir-chunk-dense` (MaxP chọn passage theo **dense**, step
  `eval-ir-chunk-dense`): **0.9127 vs 0.9067 = +0.6 ròng — ĐẠT gate +0.3**
  (bucket C chunk-selection ăn thật; structural → kỳ vọng transfer ~100%).
  Follow-up: backup artifacts sparse (`*_sparse`), step
  `dump-rankings-dev-chunk-dense` → retrain LTR (OOF gate vs 0.9406) →
  submission. **Bài học quy trình: step gate-eval nên `--rankings-out` ngay
  trong cùng kernel** (evaluate hỗ trợ sẵn) — sót 1 kernel ~1.5h vì mirror
  step cũ không dump.
- **02/09** Chunk-dense chuỗi hoàn tất: dump full 500 (lần 1 v35 — **sót
  `--max-questions 8`, dump 8 câu đè production dump local, restore từ
  backup `*_sparse`**; bài học: verify step cmd trước khi push kernel), dump
  chuẩn 500 câu — 497/500 thứ tự khác sparse, recall khớp eval 0.9127.
  **  LTR-v2 trên dump dense: 0.9294 + 1.02 = 0.9396 < 0.9406 — THUA gate**
  (gain LTR bị bóp 1.73→1.02, booster không gặt được phần pre-LTR mới; 2
  config đồng đẳng miss 39/40) → **không submit, đóng sổ chunk-dense dạng
  này**; booster/miss map lưu riêng (`ltr_rerank_dense.txt`, miss map sparse
  có backup `*_sparse`). Bài học: gate LTR variant so với **tổng OOF**, gain
  pre-LTR lớn không đảm bảo tổng cao hơn.
- **01/09 (đêm) — 02/09** **Root-cause forensics trên miss map OOF** (câu hỏi
  "vì sao rerank miss 39?"): trần metric SA (94% câu K=1 gold, trần 1.0); 40
  miss = 9 outside + 21 miss tuyệt đối + 17 miss một phần (K=2); 21 tuyệt đối
  gold thua blocker **dứt khoát mọi channel** (reranker -0.33, lexical -0.48)
  → pattern duy nhất: **"văn bản hướng dẫn/con vs văn bản mẹ"** (TT hướng dẫn
  NĐ, NĐ chi tiết luật, luật sửa đổi) — 10/21. Rank-features rank/rr fail;
  **cross-candidate hierarchy features từ title (v3) = 0.9233 + 2.44 =
  0.9477 (+0.71 — ĐẠT)**; v4 (+contained_by/family) = v3.1 (+jaccard_head1)
  = 0.9437 → revert v3 chuẩn. Feature cache theo fingerprint dump+labels —
  variant runs ~15 giây sau lần build đầu. **Forensics 02/09: v4/v3.1 chạy với
  vòng lặp `cross_candidate_block` bị mất guard `stricts[j] is None` (edit nhầm)
  — số 0.9437 của 2 variant đó là số của code sai; fix guard + rerun v3
  bit-identical 0.9477 → so sánh 0.9477 vs 0.9437 confound, bỏ. Bài học: feature
  cache key phải gồm FEATURE_VERSION (đã vá `train_ltr.py`).** Chuỗi submission:
  restore dump sparse + `push-dataset out-rankings` (+booster v3) → step
  `predict-ir-chunk-sparse-ltr-cross` → **ĐÃ SUBMIT 02/09: public 0.9295 /
  0.2000 — best mới (+0.18; transfer của +0.71 OOF ≈ 25%)**. Retest v4/v3.1
  trên code đã fix guard: v4 0.9426 / v3.1 0.9467 — cả 2 thua champion →
  **đóng sổ vĩnh viễn với code đúng**; title_jaccard_head1 được dùng nặng
  (importance 507-516) mà vẫn thua → xác nhận backfire.
- **02/09 (chiều)** **Phép thử underfitting — full-v3-sạch 1 epoch** (micro
  production chỉ thấy 36% data; "capacity 570M trần" từ v4/v5 fail thiếu căn
  cứ vì chúng cũng chỉ train ~1/3 epoch): re-point `train-reranker` sang
  `training_pairs_v3.jsonl` (0 dev leak — verified) + 2,351 steps = đúng 1
  epoch. Tối ưu đo được: `--group-by-length` (ghép batch theo độ dài token,
  cắt waste dynamic padding) — **17 → 8.3s/step @ effective 32 (gain 2.05x)**,
  runtime thật **2.13h** (đầu tiên trong project có số đo train). Kết quả:
  **gate 1 ĐẠT — dev pre-LTR 0.9177 vs 0.9067 (+1.1, recall 0.9177/prec
  0.1912)** → underfitting hypothesis XÁC NHẬN; **gate 2 ĐẠT — LTR trên dump
  mới: OOF 0.9518 vs 0.9477 (+0.41), miss 34/500 = 9/22/3, rescued 15/lost 7**.
  Phân rã: pre-LTR +5.5 câu quy đổi, LTR harvest co −3.5 (model tự cứu phần
  LTR từng gánh) → net +2 câu. Bệnh cũ trong miss mới: sibling 6/8 còn,
  dọc 7/9 còn, trap/label 2 còn (trần); 6 câu cách top-5 đúng 1-3 hạng.
  Chuỗi submission `predict-ir-chunk-sparse-ltr-cross-full` (adapter
  `reranker-lora` + booster `ltr_rerank_cross_fullv3.txt`) → **ĐÃ SUBMIT
  02/09: public 0.9343 / 0.2010 — best mới (+0.48; transfer >100% của OOF
  +0.41 vì gain nằm chủ yếu ở pre-LTR structural — model thật đáng tin hơn
  booster). Precision 0.2010 cao nhất từ trước tới nay.** Bài học quy trình:
  gate-eval luôn `--rankings-out` trong cùng kernel (tên file riêng chống đè
  dump champion); đo runtime bằng benchmark trước mọi train dài — hết thời
  ước lượng.
- **02/09 (tối)** **LTR-v3.2 vintage features — FAIL, đóng sổ** (0 GPU, ~10'):
  3 features same-instrument (`newer_same_instrument` / `same_instrument_count`
  / `is_oldest_same_instrument` — jaccard 2 tầng 0.70/0.60+doc_type, năm suy
  title riêng `_title_year` tránh silent-drift v3; v3 bit-identical verified
  trên dump mới). Signal đúng hướng trên đích (98184: gold newer 1 < blk 2;
  157372 sau `_title_year`: gold 0 < blk 1; 167426: blk oldest=1) nhưng
  **OOF 0.9437 < 0.9518** (lost 8 — cũ 7), model không dùng 3 cột mới
  (importance top-10 không có). Bài học: tín hiệu đích đúng ≠ model học được —
  v4 (sibling) và v32 (vintage) cùng chết vì cùng pattern: LTR 20K rows quá
  mỏng cho feature thưa. Nhóm vintage/sửa-đổi chuyển sang LLM fixer.

## 7. Sweep N chunk candidate (chunk-level mining)

| N | Retained% | med_pos | med_neg_rank |
|---|---|---|---|
| 20 | 89.0 | 5 | 12 |
| 40 | 93.1 | 7 | 21 |
| 60 | 95.0 | 9 | 30 |
| **100** | **96.4** | **11** | **48** |
| 200 | 97.8 | 15 | 99 |
| 1000 | 98.7 | 26 | 495 |

Chốt `chunk_n = 100`: retained 96.4% (gần bão hòa — 1000 chỉ thêm 2.3%), 11
positive chunks/câu cân bằng với 14 negatives; skip 5 hạng đầu chống
false-negative, không mất câu nào. Ước lượng full: ~5.3K câu × 23 pairs ≈ 122K
pairs (cắt bằng `--max-train-samples`).

## 8. Trạng thái + roadmap (2026-09-02)

> **Tên file dump champion:** dump full-v3 sinh từ kernel gate-1
> (`eval-ir-reranker-dev-maxp-hybrid-chunkk5-full`) ban đầu ghi
> `rankings_dev_full_v3full.json` (tên riêng chống đè dump micro khi gate FAIL);
> từ 09/09 step này ghi thẳng tên chuẩn `rankings_dev_full.json` (nội dung
> tương đương — cùng adapter full-v3) và tự push `out-rankings`. Các bản ghi
> `_v3full` trong biên bản cũ = tên gọi của dump champion hiện nay.

Submission tốt nhất **public 0.9343 / 0.2010** (full-v3-sạch 1 epoch + LTR-v3
trên dump mới, 02/09); cách top-1 leaderboard (0.96) +2.57. **Chuỗi full-v3
đã qua 2 gate (dev pre-LTR 0.9177 / OOF 0.9518) và đã submit — transfer
>100% (OOF +0.41 → public +0.48) vì gain nằm ở pre-LTR structural.** Miss map
honest mới (OOF booster
`ltr_rerank_cross_fullv3`, 02/09): 34/500 miss = outside 9 / rank_6_20 22 /
rank_21_40 3 — **taxonomy 5 nhóm bệnh trên 25 câu bucket scorer (phân tích
02/09 sau submission): (1) vintage bản cũ/sửa đổi ~6 — dễ giải nhất bằng tín
hiệu máy; (2) khung chặn con VÀ ngược lại ~7 — chiều ưu tiên phụ thuộc query
hỏng rule máy được, lợi thế thật của LLM reasoning; (3) sibling thuần ~3 —
khó nhất cho máy, chỉ nội dung phân biệt; (4) near-topic khác loại ~4;
(5) trap/K≥2 messy ~2-3 — bỏ, trần thật.** 5 câu mới rơi vào bucket (167426,
36162, 66102, 55456, 115668 — pre-LTR model thay đổi làm dịch ranh giới).
Retest v4/v3.1 (code
đúng): 0.9426 / 0.9467 — đóng sổ vĩnh viễn. Audit kernel
`audit-ir-dev-ltr` = in-sample leaky (0.9723, khớp dự đoán; chỉ outside=9 tin
được). Audit 26/08 (45/1/9) pre-LTR — stale.

**Lever thực còn lại (research 01-02/09 so với top teams ALQAC/Zalo/SoICT — thứ tự ưu tiên cập nhật sau underfitting-fix):**
- **LLM fixer sibling (Qwen3-1.7B — ~~ưu tiên #1~~ ĐÃ KILL 05-06/09, xem §9):**
  2 thiết kế MCQ độc lập cùng 0/3 rescue; lever tiếp tục qua pointwise score
  probe (§9) — không theo đuổi MCQ fixer thêm.
- **2-3 epochs train** (rẻ — 2.13h/epoch đã đo): gặt các câu cách top-5 1-3
  hạng (6 câu); không giải sibling. Chạy sau LLM fixer tier-1 nếu còn quota.
- **v7 iterative mining** (dump-train inference 10h → blocker làm negative):
  nhắm sibling/dọc qua data-side; đắt, để sau 2 lever trên.
- **BM25 backbone** (rẻ nhất, đề xuất #1 cũ): top teams (Zalo 2021 Elasticsearch,
  D2@ALQAC-25, Springer-2026) đều dùng BM25 thật; ta TF-IDF word/char max-pool.
  BM25 chuẩn hóa độ dài chunk tốt hơn (chunk 350-3500 chars). Bench paired dev
  500 — thắng TF-IDF word channel mới integrate. **Hạ ưu tiên:** chỉ đụng 9
  outside, khấu trừ kép (phải sống thêm qua reranker).
- **Re-encode dense @1024** (pool bench `bench-dense-pool` 512+1024 paired,
  ~2-2.5h): kiểm truncation — chunk tb ~1,260 chars ≈ 420-630 tokens, phần lớn
  vượt 512 → pool bench lượng chính xác. Gate pool paired +0.5 mới encode full.
  Cùng nhóm hạ ưu tiên với BM25.
- **Union chunk-selection** (5 sparse ∪ 5 dense = 10 passages, rerank ×2 đắt):
  cơ hội cuối của bucket C — risk cao vì signal pre-LTR vừa cho thấy không
  transfer qua LTR.
- **Query rewriting LLM** (D2@ALQAC-25 dùng GRPO-VI-Qwen2-7B): ưu tiên thấp —
  outside chỉ 9/500 (query expansion từng fail; benefit bị chặn trần).

**Park:** Pyvi word-seg — 2 kernel runs delta @10-@80 đảo dấu (nhiễu
run-to-run của eval chưa kiểm soát), gain không tái lập; dataset `out-pyvi`
giữ lại. 

**Đã loại bỏ (kèm bằng chứng):** **chunk_selection=dense + LTR-v2** (pre-LTR
+0.6 ĐẠT — 0.9127 vs 0.9067 — nhưng tổng OOF **0.9396 < 0.9406**: LTR nuốt
gain, booster không gặt được phần pre-LTR mới; 02/09), **rank-features LTR**
(12 features rank/rr
theo score channel — OOF **0.9365 < 0.9406**, -0.41 ròng: thừa với raw score +
overfit model bé 392 câu/fold; bài học: gate LTR variant phải so vs OOF hiện
tại, không phải dump baseline), hard-negative SFT v3/v4/v5 (**kết luận cũ
"bão hòa capacity 570M" SAI căn cứ — 02/09 chứng minh underfitting: các run
đó chỉ train ~1/3 epoch; full-v3-sạch 1 epoch +1.1 dev pre-LTR**; số 0.8957/
0.8967 giữ làm evidence của config đó), **full-v3 eval (2530 steps)** — 476/500 câu dev nằm trong
`training_pairs_v3_full.jsonl` → eval dev in-sample leaky, không có gate sạch
(nhánh chết 01/09 — tái sinh 02/09 dưới dạng full-v3-SẠCH với pairs không dev,
xem §5/§6), FP16 (đã áp dụng) + FlashAttention-2 (T4 không hỗ trợ),
cache DuckDB (đã có), dynamic top-k (sai metric — Recall@5 giảm khi trả <5),
query expansion + ColBERT retrieval (trần 1.8% — outside chỉ 9/500), metadata
query-signals (chỉ 11% miss query có tín hiệu năm/số hiệu), fusion first-stage
weighted/RRF (0 gain — reranker distribution shift), LLM judge Qwen3-1.7B
zero-shot (val -29.4, judge recall 0.64 — **lớp fixer sibling 02/09 KHÔNG bị
phủ định bởi vụ này: khác cách hỏi/thêm metadata bệnh/hẹp phạm vi**),
**swap-reranker zero-shot**
(bench 31/08: 5/6 model fail load; bge zero-shot @5 0.8453 < fine-tuned 0.9067
→ fine-tune +6.1 là giá trị thật), **candidate_k 40→80** (hybrid @80 0.9773 =
+0.5 thôi — không tương xứng chi phí rerank ×2), **model ≥ 4B bất kỳ** —
vi phạm constraint cuộc thi (tổng tham số pipeline < 4B, đã dùng 1.14B).

## 9. Lever LLM post-LTR: lịch sử + bước 0 đang chạy (06/09)

**KILL 1 — MCQ fixer (05-06/09):** 2 thiết kế độc lập (excerpt 400/k8/k2010
vs excerpt 2000/k20/max_model_len 32K), cùng verdict 0/3 rescue. Audit raw
dump: (1) all-A 5/5 lượt-1 = few-shot gold-ở-A + position anchor; (2) model
tự nói "2015 mới hơn" rồi vẫn chọn Luật 1995 = mâu thuẫn nội tại run-2 →
limit năng lực 1.7B trong paradigm select-1-of-20; (3) 50608: best_passage
che Điều 14 gold (lỗi excerpt pipeline, không phải model). Step
`llm-fixer-smoke` + `llm_fixer.yaml` giữ lại làm negative result.

**Chẩn đoán 34 miss (06/09, tính từ dump champion):** 25/34 nằm rank 6-25 với
score gap top1-gold median **0.63** (reranker sai tự tin, không phải phân vân);
3 câu rank-6 gap <0.05 (near-tie xoay ngẫu nhiên — nhóm `2-3 epochs train`);
9 ngoài top-40 (first-stage). LLM lever chỉ nhắm nhóm 22 câu gap-lớn.

**Bước 0 — pointwise score probe (step `llm-score-probe`, ~25' T4):** đổi
paradigm theo đội vô địch VLSP DRiLL 2025 (EDM/ELCOM, F2 0.7261; paper
2025.vlsp-1.19): LLM không chọn doc — LLM **chấm điểm liên tục [0,1] từng
(query, doc) độc lập** (pointwise CoT + anchor 0/0.5/1, JSON `"score"`) →
score thành feature cho LightGBM listwise fusion. Probe test giả định duy
nhất: **Qwen3-1.7B pointwise score có tách gold khỏi non-gold không** —
quần thể tự tính từ dump champion: **24 miss (gate-eligible 23 + confound
50608) + 20 control (pool 466)** ≈ 880 calls ≈ 25'; top-20 shuffle
seed-fixed, think 1024, sampling model card (0.6/0.95/20/presence 1.5).
Run đầu 06/09 hỏng (quần thể 0/0 → KILL rỗng): `load_questions` trả LIST
mà probe lookup theo `qid in dev_list` — fix map theo qid + fail-loud guard
quần thể rỗng + `select_population()` thành hàm thuần khóa test.

**Gate pre-registered (khóa trong `tests/test_llm_score_probe.py` — không
sửa sau run):**
- **ALIVE**: ≥60% gate-miss có outside-gold trong top-3 theo LLM score VÀ
  ≥95% control giữ gold top-3.
- **INVALID**: parse_fail_rate >10% (lỗi format — kết quả vô hiệu, sửa prompt
  rồi chạy lại, không kết tội năng lực).
- **Còn lại: KILL** — đóng sổ lever LLM v2, mọi kết luận chỉ từ raw
  `artifacts/llm_score_probe_raw.jsonl`.
- 50608 loại khỏi gate (excerpt che Điều 14 gold — known confound, diagnostic
  only). 50808 (gold@rank-25) + 9 câu outside loại khỏi quần thể (ngoài tầm
  window top-20).

**Nếu ALIVE:** xây fusion — pointwise score top-20 (đủ train queries cho
LightGBM, ước tính ~5-8h GPU full) + collective top-10 → 2 features mới vào
LTR-v3 → retrain OOF, gate so vs 0.9518. Nếu KILL: chuyển `2-3 epochs train`
(3 near-tie) + first-stage bench (9 outside) — benchmark.md §lever list.
