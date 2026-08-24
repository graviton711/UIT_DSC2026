# Benchmark — LegalIR

## Candidate recall sparse-only trên train

Nguồn: `evaluate-sparse-candidates` (ir_baseline.yaml, reranker.type=none),
chạy 2026-08-09, 7000 câu hỏi, ~14 phút CPU.

"Recall@K" = tỷ lệ câu hỏi mà doc đúng nằm trong top-K ứng viên sparse.
"Thêm" = điểm recall tăng thêm so với mốc liền trước — đây là phần **lợi ích
của việc nới rộng candidate thêm K-trong-10**, dùng để chọn K cho reranker.

| Mốc | Recall@K | Thêm (so với mốc trước) |
|---|---|---|
| @5 | 0.8289 | — (metric chính thức) |
| @10 | 0.8930 | +6.41 |
| @20 | 0.9343 | +4.13 |
| @30 | 0.9516 | +1.73 |
| @40 | 0.9597 | +0.81 |
| @50 | 0.9642 | +0.45 |
| @60 | 0.9683 | +0.41 |
| @80 | 0.9743 | +0.60 |
| @100 | 0.9771 | +0.28 |
| @150 | 0.9816 | +0.45 |
| @250 | 0.9860 | +0.44 |

Cách đọc: nới từ 20 lên 30 candidate cứu thêm 1.73% câu, nhưng từ 30 lên 40
chỉ còn 0.81% — lợi ích giảm dần rõ rệt từ mốc 30. Từ 40 trở lên, mỗi bước
nới 10-20 candidate chỉ kiếm thêm ~0.3-0.6%, không đáng để tăng chi phí
rerank (chi phí tỷ lệ thuận với K).

## Quyết định candidate_k cho reranker

**Chốt: `candidate_k = 40` cho mọi bước** (BGE zero-shot + fine-tune sau).

| K | Recall@K (ceiling) | Chi phí rerank |
|---|---|---|
| 30 | 0.9516 | ~75% của K=40 |
| **40** | **0.9597** | chuẩn |
| 80 | 0.9743 | gấp 2 lần K=40 |

Lý do: K=40 đạt 95.97% — 40→80 chỉ thêm 1.46 điểm với chi phí gấp đôi,
không đáng. Reranker làm nhiệm vụ **sắp xếp lại trong top-40**, không phải
nới candidate.

Lưu ý: `configs/ir_competitive.yaml` mặc định `candidate_k=80` — khi dùng
đường fine-tune (`predict-ir-rerank`) phải override về 40.

## Submission trên public test

| Submission | User | Thời gian | ID | Recall@5 | Precision@5 |
|---|---|---|---|---|---|
| sparse-only | tranminhkhoi | 2026-08-08 23:24 | 882812 | 0.8153 | 0.174 |
| Qwen3-Reranker-0.6B zero-shot top-80 (75% Qwen + 25% sparse) | — | 2026-08-09 | — | 0.7698 | 0.1636 |
| BGE-reranker-v2-m3 zero-shot top-40 (75% BGE + 25% sparse) | — | 2026-08-09 | — | 0.7923 | 0.1692 |
| BGE LoRA v1 — 1 pos + 1 neg/câu (844 steps) | — | 2026-08-16 | — | **0.1209** | 0.027 |
| BGE LoRA v2 — 1 pos + 1 hard neg/câu, 844 steps, fix num_labels | — | 2026-08-17 | — | **0.8091** | 0.1728 |
| **BGE LoRA micro + MaxP chunk_k=3** — 1 pos + 5 hard/câu, batch 8 | — | 2026-08-23 | — | **0.9157** | 0.1974 |
| BGE LoRA micro — 1 pos + 5 hard/câu, 844 steps, pairs v3, post-fix | — | 2026-08-17 | — | **0.8782** | 0.1886 |

> ⚠️ Các số 0.7698 / 0.7923 / 0.8091 / 0.1209 đo trên input CHUNKS RÁC
> (bug `best_chunk_texts` — xem section bên dưới) → không còn ý nghĩa đánh
> giá model. Số tin cậy: sparse 0.8153 (public), micro 0.8782 (public),
> **micro + MaxP 0.9157 (public)** — vượt mục tiêu Recall@5 ≥ 0.90.

**Kết luận:** fine-tune hard-negative pairs là đường đúng — micro post-fix
vượt sparse-only +6.29 điểm public (0.8782 vs 0.8153), precision cũng tăng
(0.1886 > 0.174). Zero-shot (0.7698/0.7923) từng gây tác dụng ngược do
domain pháp luật Việt — nhưng số đó đo trên input rác nên không còn ý nghĩa
so sánh; mấu chốt: relevant doc nằm trong top-40 (Recall@40 = 0.9597) và
fine-tune tận dụng được ceiling đó.

LoRA v1 (0.1209 ≈ random top-5 trong 40 candidates) là hậu quả 2 fatal bugs
đã sửa, KHÔNG phải bằng chứng fine-tune vô dụng:
1. **Head mismatch**: train `num_labels=1` nhưng predict load adapter không
   truyền `num_labels=1` → head 2 chiều mặc định → classifier đã train bị bỏ
   qua/khởi tạo sai → score nhiễu. Đã fix: `rerank.py` load adapter với
   `num_labels=1`.
2. **Cắt mất 100% hard negatives**: thứ tự file = [random negs → pos → hard
   negs], `_cap_pairs_per_question` giữ neg đầu = random (14.3% negatives) →
   model chỉ học "pos vs chunk không liên quan hoàn toàn", loss tụt 7.9e-6
   (học vẹt 13.5K cặp). Đã fix: tách `--neg-hard-per-question`/`--neg-random-
   per-question` (phân nhóm theo `retrieval_score`); train v2 = 1 pos + 1 hard
   neg/câu, `--max-steps 844` (tránh `--epochs` bị transformers 5.x nuốt).

LoRA v2 (0.8091, precision 0.1728) đã fix cả 2 bug → vượt zero-shot (+1.68)
nhưng vẫn thua sparse (-0.62, ~6 câu/1000). Số này đo trên input chunks rác
(bug best_chunk_texts) → không phản ánh model thật. Hướng đúng đã được xác
nhận bằng micro post-fix (0.8782 public): 5 hard/câu tốt hơn 1 hard, và sau
khi fix sparse chunk extraction, cùng 844 steps nhảy từ 0.8091 lên 0.8782.

## Dev protocol (smoke test trước khi train full)

Đo trên dev set 500 câu tách khỏi train (seed 2026) — KHÔNG đo trên train
questions (bị nhiễm memorize, v1 đã chứng minh recall train vô nghĩa):

| Setup | Recall@5 | Ghi chú |
|---|---|---|
| sparse-only anchor (local CPU, `evaluate --questions data/legalir/dev_500.json`) | **0.815** | khớp public 0.8153 |
| v3-micro — 844 steps pairs v3 (1 pos + 5 hard, 37,619 pairs) | **0.818** | đo SAI: input chunks rác (bug best_chunk_texts) — số vô hiệu |
| **v3-micro (sau fix bug chunk)** | **0.8727** | precision 0.1816; cùng adapter micro, chỉ eval lại trên input đúng — GPU 62 phút |
| **v3-micro + MaxP chunk_k=3** (`eval-ir-reranker-dev-maxp`, batch 4) | **0.9017** | precision 0.1876; mỗi doc chấm 3 đoạn hay nhất, lấy max — xác nhận single-chunk bottleneck; ~2.4h GPU |
| v4-micro + MaxP chunk_k=3 (`eval-ir-reranker-dev-maxp-v4`, batch 8) | 0.8957 | precision 0.1864; 2 pos + 5 hard + 1 random/câu, 49,879 pairs, DDP 1,045 steps = 2h22 — **thua mốc v3, không qua gating → bỏ hướng training-side** |

Kết quả post-fix (2026-08-17): **0.8727 / 0.1816** trên 500 câu dev —
**+5.7 so anchor sparse** (+5.5 so bản đo sai). Precision cũng tăng
(0.1816 > 0.1696) → xếp hạng thật sự tốt hơn, không phải nhiễu. Bug chunk là
nguyên nhân duy nhất của "trần 0.80" — xác nhận hướng fine-tune đúng.

Lưu ý: mọi số public cũ (zero-shot 0.7923/0.7698, v2 0.8091, v1 0.1209) đều
đo trên input sai → KHÔNG còn ý nghĩa đánh giá model. Số tin cậy:
sparse 0.8153 (public), micro 0.8727 (dev post-fix), **micro 0.8782 (public
post-fix)**.

Tương quan dev↔public rất chặt: micro 0.8727 (dev 500 câu) vs 0.8782
(public 2,000 câu) — chênh +0.0055, nhỏ hơn nhiễu 1σ của dev (≈±1.7%).
→ dev protocol đủ tin cậy để dự đoán full v3.

## Audit dev misses (micro adapter, 2026-08-22)

`audit-ir-dev` trên 500 câu dev (cùng config eval micro) — phân loại 71 miss:

| Bucket | Số câu | Chẩn đoán |
|---|---|---|
| **rank_6_20** | **51** | Gold TRONG top-40 candidates, được rerank, bị xếp rank 6-20 (median 10) → **bệnh reranker thua sát nút** — lever reranker (pos 2-3, MaxP, chất liệu) đúng hướng |
| rank_21_40 | 1 | Gold bị đẩy xuống sâu |
| outside_candidates | 19 | Gold ngoài top-40 sparse → bệnh retrieval (nới candidate_k / cải thiện first-stage) |

15/71 câu có best-gold rank ≤ 5 = **miss một phần** (câu nhiều golds, hit 1/2).

**Phát hiện định tính (sample_top5_non_gold, 30 mẫu):** nhiều blocker top-5 là
docs **liên quan thật và trả lời đúng câu hỏi** (Luật phòng chống BLGĐ 2022
Điều 23, Luật tố tụng hành chính 2015 Điều 215 "Hậu quả kháng cáo", Luật GD
2005 Điều 49, Thông tư 23/2019 khoảng cách chăn nuôi 150m...) nhưng KHÔNG
được BTC đánh dấu gold → một phần miss là **label noise phía gold set**,
không model nào cứu được. Sample gold chunks (1 mẫu do bug sparse-rank cũ):
QCVN 02-30:2018 passage = phần tiêu đề, không chứa nội dung trả lời → xác
nhận **label noise single-chunk** (chunk top-1 theo sparse không phải đoạn
evidence) có thật; câu 13426 (máu gà) blocker chunk = "biểu hiện bệnh" thay
vì "nhiệt độ bảo quản" → minh chứng thêm lúc inference.

⚠️ Lần chạy đầu của `audit` phân loại sai (70/71 outside_candidates): audit
tính lại sparse rank bằng `_retrieval_scores` sau predict — không khớp thứ
tự thật (vd gold final_rank 1 nhưng "sparse_rank" 5957). Đã fix: phân loại
bằng `reranker_score > 0` + `final_rank` từ rankings thật.

Kết luận cho mining v4: tập trung vào **phân biệt rank 6-20** (chính là 51
miss), không phải nới candidate — pos chunks 2-3 + MaxP + random negs + đa
dạng hard negatives đúng trọng tâm; gold-expansion chỉ đáng làm nếu chấp
nhận label noise BTC (bloat dữ liệu, gain không chắc).

**Xác nhận thực nghiệm single-chunk bottleneck (2026-08-23):** eval dev với
`chunk_k=3` (MaxP, KHÔNG retrain) = **0.9017** (+2.9 so 0.8727); submit
public = **0.9157 / 0.1974** (+3.75 so micro thường) → vượt mục tiêu Recall@5
≥ 0.90. Giả thuyết "chunk đại diện sai/ít" từ audit giờ là bằng chứng cứng.
MaxP hiện chỉ là inference trick trên model train single-chunk → mining v4
(pos 2/câu + random negs) dạy model trực tiếp trên đa đoạn để hợp nhất gain.

Kỳ vọng v4 (thành thật): MaxP đã ăn phần lớn gain đa đoạn → v4 kỳ vọng chỉ
+0.3 đến +1.0 điểm thêm (dev ~0.905-0.915), phần còn lại của miss là label
noise BTC + gold ngoài top-40. Tiêu chí: micro-v4 dev ≥ 0.908 → full v4;
< 0.905 → giữ submission hiện tại.

## Kết quả micro-v4: KHÔNG qua gating (2026-08-24) — dừng hướng training-side

micro-v4 (2 pos + 5 hard + 1 random/câu, 49,879 pairs, 1,045 steps DDP
2×T4 = 2h22, speedup ~1.65x vs 1 GPU) + MaxP chunk_k=3, eval dev:
**0.8957 / 0.1864** — **thua mốc v3-MaxP (0.9017) 0.6 điểm**, dưới ngưỡng
0.905 → không train full v4.

Phân tích khả dĩ: chênh -0.6 nằm trong nhiễu dev (±1.7% 1σ) — không kết luận
"tệ hơn" nhưng chắc chắn **không chứng minh tốt hơn**. Nguyên nhân khả dĩ:
(a) chunk thứ 2 của doc đúng cũng có thể không chứa evidence (label noise
không chỉ ở chunk 1) → thêm tín hiệu nhiễu; (b) random neg quá dễ loãng
gradient hard-negatives (pos:neg đổi 1:6 → 1:7); (c) MaxP inference đã chiếm
phần lớn gain đa đoạn — tầng training không còn dư địa dễ.

Bài học: gain đa đoạn nằm ở tầng inference (MaxP), không phải tầng data.
Submission tốt nhất giữ nguyên: **public 0.9157** (micro-v3 + MaxP).

Khoảng cách tới top-1 leaderboard (~0.96): cần +4.4 — vượt trần candidate
sparse (~0.962 trên dev, suy từ audit: 19/500 câu mọi gold ngoài top-40).
Các lever còn lại xếp theo tiềm năng: (1) dense hybrid retrieval (code sẵn,
config tắt — ceiling lên ~0.97-0.98), (2) fine-tune reranker lớn hơn
(Qwen3-Reranker-4B LoRA), (3) ensemble v3+v4 + tune chunk_k/blend. Chi tiết
chưa chốt.

## ⚠️ BUG CHÍ MẠNG: best_chunk_texts đọc nhầm chunks lúc inference (đã fix 2026-08-17)

`LexicalRetriever.best_chunk_texts` (src/legal/indexing/sparse.py) map
`document_id → index` theo `enumerate(documents)` của **input** (40 candidates
→ index 0..39), trong khi `chunk_document_indices` fit trên TOÀN corpus
(0..8531) → mask khớp nhầm chunks của **corpus[0..39]** (40 docs cố định đầu
thư viện) thay vì candidates thật.

**Ảnh hưởng:** MỌI inference dùng `chunk_k > 0` — zero-shot BGE/Qwen
(0.7923/0.7698), LoRA v2 (0.8091), micro-v3 (0.818): reranker chấm 75% điểm
(blend 0.25) trên chunks rác cố định → giải thích chính xác vì sao mọi bản
thọt quanh 0.80–0.82 dù ceiling 0.9597.

**Training KHÔNG dính:** positives + hard negatives (`pairs.py` lấy
`chunk_texts[chunk_index]` theo global index) → model v2/micro đã học ĐÚNG.
Chỉ random negatives (`pairs.py` gọi `best_chunk_texts`) dính — 13,496 rows
có passage = chunk của corpus[0..1] (đã verify bằng chứng cứng: 13,494/13,496
mang document_id khác) — nhưng v2/v3 train `--neg-random-per-question 0` nên
không ảnh hưởng.

**Fix (1 dòng):** map qua `self.document_indices` (build trong `fit`) thay vì
`enumerate(input)`. Đã fix + 61 tests pass. Adapter đã train (v2/micro) học
ĐÚNG — chỉ inference bị nhìn input rác → eval lại dev sau fix: **0.8727**
(xem dev protocol bên trên).

Kỳ vọng cập nhật (sau khi có số post-fix 0.8727): micro chỉ thấy **1/3 dữ
liệu** (844/2530 steps) mà đã +5.7 so sparse → full v3 (2530 steps, 3x pairs,
5 hard đã sort theo retrieval_score) kỳ vọng **0.88–0.90**, mục tiêu 0.89+
khả thi. Lever còn lại nếu thiếu: pos chunks 2–3/câu (median 11 pos, mới dùng
1), random negatives (chuẩn paper BGE), 2 lượt data, dense retrieval (nâng
ceiling > 0.9597). Model lớn hơn (Qwen3-Reranker-4B/8B / ensemble) chỉ cần
khi các lever trên hết tác dụng.

Quyết định (2026-08-17): micro post-fix dev **0.8727 ≥ 0.815** → vượt gating.
Đã submit public: **micro = 0.8782 / 0.1886** (+6.29 so sparse) — xác nhận
tương quan dev↔public. Bước kế: full v3 (`train-reranker`: `--max-steps 2530`,
`--pairs training_pairs_v3_full.jsonl` = 40,475 pairs = 6,748 câu × 1 pos +
5 hard đã sort theo retrieval_score, ≈ 9-10h) → `predict-ir-rerank` → submit.

Dự đoán gain full v3 khiêm tốn hơn "3x data" (câu mới chỉ +7.6%, còn lại là
hard đa dạng cho câu cũ; cross-encoder fine-tune diminishing returns nhanh):
**+0.5 đến +2.0** → full v3 ≈ 0.883-0.898. Nếu chưa đủ 0.90, lever theo thứ tự
gain/cost: pos chunks 2-3/câu (+0.8-1.8, ~11h), 2 lượt data 5,060 steps
(+0.5-1.5, ~19h 2 session), blend tune 0.25→0.30-0.35 (+0.2-0.4, ~1h predict
lại), ensemble micro + full (+0.3-0.5), cuối cùng mới là model lớn hơn
(Qwen3-Reranker-4B LoRA — 8GB bf16 có thể fit T4 16GB với gradient
checkpointing, chưa benchmark, rủi ro OOM).

## Sweep N chunk candidate (chunk-level mining)

Nguồn: `sweep-chunk-n` (mine-negatives --sweep), chạy 2026-08-10, 1000 câu
sample, 625.7s CPU, với skip `chunk_neg_min_rank=5` (recipe FlagEmbedding
range 2-200 / Sentence Transformers range_min 10 / DRILL skip top-5 / ViDRILL
rank 10-40 — tránh false negative near-duplicate). "Retained" = % câu có ≥1
positive chunk trong top-N (câu còn lại bị skip trong mining); "med_pos" =
median positive chunks/câu; "med_neg_rank" = median rank (toàn cục) của
negative chọn được (skip 5 hạng đầu, dedup 2 chunk/doc, random sample 14
trong window) — rank càng nhỏ càng hard.

| N | Retained% | med_pos | med_neg_rank | med_pairs/câu |
|---|---|---|---|---|
| 20 | 89.0 | 5 | 12 | 14 |
| 40 | 93.1 | 7 | 21 | 18 |
| 60 | 95.0 | 9 | 30 | 20 |
| **100** | **96.4** | **11** | **48** | **23** |
| 200 | 97.8 | 15 | 99 | 26 |
| 400 | 98.4 | 19 | 198 | 31 |
| 1000 | 98.7 | 26 | 495 | 37 |

**Chốt: `chunk_n = 100` cho chunk-level mining** (`reranker.chunk_n`).
Lý do: giữ 96.4% câu (gần bão hòa — 1000 chỉ thêm 2.3%), median 11 positive
chunks/câu cân bằng với 14 negatives. Skip 5 hạng đầu không làm mất câu nào
(retained%/med_pos/med_pairs giống hệt phiên không skip — chunk top-5 gần như
luôn là positive hoặc cùng doc positive, xác nhận giả định false-negative).
`med_neg_rank ≈ (6+N)/2` xác nhận random sample đều trong window [6, N]:
negative phủ rộng độ khó (hard + easy) thay vì top cứng — theo recipe
FlagEmbedding/DRILL. Ước lượng toàn bộ: ~5.3K câu × 23 pairs ≈ 122K pairs
(vẫn phải cắt bằng `--max-train-samples` sau benchmark throughput).
