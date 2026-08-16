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

**Kết luận:** cả 2 reranker zero-shot đều thua sparse-only. BGE hơn Qwen
(+2.25 recall) nhưng vẫn thấp hơn sparse (-2.3 recall). Xác nhận: zero-shot
cross-encoder trên domain pháp luật Việt gây tác dụng ngược — relevant doc
có trong top-40 (Recall@40 = 0.9597) nhưng reranker chưa train xếp hạng tệ
hơn thứ tự sparse. Đường còn lại: fine-tune với hard-negative pairs
(paper chuẩn, +13-23% MRR). Lưu ý: bản BGE này chạy fp32 + batch 4 + passage
không cap — không phải config đã tối ưu, nhưng hướng đi không đổi.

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
