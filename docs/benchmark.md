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
