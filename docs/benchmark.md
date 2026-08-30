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

*dev eval LTR = in-sample (booster final train trên chính 491 câu dev) — chỉ
dùng làm smoke pipeline; ước lượng trung thực = OOF gate.

## 3. Submission public test

| Submission | Ngày | Recall@5 | Precision@5 |
|---|---|---|---|
| sparse-only | 2026-08-08 | 0.8153 | 0.174 |
| micro + MaxP chunk_k=3 | 2026-08-23 | 0.9157 | 0.1974 |
| micro + MaxP chunk_k=5 | 2026-08-26 | 0.9222 | 0.1990 |
| **micro + MaxP chunk_k=5 + LTR combiner** | **2026-08-30** | **0.9277** | **0.1994** |

## 4. Audit miss + label noise (phân tích lỗi)

- Audit micro (2026-08-22): 71 miss = **51 rank_6_20** / 1 rank_21_40 / 19 outside.
- Re-audit MaxP+RRF chunk_k=5 (2026-08-26): 55 miss = **45 rank_6_20 (82%)** /
  1 rank_21_40 / **9 outside (1.8%)** — MaxP đã cứu gần hết phần retrieval.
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
| LTR combiner (head-40, 17 features) | OOF +1.73 (0.9233→0.9406, rescued 18/lost 9) | ĐẠT gate +0.3 → public +0.55 |

Bài học xuyên suốt: gain đa đoạn nằm ở **tầng inference (MaxP)**, không phải
tầng data (v4/v5 fail); fusion first-stage không phải đòn bẩy vì reranker
distribution shift — lever phải tác động vào tầng chấm.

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

## 8. Trạng thái (2026-08-30)

Submission tốt nhất **public 0.9277 / 0.1994** (chunk_k=5 + LTR combiner); cách
top-1 leaderboard (0.96) +3.2. Lever kế: **LLM judge Qwen3-1.7B**
(`docs/llm_judge_gate.md` — gate val +0.3 ròng), rồi dense-chunk-selection /
grouped CE.
