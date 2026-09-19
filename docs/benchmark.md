# Benchmark — LegalIR

> Số liệu + kết luận dùng cho báo cáo/paper. Narrative triển khai chi tiết
> xem [experiments/timeline.md](experiments/timeline.md). **Cảnh báo:** mọi số
> đo trước 2026-08-17 chạy trên input chunks rác (bug `best_chunk_texts`).
> Số tin cậy bắt đầu từ sparse 0.8153 (public), micro 0.8727 (dev).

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

**Chốt `candidate_k = 40`:** 40→80 chỉ +1.46 điểm với chi phí rerank gấp đôi.

### 1b. Candidate recall sparse vs hybrid (dev 500, `eval-candidates-dev`, 2026-08-31)

| Luồng | @5 | @10 | @20 | @40 | @50 | @80 | @250 |
|---|---|---|---|---|---|---|---|
| sparse-only | 0.8150 | 0.8930 | 0.9240 | 0.9517 | 0.9577 | 0.9647 | 0.9803 |
| **hybrid (production)** | **0.9037** | 0.9487 | 0.9637 | **0.9723** | 0.9723 | 0.9773 | 0.9877 |

Kết luận: trần first-stage = **hybrid @40 0.9723**. Candidate_k 40→80 chỉ +0.5.
Dự địa @5→@40 = **6.86 điểm nằm ở tầng chấm** (reranker + LTR đang gặt ~2.0).

## 2. Dev protocol + tương quan dev↔public

Dev 500 câu tách khỏi train (seed 2026). Tương quan dev→public giữ tốt:

| Setup | Dev Recall@5 | Public Recall@5 |
|---|---|---|
| sparse-only anchor | 0.815 | 0.8153 |
| micro LoRA (844 steps) | 0.8727 | 0.8782 |
| micro-dense LoRA (13/09) | 0.8693 | — |
| micro + MaxP chunk_k=3 | 0.9017 | 0.9157 |
| micro + MaxP chunk_k=5 | 0.9067 | 0.9222 |
| full-v3 1 epoch + LTR-v3 | (OOF 0.9518) | 0.9343 |
| full-v3 2 epochs (13/09) | 0.9453 | 0.9310 |
| + LTR combiner | (OOF 0.9406*) | 0.9277 |
| + LTR-v3 cross features | (OOF 0.9477) | 0.9295 |

*dev eval LTR = in-sample — chỉ dùng làm smoke pipeline; ước lượng trung thực = OOF gate.

## 3. Submission public test

| Submission | Ngày | Recall@5 | Precision@5 |
|---|---|---|---|
| sparse-only | 2026-08-08 | 0.8153 | 0.174 |
| micro + MaxP chunk_k=3 | 2026-08-23 | 0.9157 | 0.1974 |
| micro + MaxP chunk_k=5 | 2026-08-26 | 0.9222 | 0.1990 |
| **micro + MaxP chunk_k=5 + LTR** | **2026-08-30** | **0.9277** | **0.1994** |
| **+ LTR-v3 cross features** | **2026-09-02** | **0.9295** | **0.2000** |
| **full-v3-sạch + LTR-v3 dump mới** | **2026-09-02** | **0.9343** | **0.2010** |
| full-v3 fresh + LTR tune-best (booster v24) | 2026-09-14 | 0.9307 | — |

## 4. Audit miss + label noise

- Audit micro (2026-08-22): 71 miss = **51 rank_6_20** / 1 rank_21_40 / 19 outside
- Re-audit MaxP+RRF chunk_k=3 (2026-08-26): 55 miss = **45 rank_6_20 (82%)** / 9 outside
- Bản đồ miss honest (OOF booster v3 cross, 02/09): **34/500 = 9 outside / 22 rank_6_20 / 3 rank_21_40**
- Gold miss có rerank score TB **0.428** vs blocker top-5 **0.623** → bệnh là năng lực phân biệt tầng chấm

**Taxonomy blockers (30 mẫu review tay):**
- **A ~27%** label noise BTC (blocker thực sự trả lời được câu hỏi nhưng không gold)
- **B ~23%** wrong vintage/instrument (`year_overlap`, `document_number_exact` ăn được → LTR)
- **C ~30%** chunk-selection failure (MaxP + chunk_k ăn một phần)
- **D ~20%** nhầm thật, score thấp (cần LLM reasoning)

## 5. Các phép thử chính

| Thử | Số liệu | Kết luận |
|---|---|---|
| Dense-pool | dense 0.9682 / sparse 0.9236 / hybrid 0.9713 @40 | Dense xứng đáng → encode full corpus |
| Fusion weighted/RRF | 0.9017/0.9027 vs sparse 0.9017 | 0 gain — reranker distribution shift |
| v4 training (2 pos + 5 hard + 1 random) | 0.8957 | FAIL — MaxP chiếm phần gain đa đoạn |
| v5 training (sparse-hard + dense-hard) | 0.8967 | FAIL — negatives đa nguồn |
| MaxP chunk_k=5 | 0.9067 (+0.4 dev, +0.65 public) | Bucket C thật |
| Chunk-selection dense + LTR-v2 | pre-LTR +0.6, tổng OOF 0.9396 < 0.9406 | LTR nuốt gain → đóng sổ |
| Cross-candidate hierarchy features (LTR-v3) | OOF 0.9477 (+0.71 vs v1) | Gate ĐẠT. Root-cause 21 miss tuyệt đối |
| Full-v3-sạch 1 epoch | dev pre-LTR 0.9177 (+1.1) | Underfitting XÁC NHẬN. Capacity 570M trần = SAI |
| Full-v3 2 epochs (13/09) | dev 0.9453 / public 0.9310 | FAIL overfit — train loss vẫn giảm, dev rớt. Revert 1.0 |
| Dense-consensus micro (13/09) | 0.8693 vs sparse 0.8727 | FAIL gate +0.5 → kill. Positive-selection không phải bottleneck |
| LLM judge Qwen3-1.7B zero-shot | val -29.4, recall 0.64 | KHÔNG ĐẠT — lever đóng sổ |
| Stage-aware hybrid mining micro (14/09) | 0.9033 vs sparse-k3 0.9017 (+0.16) | FAIL gate +0.5 (cần ≥0.9062) nhưng direction dương — chưa kết luận, thiếu ô full+hybrid-train |
| LTR tune 60 trials (14/09) | OOF-honest best 0.9387 (median 0.9257) → public 0.9307 | FAIL public (−0.36 vs 0.9343): best-of-60 lạc quan ~0.8, realized về vùng incumbent. Kill tune trên nền dev hiện tại |
| D1-C semi-hard ranks 6--40 paired mini (18/09) | shadow 256: 0.8812 vs fresh D0 0.8851; delta -0.0039, rescue/lost 3/3, CI [-0.0234, +0.0156] | Không chạm kill gate -0.005 nhưng không có gain; `PARK`, chỉ full experiment nếu được duyệt riêng |
| D2 grouped-LCE tau=1.0 vs grouped-BCE (19/09) | shadow 256: 0.8890 vs 0.8822; delta +0.0068, rescue/lost 4/2, margin +0.1370, CI [-0.0078, +0.0234] | Mọi mini gate đạt: `PROMOTE` sang full experiment; CI còn chứa 0 và Recall@1 giảm nên chưa adopt production |

## 6. Sweep N chunk candidate

| N | Retained% | med_pos | med_neg_rank |
|---|---|---|---|
| 20 | 89.0 | 5 | 12 |
| 40 | 93.1 | 7 | 21 |
| 60 | 95.0 | 9 | 30 |
| **100** | **96.4** | **11** | **48** |
| 200 | 97.8 | 15 | 99 |
| 1000 | 98.7 | 26 | 495 |

Chốt `chunk_n = 100`: retained 96.4%, 11 positive chunks/câu cân bằng với 14 negatives.

## 7. Roadmap (2026-09-14)

Tái lập reproduce: stack hiện tại deterministic từ data hiện tại (mine lại SHA khớp). Champion 0.9343 thành lịch sử (corpus drift 17–26/08, pairs champion không tái tạo được — xem timeline 14/09). Baseline reproduce được: **public 0.9307**. Cách top-1 (0.96) +2.93.

**Lever thực còn lại (thứ tự ưu tiên):**

| # | Lever | Chi phí | Target |
|---|---|---|---|
| 1 | **v7 iterative mining** (best adapter re-mine hards → retrain) | ~10h | 22 miss rank_6_20 — FPT top-2 (top-30 self-mine) + Gao-2021 LCE + HYRR backing |
| 2 | **Embedder legal-specific** (CATI-AI-vietnamese-legal-v3, đo recall@40 trước) | re-index ~30' + retrain | Trần first-stage 0.9723 |
| 3 | **BM25 backbone** | Rẻ | 9 outside — chunk 350-3500 chars |
| 4 | **Re-encode dense @1024** | ~2.5h | Kiểm truncation |
| 5 | **Union chunk-selection** | Rerank ×2 | Bucket C — risk cao |
| 6 | **Query rewriting LLM** | — | outside 9/500 — thấp |

**Đã loại (kèm bằng chứng):** chunk_selection=dense + LTR-v2, rank-features LTR, hard-negative v4/v5, **full 2 epochs (13/09, overfit)**, **dense-consensus positives (13/09, micro -0.34)**, **AITeamVN/Vietnamese_Reranker zero-shot (13/09, 0.8153 < bge 0.8453)**, **LLM pointwise probe (13/09, rescue MISS 4/24, scorer bão hòa 1.00 → dòng LLM đóng sổ toàn tập)**, **stage-aware hybrid micro-LoRA (14/09, +0.16 dưới gate)**, **LTR tune 60 trials (14/09, OOF best 0.9387 → public 0.9307: selection bias best-of-60 ≈ +0.8, chỉ adopt lại khi best vượt median + margin trên phân phối data mới)**, FP16+FlashAttention-2, dynamic top-k, query expansion, LLM judge zero-shot, swap-reranker zero-shot, candidate_k 40→80, model ≥ 4B.

**Park (thiếu bằng chứng on-task):** Qwen3-Reranker-0.6B fine-tune — MTEB hơn BGE nhưng 0 số đo VN-legal, DRiLL top-teams 100% BGE, code chưa hỗ trợ (cần scoring head causal-LM + path inference). Pyvi word-seg — gain không tái lập.

**Queued (viết spec trước, chạy khi slot trống):**
- `train-reranker-full-hybrid` — ô quyết định còn thiếu (full+hybrid-train+hybrid-eval): cùng config `train-reranker` nhưng cần dựng lại nhánh mine hybrid (step `mine-pairs-v3-hybrid` + dataset `out-pairs-hybrid` đã gỡ 16/09 khi dọn chain), output dir + dataset riêng (`reranker-lora-full-hybrid`), max-steps = 1 epoch hybrid pairs, ~2.1h GPU. Eval cùng-config chunkk5-full, gate ≥ 0.9243 (+0.5 vs 0.9197). Pass → thay champion chain; fail → kill hybrid toàn tập. Backing: Gao-2021 LCE (train retriever yếu hơn inference → drop nặng) + HYRR (hybrid-train thắng trên mọi retriever).
- `train-ltr-tune` — **CHẠY XONG 14/09, KILL public**: best OOF-honest 0.9387 (lambdarank R400 lr 0.03 leaves 31 l2 1.0; xendcg thua A/B) → public 0.9307 (−0.36). Adopt gate cũ (+0.3 vs incumbent) thiếu sót selection bias — policy mới: chỉ adopt khi best vượt **median + margin**. Code + ensemble folds giữ lại, dùng lại khi có phân phối dump mới.

## 8. Xem thêm

- [Experiments timeline](experiments/timeline.md) — chi tiết từng experiment 08/08→02/09
- [LLM experiment](experiments/llm-experiment.md) — LLM fixer + pointwise probe + gate logic
