# Hướng Tối Ưu Còn Lại — LegalIR (2026-08-27)

Lọc từ đề xuất ban đầu của tranminhkhoi, đối chiếu bằng chứng thực nghiệm
(6 phép thử fail + chunk_k=5 +0.65 public). **Đã loại bỏ:** hard-negative
SFT reranker (v3/v4/v5 — bão hòa), FP16 (đã làm) + FlashAttention-2 (T4
không hỗ trợ), cache DuckDB (đã có), dynamic top-k (sai metric — Recall@5
giảm khi trả <5), query expansion + ColBERT retrieval (trần 1.8% —
outside_candidates chỉ còn 9/500 sau MaxP+RRF), metadata query-signals
(đã kiểm chứng: chỉ 11% miss query có tín hiệu năm/số hiệu).

---

## 1. Dense-chunk-selection cho MaxP — ưu tiên cao nhất

* **Bài toán (bucket C):** MaxP chọn top-k chunk theo **sparse** — evidence
  chunk không vào phòng chấm khi sparse ưu tiên đoạn sai. Bằng chứng dư địa:
  chỉ tăng chunk_k 3→5 (vẫn theo sparse) đã **+0.65 public** (0.9157→0.9222).
* **Thuật toán:** encode query dense 1 lần (embeddings toàn corpus 267k chunks
  500-char **đã có sẵn** trong out-index) → với mỗi candidate doc, chọn top-k
  lexical-chunk theo **dense score** (map dense-chunk vào lexical-chunk qua
  offset overlap) → rerank như cũ.
* **Chi phí:** không model mới, không train; đổi nhánh chọn chunk trong
  `ranking.py`; eval dev ~45 phút sharded.
* **Kỳ vọng:** +0.3-0.8; **gate:** dev ≥ +0.3 ròng (paired, deterministic).

## 2. LTR combiner / Meta-learner fusion — XONG: submit public 0.9277 (best mới)

* Steps `dump-rankings-dev` → `train-ltr`: LightGBM lambdarank, features =
  6 scores dump + 11 `pair_features()`, **OOF 5-fold** trên dev 500.
* **Kết quả gate (2026-08-30): baseline OOF 0.9233 → LTR 0.9406 (+1.73 điểm
  ròng, rescued 18 / lost 9, 491 câu) — ĐẠT gate +0.3.**
* Tích hợp inference: `src/legal/retrieval/ltr.py` (`LTRRescorer` — Booster
  LightGBM + 17 features khớp train 1:1) + `HybridRanker` reorder head
  `ltr_candidate_k` (mặc định 40 — chỉ đổi thứ tự, không đổi score); model
  flat `artifacts/ltr_rerank.txt` qua `reranker.ltr_model` (fail loud nếu
  thiếu file).
* Steps mới `eval-...-chunkk5-ltr` / `predict-...-chunkk5-ltr` (+ smoke) đều
  **bật dense rrf** để khớp phân phối lúc train (dump có dense ON; tắt dense
  thì dense_score all-zero tại inference → model rơi nhánh "dense thấp" sai).
* **Kết quả (2026-08-30): submit public 0.9277 / 0.1994 (+0.55 vs 0.9222) —
  best mới.** Eval dev 0.9723 là **in-sample** (booster final train trên
  chính 491 câu dev → chỉ có giá trị smoke, không phải ước lượng
  generalization); con số trung thực = OOF gate +1.73, quy về public +0.55
  đúng tương quan dev→test.

## 3. LLM Judge — Qwen3-1.7B (tầng 3, gate trước khi integrate)

* **Bài toán (bucket B+D ~43% miss):** reranker 570M chấm nhầm near-miss
  (same-topic khác văn bản) và nhầm thật; LLM đọc hiểu bù chỗ cross-encoder mù.
* **Model:** `Qwen/Qwen3-1.7B` non-thinking mode — **budget 2.84B/4B ✓**
  (Qwen3-4B vượt thể lệ 4B tổng; "Qwen3.6" chỉ có bản Max API commercial).
  T4 16GB fp16 ~3.4GB, chạy song song reranker ok.
* **Thiết kế:** rescore **top-20 đầu LTR** (post-LTR order) bằng p_yes
  text-only, reorder stable, tail giữ nguyên — chi tiết đầy đủ trong
  `docs/llm_judge_gate.md`.
* **Gate (chống lặp bài học in-sample của LTR):** 1 kernel full dev 500,
  split seed 2026 tune 250 / val 250 — prompt chỉ hiệu chỉnh trên tune,
  **verdict chỉ đọc val: +0.3 recall@5 ròng** (LTR → LTR+judge); band analysis
  post-LTR quyết định trần cửa sổ; dump `judge_scores_dev.json` về local để
  phân tích không tốn kernel. Chi phí gate ~2h T4.
* **Kỳ vọng nếu ĐẠT:** public ~0.933-0.941.

## 4. Task 2 LegalQA — đất trống (cần xác nhận trọng số tổng điểm)

* Chưa tối ưu gì. Hai hướng từ đề xuất gốc vẫn hợp lệ:
  * **SFT Qwen3 generator** (QLoRA trên pairs retrieved-context → answer) +
    DPO metric-aligned (METEOR + ROUGE-L reward) — hướng LLM trả lời ngắn,
    bám văn phong đáp án chuẩn.
  * **Post-processing entity verification** — đè số liệu (mức phạt, thời hạn)
    từ `best_passage` khi LLM sinh sai: triệt tiêu hallucination số liệu.
* ⚠️ Trước khi đầu tư: xác nhận leaderboard chấm Task 2 thế nào và trọng số
  tổng điểm cuộc thi.

---

## Bảng ưu tiên thực thi

| # | Hướng | Chi phí | Kỳ vọng Recall@5 | Gate | Trạng thái |
|---|---|---|---|---|---|
| 2 | LTR combiner | 45' GPU + vài phút CPU | +0.2-0.5 | +0.3 | **XONG — submit public 0.9277 (+0.55), best mới** |
| 1 | Dense-chunk-selection | ~2h code + 45' eval | +0.3-0.8 | +0.3 | kế tiếp |
| 3 | LLM judge Qwen3-1.7B | 2-3h code + ~2h T4 gate | +0.5-1.5 | val +0.3 ròng | thiết kế gate xong (`docs/llm_judge_gate.md`) — chờ implement |
| 4 | Task 2 LegalQA | lớn (SFT + DPO) | (metric khác) | — | chờ xác nhận |
