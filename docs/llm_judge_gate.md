# Gate LLM Judge — Thiết kế & Tiêu chí (2026-08-30)

Tầng 3 xếp hạng: **Qwen3-1.7B judge** rescore top-20 đầu LTR → reorder → top-5
submission. Tài liệu này chốt thiết kế gate trước khi integrate — rút bài học
LTR: *eval dev là in-sample khi model train trên chính dev* → gate phải
paired, held-out, deterministic.

## Vị trí trong pipeline

```
sparse + MaxP chunk_k=5 → 40 candidates
  → LTR reorder head-40                       (tầng 2 — public 0.9277)
  → Qwen3-1.7B judge p_yes trên top-20 đầu LTR (tầng 3 — gate này)
  → sort p_yes desc (stable) trong top-20, tail giữ nguyên → top-5
```

Nguyên tắc giữ nguyên từ LTR: **chỉ REORDER, không đổi score**; cửa sổ tác
động top-20 (phủ band rank_6_20 = 45/55 miss pre-LTR; gold rank >20 không
thể cứu — chấp nhận, xem phân tích band ở bước gate).

## Trách nhiệm

Module mới `src/legal/retrieval/judge.py` (`LLMJudge` — score top-20/câu) +
script gate `scripts/gate_llm_judge.py` (chạy 1 lần trên kernel, không vào
inference). Gate quyết định ĐẠT/KHÔNG ĐẠT; integrate chỉ làm khi ĐẠT.

## Input / Output (gate kernel)

**Input (mounts: `data`, `out-rankings`):**
- `artifacts/rankings_dev_full.json` — dump 6 scores × 40 candidates × 500 câu.
- `artifacts/ltr_rerank.txt` — booster LTR (dataset out-rankings v2).
- `data/legalir/dev_500.json` — labels; documents theo `configs/ir_baseline.yaml`.
- **Guard đầu vào:** dump < 100 câu hoặc > 200 rows/câu → die ngay với thông
  báo rõ (bài học 2026-08-30: file hỏng 8×8532 từ smoke 27/8 bị push đè dataset
  làm smoke "treo" ~1.7h pair_features).

**Output (artifacts → pull về local):**
- `artifacts/judge_scores_dev.json` — 500 câu × 20 hàng: `{question_id, document_id,
  p_yes, rank_post_ltr}`. Mọi phân tích threshold/window sau đó làm LOCAL, không tốn kernel.
- Log: recall@5 paired tune-250 / val-250 + phân bố miss post-LTR theo band.

## Workflow kernel (1 lần, T4, ~2h, 1 GPU không sharding)

1. Load dump + documents + booster (CPU ~22 phút, mirror `train_ltr.py`).
2. Tính LTR order cho 500 câu (booster final + 17 features — CPU ~1 phút).
3. Judge zero-shot chấm top-20 mỗi câu: 10,000 prompts, fp16, batch, greedy-equivalent
   (p_yes từ logits vị trí cuối — deterministic với cùng batch composition).
4. **Split seed 2026: tune 250 / val 250** (sau judging, trên toàn bộ câu usable).
5. Verdict **CHỈ ĐỌC val-250**: recall@5 paired LTR → LTR+judge trên val.
   Tune-250 chỉ in ra để chẩn đoán (prompt sẽ không được chỉnh theo val).
6. Dump `judge_scores_dev.json` + band analysis (miss post-LTR rơi ở rank 6-10 /
   11-20 / >20 — quyết định cửa sổ có đủ rộng không).

## Tiêu chí ĐẠT

- **Gate: val-250 +0.3 điểm recall@5 ròng** (LTR → LTR+judge, paired) — cùng ngưỡng LTR.
- Điều kiện dừng sớm: band analysis cho thấy <5 câu gold nằm trong top-20 post-LTR
  (trần cửa sổ quá thấp) → KHÔNG ĐẠT mà không cần chấm.
- Sau gate: nếu ĐẠT → plan integrate (class judge vào HybridRanker + predict sharded
  T4x2 + submit, kỳ vọng public ~0.933-0.941). Nếu KHÔNG ĐẠT → thử phân tích local
  trên dump (threshold/window) trước khi bỏ lever.

## Decisions kỹ thuật quan trọng

1. **Text-only:** judge KHÔNG nhận 6 scores retrieval — tín hiệu độc lập → ensemble
   với tầng 2 mạnh hơn; tránh model bỏ qua văn bản vì tin score.
2. **Qwen/Qwen3-1.7B, fp16, budget 2.84B/4B ✓** (~3.4GB T4). Non-thinking: empty
   `<think>` block, chấm token yes/no trực tiếp (không sinh dài).
3. **Prompt pattern tái dùng `QwenReranker`** (src/legal/retrieval/rerank.py:155):
   chat template prefix/suffix, left-pad, `logits[:, -1]` → softmax 2 token
   `yes`/`no`. Instruction tiếng Việt pháp lý: nhận diện đúng văn bản/vintage/số hiệu.
4. **Passage:** `best_passage(query, document, max_chars=4500)` + title — cùng cap
   với TransformerReranker, đủ chụp evidence, giữ prefill thấp.
5. **Sắp xếp thuần p_yes** (không blend với LTR score) ở gate — 1 tham số ít hơn,
   signal sạch; blend là biến tune cho phase integrate nếu gate dương.
6. **Chống overfit:** mọi chỉnh prompt chỉ được nhìn tune-250; val-250 read-once.

## Interface với module khác

- `retrieval.rerank`: `best_passage`, pattern QwenReranker (không sửa file này).
- `retrieval.ltr` (`LTRRescorer`): gate dùng lại nguyên logic tính LTR order —
  import từ module, không copy code features.
- `scripts/kaggle_cli.py`: 2 steps `gate-llm-judge-smoke` (8 câu, ~15-30 phút) và
  `gate-llm-judge` (full, ~2h) — **pseudo-command runtime intercept** như
  `train-ltr`: runtime chạy thẳng `scripts/gate_llm_judge.py` với args sau tên
  step (không qua legal.cli parser); `REQUIRED_OUTPUTS` assert
  `artifacts/judge_scores_dev.json` cho step full.
- Phase integrate (sau khi ĐẠT): `HybridRanker` gọi `LLMJudge` sau `_ltr_rescore`,
  config `reranker.judge_model` + `judge_window` (mặc định 20); predict step mới.

## Chi phí

- Code + pytest: ~2-3h (judge.py mỏng — phần nặng là pattern có sẵn).
- Kernel: smoke ~15-30 phút (doc load + pair_features + tải model chiếm phần
  lớn); gate ~2h T4 (1 lần — pair_features ~30-40 phút + judge 10K prompt
  ~30-45 phút). Progress log mỗi câu (smoke) / mỗi 10 câu (full), kèm log
  ranh giới pha (loop LTR features / nạp judge model / judge loop).
- Integrate (nếu ĐẠT): predict T4x2 sharded ~2.5-3h (10K-20K prompt thêm trên test).
