# Archive — dòng LLM đã đóng sổ (kill 13/09)

- `llm_fixer_smoke.py` — MCQ fixer Qwen3-1.7B (kill 03/09).
- `llm_score_probe.py` — pointwise score probe, rescue MISS 4/24, scorer bão
  hòa 1.00 (kill 13/09).

Kết luận đầy đủ: `docs/benchmark.md` ("Đã loại") + `docs/experiments/llm-experiment.md`
+ `docs/experiments/timeline.md`. Code chạy được độc lập (`ROOT = parents[2]`)
nhưng không còn wired vào pipeline (STEPS/runtime/tests đã gỡ).
