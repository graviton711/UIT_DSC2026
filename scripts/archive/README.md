# Archive — code đã đóng sổ, không wired vào pipeline

- `llm_fixer_smoke.py` — MCQ fixer Qwen3-1.7B (kill 03/09).
- `llm_score_probe.py` — pointwise score probe, rescue MISS 4/24, scorer bão
  hòa 1.00 (kill 13/09).
- `bench_dense.py` — phép thử dense trong pool top-K sparse (kết luận đã ghi
  `docs/benchmark.md` §5; kill 16/09 khi dọn repo).
- `eval_candidates_dev.py` — đo candidate Recall@K dev 500 sparse vs hybrid
  (kết luận đã ghi `docs/benchmark.md` §1b; kill 16/09).

Kết luận đầy đủ: `docs/benchmark.md` ("Đã loại") + `docs/experiments/llm-experiment.md`
+ `docs/experiments/timeline.md`. Không còn wired vào pipeline (STEPS/runtime/tests
đã gỡ). `llm_*.py` + `eval_candidates_dev.py` là script có `__main__`, chạy tay
được (`ROOT = parents[2]`); `bench_dense.py` chỉ là library (hàm `run_bench_dense`)
— muốn chạy lại phải viết runner hoặc lấy từ git history.
