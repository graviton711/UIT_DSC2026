# D2 grouped objective mini — frozen contract

## Identity

- Name/date: `D2-GROUPED-LCE-TAU1-MINI`, 2026-09-18.
- Code base: `main` starting at `aaf5834ee8572b4c9ab641a8115d2421ec6ad842` plus recorded working-tree fingerprint.
- Seed: `2026`.
- Hardware: exactly two Kaggle Tesla T4 GPUs; one query-group/GPU.

## Contract

- Failure bucket: the pointwise BCE objective may not directly optimize the
  positive-versus-five-blocker ordering used by the reranker.
- Falsifiable hypothesis: on the exact frozen D1-C groups, changing only the
  objective from weighted BCE to localized group softmax improves shadow
  Recall@5 by at least `0.005`, increases median gold-minus-top-blocker raw-logit
  margin, rescues more queries than it loses, loses at most two queries, and
  reduces Precision@5 by no more than `0.002`.
- Primary paired baseline: a fresh grouped-BCE arm, not the historical row-BCE
  checkpoint. Historical D1-C row-BCE Recall@5 `0.8811848958333333` is a
  secondary safety anchor only.
- Independent variable: `weighted BCE(pos_weight=5)` versus per-query
  `cross_entropy(logits / tau, positive_index)` with frozen `tau=1.0`.
- Frozen data: `training_pairs_d1.jsonl`, SHA256
  `d8b8bd6db6fef9575a31dc6e9d7c03d500e85fd16361b2fff2acf8e41be883ab`;
  497 groups, each exactly one positive and five unique-document negatives.
- Frozen shadow candidates: `candidate_manifest_shadow.json`, SHA256
  `80d8326cbb1b2920e68aefcfd22d03c32a563ef0f2cb60370f690729e461e551`;
  256 non-dev queries, MaxP 5 and retrieval blend 0.25.
- Frozen controls: BGE reranker, LoRA r16/alpha32/dropout0.05, max length
  2048, LR `2e-4`, cosine scheduler, warmup ratio 0.1, weight decay 0.01,
  gradient accumulation 1, gradient checkpointing, same deterministic
  group-aware length order, same masked padding slot, same initialization and
  exactly 249 optimizer steps.
- Padding: 497 real groups plus one deterministic duplicate slot. The duplicate
  is scored for synchronized two-GPU batching but masked from both losses.
- Evaluation: the existing 256-query frozen shadow manifest. It is smoke-only;
  no hyperparameter, temperature, batch or negative-selection change is allowed
  after observing the result.
- Stop conditions: any input hash mismatch, group invariant failure, GPU count
  other than two, initialization/order mismatch, NaN/inf, coverage below
  497/497, or optimizer steps other than 249.
- Budget: one Kaggle job, two fresh training arms plus two shadow scoring passes,
  maximum five hours.
- Isolated output: `artifacts/challengers/d2-grouped-lce-20260918-grouped-objective-mini/`.

## Decision rule

- `PROMOTE`: every primary gate passes and grouped-LCE Recall@5 is not below
  the historical row-BCE safety anchor.
- `PARK`: positive objective signal is present but a primary/safety gate is not
  fully met, including LCE beating grouped-BCE while remaining below old BCE.
- `FAIL`: the run is invalid or the objective effect is not directionally
  positive.

Production config, model pointer, D1-C artifacts and submissions remain
untouched regardless of the mini verdict.
