# D1-v3 Pool80 exploratory contract — 2026-09-18

## Identity

- Name/date: `D1-v3-RC-SafeBand-Pool80-v1`, 2026-09-18.
- Owner: repository user; implementation by Codex.
- Code identity: recorded in each output `run_manifest.json` and hashes bundle.
- Frozen source: v36 D0 adapter, exact v36 122-query D0 population, D0 pairs,
  calibrated risk model and threshold grid.
- Seed: `2026`.

## Contract

- Failure bucket: 17/122 queries in D1-v2 had fewer than five candidates in
  the intersection of legal guard, D0 median lower edge, positive-relative
  upper edge, calibrated-risk threshold and family cap.
- Hypothesis: doubling the retrieval/reranker candidate window from 40 to 80
  supplies enough additional candidates for exact 1:5 coverage without
  changing selection semantics.
- Baseline: `D1-v2-RC-SafeBand-v1`, candidate window 40, best diagnostic
  coverage 105/122.
- Single intended independent variable: `candidate_k: 40 -> 80`.
- Frozen controls: exact v36 D0 adapter and query IDs, top-5 chunks/document,
  RRF retrieval, MaxP scorer, legal guard, D0 median lower edge, calibrated
  risk filter, positive-relative delta upper edge, family cap 2, seed 2026 and
  deterministic uniform random sampling. Top-down selection is prohibited.
- First gate: exact 1:5 coverage 122/122 and the existing hardness gate across
  at least one of the already frozen 17 threshold-grid points.
- Safety status: the top-40 calibration is diagnostic-only after expanding the
  support to ranks 41–80. Even if coverage/hardness pass, mini-training remains
  blocked until an independent human audit of 480 non-overlapping rows from the
  selected pool-80 policy meets unsafe estimate <=3% and one-sided UCB <=5%.
- Compute budget: one score-only Kaggle T4x2 job, maximum four hours; no
  optimizer/trainer initialization and zero training steps.
- Stop conditions: source adapter/index/data hash mismatch, any dev overlap,
  malformed 80-document manifest, no joint coverage/hardness point, or an
  incomplete selected-policy certification queue.
- Challenger path:
  `artifacts/challengers/d1-v3-pool80-score-20260918-<run-id>/`.
- Frozen-input dataset slug: `legalir-d1-v36-calibration`.

## Interpretation rule

This is explicitly post-hoc exploratory work following the D1-v2 kill. A
pool-80 coverage pass does not reverse that result and does not authorize GPU
training. It only justifies the fresh selected-policy safety audit. A failure
at pool 80 kills this expansion without widening again or relaxing another
filter on the same evidence.
