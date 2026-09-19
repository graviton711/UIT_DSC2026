# D1-v2 calibrated Phase-A verdict — 2026-09-18

## Outcome

**`KILL_D1` — `MINI NOT RUN BY DESIGN`**

The repository user explicitly confirmed that all 300 calibration rows had
been personally re-reviewed. The normalized adjudication file preserves the
original model reviewer as provenance and records the repository user as the
human adjudicator. It contains 292 clearly non-relevant legal contrasts and
eight unsafe rows (four confirmed relevant and four likely relevant).

Calibration was therefore allowed to proceed. It did not authorize training:
the preregistered safety, exact-coverage and hardness gates still had to pass
jointly before any GPU or Kaggle action.

## Frozen calibration and threshold grid

- calibration rows: 300;
- unsafe rows: 8;
- cross-fitted Brier score: `0.025593827367175154`;
- registered risk/delta grid points: 68;
- familywise Bonferroni safety-passing points: 17;
- points passing safety + exact coverage + hardness jointly: 0.

The best diagnostic point was:

- calibrated-risk threshold: `0.01934954289743592`;
- positive-relative delta upper bound: `-1.9562255859374995`;
- weighted unsafe estimate: `0.0035441965903121133`;
- familywise one-sided upper confidence bound: `0.04392620074038416`;
- exact 1:5 coverage: 105/122 queries (`0.860655737704918`);
- failure: 17 queries had fewer than five candidates after the frozen safe
  band and family cap;
- D1 raw-logit p50/p75: `-1.787109375` / `-0.423583984375`;
- D0 raw-logit p50/p75: `-3.248046875` / `-1.3125`;
- hardness gate: pass.

Thus safety and hardness were compatible, but the best registered operating
point missed exact coverage by 17 queries. No threshold relaxation, family-cap
relaxation, D0 backfill or sparse fallback was attempted after observing the
labels. The frozen protocol says that failure of any joint gate kills broader
D1 feasibility.

## Execution and provenance

No trainer was initialized, no GPU work started and no Kaggle kernel or dataset
was pushed. Independent certification was not requested because calibration
feasibility had already failed.

The self-contained bundle is:

`artifacts/challengers/d1-v2-rc-safeband-20260917-human-adjudicated-grid-20260918/`

All 19 files listed in its `hashes.json` verify. Key hashes are:

- `calibration_adjudications.jsonl`:
  `c9738658a4157624c79c6e6d074d907d8856b011467030b6e115b54944a1ce1c`;
- `risk_model.json`:
  `2d81ae4033b2e4f234b472ea30980961dd1e69fc0fcae2421552c40e699d3dbd`;
- `threshold_grid.json`:
  `34ebd834801d67ccf9b52efc0bcff05fc93130ee972c764b9c2f087214f26819`;
- `phase_a_grid_evaluation.json`:
  `017c75815a73dd9cb792304b723fd252d77ae21d50b8e66550d2c0f94e1d93b4`;
- `phase_a_gate.json`:
  `5ec8359eef9f2a57fbc48bae7991da15be84ada80f8c75f70f328747e15dba47`.

The v36 source remains invalid for a positive scientific/adoption claim because
it predates the required `candidate_manifest_full.json` contract. This does not
justify spending GPU budget on a policy that already fails the frozen coverage
gate; it is an additional reason not to promote the challenger.

## Decision

`D1-v2-RC-SafeBand-v1` is killed. Historical P10/C arms remain killed. The
controller must continue to fail before `_push_step`; production config,
production artifacts and submissions remain unchanged.
