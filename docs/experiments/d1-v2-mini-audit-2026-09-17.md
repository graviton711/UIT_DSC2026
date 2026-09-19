# D1-v2 RC-SafeBand implementation and Phase-A audit — 2026-09-17

## A. Implementation delta

The only principal challenger policy implemented is
`D1-v2-RC-SafeBand-v1`. Historical `D1-P10-v1` and `D1-C-v1` remain available
for deterministic diagnostic replay, not as new training arms.

The new implementation adds:

- an inspectable feature manifest with incumbent raw MaxP logit, sigmoid
  diagnostic, best-gold logit, positive-relative delta, within-query rank and
  quantile, serving/RRF/sparse/dense ranks and margins, exact MaxP chunk and
  passage provenance, passage length and chunk count;
- observed legal identity fields, truthful resolved/missing indicators,
  relation/vintage coverage, exact-duplicate/alias guards, near-duplicate
  quarantine, cross-query positive counts and hub frequencies;
- hard excludes for known gold/exact equivalence and conservative quarantine
  for unresolved number/year/family or fuzzy identity;
- the frozen human taxonomy where confirmed/likely/unresolved relevance is
  unsafe and only a clearly non-relevant legal contrast is safe;
- L2 logistic risk estimation followed by isotonic calibration, with
  cross-fitted Brier, calibration, precision-recall and confusion artifacts;
- a learned risk/positive-relative-delta grid with Bonferroni family-wise
  one-sided control, deterministic safe-band sampling from
  `(2026, query_id, policy_version)`, family cap 2, no fallback, and exact 1:5
  pair validation/replay;
- a no-GPU Phase-A preflight that creates the review/provenance bundle and
  blocks before any remote push when ground truth is incomplete.

Production `configs/production.yaml`, production pointers, model artifacts and
submissions were not changed.

## B. Preserved post-v36 fixes

- **Trainer preservation:** the existing exact 1:5 contract remains protected
  from legacy cap sorting/truncation/reselection; v2 adds its own ordered exact
  1:5 validator and byte replay.
- **No sparse fallback:** raw incumbent logits remain mandatory. No v2 code
  catches scorer errors to materialize sparse-score pairs.
- **Dev-before-score:** existing filtering and zero-call spy tests remain.
- **Paired initialization parity:** the shared trainer still resets seed before
  model initialization. Phase B was not reached.
- **Variable chunks:** scored candidates still accept 1–5 frozen chunks/doc,
  with exact MaxP argmax provenance.
- **Consumed-input provenance:** the LegalIR-only fingerprint gate remains;
  unused README/LegalQA files do not control D1 validity.
- **Full candidate payload:** `candidate_manifest_full.json` remains mandatory
  for future train bundles. The current preflight does not pretend v36 has it.
- **Progress and trainer telemetry:** existing periodic scoring logs and direct
  runtime/loss/throughput/environment fields remain intact.

Regression result after implementation: **145 passed, 8 skipped**; targeted D1
tests are **27 passed**. Ruff and Python compilation pass.

## C. Chain execution

The supported controller command was executed:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_d1_kaggle_chain.ps1 start
```

It ran the mandatory local preflight and exited with code 1 by design before
`_push_step`:

| Step | Kaggle version/job | Dependency | Status | Runtime | Artifact hash |
|---|---|---|---|---:|---|
| `index-lexical` | none | local Phase A | `NOT_STARTED_BY_GATE` | 0 GPU s | n/a |
| `index-dense` | none | `index-lexical` | `NOT_STARTED_BY_GATE` | 0 GPU s | n/a |
| `d1-mini-train` | none | Phase A + indices | `NOT_STARTED_BY_GATE` | 0 GPU s | n/a |

Controller preflight output:

`artifacts/challengers/d1-v2-rc-safeband-20260917-controller-preflight-20260917-212608/`

The gate records `kaggle_chain_started=false`, `gpu_work_started=false` and
`trainer_initialized=false`. No `kaggle/.run-state.json` was created, so there
is no remote output to pull.

## D. Phase A

### Ground truth and calibration

The repository/artifacts search found four review-like JSONL files containing
480 rows in total; every v1 label field is null. The v36 source root contributes
400 of those rows across its base/enriched review files (same 200 keys), all
invalid as adjudication input. No legitimate non-dev human dataset exists.

- required development/calibration labels: 300;
- valid supplied: 0;
- missing calibration labels: 300;
- required independent certification reserve: 480;
- missing certification-reserve labels: 480.

The two new queues are deterministic, non-overlapping and carry stratum
population size, inclusion probability and sampling weight. Every review row
includes the query/gold IDs, candidate ID, MaxP chunk ID, raw MaxP logit,
best-gold/delta values and the full MaxP passage. The certification file is
explicitly a reserve pending a frozen selected policy; it is not reported as a
completed certification audit.

Because ground truth is absent, no risk model was fitted, no calibration curve
or threshold was fabricated, and unsafe estimate/UCB are correctly unavailable.

### Frozen feature inventory

The source scored payload contains 4,880 candidate rows from 122 baseline-
eligible queries:

| Inventory | Count | Share |
|---|---:|---:|
| guard eligible | 3,896 | 79.84% |
| hard excluded | 131 | 2.68% |
| quarantined | 853 | 17.48% |
| number/year resolved | 4,013 | 82.23% |
| number/year unresolved | 867 | 17.77% |
| family resolved | 3,998 | 81.93% |
| family unresolved | 882 | 18.07% |
| relation-edge coverage | 0 | 0% |
| vintage coverage | 0 | 0% |

Unresolved sentinels such as `unknown:<document_id>` are not counted as family
coverage. Cross-query positive counts and candidate hub frequencies are stored;
unavailable query-similarity/effective-date/authority signals are explicit
missing values, not invented facts.

Safety, exact 1:5 coverage, hardness and diversity gates cannot be evaluated
without a fitted/frozen risk policy and independent certification. Phase A
therefore stops at the ground-truth prerequisite rather than weakening a gate.

## E. Mini training

`MINI NOT RUN BY DESIGN`

Neither D0 nor D1-v2 was initialized or trained. Consequently there are no
400-step losses, paired shadow Recall@1/3/5, Precision@5, rescued/lost,
bootstrap, margins or slice metrics. The old v36 40-step result is not reused
as v2 evidence.

## F. Provenance

The new Phase-A preparation bundle is self-consistent: all 13 files listed in
its `hashes.json` verify, including the exact 77,081,947-byte scored source
snapshot, feature manifest, two review queues, contract, gate and report.

The v36 upstream scientific run remains `INVALID_PROVENANCE` because its
candidate hash covered 160 queries while the pulled bundle omitted six
ineligible candidate manifests and has no `candidate_manifest_full.json`.
Accordingly, v36 is used only to prepare human review work; this audit makes no
safety/hardness/coverage claim from it. A future current-run Phase A must include
the full candidate payload before it may pass.

For the scope actually completed here—the blocked Phase-A review bundle—the
artifact hashes and source snapshot are reconstructable. No final pulled
training bundle exists because the remote chain was correctly not launched.

## G. Final verdict

**`BLOCKED_MISSING_GROUND_TRUTH`**

The decisive prerequisite is missing: 300 calibration adjudications and an
independent selected-policy certification audit. Launching the 400-step mini
would violate the registered experiment. The next valid action is human
adjudication of `calibration_review_queue.jsonl`; after calibration freezes the
policy, the certification reserve must be confirmed/redrawn against selected
rows and independently reviewed. No threshold tuning, P10/C retry, GPU training
or full 2,351-step request is justified now.
