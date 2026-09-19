# Direction 1 incumbent-aware mining audit — 2026-09-17

## 1. Scope

This work implements an opt-in Direction 1 (D1) self-mining path and evaluates
an isolated Kaggle mini-run. The user explicitly authorized the remote smoke
run after local verification. Kaggle versions 35 and 36 were diagnostic jobs,
not production-chain runs: no intermediate dataset was published, no
submission was generated, and no production config or incumbent artifact was
replaced.

Version 35 stopped before GPU work because the uploaded dataset omitted
`data/README.md` (598 bytes), so its whole-tree fingerprint differed from the
local tree. The gate was corrected to strictly hash the LegalIR inputs actually
consumed by D1. Version 36 completed and its output was pulled to the isolated
challenger directory documented below.

Starting and ending Git HEAD are both
`aaf5834ee8572b4c9ab641a8115d2421ec6ad842`. No commit, branch, checkout,
merge, rebase, reset, stash, tag, or Git push was performed.

## 2. Experiment contract

- Hypothesis: replacing only the negative-selection policy with frozen
  incumbent blockers improves honest paired pre-LTR Recall@5.
- Baseline: fresh D0 random-negative LoRA trained from the same base and random
  initialization as D1.
- Challenger: D1-P10-v1, selecting one hardest safe top-10 blocker plus four
  deterministic weighted samples from the same frozen incumbent scores.
- Controlled variables: train and shadow query IDs, positive passages, BGE
  base, LoRA r16/alpha32/dropout 0.05, target modules, max length 2048,
  optimizer/scheduler/effective batch, seed 2026, and exactly 40 optimizer
  steps per arm.
- Primary mini metric: paired shadow Recall@5; the mini-run is smoke evidence
  only and cannot authorize production adoption.
- Mining gates: exact 1:5 groups, harder logit distribution than D0, at least
  60% of queries harder on average, ambiguous selections at most 15%, complete
  hashes, byte-identical replay, no dev mining, no sparse fallback, and no
  trainer reselection.
- Full-run adoption gate remains at least +0.005 honest full-dev Recall@5,
  Precision@5 regression no worse than 0.002, rescued greater than lost, at
  most two lost, and a paired-bootstrap interval excluding zero.

The direct implementation prompt orders candidates by raw-logit hardness,
serving rank, and document ID. One research note instead described serving
rank as primary. This implementation follows the direct prompt and records the
choice. Live documents can expose 1–5 chunks, so validation accepts that input
cardinality while still materializing exact 1:5 training groups.

## 3. Implementation

The opt-in path adds:

- raw reranker logits without inverse-sigmoid reconstruction;
- the shared production retrieval/reranker blend for serving-rank provenance;
- deterministic candidate, score, selection, pair, review, environment, and
  hash manifests;
- dev exclusion before candidate retrieval or incumbent scoring;
- family/version guards, ambiguity flags, exact group validation, and
  byte-identical replay;
- a trainer contract that forbids D1 row reselection or mid-group truncation;
- paired D0/D1 initialization and fixed-step mini-training;
- an isolated `d1-mini-train` Kaggle step and a user-operated three-step chain
  (`index-lexical -> index-dense -> d1-mini-train`);
- `scripts/analyze_d1_smoke.py`, which verifies pulled hashes and contracts,
  computes paired/rank/length diagnostics, evaluates P10 and deterministic C,
  and produces the enriched manual-review sample.

Production `max_steps=2351`, the eight-step production chain, submission
files, and model promotion behavior are unchanged.

## 4. Data and runtime provenance

Version 36 consumed only these pinned LegalIR inputs:

- corpus: 8,532 files, 488,693,666 bytes,
  SHA-256 `cb5f3ee5da970227a3e683c4549cee6c8466bc8d215b9a6c1ffffd8561dbd283`;
- train JSON: 1,526,741 bytes,
  SHA-256 `c39cde9e74977e350f1456e7d487aafe67d2bcbaa4fa26fcabd557fe635635b7`;
- dev JSON: 98,878 bytes,
  SHA-256 `f3b76076465b1a3c3c0435414ca6be698e614badac972a3a75a043ab5d821c6f`.

`data/README.md` and `data/legalqa/**` are explicitly excluded because the D1
job does not consume them. The observed LegalIR tree hash is
`bf112a84f76bb97f5d727be931039576a16d8db4b0a21f0d2b60d85884d7c9ca`;
it differs from a historical reference, and both values remain recorded rather
than being silently normalized.

Runtime was 2,580.13 seconds (about 43 minutes) on two Tesla T4 GPUs. The
environment recorded Python 3.12.13, torch 2.10.0+cu128, transformers 5.0.0,
peft 0.19.1, datasets 5.0.0, accelerate 1.13.0, and numpy 2.5.1. Dependency
resolver warnings seen at startup did not stop this isolated path, but these
versions must not be assumed compatible with unrelated MoviePy/Numba jobs.

## 5. Training results

Of 128 requested train queries, 122 were eligible; 32 disjoint shadow queries
were evaluated. Each arm contained 732 rows: 122 positives and 610 negatives.
Both arms reached exactly global step 40 and epoch 0.869565, with effective
batch size 16 and the same learning-rate schedule.

| Arm | Logged losses (10-step intervals) | Mean logged loss |
|---|---|---:|
| D0 | 1.0339, 0.5434, 0.5727, 0.7230 | 0.7182 |
| D1-P10 | 2.0809, 1.4766, 1.0581, 1.1722 | 1.4469 |

D1's higher loss is consistent with substantially harder negatives; it is not
itself evidence of better retrieval. Future runs now persist trainer runtime,
loss, samples/second, and steps/second directly in the run manifest. Version
36 predates that patch, so its aggregate runtime is reliable but those per-arm
summary fields are reconstructed only from trainer state/logs.

## 6. Paired shadow evaluation

| Metric | D0 | D1-P10 | Delta |
|---|---:|---:|---:|
| Recall@1 | 0.546875 | 0.546875 | 0 |
| Recall@3 | 0.750000 | 0.750000 | 0 |
| Recall@5 | 0.843750 | 0.843750 | 0 |
| Precision@5 | 0.175000 | 0.175000 | 0 |

There were no rescued or lost queries, all 32 were unchanged with respect to
top-5 correctness, and the paired-bootstrap 95% interval for Recall@5 delta was
`[0, 0]`. Six gold ranks changed but none crossed the top-5 boundary:
117824 15→20, 42204 2→3, 47498 9→10, 5948 10→9, 85060 24→23, and 95034 2→3.
The result is neutral/inconclusive, not a win.

## 7. Pair-quality diagnostics

D1 and D0 shared only 45 of 610 negative query-document pairs (7.38%). D1
selected 546 unique documents from 502 families. Its negative passages were
longer than D0 (mean 1,662 vs 1,447 characters; median 1,284.5 vs 1,132; p90
3,441 vs 3,179), so loss values are not directly comparable as a measure of
policy quality.

Both registered policies passed the exact-group and hardness gates but failed
the ambiguity gate:

| Policy | Ambiguous | Rate | Required | Hardness gates |
|---|---:|---:|---:|---|
| D1-P10-v1 | 106/610 | 17.38% | ≤15% | pass |
| D1-C-v1 diagnostic | 109/610 | 17.87% | ≤15% | pass |

For P10, 100% of query means were harder than D0. For C, 79.51% were harder.
P10 raw-logit p50/p75 were 1.1919/2.7554 versus D0 -3.2480/-1.3125. C was
-2.2402/-0.7120 and also exceeded D0 on both quantiles.

An enriched deterministic 200-row review sample was produced: 50 highest-logit
ambiguous rows, 75 non-ambiguous top-5 rows, and 75 deterministic remainder
rows. A preview exposes credible false-negative risk (for example, newer or
amending statutes and directly related administrative instruments). It also
shows that document number/year metadata are often absent even when the source
slug contains useful signals. This preview is not a completed human 200-row
label audit; the registered manual false-negative gate remains pending.

## 8. Provenance finding

Every file listed in version 36 `hashes.json` matches, D1 pair replay is
byte-identical, scored-to-selection hashes match, pair counts and positive maps
match, both arms have exact steps and identical adapter hyperparameters, and
train/shadow IDs are disjoint.

However, version 36 calculated `candidate_cache_sha256` over all 160 initial
queries, while its output bundle retained only the 122 eligible train queries
plus 32 shadow queries. The six ineligible D0 candidate rows were omitted.
Therefore the complete candidate hash payload cannot be reconstructed from the
pulled bundle. The functional experiment completed, but its research evidence
status is `INVALID_PROVENANCE`.

Future bundles now require `candidate_manifest_full.json`, and the final local
fixture proves that this full payload is present and hashed. Version 36 is not
retroactively relabeled or repaired.

## 9. Bugs found and protections added

1. D1 rows could have been reselected by legacy trainer caps: exact 1:5
   contracted rows are now preserved or rejected loudly.
2. Generic mining could fall back to sparse scores: D1 requires frozen
   incumbent raw logits and records fallback reasons.
3. Dev rows could reach provider/scorer code before later filtering: D1 filters
   them before either call and tests zero dev calls.
4. Paired arms could initialize LoRA from different RNG states: D1 resets seed
   before each model initialization through an opt-in flag.
5. Live documents may have fewer than five chunks: input validation accepts
   1–5 while keeping MaxP provenance and exact training groups.
6. A full `data/` fingerprint incorrectly treated an unused README as a model
   input: consumed Task 1 inputs are now gated individually.
7. Version 36 did not save the full pre-eligibility candidate payload: future
   bundles require and hash `candidate_manifest_full.json`.
8. Incumbent scoring could look stalled during a long quiet period: future runs
   log progress every ten queries.
9. The local `kaggle` executable was unavailable although its Python module was
   installed: the controller now supports an explicit module-runner Python.
10. A fixture used unordered multi-gold data: deterministic gold ordering is
    now covered by regression tests.

## 10. Verification

The final functional fixture used 9 input queries, excluded the one dev query
before provider/scorer calls, trained on 8 exact 1:5 groups (48 rows), replayed
byte-identically, and preserved rows through the trainer. It saved both
`candidate_manifest.json` and required `candidate_manifest_full.json`; in this
fixture their bytes and SHA-256 are identical.

Final verification command results:

- targeted D1/Kaggle tests: 42 passed, 8 skipped;
- full pytest: 140 passed, 8 skipped;
- `ruff check src tests scripts`: pass;
- `compileall -q src scripts tests`: pass.

The project `.venv` launcher remains broken because its original Python
executable is absent; checks used the bundled Python 3.12 runtime with project
site-packages on `PYTHONPATH`.

## 11. Verdict and next decision

- Version 36 functional smoke: **PASS**. The job trained and evaluated both
  arms without leakage, fallback, truncation, or production mutation.
- Version 36 research evidence: **INVALID_PROVENANCE** because the full
  candidate-hash payload is missing.
- D1-P10-v1 and D1-C-v1 as currently defined: **KILL / DO NOT SCALE**. Both
  exceed the pre-registered 15% ambiguity ceiling and neither has completed the
  manual false-negative audit. P10 also produced zero paired Recall@5 gain.
- Broader incumbent-aware mining direction: **PARK**, not abandon. Reconsider
  only after a principled missing-label/metadata guard is specified as a new
  policy and tested against the existing review sample.

Do not launch a larger D1 train or promote either adapter. The next useful work
is to label the 200-row review, build an evidence-based guard for amendments,
versions, and related instruments, then run a new diagnostic selection pass.
Repeating the same 43-minute mini-train merely to repair the archive would not
answer the failure mode.

Direction 2/LCE is not ready: it should wait for a stable, audited exact 1:5 D1
group manifest.

## 12. Reproduction and artifact locations

Analyze the pulled output:

```powershell
python scripts/analyze_d1_smoke.py --run-root artifacts/challengers/d1-local-20260917-kaggle-mini
```

Run the isolated chain later (only after defining a revised policy):

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_d1_kaggle_chain.ps1 start
powershell -ExecutionPolicy Bypass -File scripts/run_d1_kaggle_chain.ps1 status
powershell -ExecutionPolicy Bypass -File scripts/run_d1_kaggle_chain.ps1 pull
```

Primary paths:

- pulled run: `artifacts/challengers/d1-local-20260917-kaggle-mini/`;
- machine-readable analysis: `analysis_report.json`, SHA-256
  `5617482485ebc2b96e3293aaf1b54fa18367b1ab2ad1156bceabafda401f0c96`;
- 200-row review: `manual_review_enriched.jsonl`, SHA-256
  `b3163c58264bd53f69a24e7892937b50e5647242bbc76597452a96e7f7ed8b5a`;
- final contract fixture:
  `artifacts/challengers/d1-local-20260917-fixture-final/`.

The output and report are challenger artifacts only. Pre-existing changes in
`submissions/`, `kaggle/`, and unrelated working-tree files were preserved.
