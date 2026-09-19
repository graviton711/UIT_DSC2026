# D1-C-SH6-40-v1 paired mini result — 2026-09-18

## Identity

- Run: Kaggle runner version 40, `sh6-40-mini`.
- Policy: `D1-C-SH6-40-v1`; evidence level `smoke-only`.
- Code: commit `aaf5834ee8572b4c9ab641a8115d2421ec6ad842`, working-tree
  diff SHA-256
  `2adf045fd7893f436e1135749d00dc54868c3360276e56341114e8bde7661005`.
- Config SHA-256:
  `4e0c8e064563d6adbb06095d5f3c3896e5760591ea8ded9aab26f215f000057e`.
- Seed: 2026.
- Consumed LegalIR tree SHA-256:
  `598edac72681008c7a49cc0d4b28069d7b1de6d64dd3ecd3b982c3c50441bb9b`;
  corpus SHA-256:
  `cb5f3ee5da970227a3e683c4549cee6c8466bc8d215b9a6c1ffffd8561dbd283`.
  The run explicitly records that the broader historical LegalIR reference
  hash does not match. This does not mix the paired arms, but the consumed
  train/dev/corpus hashes, rather than the historical full-data hash, are the
  reproduction identity for this result.
- Environment: Python 3.12.13, two Tesla T4 GPUs, torch 2.10.0+cu128,
  transformers 5.0.0, PEFT 0.19.1, accelerate 1.13.0 and numpy 2.5.1.
- Pulled artifact:
  `artifacts/challengers/d1-c-semihard-6-40-20260918-sh6-40-mini/`; raw Kaggle
  pull: `kaggle/output/20260918-200652/`.

## Contract

- Failure bucket: reranker ordering errors in serving ranks 6--20, with ranks
  21--40 as secondary support.
- Hypothesis: uniform negatives from frozen serving ranks 6--40 retain useful
  boundary signal without the extreme head concentration of P10.
- Baseline: freshly initialized D0 BCE arm.
- Challenger: freshly initialized semi-hard BCE arm.
- One changed variable: the five negative documents per query. All other
  controls are paired: base model, LoRA architecture, positive passage,
  optimizer/scheduler, max length 2048, effective global batch 16, MaxP,
  retrieval blend 0.25, one exact pass and seed 2026. The seed is reset before
  each model initialization.
- Population: deterministic non-dev training buckets 2--5 and disjoint non-dev
  shadow bucket 1. Of 512 requested training queries, D0 eligibility retained
  497: seven had the gold outside the candidate window and eight lacked enough
  D0 negatives. Both arms use those exact same 497 queries and positives.
- Primary metric: paired shadow Recall@5 over 256 queries. Eliminate on
  `delta Recall@5 <= -0.005` or `lost - rescued >= 3`. A non-eliminated mini can
  only support a later full experiment; it cannot adopt production.
- Budget: at most five hours on Kaggle T4x2. The job completed in 11,867.75 s
  (3 h 17 min 47.75 s) inside the budget.

## Artifact and population audit

- All 46 files listed in `hashes.json` were present and matched both recorded
  size and SHA-256: 2,083,624,552 bytes verified. The raw pull and unpacked
  artifact have identical `hashes.json` SHA-256
  `df96dd7b892eb2a3a95e8a78ff6d9e4f6b00ccbead363842166aa46032cec8ce`.
- Full candidate payload -> recorded candidate-cache canonical hash: pass.
- Scored manifest -> selection source canonical hash: pass.
- D1 selection -> pair JSONL byte replay: pass.
- D0 and D1 each contain 2,982 rows: 497 exact groups of one positive and five
  unique-document negatives. Query IDs and positive document/chunk maps are
  identical.
- Training and shadow IDs are disjoint; neither population overlaps the 500
  dev IDs.
- Both arms reached exactly 187 optimizer steps. Adapter configs and learning
  rate schedules match.
- Every D1 negative has `guard_status=safe`, a unique document within its query
  and pre-LTR rank 6--40. The eligible rank-window pool contains 33--35 safe
  documents/query (median 35).
- Rank sampling is spread across the full support: 366 rows at ranks 6--10,
  721 at 11--20, 711 at 21--30 and 687 at 31--40. Median selected rank is 23.
  There is no sign of an accidental top-down selector.
- D1 selected 2,485 negatives, 1,790 unique documents and 1,394 normalized
  families. D0 query-document overlap is 334/2,485 (13.44%). Ambiguity is
  412/2,485 (16.58%) and remains diagnostic-only under the frozen contract.

The 300 human labels were not loaded by the semi-hard selector or trainer.
Post-hoc document overlap covers 37 selected negatives. Only 27 preserve the
exact reviewed MaxP chunk and passage hash: 26 are
`clearly_nonrelevant_legal_contrast` and one is `likely_relevant`. Ten other
document overlaps changed MaxP passage, so their old passage labels are not
counted as direct passage-level evidence. The exact unsafe match is query
`97402`, document `266417`, rank 22; it is directly about a narrow use of ODA
and therefore is a plausible false negative. This reused,
development-selected label set is not an independent contamination estimate
and cannot certify or invalidate the full policy by itself.

One provenance limitation remains: `base_model_revision` records the Hugging
Face model name `BAAI/bge-reranker-v2-m3`, not an immutable Hub commit hash.
Both paired arms loaded the same cached base weights in one kernel, so the
within-run comparison remains valid, but exact future reproduction is weaker
than it would be with a pinned model revision.

## Results

| Metric | D0 baseline | D1-C semi-hard | Delta |
|---|---:|---:|---:|
| Recall@1 | 0.621094 | 0.622396 | +0.001302 |
| Recall@3 | 0.819661 | 0.821615 | +0.001953 |
| **Recall@5** | **0.885091** | **0.881185** | **-0.003906** |
| Precision@5 | 0.189844 | 0.188281 | -0.001563 |
| Candidate coverage | 0.988281 | 0.988281 | 0 |
| Mean gold minus top-blocker logit | 1.182961 | 1.041306 | -0.141655 |

Paired shadow outcome:

- rescued: 3 (`106794`, `129190`, `60788`);
- lost: 3 (`142758`, `47498`, `95442`);
- unchanged for the binary any-gold-in-top-5 indicator: 250;
- percentile bootstrap 95% CI for Recall@5 delta:
  `[-0.0234375, 0.015625]`;
- exact two-sided sign-flip check over the eight queries with non-zero Recall@5
  change: `p=0.84375`.

Equal rescued/lost counts do not mean zero Recall delta. Two additional
multi-gold queries (`146776` and `44318`) retained at least one gold in top 5
but lost half of their gold recall. Across all eight changed queries, the
summed recall change is -1.0, hence `-1/256 = -0.00390625`.

Failure transition audit:

| Query | Outcome | Gold rank transition | Recall@5 delta |
|---|---|---:|---:|
| `106794` | rescued | 7 -> 5 | +1.0 |
| `129190` | rescued | 6 -> 5 | +1.0 |
| `60788` | rescued | 6 -> 4 | +1.0 |
| `142758` | lost | 4 -> 7 | -1.0 |
| `47498` | lost | 5 -> 10 | -1.0 |
| `95442` | lost | 5 -> 6 | -1.0 |
| `146776` | partial multi-gold loss | second gold 5 -> 7 | -0.5 |
| `44318` | partial multi-gold loss | second gold 5 -> 6 | -0.5 |

Seven of the eight changes are movements across or immediately around the
top-5 boundary; candidate coverage is identical. The observed effect is thus a
cutoff-ordering trade rather than a retrieval-coverage change. Query `47498`
is the only larger demotion (5 -> 10) and is the strongest individual failure
case for later qualitative review.

Both runs completed normally. D0 trained for 534.25 s with loss 0.65455; D1
trained for 544.83 s with loss 0.72024. The higher D1 loss is consistent with a
different/harder negative distribution and is not a quality metric. More
importantly, the shadow separation margin also decreased by 0.14165, so there
is no secondary evidence that the negative Recall@5 delta hides a broadly
better scorer.

## Gate and interpretation

- Recall elimination gate: pass narrowly, because -0.003906 is above -0.005.
- Lost-minus-rescued gate: pass, because 3 - 3 = 0.
- Directional-gain criterion: fail; Recall@5 and Precision@5 are both lower.
- Statistical evidence: inconclusive; the CI spans a practically meaningful
  loss and gain, and the exact paired check supplies no evidence against the
  null.
- Production adoption: forbidden by the preregistered scope regardless of the
  mini result.

The mini therefore does not falsify semi-hard ranks 6--40 under the registered
kill threshold, but it also provides no evidence of improvement. Scaling the
same BCE arm is optional evidence collection, not an expected-gain run. If a
full experiment is authorized, it must keep this policy frozen, pin the base
model to an immutable revision, use a fresh honest evaluation population, and
retain the same paired D0 control. D2/LCE remains a separate objective ablation
on the exact frozen pair manifest rather than being mixed into this result.

## Verdict

`PARK` — valid paired smoke, no clear-regression gate trigger, but observed
direction is negative and uncertainty is wide. A full experiment is optional,
not implied. Do not adopt, do not replace production artifacts, and do not
claim gain. The only scientifically valid continuation of this exact lever is
one separately authorized full paired experiment; otherwise stop BCE
semi-hard here and move to the preregistered D2/LCE ablation.
