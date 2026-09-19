# D1-C-SH6-40-v1 no-GPU audit — 2026-09-18

## Identity

- Policy: `D1-C-SH6-40-v1`.
- Code base: `main` at `aaf5834ee8572b4c9ab641a8115d2421ec6ad842`
  plus the recorded working tree.
- Seed: 2026.
- Source: complete v37 Pool80 bundle; all 11 recorded source hashes match.
- Output:
  `artifacts/challengers/d1-c-semihard-6-40-20260918-policy-audit-002/`.
- Runtime stage: local CPU/no-GPU audit. Trainer and Kaggle were not started.

## Contract

The selector uniformly samples five non-gold documents without replacement
from serving pre-LTR ranks 6--40 after only known-positive/duplicate/alias hard
guards. It does not use the v2/v3 risk model, metadata ambiguity, a family cap,
top-down selection or backfill outside the rank window. The negative passage is
the frozen incumbent MaxP argmax passage.

The 300 human labels are development audit evidence only. The selector runs and
materializes pairs before the audit script loads labels; labels are not used for
training or independent certification.

## Results

- Complete query groups: 122/122.
- Selected negatives: 610; minimum pool size: 33/query.
- Rank distribution: 97 at 6--10, 181 at 11--20, 165 at 21--30 and 167 at
  31--40.
- Unique selected documents: 536; D0 query-document overlap: 78/610.
- Ambiguous rows: 115/610, diagnostic only.
- Pair replay: byte-identical; trainer exact 1:5 preservation: pass.
- Full v37 source hash verification and derived top-40 provenance: pass.

Hardness against D0:

| Metric | D0 | Semi-hard |
|---|---:|---:|
| raw-logit p50 | -3.24805 | -2.83398 |
| raw-logit p75 | -1.31250 | -1.17554 |
| query mean harder than D0 | — | 56.56% |

The two distribution quantiles pass the historical diagnostic. The historical
P10 threshold requiring at least 60% harder query means does not pass.

300-label audit on the ranks 6--40 pool:

- 264 audited rows: 259 clearly non-relevant, three likely relevant and two
  confirmed relevant;
- weighted unsafe point estimate: 1.9674%;
- Kish effective n: 257.88;
- approximate one-sided 95% UCB: 3.9665%;
- 34 selected rows have existing labels and all are clearly non-relevant.

The audit passes the registered development screen of point estimate <=5% and
UCB <=10%. It does not certify the policy independently because the same labels
were previously used in D1-v2 development and informed the decision to reopen a
semi-hard arm.

## Verdict

`PARK_PENDING_MINI_CONSENSUS`.

Coverage, provenance, replay and the development false-negative screen pass.
The policy is only slightly harder than D0 and misses the old 60% P10 query gate,
which is disclosed as the main trade-off rather than tuned away. A paired
one-pass D0-BCE versus semi-hard-BCE mini chain has been prepared but not
launched. D2/LCE remains a later isolated objective ablation on the same frozen
pairs.
