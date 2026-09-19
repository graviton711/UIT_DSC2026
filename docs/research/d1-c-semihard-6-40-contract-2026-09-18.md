# D1-C-SH6-40-v1 — frozen semi-hard policy contract

Date: 2026-09-18 (Asia/Saigon). Scope: LegalIR Task 1, research challenger
only. No Kaggle job or trainer was started while freezing this contract.

## Decision

The P10 result does not falsify the semi-hard mechanism: P10 concentrated
65.7% of its selected rows in reranker ranks 1--5, while the historical C
comparator was never trained. The risk-filtered v2/v3 policies fail coverage,
but that result is specific to their risk/lower-edge/delta intersection.

This contract freezes one new policy, `D1-C-SH6-40-v1`, for review before a
paired mini-train. It does not reopen P10, v2 or v3.

## Falsifiable hypothesis

Uniform negatives from the frozen incumbent's serving ranks 6--40 retain more
decision-boundary information than D0 sparse mining while avoiding the extreme
head concentration of P10. On a larger non-dev paired mini-run, the policy must
not cause a clear shadow Recall@5 regression or excess lost queries.

Failure bucket: reranker ordering errors inside candidate ranks 6--20, with a
secondary interest in ranks 21--40.

## Frozen selection policy

- Seed: `2026`; per-query RNG is derived from
  `SHA256("2026|<query_id>|D1-C-SH6-40-v1")`.
- Candidate support: serving hybrid top-40 only, five production-selected
  chunks per document, frozen incumbent MaxP and retrieval blend 0.25.
- Pool: non-gold candidates whose **pre-LTR serving rank is inclusively 6--40**.
- Hard guards only: known positive, repeated document ID, exact duplicate,
  confirmed duplicate and confirmed alias.
- Sampling: five documents uniformly without replacement. No forced hardest
  row, top-down selection, family cap or backfill outside ranks 6--40.
- Training passage: frozen incumbent MaxP argmax passage for each selected
  document.
- `ambiguous` and missing metadata remain diagnostics. They do not filter the
  pool and the parser is unchanged.
- The D1-v2 logistic/isotonic risk model, risk threshold, delta threshold and
  D0 lower edge do not participate in selection.
- Every eligible query must emit exactly one frozen production positive and
  five unique-document negatives; insufficient rows fail loudly.

This is the only selection policy in the proposed mini-run. Changing the rank
window, sampling distribution, guards or passage policy creates a new policy.

## Frozen 300-label role

The 300 human adjudications from D1-v2 are used as development audit evidence
only. They are not inputs to the selector, trainer, loss, sample weights or
checkpoint choice and are not an independent certification set.

On the valid v37-derived top-40 population:

- 264/300 adjudications fall in the safe ranks 6--40 pool;
- 259 are clearly non-relevant legal contrasts, three likely relevant and two
  confirmed relevant;
- weighted unsafe estimate: `0.019674120216354757`;
- Kish effective sample size: `257.87579400119495`;
- one-sided 95% UCB: `0.03966531367571119`;
- 34/610 frozen selected rows have an existing label and all 34 are safe.

These numbers pass the historical development screen of point estimate <=5%
and UCB <=10%. Because the broader direction was selected after inspecting the
same 300 rows, they authorize only a paired mini discussion, not adoption.

## Provenance and no-GPU audit

Audit root:
`artifacts/challengers/d1-c-semihard-6-40-20260918-policy-audit-002/`.

The audit verifies all 11 v37 source hashes, derives a complete hybrid top-40
candidate manifest from the full Pool80 payload, recomputes serving ranks within
top-40, freezes selection, materializes pairs, and hashes every output. Pair
replay is byte-identical and the trainer's exact 1:5 cap preserves all rows.

Results on the current 122-query audit population:

- exact coverage: 122/122 queries and 610 negatives;
- minimum eligible ranks 6--40 pool: 33 documents/query;
- selected logit p50/p75: -2.83398 / -1.17554;
- D0 logit p50/p75: -3.24805 / -1.31250;
- queries whose selected mean is harder than D0: 56.56%;
- ambiguity: 115/610, diagnostic only;
- no trainer or remote Kaggle job initialized.

The p50/p75 hardness checks pass. The historical P10 gate requiring 60% of
queries to be harder does not pass. This is not silently relaxed: the proposed
mechanism targets a less aggressive semi-hard distribution, so the mixed
hardness result is disclosed for the user decision before training.

## Proposed paired mini contract

- Baseline: fresh D0 BCE arm.
- Challenger: fresh `D1-C-SH6-40-v1` BCE arm.
- Population: deterministic non-dev buckets 2--5, limit 512 requested queries;
  both arms use the exact same D0-eligible query IDs and positives.
- Shadow: non-dev bucket 1, limit 256; disjoint from training and `dev_500`.
- Model and controls: BGE reranker v2 m3, identical fresh LoRA initialization,
  BCE, max length 2048, optimizer/scheduler/effective batch, MaxP, blend 0.25
  and seed 2026.
- Steps: one exact pass over frozen pair rows, calculated before model init as
  `ceil(pair_rows / global_batch_16)` and identical for both arms.
- Artifacts: complete candidate/scored/selection/pair manifests, environment,
  logs, checkpoints, paired query metrics and hashes under
  `artifacts/challengers/d1-c-semihard-6-40-20260918-sh6-40-mini/`.
- Budget: at most five hours wall time on Kaggle T4x2; stop on missing hash,
  dev overlap, population mismatch, non-byte-identical replay, trainer
  reselection or any unexpected control drift.

Mini primary metric: paired shadow Recall@5. Report Precision@5, rescued/lost,
rank transitions and paired bootstrap interval. Eliminate on Recall@5 decrease
of at least 0.005 or `lost - rescued >= 3`. A non-regressing mini only supports
a later full experiment; it cannot adopt production.

D2/LCE is a separate follow-up arm on the exact frozen semi-hard pair manifest.
It is not combined into this BCE mini, so the effects of negative distribution
and objective remain identifiable.

## Current verdict

`PARK_PENDING_MINI_CONSENSUS` — provenance, exact coverage, replay and the
development false-negative screen pass; hardness is deliberately milder and
misses the old 60% P10 diagnostic. The policy and chain are prepared, but no
remote job has been launched.
