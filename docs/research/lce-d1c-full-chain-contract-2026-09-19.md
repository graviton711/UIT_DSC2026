# Grouped-LCE → D1-C → grouped-LCE full-chain contract

Date: 2026-09-19 (Asia/Saigon). Status: implementation only; no remote run.

## Hypothesis and scope

The experiment targets reranker ordering errors inside the serving top-40.
Starting from the current `main` retrieval and multi-positive/full-negative v6
miner, grouped localized cross entropy should learn a stronger first
reranker. Uniform incumbent-aware negatives from serving ranks 6--40 should
then expose a useful second training distribution, and a fresh grouped-LCE
fit on exact D1-C 1:5 groups should improve paired full-dev Recall@5 without
excess lost queries.

Production remains the v5 rerank-only chain. This challenger is isolated and
must not update `reranker.model_path`, the production dataset slugs, or the
production submission.

## Frozen flow and controls

`main retrieval -> mine-pairs-v6 -> grouped LCE -> D1-C ranks 6--40 -> grouped LCE -> eval -> predict`

- Seed: 2026.
- Corpus, train/dev files and lexical/dense index versions must be recorded by
  the run artifacts. `dev_500` is excluded before candidate/scorer calls.
- Retrieval, chunking, candidate window, dense chunk selection, MaxP and final
  reranker fusion come from `configs/production.yaml`.
- First miner is `main` v6: all positives and 15 inference-window negatives;
  no pair cap is reintroduced by the LCE trainer.
- First and second grouped-LCE fits use fresh LoRA initialization, tau 1.0,
  one epoch, and isolated adapter paths. Multi-positive groups optimize the
  summed positive softmax probability; exact D1-C groups reduce to ordinary
  one-positive localized CE.
- D1-C policy is exactly `D1-C-SH6-40-v1`: five unique non-gold documents,
  uniform without replacement from incumbent pre-LTR serving ranks 6--40,
  hard guards only, MaxP argmax passage, no risk filter, family cap or backfill.
- The first LCE adapter, D1-C manifests/pairs, and final LCE adapter are each
  published to a distinct dataset and form resumable checkpoints.
- LTR is optional. The default challenger predicts directly after the final
  reranker. The LTR variant first creates a fresh dev dump, trains 5-fold OOF
  LightGBM, then predicts with an explicit `reranker.ltr_model` override.

## Evaluation and gate

Primary comparison: paired full `dev_500` Recall@5 versus the current v5
production artifact under the same retrieval window. Report Precision@5,
rescued/lost queries, outside-window queries and rank transitions. Any result
used for adoption must include the honest full-dev population; an LTR result
must additionally report OOF metrics.

Minimum promotion screen for a later adoption decision:

- Recall@5 delta at least +0.005;
- lost queries no greater than rescued queries and no more than six lost;
- Precision@5 delta no worse than -0.002;
- no dev leakage, provenance/hash failure, missing group, NaN/inf, or artifact
  handoff from a stale dataset version.

These gates do not authorize automatic production adoption. A failed gate is
`KILL`; a positive but uncertain result is `PARK`; only a valid full run that
passes every gate can be considered for `ADOPT`.

## Budget and stopping conditions

Budget: one full distributed Kaggle chain, at most 24 GPU-hours total and 11
hours for any single kernel. Stop immediately on dataset publish/mount error,
candidate or pair replay mismatch, fewer than one positive/one negative in an
LCE group, D1-C selection outside ranks 6--40, unexpected seed/config drift,
or a missing adapter checkpoint. Outputs must remain under the challenger
dataset/model names declared in `scripts/kaggle_cli.py`.

Commands (not executed while resolving this merge):

```powershell
python scripts/kaggle_cli.py run-chain --chain chain-lce-d1c
python scripts/kaggle_cli.py run-chain --chain chain-lce-d1c-ltr
```
