# Pipeline fix log

This log records failures, their causes, implementation changes, and validation.
Original run artifacts remain unchanged; a code fix does not imply that an
affected experiment has completed successfully.

## FIX-001 — Support the TimeBase delayed learning-rate decay

Date: 2026-10-19. Status: implemented and validated; full experiment rerun pending
at the time of this entry.

### Failure and cause

Paper 4.1 run `20261019T172728Z-1a1346` stopped during PDF-only protocol design
validation with `Unsupported schedule or checkpoint selection`. Author fetching,
model generation, and training had not started.

The design session selected the paper's delayed decay, written as free text:
`multiply learning rate by 0.8 each epoch after the first three epochs`.
The validator accepted only `"constant"`. The design prompt encouraged
paper-specified training controls without explicitly stating that restriction.
Checkpoint selection (`lowest validation MSE`) was valid; the combined error
message obscured which field failed.

### Changes

- [Protocol validator](reproduction/configuration.py): accepts `"constant"` or a
  strict object `{"type":"exponential","factor":0.8,"start_epoch":4}`. Rejects
  unknown fields, unsupported types, nonfinite/out-of-range factors, and invalid
  starting epochs. Reports schedule and checkpoint errors separately.
- [Design instructions](reproduction/prompts/design.md): specify accepted schedule
  representations and require unsupported choices to be documented.
- [Shared execution instructions](reproduction/prompts/common.md): require both
  implementations to set and log each epoch's learning rate using the same rule.
- [Schedule tests](reproduction/tests/test_schedules.py): cover existing constant
  protocols, structured decay, invalid inputs, and distinct checkpoint errors.
- [Pipeline documentation](reproduction/README.md): documents the schedule contract
  and its verification limits.

Epochs are numbered from 1. Before training epoch `e`, set every optimizer
parameter group's learning rate to:

```text
base_lr * factor ** max(0, e - start_epoch + 1)
```

For the recovered paper 4 protocol:

| Epoch | Learning rate |
|---|---:|
| 1–3 | 0.01 |
| 4 | 0.008 |
| 5 | 0.0064 |

### Recovery artifacts and command

The [corrected protocol](papers/point-forecasting/paper4/paper4.1/protocol.json) preserves the
original design choices, changing only the schedule representation. Its
[rationale](papers/point-forecasting/paper4/paper4.1/protocol.md) records the source failed run and
the recovery. The original failed run and its audit seal were not modified.

From the repository root:

```bash
python3 forge.py run \
  --paper papers/point-forecasting/paper4/paper4.pdf \
  --dataset datasets/ETTh1.csv \
  --author-repo https://github.com/hqh0728/TimeBase.git \
  --experiment paper4.1 \
  --protocol papers/point-forecasting/paper4/paper4.1/protocol.json \
  --benchmark-suite autoreproduce
```

This starts a new run using the corrected protocol, skipping protocol generation.

### Validation and limits

- Corrected protocol passed schema and ETTh1 dataset validation.
- `forge.py plan` accepted the recovered configuration with protocol design disabled.
- Test suite: 37 tests run; 36 passed, one optional Docker integration test skipped.
- Whitespace checks passed for the changed implementation and documentation.

The full paper 4 training/evaluation pipeline was not rerun as part of this fix.
Both execution sessions are instructed to implement and log the schedule; the
metric evaluator does not independently establish training-schedule adherence.

For future entries, record a unique fix ID, date, affected run, failure, root cause,
changed files, recovery steps, validation, and any remaining limitations.

## FIX-002 — New engine review scope, seed execution, and training evidence

Date: 2026-11-30. Status: regression checks pass; live validation is recorded below.

### Failures and causes

Initial Paper 1 `--engine langgraph` attempts exposed several engine-level issues:

- The controller did not explicitly forward the frozen tool-call budget into its
  MCP subprocess; Codex's environment filtering prevented tool initialization.
- Shared review instructions required source/execution evidence even at the
  pre-implementation protocol stage.
- A simplified paper equation/parameter count was interpreted as a prohibition
  on biases, conflicting with preserving the original author architecture.
- The protocol accepted three seeds, while the new engine originally trained and
  evaluated only one checkpoint per model.
- Reviewers lacked the trusted evaluator interface/source and requested that
  candidates implement host-owned metrics and seed selection.
- Planner retries lacked the previous draft and accumulated review feedback, so
  a correction could disappear during a later repair.
- Training evidence could contain epoch claims while stdout logs were empty.
  A fixable evidence gap could stop as inconclusive without a pre-test repair.
- Failure summaries could lose reviewer findings or collapse inconclusive into a
  generic failure.

### Changes and invariants

The new engine now passes the tool budget explicitly, labels each review stage,
and supplies reviewers with read-only host evaluator source and an execution
contract. The contract identifies raw candidate training data versus host-scaled
final windows. No protected test values are exposed to development or review.

`method_settings.paper_choices` classifies explicit, assumed, unspecified and
inapplicable details. Unspecified choices cannot impose architectural values.
Paper omissions alone do not justify removing biases; original author defaults
are preserved and independent defaults are documented for alignment review.
Explicit paper requirements remain enforceable.

The host trains each model once per active seed in separate workspaces, validates
all seed records, snapshots each checkpoint, and performs two fresh streaming
passes per model and seed. Trusted per-seed MSE/MAE are averaged arithmetically.
Missing seeds, mismatched coverage or inconsistent replay cannot pass. OLS/Ridge
use solver/validation evidence rather than fabricated optimizer epochs.

Training stdout must record each actual epoch or solver invocation, with its
model, seed, validation metric and window counts. Host checks compare these logs
with the evidence and protocol. Reviewers additionally inspect source and
checkpoint selection metadata; matching declarations are not proof of optimizer
internals.

Planner repairs receive the prior contract and all previous review feedback.
Actionable inconclusive findings can use the bounded pre-test repair loop while
retaining the original verdict. Unsupported assets/tasks remain unsupported.
There is no return to implementation after final test exposure. Failure reports
retain findings and unknowns, and distinguish inconclusive outcomes.

### Validation

`reproduction/tests/test_new_engine.py` exercises both branches and all three
seeds using mocked Docker transport and the real trusted metric evaluator. It
checks two fresh passes, per-seed results, metric averaging rather than prediction
ensembling, stage-specific evidence, architecture evidence classification,
checkpoint/epoch/seed selection, solver evidence, stdout coverage, repair-history
persistence and failure reasons. Existing evaluator/isolation/export tests remain
part of the suite. These tests are not a claim that every catalog paper has run.

Live Paper 1 validation archive:
`papers/point-forecasting/paper1/paper1.langgraph/runs/lg-20261130T203336Z-43c937/`.
Its manifest and RESULTS.md are the authority for the final outcome. Earlier
failed/interrupted archives are retained unchanged. A future run uses the repaired
engine; finalized historical attempts are not resumed or silently rewritten.

### Final Paper 1 validation outcome

All six training runs passed source/training review. All 36 chronological
inference passes completed, covering all three models and seeds 42/43/44 in both
branches with two fresh passes per checkpoint. Every per-seed replay passed and
the independently computed arithmetic-mean comparison was `numerical_match`.
The original numerical archive remains sealed and unchanged.

A result-review scope/provenance gap was resolved through a separate audited
`recheck`, with no retraining, inference, protected observation reads or model
changes. The recheck passed numerical-record review and completed all three
alignment assessments, retaining comments and detailed responses:

- Full completed report: `papers/point-forecasting/paper1/paper1.langgraph/runs/lg-recheck-20261130T214252Z-e076ac/RESULTS.md`.
- Curated export: `papers/point-forecasting/paper1/paper1.langgraph/committed/lg-recheck-20261130T214252Z-e076ac/`.

Runtime image IDs are pinned independently of mutable tags. Result-only review
archives preserve original runtime identity while recording their separate review
environment. Stage-specific alignment instructions prevent a five-criterion paper
rubric from replacing the four-category code rubric; malformed judgments receive
bounded retries rather than numeric rescaling. Recheck regression tests verify
that the original seal is unchanged and no training/inference service is invoked.
