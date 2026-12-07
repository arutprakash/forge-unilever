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

## FIX-003 — Separate reference fidelity from paper fidelity

Date: 2026-12-01. Status: regression coverage passes; live Paper 2 validation is
recorded in the run archives referenced below.

### Failure and cause

Paper 2 run `lg-20261201T162449Z-546615` stopped because the frozen paper-based
contract required zero-DC output and positive-bin indexing while the author
repository used its original bin-zero mapping. The paper really does describe
adding a zero-frequency zero before inverse FFT (PDF page 5, section 3.3).
Removing that paper requirement would conceal a genuine paper/code difference.
Rewriting the reference to satisfy it would cease to preserve the author method.
The engine had applied a single architecture requirement to two distinct roles.

A later pre-test validation exposed a separate review-input gap: training review
was asked to establish reference provenance without the original repository,
adaptation record or preceding source-approval receipt. Its epoch/checkpoint
checks passed, but it reopened the unavailable source comparison.

### General changes

- `methodology.py` defines author-reference and paper-only roles for every method.
  Shared experimental controls still apply to both. The reference preserves
  actual author computations; the independent branch follows the paper.
- Explicit paper choices require a one-based PDF page and supporting quotation.
  Trusted runtime extraction checks literal support against the original PDF;
  semantic review still checks entailment. Derived interpretations remain
  assumptions rather than being promoted into stronger operational requirements.
- Author reviewers may report evidence-backed `paper_discrepancies` while passing
  a faithful reference. Modified author computations, wrong methods, missing
  assets and shared-control violations remain blocking. This does not certify
  the reference as paper-faithful or force numerical agreement.
- Source and training reviewers have stage-specific responsibilities. Training
  inputs now include the preceding source approval, reviewed/locked inventories
  and source-lock record. Author training review additionally receives the pinned
  original repository and adaptation record; the independent branch receives no
  reference-specific evidence. Review-input folders are unique per repair attempt.
- Discrepancies survive into comparison metadata, verified records, human-readable
  reports, and final code/mixed alignment. The independent implementation and its
  paper-only alignment assessment do not receive author-specific discrepancy text.
- Malformed review output gets bounded schema retries without erasing substantive
  findings. Frozen pre-test designs are revalidated against the actual dataset.

A completed comparison may be a numerical mismatch or show a genuine paper/code
method difference. Those are experimental findings, not automatic execution
failures. No scoring threshold was relaxed, and no test observations were used to
repair implementations or choose the resolution.

### Regression and live validation

Tests cover a faithful reference with a reported indexing difference, a valid
numerical mismatch, preserved blocking findings for changed reference code,
independent-context isolation, literal quotation validation, trusted PDF-cache
binding, review schema retries, training-stage approval receipts, author-only
provenance mounts, and frozen-design dataset validation.

Fresh live validation uses the previously approved, pre-test Paper 2 design and
pinned author revision, with new implementations/training:
`papers/point-forecasting/paper2/paper2.langgraph/runs/lg-20261201T184140Z-24a450/`.
The run completed with both branches verified over seeds 42, 43 and 44. All
12 fresh inference passes completed; every seed passed prediction replay. Mean
MSE differed by 1.21% and mean MAE by 1.55%, both within the unchanged 5%
comparison tolerance. Alignment completed with explanatory comments. The archive
seal verified all 2,374 files; its curated export is under
`papers/point-forecasting/paper2/paper2.langgraph/committed/lg-20261201T184140Z-24a450/`.
Earlier failed or interrupted archives remain unchanged.

After completion, the host additionally restricted nonblocking discrepancy
records to author-reference reviews and final result summaries. All actual run reviews conform to this
role constraint; paper-only and host-review violations must remain blocking.

## FIX-004 — Validate the selected research target before implementation

Date: 2026-12-01. Status: regression checks and PDF-only live validation pass.

### Failure and cause

Paper 3 run `lg-20261201T191127Z-fb1fec` chose Linear, NLinear and DLinear with Adam
instead of the paper's central OLS estimator. The supplied repository correctly
contains OLS and deliberately omits the comparison implementations. Calling this
only a missing-assets failure obscures the preceding planning error.

Understanding output mixed primary and comparison models in prose. Planning
received a DLinear preset as a schema example. Neither host checks nor the
protocol reviewer required a primary-target decision or preserved estimator
identity. Consequently, an internally coherent but scientifically wrong task
passed protocol review. Previous architecture/evidence fixes did not test this
failure class.

### General changes

- Planning receives a method-neutral field/type guide with all supported fitting
  algorithms, including the existing OLS/Ridge execution paths.
- Understanding must produce a structured catalog distinguishing primary targets
  from comparisons and closed-form estimators from iterative ones. Every entry
  needs literal PDF support; bounded retries identify the offending target.
- Every protocol model maps explicitly to a catalog entry. Host validation rejects
  baseline-only defaults, missing mappings and changed fitting algorithms before
  implementation. Explicitly supplied model selections remain authoritative.
- Protocol review independently checks target centrality and estimator identity
  against the abstract, contributions and experiments. Quotation presence alone
  does not prove that a method is the paper's primary contribution.
- Understanding receives trusted extracted PDF pages. Literal matching tolerates
  actual line-end word hyphenation without removing ordinary in-line hyphens or
  accepting missing/changed words.

These checks address target selection generally; they do not prove scientific
correctness or guarantee support for every paper. Old sealed results are retained.
No numerical threshold or test-result-driven model selection was introduced.

### Validation

Regression tests reproduce baseline-only selection, replacement of OLS with
Adam, ungrounded target identities, incomplete mappings and exhausted understanding
retries. They also cover explicit comparison requests, valid closed-form targets,
neutral schema guidance, and PDF word wrapping. Live validation uses only the
Paper 3 PDF and dataset shape metadata, stopping before author fetch,
implementation, training or test exposure.

Live validation `paper3.langgraph/planning-checks/target-20261201T205822Z`
identified OLS/OLS_IN as primary and the neural models as comparisons. Its first
plan selected only `OLS`, with optimizer `OLS`; the first protocol review passed.
`planning-result.json` retains the specification, proposed contract and approval.
This validates planning, not a completed Paper 3 numerical reproduction.
The full regression suite ran 105 tests: 104 passed and one was skipped.
Explicit common controls can still change iterative optimizers (e.g. Adam to
SGD); a regression test ensures this never converts a closed-form target into
gradient training.

## FIX-005 — Treat solver provenance as a description, not an optimizer enum

Date: 2026-12-01. Status: regression checks and full Paper 3 execution pass.

### Failure and cause

Paper 3 run `lg-20261201T211038Z-e59755` selected OLS correctly, then both branches
failed `validate_training` because the host compared their descriptive `solver`
strings to the exact protocol label `OLS`. Their recorded descriptions were
`sklearn LinearRegression (dense SVD)` and an explicit SVD Ridge description
including the author's nonzero penalty. Source review had already accepted the
implementations and recorded that reference/paper difference. The failure was
an inappropriate string-equality assertion, not absent solver evidence.

The implementation prompt only requested a solver field, without documenting
an enum. Repeated feedback merely said to identify the solver. Thus all bounded
repair attempts retained truthful descriptions and failed the same hidden rule.

### Changes and validation boundary

Solver evidence now requires a bounded, nonempty description of the actual
implementation, not equality with `protocol.training.optimizer`. The host
preserves the description rather than relabeling a regularized fit as
unregularized OLS. Actual fitting-method fidelity remains a source-review
responsibility, with author/reference differences recorded visibly.

The host still enforces active seeds, model coverage/order, checkpoint existence,
finite validation metrics, stdout/evidence agreement and train/validation window
counts. Iterative schedule and selection checks, test coverage, replay and
metric tolerances are unchanged. Evidence/log mismatches still fail.

The execution contract and implementation/review prompts now explain the field.
Reviewers also receive the trusted training validator source. Invalid-field
errors describe the expected shape and the observed value.

Regression coverage includes both real failed solver descriptions, blank or
invalid descriptors, inconsistent stdout/seed/window/metric records and absent
checkpoints. The original Paper 3 evidence validates unchanged under the new
validator; the failed archive's original seal still verifies. The full suite ran
106 tests: 105 passed and one skipped.

Fresh run `lg-20261201T213454Z-9ff579` completed both branches with shared seeds
42, 43 and 44, no implementation/training repairs, all 12 prediction passes,
all six replay checks, result verification and alignment comments. The averaged
MSE gap is 6.22% and MAE gap 3.75%. The unchanged 5% tolerance therefore records
`metric_mismatch`; execution status is `complete`. No post-test model tuning or
threshold change was made. Curated outputs are under
`papers/point-forecasting/paper3/paper3.langgraph/committed/lg-20261201T213454Z-9ff579/`.
