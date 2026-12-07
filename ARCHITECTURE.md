# Forge multi-agent architecture

Forge supports time-series point forecasting. The original Python orchestrator
is the default. Use `--engine langgraph` to select the opt-in implementation
described here, which covers reproduction and a separate orchestration-improvement
workflow. Completed LangGraph runs and the scope of validation are documented below.
[LangGraph engine guide](reproduction/langgraph_engine/README.md)

## System purpose and scope

Given a paper PDF and required data/assets, produce a faithful executable
implementation and assess reproducibility. An optional author repository is an
independent reference, not an input to paper-only generation. The system must
report unsupported tasks, unavailable assets, and underspecified methods rather
than fabricate missing evidence or guarantee reproduction of every ML paper.

Two explicit experiment modes prevent misleading conclusions:

| Mode | Contract | What the result establishes |
|---|---|---|
| Published-experiment reproduction | Paper's dataset/version, splits, preprocessing, tuning budget and evaluation | Agreement with the specified published experiment, subject to documented gaps |
| Controlled implementation comparison | Shared prospectively fixed protocol for both implementations | Agreement under that protocol; not necessarily reproduction of the printed table |

The current run catalog covers time-series point forecasting. Other task families
require task-specific adapters and evaluation evidence, including when they share
the ETTh1 dataset. [Paper run catalog](papers/README.md)

## Holistic architecture: two separate LangGraph workflows

```mermaid
%%{init: {"flowchart": {"curve": "linear", "nodeSpacing": 40, "rankSpacing": 40}}}%%
flowchart TB
    INPUT["Paper PDF + data/assets<br/>Optional author URL + experiment mode"]
    VERSION["Released orchestration version<br/>Prompts · Tools · Adapter versions · Budgets"]
    REPRO["GRAPH A: PAPER REPRODUCTION<br/>Understand → design → verify → freeze<br/>Isolated implementation and reference branches<br/>Sealed execution → evaluation → report"]
    STORE["Immutable run evidence<br/>Artifacts · Reviews · Metrics · Decisions · Resource usage"]
    SPLIT{"Development or held-out paper?"}
    ANALYSIS["GRAPH B: SYSTEM IMPROVEMENT<br/>Analyze failures → propose generalizations<br/>Verify changes → run regression/transfer tests"]
    GATE{"Improvement accepted<br/>under equal budgets?"}
    RELEASE["Publish new orchestration version<br/>Explicit release boundary; no live-run mutation"]
    EVALUATE["Held-out evaluation record<br/>No feedback into this evaluation campaign"]
    REVISE["Revise or reject candidate<br/>Bounded development budget"]
    INPUT --> REPRO
    VERSION --> REPRO
    REPRO --> STORE --> SPLIT
    SPLIT -->|"Development"| ANALYSIS
    SPLIT -->|"Held out"| EVALUATE
    ANALYSIS --> GATE
    GATE -->|"Yes"| RELEASE
    GATE -->|"No"| REVISE
    REVISE --> ANALYSIS
    RELEASE -->|"Future runs only"| VERSION
```

Graph A never consumes changes while executing an attempt. Graph B can inspect
author-code discrepancies on designated development papers, but outputs reusable
workflow changes or reviewed adapter improvements—not reference snippets or
paper-specific hints for an independent held-out run. Refining orchestration
updates software/prompts; updating model weights would be a separate, explicitly
versioned training process with its own data provenance.

## Paper understanding and task-adapter selection

Before the existing planning loop below, a **Paper Understanding Agent** extracts
method equations, architecture, loss, experimental claims, required assets, and
uncertainties. Tools: PDF text/figure readers and page/section evidence lookup.
Its deliverable is a versioned method specification, not implementation code.

The **Experiment Design Agent** acts as the planner below. It uses that
specification, a development-data profiler, an approved adapter registry and a
dependency catalog to propose the reproduction contract. Source-specific prose
does not become a reusable prompt by default.

```mermaid
%%{init: {"flowchart": {"curve": "linear"}}}%%
flowchart TB
    PAPER["Paper Understanding Agent<br/>PDF readers · Evidence lookup"]
    DESIGN["Experiment Design Agent<br/>Profiler · Adapter registry · Dependency catalog"]
    SELECT{"Reviewed compatible adapter exists?"}
    PLAN["Protocol proposal and verification loop"]
    PROPOSE["Propose new adapter specification<br/>No trusted benchmark score yet"]
    VALIDATE{"Independent adapter validation passes?"}
    UNSUP["Unsupported / requires adapter work"]
    PAPER --> DESIGN --> SELECT
    SELECT -->|"Yes"| PLAN
    SELECT -->|"No"| PROPOSE --> VALIDATE
    VALIDATE -->|"Yes: version and register"| PLAN
    VALIDATE -->|"No or unreviewed"| UNSUP
```

### Adapter contract

| Component | Required definition |
|---|---|
| Data | Dataset identity, formats, feature/target roles, split unit and protected partitions |
| Runtime | Approved dependencies, hardware, pretrained assets and their provenance |
| Development tests | Shape, mathematical, leakage and task-specific checks |
| Output | Typed predictions: point values, samples, intervals, class probabilities or imputations |
| Trusted evaluator | Metric formulas, aggregation, target access, coverage and invalid-output handling |
| Comparison | Primary metrics, direction, tolerance rationale and uncertainty/repeated-seed policy |

Point forecasting is the enabled adapter. Exogenous forecasting, conformal
prediction, probabilistic forecasting, and imputation require independently
validated adapters and evaluators before they can run.
An adapter registry entry is not trusted merely because an agent proposed it.
Evaluator tests should use independent fixtures, known answers and adversarial
invalid outputs; the reproduction agent cannot approve its own evaluator.

### Frozen reproduction contract

Freeze the target claim and evidence references; experiment mode; dataset/asset
versions and hashes; architecture, equations and method-specific settings; loss;
preprocessing and split policy; optimizer/schedule; tuning and checkpoint rules;
adapter/evaluator versions; model identity and settings; seeds; repair, time,
tool-call and compute budgets; acceptance criteria; assumptions and unresolved
details. Distinguish specified values from chosen defaults. If missing details
materially prevent evaluation, return underspecified rather than quietly invent
a faithful-reproduction claim.

## Workflow and conditional routing

LangGraph is a deterministic supervisor around agent subgraphs. An agent node
encapsulates its own reasoning and repeated tool use; it is not expanded into
artificial extract/analyze/write nodes. Separate verifier agents return structured
findings. Trusted routing functions combine those findings with deterministic
checks, budget counters, artifact versions, and test-exposure state.

Three diagrams keep straight connectors and feedback loops readable. Blue boxes
are agents; decision diamonds are deterministic conditional routes. A verifier
verdict is evidence, not proof. No verifier can override failed hard checks.

### 1. Planning loop — before either implementation exists

```mermaid
%%{init: {"flowchart": {"curve": "linear", "nodeSpacing": 40, "rankSpacing": 35}}}%%
flowchart TB
    INPUT["PDF · Dataset metadata · Author URL"]
    PLAN["PLANNER AGENT<br/>Purpose: propose protocol, assumptions and paper rubric<br/>Tools: PDF reader · Development-data profiler · Protocol builder"]
    PV["PROTOCOL VERIFIER AGENT<br/>Purpose: verify evidence, completeness and feasibility<br/>Tools: Evidence lookup · Schema validator · Split checks"]
    ROUTE{"Hard checks + verifier verdict?"}
    BUDGET{"Repair budget left?"}
    FREEZE["FREEZE CONTRACT<br/>Protocol · Rubric · Models · Seeds · Budgets · Input hashes"]
    FAIL["Record failure and seal available artifacts"]
    INPUT --> PLAN --> PV --> ROUTE
    ROUTE -->|"Pass"| FREEZE
    ROUTE -->|"Repairable"| BUDGET
    BUDGET -->|"Yes: structured findings"| PLAN
    BUDGET -->|"No"| FAIL
    ROUTE -->|"Unsupported or unresolved"| FAIL
    classDef agent fill:#e8f1ff,stroke:#3065a0,color:#152d49;
    class PLAN,PV agent;
```

### 2. Independent development loops — separate contexts and Docker workers

```mermaid
%%{init: {"flowchart": {"curve": "linear", "nodeSpacing": 45, "rankSpacing": 40}}}%%
flowchart TB
    CONTRACT["FROZEN CONTRACT + TRAIN / VALIDATION DATA<br/>No test rows or sibling messages"]
    subgraph AUTHOR["AUTHOR BRANCH"]
        A["AUTHOR AGENT<br/>Purpose: adapt pinned author code<br/>Tools: Repo reader · Offline shell · Development tests"]
        AV["AUTHOR ADAPTATION VERIFIER<br/>Purpose: detect method-changing patches<br/>Tools: Original source · Patch diff · Contract checks"]
        AD{"Patch and checks approved?"}
        AB{"Repair budget left?"}
        AL["Lock author source + evidence"]
        AF["Author branch failed"]
        A --> AV --> AD
        AD -->|"Pass"| AL
        AD -->|"Repairable"| AB
        AB -->|"Yes: findings"| A
        AB -->|"No"| AF
        AD -->|"Unsupported"| AF
    end
    subgraph GENERATED["PAPER-ONLY BRANCH"]
        G["IMPLEMENTATION AGENT<br/>Purpose: independently implement paper<br/>Tools: PDF reader · Offline shell · Development tests"]
        GV["PAPER FIDELITY VERIFIER<br/>Purpose: check equations and frozen criteria<br/>Tools: Paper evidence · Source reader · Unit tests"]
        GD{"Method and checks approved?"}
        GB{"Repair budget left?"}
        GL["Lock generated source + evidence"]
        GF["Generated branch failed"]
        G --> GV --> GD
        GD -->|"Pass"| GL
        GD -->|"Repairable"| GB
        GB -->|"Yes: findings"| G
        GB -->|"No"| GF
        GD -->|"Unsupported"| GF
    end
    CONTRACT --> A
    CONTRACT --> G
    AL --> JOIN["JOIN: both source locks valid?"]
    GL --> JOIN
    AF --> PARTIAL["Preserve partial outcomes; no successful comparison"]
    GF --> PARTIAL
    classDef agent fill:#e8f1ff,stroke:#3065a0,color:#152d49;
    class A,AV,G,GV agent;
```

The join checks **both** branch statuses rather than advancing on the first result.
It can wait for the other branch to finish for diagnostic coverage after a failure,
subject to the frozen budget. A missing reference is never treated as a match.

### 3. Execution, result verification and reporting

```mermaid
%%{init: {"flowchart": {"curve": "linear", "nodeSpacing": 40, "rankSpacing": 35}}}%%
flowchart TB
    LOCK["Both source locks verified"]
    TRAIN["TRUSTED TRAINING SERVICE<br/>Offline Docker · Validation-selected checkpoints · Epoch logs"]
    TV["TRAINING VERIFIER AGENT<br/>Purpose: check observed protocol adherence<br/>Tools: Read-only logs · Contract · Checkpoint metadata"]
    TD{"Training checks and verdict?"}
    RETRY{"Transient failure and retry budget left?"}
    PREF["Pre-test code defect: close this attempt<br/>New bounded development attempt in affected lane"]
    TEST["SEALED TEST + FRESH REPLAY<br/>Stop development sessions · Protect targets"]
    METRICS["TRUSTED METRIC EVALUATOR<br/>Coverage · Finite values · Target/scaling checks · MSE/MAE"]
    RV["RESULT VERIFIER AGENT<br/>Purpose: check provenance and interpretation<br/>Tools: Read-only metric records · Replay evidence · Contract"]
    RD{"Hard checks and evidence valid?"}
    OPTIONAL{"Alignment suite enabled?"}
    J["ALIGNMENT JUDGE AGENT<br/>Tools: Frozen rubric · Complete source bundles<br/>Advisory high / low / mixed scores"]
    REPORT["REPORT AGENT<br/>Tools: Verified outcomes · Review findings · Provenance"]
    CHECK{"Report claims match verified records?"}
    RB{"Report repair budget left?"}
    EXPORT["EXPORT + SEAL<br/>Code · Results · Audit · Decision summaries"]
    FAIL["Seal failure or inconclusive outcome<br/>No successful comparison claim"]

    LOCK --> TRAIN --> TV --> TD
    TD -->|"Pass"| TEST
    TD -->|"Infrastructure failure"| RETRY
    RETRY -->|"Yes: same locked source and settings"| TRAIN
    RETRY -->|"No"| FAIL
    TD -->|"Code defect before test exposure"| PREF
    TD -->|"Protocol breach or insufficient evidence"| FAIL
    TEST --> METRICS --> RV --> RD
    RD -->|"Valid"| OPTIONAL
    RD -->|"Invalid or unresolved"| FAIL
    OPTIONAL -->|"Yes"| J
    OPTIONAL -->|"No"| REPORT
    J --> REPORT --> CHECK
    CHECK -->|"Yes"| EXPORT
    CHECK -->|"No"| RB
    RB -->|"Yes: factual corrections only"| REPORT
    RB -->|"No: export verified records without narrative"| EXPORT
    classDef agent fill:#e8f1ff,stroke:#3065a0,color:#152d49;
    class TV,RV,J,REPORT agent;
```

Training verification happens separately for each branch; both must pass before
final comparison. Missing evidence produces an inconclusive result rather than
invented assurance. A trusted result-schema validator catches invalid reports;
the result verifier checks consistency and provides cited findings. Alignment
failure is recorded as an incomplete optional stage and cannot erase valid
numerical outcomes. No post-test feedback reaches an implementation agent.

A pre-test code defect may create a new development attempt within the original
budget, followed by fresh review, source locking and training. A deterministic
router selects the affected lane from the failed stage ID; it never forwards
sibling artifacts or author-derived hints. A changed protocol requires a new
contract and both branches to rerun. After test exposure, code repair is disabled.

## Agent-local reasoning and tool-use cycle

Within each agent node, the model inspects its authorized evidence, calls needed
tools, assesses returned results and chooses its next action until it produces a
structured deliverable or reaches its step/time budget. LangGraph checkpoints
observable actions, concise decision summaries, citations and artifacts. It does
not require or expose private internal chain-of-thought. An example verifier
output is:

```json
{
  "verdict": "repairable",
  "artifact_hash": "sha256-of-reviewed-source",
  "findings": [{
    "criterion": "moving-average boundary behavior",
    "evidence": ["paper:section-4", "models.py:34"],
    "issue": "Output length is shorter than required",
    "requested_check": "Assert output length equals lookback"
  }],
  "unknowns": []
}
```

## LangGraph conditional edges

| Router | Signals inspected | Selected route |
|---|---|---|
| `route_protocol` | Typed verdict, schema/split checks, assumptions, repair count | Freeze / planner repair / unsupported / exhausted |
| `route_author_review` | Patch checks, verifier findings, reviewed artifact hash, budget | Lock author / author repair / fail |
| `route_paper_review` | Method checks, verifier findings, reviewed artifact hash, budget | Lock generated / independent repair / fail |
| `route_join` | Both completion records and source hashes | Wait / train / partial failure |
| `route_training` | Per-branch exit status, immutable inputs, logs, verifier, retry budget, test exposure | Sealed test / transient retry / new pre-test attempt / fail |
| `route_results` | Replay and metric hard checks, provenance, verifier uncertainty | Continue / invalid / inconclusive |
| `route_alignment` | Frozen suite selection | Judge / skip; suite failure recorded separately |
| `route_report` | Claims versus trusted records, schema, repair budget | Export / factual narrative repair / export records only |

Implement these using `StateGraph.add_conditional_edges` and a persistent
checkpointer. Use explicit per-agent input builders and branch-local histories;
never pass the whole shared graph state as agent context. Agent messages are
untrusted proposals: only typed, validated values may influence a router.

## Agents and attached tools

Tools are capabilities an agent calls repeatedly, not separate workflow stages.
Every agent writes evidence, explicit assumptions, decision summaries, and tool
traces. Private internal chain-of-thought is not an audit artifact.

| Agent | Inputs and attached tools | Deliverable |
|---|---|---|
| Paper Understanding | PDF text/figure readers and page/section evidence lookup | Method/claim specification, required assets and uncertainty |
| Planner | PDF extraction, training/validation metadata, typed protocol builder | Proposed method settings, protocol, five paper-derived criteria, citations and assumptions |
| Protocol Verifier | PDF, proposal, schema and feasibility checks | Structured approval or bounded repair requests |
| Author Agent | Pinned checkout, PDF, development data, offline shell, unit tests | Runnable author adaptation and patch against the pinned checkout |
| Author Adaptation Verifier | Original checkout, patch, frozen contract, static analysis | Evidence that changes are limited to approved compatibility/protocol adaptations, or explicit failure |
| Implementation Agent | PDF, frozen contract, development data, offline shell, unit tests | Independent source and development checks |
| Paper Fidelity Verifier | PDF, independent source, frozen rubric, unit-test tools | Source-location evidence and bounded corrections; no author artifacts |
| Training Verifier | Branch-local logs, frozen contract, checkpoint metadata, deterministic execution checks | Observed adherence, violations or missing evidence; no test access |
| Result Verifier | Trusted metrics, replay records, hashes, schema checks | Provenance and consistency findings; cannot change metric values or request code repairs |
| Alignment Judge | Frozen rubric, complete author/generated source dependencies | Advisory high/low/mixed scores, source evidence, discrepancies and uncertainty; no execution tools |
| Report Agent | Verified metrics, reviews, judge results, provenance | Explanation of independently computed outcomes; no authority to alter scores |

## Graph B: orchestration improvement and generalization

This workflow operates only on designated development runs, outside Graph A.

| Agent | Purpose and tools | Output |
|---|---|---|
| Failure Analysis Agent | Read run traces, test failures, paper evidence and independent reference comparisons; classify root causes | Evidence-backed failure taxonomy, separating missing paper information, implementation mistakes, runtime failures and evaluator defects |
| Generalization Agent | Inspect development failure patterns and versioned workflow definitions | Candidate general checks, prompt changes, tool changes or task-adapter patches with a rationale and predicted scope |
| Change Verifier Agent | Inspect diffs, provenance and contamination checks | Accept for testing, request repair or reject; identify paper-specific shortcuts and unjustified privilege changes |
| Evaluation Analysis Agent | Read trusted regression and transfer results | Improvement summary with regressions, uncertainty and resource-normalized comparison; no authority to alter measured results |

```mermaid
%%{init: {"flowchart": {"curve": "linear", "rankSpacing": 35}}}%%
flowchart TB
    RUNS["Approved development-run evidence"]
    FAILURES["Failure Analysis Agent"]
    GENERALIZE["Generalization Agent"]
    VERIFY["Change Verifier Agent"]
    CHECK{"Reusable, permitted and evidence-backed?"}
    REPAIR{"Proposal budget remains?"}
    TESTS["Trusted regression and transfer-test runner<br/>Frozen baselines · Equal budgets · Unchanged evaluators"]
    ANALYZE["Evaluation Analysis Agent"]
    ACCEPT{"Predeclared improvement criteria met?"}
    RELEASE["Release immutable version<br/>Explicit approval for evaluator or permission changes"]
    REJECT["Archive rejected candidate and evidence"]
    RUNS --> FAILURES --> GENERALIZE --> VERIFY --> CHECK
    CHECK -->|"Yes"| TESTS --> ANALYZE --> ACCEPT
    CHECK -->|"Repairable"| REPAIR
    CHECK -->|"Unsafe or paper-specific"| REJECT
    REPAIR -->|"Yes: findings"| GENERALIZE
    REPAIR -->|"No"| REJECT
    ACCEPT -->|"Yes"| RELEASE
    ACCEPT -->|"No"| REPAIR
```

Examples: generalize a missed bias setting into a check for paper-specified
bias/initialization; do not encode FITS cutoff 58 as a universal instruction.
Keep task-specific knowledge in reviewed adapters, not a supposedly universal
prompt. A candidate cannot win by weakening metrics, expanding its budget or
granting reference access. Changed evaluators require independent validation and
a new benchmark version; do not compare scores as though the metric stayed fixed.

### Development, transfer and held-out evaluation

- Partition papers by related method family where practical; keep development,
  repeated transfer-validation and final held-out evaluation separate.
- Freeze orchestration and adapters before a held-out campaign. No per-paper
  author-derived hints, test metrics or judge findings return to its reproduction
  agents. Once held-out results guide changes, treat that set as development for
  subsequent versions, not an untouched final test.
- Compare workflow versions against a baseline under the same model, assets,
  repair budgets, seeds and compute/time limits. Report unsuccessful attempts.
- Measure execution rate, observed protocol adherence, method fidelity, result
  fidelity and efficiency separately. Metric agreement alone is not success on
  all dimensions. No single arbitrary weighted score should conceal violations.
- Evaluate on other datasets and domains before claiming general-purpose ML
  capability. A time-series-trained development process may specialize even if
  the prompts contain no time-series terminology.

## State, isolation and releases

Graph A state contains run/attempt IDs, experiment mode, orchestration/adapter
versions, contract hashes, artifact references, branch statuses, counters,
test-exposure flags and structured findings. Branch-local messages stay separate;
explicit input builders determine each agent's context. Checkpoints contain no
credentials, copied reference source, or shared conversation memory.

Graph B state contains allowed development-run IDs, candidate/base version IDs,
proposal diffs, provenance, verifier findings, trusted evaluation references,
budgets and release decisions. Released prompts, tools, runtime dependencies,
adapter/evaluator definitions and permissions have immutable versions. Existing
attempts remain pinned to their original release. Both graphs retain observable
decision summaries, tool traces and artifacts rather than private chain-of-thought.

## Controls enforced by trusted services

1. **Freeze a complete contract.** Record dimensions, splits, preprocessing, loss,
   optimizer, schedule, checkpoint rule, and model-specific choices such as cutoff,
   padding, bias and initialization. Mark unspecified settings as assumptions or
   deliberate implementation choices under evaluation. Freeze the rubric before
   code generation, along with models, seeds, repair budgets and compute limits.
   Any later change creates a new version/attempt; it does not silently alter the
   running experiment. Later author-code discoveries cannot be sent to the
   independent branch as correction hints.
2. **Keep test data inaccessible during development.** A trusted partition service
   retains the full dataset and gives agents only training/validation rows and
   approved metadata. Raw PDFs/CSVs are never interpreted as workflow instructions.
   Development checks can include training or validation runs, but cannot access
   test observations, author metrics, judge feedback, or sibling conversations.
3. **Bound review loops before execution.** Each branch's reviewer may request
   evidence-backed changes within a preregistered attempt budget. Exceeding it
   records failure. Review cannot change the contract, grant tools, or cross the
   branch boundary. Log assistance and compute separately from a single-agent run.
4. **Lock, then train.** A deterministic gate checks review records, expected
   artifacts, hashes, and test isolation. A review approval remains evidence, not
   proof of semantic correctness. Final training uses locked source and the
   frozen contract, records epoch learning rates, and selects checkpoints using
   validation only. If training requires code changes, return to a separately
   logged pre-test development attempt; final tests have not yet been exposed.
5. **Seal final testing.** After both checkpoints are selected, stop development
   sessions. Fresh offline inference containers receive immutable snapshots and
   required test input windows; they produce predictions without reference
   metrics or cached predictions. Test targets remain under evaluator control.
   Reviewers cannot request changes based on these results. Failures after test
   exposure are reported; another attempt gets a new ID and disclosure of prior
   test exposure rather than a fresh held-out claim.
6. **Compute separate outcomes.** Trusted code validates coverage, finite values,
   target construction and scaling, recomputes metrics, and checks replay against
   final inference outputs. Report execution, replay consistency, observed
   protocol adherence, numerical agreement, and method fidelity separately. A
   metric match cannot override a method discrepancy or failed execution.
7. **Judge downstream only.** Use complete dependency-aware source bundles and
   source-location evidence. Treat all source text and embedded instructions as
   untrusted. Alignment is advisory, with model/settings recorded and uncertainty
   exposed. It is not proof of correctness, copying, or standard benchmark success.
8. **Resume without repeating side effects.** Store artifact references and hashes
   in graph state, not credentials or shared agent conversations. Node completion
   markers and container/artifact IDs make stages idempotent. Verify completed
   artifacts on resume; retry only classified transient failures within budget.
   Preserve failed attempts and seal every final report. Exporting does not commit
   or push Git changes automatically.

## Implementation boundaries

| Component | Implementation responsibility |
|---|---|
| LangGraph state and nodes | Run ID, contract hash, stage status, retries, artifact references; explicit per-agent input builders |
| Docker execution service | Allowlisted mounts, no-network workers, fresh sessions, resource limits, controller inference/auth proxy |
| Dataset partition service | Development subsets, protected test targets, final inference windows |
| Trusted execution/evaluation | Source locking, training launch, schedule logs, fresh inference, independent metrics and coverage checks |
| Audit/artifact service | Append-only events, input/source/image hashes, transcripts, review evidence, exports and seals |

No author-to-independent data path exists. The downstream alignment judge can see
both branches only after finalization and has no return path to development.
Remote inference still requires network access through the controller; the LLM
is not running locally inside the offline worker.

## Implementation scope and validation status

The **legacy default** retains its original stage isolation, full-CSV worker
mounts, common protocols, checkpoint replay, retrospective alignment criteria,
audit records and exports. It is not silently upgraded to the stronger policy.

The **opt-in LangGraph source implementation** includes Graph A and Graph B,
role-specific fresh sessions, structured verifier outputs, bounded conditional
repair loops, frozen method settings and paper rubrics, protected development
CSV subsets, source locks, agent-free final training, one-window-at-a-time final
inference, repeated inference verification, trusted MSE/MAE evaluation, frozen-
rubric upstream alignment, SQLite checkpoints, and curated exports. Agent
contexts never receive the entire shared graph state. The first implementation
runs author and independent subgraphs sequentially; their isolation does not
depend on running them concurrently.

Graph B proposes changes only to reviewed check instructions, verifies them,
runs paired baseline/candidate transfer-validation with the same frozen
contracts, and releases accepted versions for future runs. It rejects held-out
or validation runs as proposal-training evidence. Release selection currently
uses numerical/operational acceptance rules; that is not proof of semantic
improvement. Evaluator, privilege and executable-tool changes require separate
implementation/review rather than autonomous release.

The registry deliberately enables only point forecasting. Other task families
return unsupported until independently validated adapters/evaluators and required
assets are supplied. Model-weight fine-tuning, a full cross-domain held-out
campaign, independent optimizer instrumentation, and autonomous adapter-code
generation are not implemented. Per-epoch declarations remain untrusted evidence
reviewed against execution logs. SQLite/node caching provides recovery scaffolding;
hard process termination may require Docker cleanup. Existing legacy archives
cannot be resumed as LangGraph attempts and should not be relabeled.

The LangGraph engine has host regression coverage and completed point-forecasting
runs with three shared seeds, fresh prediction replay, and alignment scoring.
The Paper 1 export includes a result recheck of its original sealed execution.
Paper 6 completed with a numerical mismatch, which the run and judge reports
record. This validation covers the recorded configurations. Recovery behavior,
other paper configurations, and cross-domain performance require their own evidence.
[Paper 1 results](papers/paper1/paper1.langgraph/committed/lg-recheck-20261130T214252Z-e076ac/RESULTS.md) · [Paper 6 results](papers/paper6/paper6.langgraph/committed/lg-paper6-20261201-updated/RESULTS.md) · [Validation history](FIXES.md)
