# LangGraph reproduction

Status: complete
Mode: controlled; phase: development
Model: None; release: langgraph-base-v1

## Independent outcomes

- Execution / protocol verification: verified
- Numerical comparison: metric_mismatch
- Alignment stage: skipped
- Reference acceptance means author-code fidelity; paper-only fidelity is assessed separately.
- Method and training verifiers supply evidence, not correctness proofs.
- Epoch records are declarations checked against logs, not trusted optimizer instrumentation.
- Post-test feedback is never routed to implementation agents.

## Author reference versus paper

The reference preserves author code; these differences do not assert paper fidelity.

- Geometric attention: The paper gives a sum of softmax dot-product attention and a separately value-multiplied, reduced wedge term. The author implementation mixes dot scores and wedge magnitudes before one softmax and value multiplication; its default alpha=1 removes the dot-score contribution.
- Projection and wavelet order in Figure 1: The Figure 1 caption describes wavelet transformation followed by projection, whereas the author model projects before the wavelet transform. The construction text on the same page also specifies projection first.

Metrics are arithmetic means over shared seeds: 42, 43, 44.

| Model | Metric | Author | Generated | Relative gap |
|---|---|---:|---:|---:|
| SimpleTM | mse | 0.437308 | 0.530815 | 21.38% |
| SimpleTM | mae | 0.448607 | 0.535568 | 19.38% |
