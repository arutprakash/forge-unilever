# LangGraph reproduction

Status: complete
Mode: controlled; phase: development
Model: None; release: langgraph-base-v1

## Independent outcomes

- Execution / protocol verification: verified
- Numerical comparison: metric_mismatch
- Alignment stage: complete
- Reference acceptance means author-code fidelity; paper-only fidelity is assessed separately.
- Method and training verifiers supply evidence, not correctness proofs.
- Epoch records are declarations checked against logs, not trusted optimizer instrumentation.
- Post-test feedback is never routed to implementation agents.

## Author reference versus paper

The reference preserves author code; these differences do not assert paper fidelity.

- OLS fitting method: The paper describes unregularized scikit-learn LinearRegression, whereas the author's OLS implementation uses Ridge with a nonzero alpha; the selected author run uses alpha 0.00001. Both use SVD. The reference preserves the author computation.

Metrics are arithmetic means over shared seeds: 42, 43, 44.

| Model | Metric | Author | Generated | Relative gap |
|---|---|---:|---:|---:|
| OLS | mse | 0.518319 | 0.550545 | 6.22% |
| OLS | mae | 0.513506 | 0.532768 | 3.75% |
