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

- Final forecast normalization: The paper describes the final forecast as the sum of per-scale predictions. The author implementation sums the scale outputs and then applies the finest-scale per-window denormalization, including learned affine parameters; this extra operation is not expressed in the paper equation.

Metrics are arithmetic means over shared seeds: 42, 43, 44.

| Model | Metric | Author | Generated | Relative gap |
|---|---|---:|---:|---:|
| TimeMixer | mse | 0.431778 | 0.543570 | 25.89% |
| TimeMixer | mae | 0.450230 | 0.531570 | 18.07% |
