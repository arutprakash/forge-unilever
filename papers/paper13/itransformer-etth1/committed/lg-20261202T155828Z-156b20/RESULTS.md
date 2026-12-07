# LangGraph reproduction

Status: complete
Mode: controlled; phase: development
Model: None; release: langgraph-base-v1

## Independent outcomes

- Execution / protocol verification: verified
- Numerical comparison: numerical_match
- Alignment stage: skipped
- Reference acceptance means author-code fidelity; paper-only fidelity is assessed separately.
- Method and training verifiers supply evidence, not correctness proofs.
- Epoch records are declarations checked against logs, not trusted optimizer instrumentation.
- Post-test feedback is never routed to implementation agents.

## Author reference versus paper

The reference preserves author code; these differences do not assert paper fidelity.

- Final encoder normalization: The author encoder applies an additional LayerNorm after the last block and before projection; Algorithm 1 projects the final block output directly. The adaptation preserves the author operation.

Metrics are arithmetic means over shared seeds: 42, 43, 44.

| Model | Metric | Author | Generated | Relative gap |
|---|---|---:|---:|---:|
| iTransformer | mse | 0.447735 | 0.446517 | -0.27% |
| iTransformer | mae | 0.455122 | 0.454235 | -0.19% |
