# Alignment evaluation

upstream evaluators on custom tasks, not official ReproduceBench leaderboard

| Alignment evaluator | Score / 100 | Judge comment |
|---|---:|---|
| high | 77 | The paper-only model and training logic closely match the frozen choices; deductions reflect unverified data and execution behavior and the missing author-reference evidence, whose fidelity remains inconclusive. [Details](high.txt) |
| low | 80 | The implementations share the main FITS pipeline and controlled training setup, while frequency indexing, normalization, initialization and loss prevent equivalence; host-side evaluation and actual run behavior remain unverified. [Details](low.txt) |
| mixed | 86 | The paper-only code closely follows the frozen pipeline, dimensions and training assumptions; deductions reflect absent execution evidence and inconclusive verification of author-source preservation and discrepancy recording. [Details](mixed.txt) |
