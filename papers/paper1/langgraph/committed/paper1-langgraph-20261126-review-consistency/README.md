# Paper1: verified LangGraph experiment

The [final graph report](results/graph-report.json) records passing numerical
comparison, trusted prediction replay and final alignment. See the
[stage summary](results/GRAPH-RESULTS.md), [protocol](protocol.json),
[generated implementation](generated-code/implementation.md), and
[provenance](provenance.json). Generated source is copied without modification.

Reproduce from the repository root:

```bash
python3 forge.py run --paper papers/paper1/paper1.pdf \
  --dataset datasets/ETTh1.csv \
  --author-repo https://github.com/cure-lab/LTSF-Linear.git \
  --author-ref 0c113668a3b88c4c4ee586b8c5ec3e539c4de5a6 \
  --protocol papers/paper1/langgraph/committed/paper1-langgraph-20261126-review-consistency/protocol.json \
  --orchestrator langgraph --experiment paper1.langgraph
```

Checkpoints, predictions, author checkout and raw transcripts are excluded.
Retraining is required for inference using this text-only snapshot.
Verify this export with:

```bash
python3 forge.py verify --run-dir papers/paper1/langgraph/committed/paper1-langgraph-20261126-review-consistency
```
