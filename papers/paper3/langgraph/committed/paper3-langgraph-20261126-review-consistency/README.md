# Paper3: verified LangGraph experiment

The [final graph report](results/graph-report.json) records passing numerical
comparison, trusted prediction replay and final alignment. See the
[stage summary](results/GRAPH-RESULTS.md), [protocol](protocol.json),
[generated implementation](generated-code/implementation.md), and
[provenance](provenance.json). Generated source is copied without modification.

Reproduce from the repository root:

```bash
python3 forge.py run --paper papers/paper3/paper3.pdf \
  --dataset datasets/ETTh1.csv \
  --author-repo https://github.com/sir-lab/linear-forecasting.git \
  --author-ref 9abf0db2b73ff27ebdaf8b852d9eca0fed660b71 \
  --protocol papers/paper3/langgraph/committed/paper3-langgraph-20261126-review-consistency/protocol.json \
  --orchestrator langgraph --experiment paper3.langgraph
```

Checkpoints, predictions, author checkout and raw transcripts are excluded.
Retraining is required for inference using this text-only snapshot.
Verify this export with:

```bash
python3 forge.py verify --run-dir papers/paper3/langgraph/committed/paper3-langgraph-20261126-review-consistency
```
