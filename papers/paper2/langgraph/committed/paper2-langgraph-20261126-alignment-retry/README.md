# Paper2: verified LangGraph experiment

The [final graph report](results/graph-report.json) records passing numerical
comparison, trusted prediction replay and final alignment. See the
[stage summary](results/GRAPH-RESULTS.md), [protocol](protocol.json),
[generated implementation](generated-code/implementation.md), and
[provenance](provenance.json). Generated source is copied without modification.

The source run finished training and replay but its final reviewer failed at
model capacity. The final report is from an audited review-only continuation
using the same sealed source and protocol. The original partial report is
preserved in `results/source-graph-report.json`; the continuation script and
provenance are included. No training or numerical evaluation was repeated for
the continuation.

Reproduce from the repository root:

```bash
python3 forge.py run --paper papers/paper2/paper2.pdf \
  --dataset datasets/ETTh1.csv \
  --author-repo https://github.com/VEWOXIC/FITS.git \
  --author-ref d040bb015b6299da26d879b90dd19c80fb72c160 \
  --protocol papers/paper2/langgraph/committed/paper2-langgraph-20261126-alignment-retry/protocol.json \
  --orchestrator langgraph --experiment paper2.langgraph
```

Checkpoints, predictions, author checkout and raw transcripts are excluded.
Retraining is required for inference using this text-only snapshot.
Verify this export with:

```bash
python3 forge.py verify --run-dir papers/paper2/langgraph/committed/paper2-langgraph-20261126-alignment-retry
```
