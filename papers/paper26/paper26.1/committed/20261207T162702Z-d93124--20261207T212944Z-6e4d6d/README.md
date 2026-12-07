# paper26.1 — preserved experiment

Source run: `20261207T162702Z-d93124`. Generated source is copied without modification.
See [numerical results](results/RESULTS.md), [protocol](protocol.json), and
[provenance](provenance.json). See [alignment evaluation](benchmark/RESULTS.md).

## Reproduce from the repository root

```bash
python3 forge.py run \
  --paper PATH_TO_ORIGINAL_PDF \
  --dataset PATH_TO_ORIGINAL_CSV \
  --author-repo https://github.com/showmeon/TimeEmb \
  --author-ref 9adf3fba801b34642e7191b45e08aff224b26e67 \
  --protocol papers/paper26/paper26.1/committed/20261207T162702Z-d93124--20261207T212944Z-6e4d6d/protocol.json \
  --experiment paper26.1 \
  --benchmark-suite autoreproduce
```

Use the original input files matching the SHA-256 hashes in provenance. Runtime
dependencies and image identities are recorded there; the pipeline Dockerfile
provides the pinned environment. Code entry points are documented in
`generated-code/README.md`. Paths such as `/inputs` refer to container mounts.
Checkpoints are excluded, so inference replay requires retraining or the original
ignored run archive. Exact rerun scores may vary with model generation and training.

## Verify this export

```bash
python3 forge.py verify --run-dir papers/paper26/paper26.1/committed/20261207T162702Z-d93124--20261207T212944Z-6e4d6d
```

Only small text source and reports are preserved. Original runs retain large
artifacts and raw audit traces. Benchmark alignment uses upstream evaluators on a
custom task and is not an official ReproduceBench leaderboard score. Generated
code may require license review before redistribution; no new license is assigned.
