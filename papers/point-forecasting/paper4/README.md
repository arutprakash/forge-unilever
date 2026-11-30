# Paper 4 — TimeBase

Author Repo - https://github.com/hqh0728/TimeBase.git

DataSet - /Users/arut/repo/forge-unilever/datasets/ETTh1.csv

Paper - https://proceedings.mlr.press/v267/huang25az.html

```bash
python3 forge.py run \
  --paper papers/point-forecasting/paper4/paper4.pdf \
  --dataset datasets/ETTh1.csv \
  --author-repo https://github.com/hqh0728/TimeBase.git \
  --experiment paper4.1 \
  --protocol papers/point-forecasting/paper4/paper4.1/protocol.json \
  --benchmark-suite autoreproduce
```
