# Paper 20 — CI-vs-CD (PRReg)

Author Repo - https://github.com/hanlu-nju/channel_independent_MTSF.git

DataSet - /Users/arut/repo/forge-unilever/datasets/ETTh1.csv

Paper - https://arxiv.org/abs/2304.05206

```bash
python3 forge.py run \
  --paper papers/point-forecasting/paper20/paper20.pdf \
  --dataset datasets/ETTh1.csv \
  --author-repo https://github.com/hanlu-nju/channel_independent_MTSF.git \
  --experiment paper20.1 \
  --benchmark-suite autoreproduce
```
