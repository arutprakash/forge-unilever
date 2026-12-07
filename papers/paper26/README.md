# Paper 26 — TimeEmb

Author Repo - https://github.com/showmeon/TimeEmb

DataSet - /Users/arut/repo/forge-unilever/datasets/ETTh1.csv

Paper - https://arxiv.org/pdf/2510.00461

```bash
python3 forge.py preflight

python3 forge.py run \
  --paper papers/paper26/paper26.pdf \
  --dataset datasets/ETTh1.csv \
  --author-repo https://github.com/showmeon/TimeEmb \
  --experiment paper26.1 \
  --benchmark-suite autoreproduce
```