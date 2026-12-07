# Paper10

Author Repo - https://github.com/lss-1138/SegRNN

DataSet - /Users/arut/repo/forge-unilever/datasets/ETTh1.csv

Paper - https://arxiv.org/abs/2308.11200

```bash
python3 forge.py preflight

python3 forge.py run \
  --paper papers/paper9/paper9.pdf \
  --dataset datasets/ETTh1.csv \
  --author-repo https://github.com/lss-1138/SegRNN \
  --experiment paper9.1 \
  --benchmark-suite autoreproduce
```