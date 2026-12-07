# Paper 8 — PatchTST

- [A Time Series is Worth 64 Words: Long-term Forecasting with Transformers](https://arxiv.org/pdf/2211.14730)
- [Author implementation](https://github.com/yuqinie98/PatchTST)
- Dataset: `datasets/ETTh1.csv`

Run from the repository root in an environment with the dependencies in
`reproduction/requirements-orchestration.txt` installed.

```sh
python forge.py run \
  --paper papers/paper8/paper8.pdf \
  --dataset datasets/ETTh1.csv \
  --author-repo https://github.com/yuqinie98/PatchTST \
  --experiment langgraph-14f5538 \
  --orchestrator langgraph \
  --execution-repairs 4
```
