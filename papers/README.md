# Papers grouped by task and dataset

All groups can use **ETTh1 as underlying data**, with different task adapters.
Only `datasets/ETTh1.csv` is currently provided. Shared data does not imply a
shared evaluation protocol or comparability with published results.

| Cluster | Papers | Shared dataset/setup | Evaluation |
|---|---|---|---|
| [Point forecasting](point-forecasting/) | **25** — 1–16, 19–27 | ETTh1; freeze forecasting splits, lookback, horizon and preprocessing | MSE, MAE |
| [Exogenous forecasting](exogenous-forecasting/) | **2** — 17: TimeXer; 18: CrossLinear | ETTh1; explicit target such as OT, other channels as covariates; define future covariate availability | Target-only MSE, MAE |
| [Conformal prediction](conformal-prediction/) | **1** — 28: ECI | ETTh1 custom adaptation; chosen target, base forecaster and calibration split | Coverage, interval width |
| [Probabilistic forecasting](probabilistic-forecasting/) | **1** — 29: K2VAE | ETTh1; required preprocessing and forecast samples | CRPS, NMAE |
| [Imputation](imputation/) | **1** — 30: PSW-I | ETTh1; reproducible missing-value masks | MSE, MAE on masked entries only |
| **Total** | **30** | | |

The current runtime evaluates point forecasts only. Exogenous target selection,
conformal calibration, probabilistic scoring and imputation masks need additional
pipeline support. ECI on ETTh1 is an adaptation, not its workbook Amazon-stock
reference. GPT4TS also needs pretrained weights/dependencies. Each paper README
contains a run attempt or a clearly marked planning-only command.

## Paper index

| Paper | Method | Folder | Command |
|---|---|---|---|
| 1 | DLinear/NLinear | [point-forecasting/paper1](point-forecasting/paper1/README.md) | `run` |
| 2 | FITS | [point-forecasting/paper2](point-forecasting/paper2/README.md) | `run` |
| 3 | OLS-Linear | [point-forecasting/paper3](point-forecasting/paper3/README.md) | `run` |
| 4 | TimeBase | [point-forecasting/paper4](point-forecasting/paper4/README.md) | `run` |
| 5 | FEDformer | [point-forecasting/paper5](point-forecasting/paper5/README.md) | `run` |
| 6 | CrossGNN | [point-forecasting/paper6](point-forecasting/paper6/README.md) | `run` |
| 7 | GPT4TS (OFA) | [point-forecasting/paper7](point-forecasting/paper7/README.md) | `plan` |
| 8 | PatchTST | [point-forecasting/paper8](point-forecasting/paper8/README.md) | `run` |
| 9 | SegRNN | [point-forecasting/paper9](point-forecasting/paper9/README.md) | `run` |
| 10 | TimesNet | [point-forecasting/paper10](point-forecasting/paper10/README.md) | `run` |
| 11 | Pathformer | [point-forecasting/paper11](point-forecasting/paper11/README.md) | `run` |
| 12 | TimeMixer | [point-forecasting/paper12](point-forecasting/paper12/README.md) | `run` |
| 13 | iTransformer | [point-forecasting/paper13](point-forecasting/paper13/README.md) | `run` |
| 14 | SimpleTM | [point-forecasting/paper14](point-forecasting/paper14/README.md) | `run` |
| 15 | TimeKAN | [point-forecasting/paper15](point-forecasting/paper15/README.md) | `run` |
| 16 | PhaseFormer | [point-forecasting/paper16](point-forecasting/paper16/README.md) | `run` |
| 17 | TimeXer | [exogenous-forecasting/paper17](exogenous-forecasting/paper17/README.md) | `plan` |
| 18 | CrossLinear | [exogenous-forecasting/paper18](exogenous-forecasting/paper18/README.md) | `plan` |
| 19 | RevIN | [point-forecasting/paper19](point-forecasting/paper19/README.md) | `run` |
| 20 | CI-vs-CD (PRReg) | [point-forecasting/paper20](point-forecasting/paper20/README.md) | `run` |
| 21 | DDN | [point-forecasting/paper21](point-forecasting/paper21/README.md) | `run` |
| 22 | Amplifier | [point-forecasting/paper22](point-forecasting/paper22/README.md) | `run` |
| 23 | FreDF | [point-forecasting/paper23](point-forecasting/paper23/README.md) | `run` |
| 24 | PS-Loss | [point-forecasting/paper24](point-forecasting/paper24/README.md) | `run` |
| 25 | RAFT | [point-forecasting/paper25](point-forecasting/paper25/README.md) | `run` |
| 26 | TimeEmb | [point-forecasting/paper26](point-forecasting/paper26/README.md) | `run` |
| 27 | TS2Vec | [point-forecasting/paper27](point-forecasting/paper27/README.md) | `run` |
| 28 | ECI | [conformal-prediction/paper28](conformal-prediction/paper28/README.md) | `plan` |
| 29 | K2VAE | [probabilistic-forecasting/paper29](probabilistic-forecasting/paper29/README.md) | `plan` |
| 30 | PSW-I | [imputation/paper30](imputation/paper30/README.md) | `plan` |

## Relocated archives

Paper numbers and existing experiments are preserved. Run, evaluation and curated
export contents were moved unchanged to preserve audit seals. Historical absolute
paths inside those archives describe their original locations; use the current
paper README commands for new runs. Seals still verify at the new locations.

[Mapping and PDF hashes](catalog.json) · [Pipeline documentation](../reproduction/README.md)
