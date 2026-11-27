# BW-BKMeans

Code and data for the paper:

> R. Margdane and Y. Bentaleb, *A Bi-Level Weighted Block K-means with Redundancy
> Regularization for Mixed Data*, Statistics, Optimization and Information Computing
> (submitted).

BW-BKMeans is a K-means-type clustering algorithm for data organized in blocks of
variables. It handles mixed data (quantitative and categorical variables) and missing
values natively, learns weights for the blocks and for the variables within each
block, and penalizes the redundancy between blocks (CRMP) directly in the objective
function.

## Installation

Python 3.10 or later.

```bash
pip install -r requirements.txt
```

## Quick start

```bash
python src/example.py
```

This runs BW-BKMeans with the frozen settings of the paper on Heart Disease and prints
`ARI = 0.404` and the block weights `[0.21 0.33 0.46]` (Tables 6 and 8 of the paper).

Basic use on your own data:

```python
from bwbkmeans import BWBKMeans, make_mixed_data

# df: pandas DataFrame
# types: dict {column name: "q" (quantitative) or "c" (categorical)}
# blocks: dict {block name: list of column names}
data = make_mixed_data(df, types, blocks)
model = BWBKMeans(K=3, seed=0, gamma1=0.5, gamma2=2.0, gamma_tau=2.0,
                  cat_scale="prior").fit(data)
labels = model.labels_
```

The paper keeps the solution with the smallest objective value over 10
initializations (seeds 0 to 9); see `src/example.py`.

## Frozen settings

| Method | Setting |
|---|---|
| BW-BKMeans | gamma1 = 0.5, gamma2 = 2, gamma_tau = 2, cat_scale = "prior", 10 initializations |
| TW-K-Means | (gamma_lambda, gamma_eta) = (0.5, 1) |
| W-K-Means | beta = 5 |
| K-Prototypes | gamma = 2 |
| AE + K-means | bottleneck size 8 |
| Rezaei-Daneshpour | Tr = 0.2 |
| W-MV-KM-L2 | automatic (authors' rule) |
| Mixture model (StepMix), K-Medoids Gower, K-Medoids Mousavi | no tuning parameter |

The settings were selected on simulated training data and, for BW-BKMeans, on eight
development datasets. The classes of the eight evaluation datasets were never used for
tuning.

## Repository structure

```
src/        source code (all scripts import each other from this folder)
data/uci/        the eight evaluation datasets (UCI Machine Learning Repository)
data/rdatasets/  development and additional datasets (see data/SOURCES.md)
results.zip all results reported in the paper (JSON files); unzip it to obtain results/
tests/      unit tests (python -m pytest tests)
```

Main source files:

| File | Content |
|---|---|
| `bwbkmeans.py` | BW-BKMeans (objective, BCD steps, MM update of the block weights, CRMP) |
| `baselines.py`, `baselines2.py` | the nine comparison methods |
| `metrics.py` | ARI, NMI, ACC, purity, Gower distance, Silhouette, Davies-Bouldin |
| `data.py`, `datasets_config.json` | loaders, variable types and block definitions of the eight evaluation datasets |
| `data_new.py` | loaders and blocks of the development and additional datasets |
| `data.py` (`simulate`), `sim2.py` | simulated data generator (families F1 to F4) |

## Reproducing the results

First unzip `results.zip` at the root of the repository; this creates the `results/`
folder. Then run the scripts **from the `results/` folder**, so that the outputs are
written next to the reference results:

```bash
unzip results.zip
cd results
```

| Paper | Command | Output |
|---|---|---|
| Hyperparameter selection, baselines (simulated training data) | `python ../src/dev_v5.py` | `dev_v5.json` |
| Hyperparameter selection, BW-BKMeans (simulated + development data) | `python ../src/dev6.py sim` and `real`, same for `dev6b.py`, `dev6c.py` | `dev6*_*.json` |
| Rejected variants (block reference proportional to size; variant (g)) | `dev6d.py`, `dev7.py` | `dev6d_*.json`, `dev7_*.json` |
| Table 6 (eight real datasets, all methods) | `BWBK_OUT=eval6_art python ../src/run_eval6.py heart,adult,dermatology,credit,hepatitis,wisconsin,horse_colic,drug "BW-BKMeans|TW-K-Means|W-K-Means|K-Prototypes|W-MV-KM-L2|K-Medoids Gower|K-Medoids Mousavi|Rezaei-Daneshpour|Mixture (StepMix)|AE + K-means"` | `eval6_art/` |
| Development and additional datasets | `python ../src/run_eval6.py <names>` | `eval6/` |
| Table 7 (simulated validation data) | `python ../src/sim_validation_bw.py` (BW-BKMeans) and `dev_v5.py` (baselines) | `v6_sim_valid.json`, `dev_v5.json` |
| Table 8 (learned weights) | stored with the BW-BKMeans results | `eval6_art/*BW-BKMeans.json` |
| Table 9 (effect of gamma2) | `python ../src/tables_sim.py 11` and `python ../src/tables_real.py g2` | `tab11_sim.json`, `tables_real/g2_*.json` |
| Table 10 (redundancy injection) | `python ../src/redinj.py heart,adult,dermatology,credit,hepatitis,wisconsin,horse_colic,drug art` | `redinj_art.json` |
| Table 11 (ablation) | `python ../src/tables_real.py abl` and `python ../src/cmp_v7.py` | `tables_real/abl_*.json`, `cmp_v7.json` |
| Table 12 (block partitions) | `python ../src/tables_real.py part` | `tables_real/part_*.json` |
| Table 13 (sensitivity) | `python ../src/tables_sim.py 12` and `python ../src/tables_real.py sens` | `tab12_sim.json`, `tables_real/sens_*.json` |
| Table 14 (missing values) | `python ../src/tables_real.py miss` | `tables_real/miss.json` |
| Table 15 (scalability) | `python ../src/tables_real.py scal` and `python ../src/tables_sim.py 14` | `tables_real/scal.json`, `tab14_sim.json` |
| Initialization study, distance correlation variant | `python ../src/annex_runs.py init` and `dcor` | `annex/` |
| All tables in LaTeX from the JSON files | `python ../src/make_tables.py` | `tables_results.tex` |

The data folders can be changed with the environment variables `BWBK_UCI_DIR` and
`BWBK_RDATA_DIR`. Some experiments take several hours; the scripts use two processes
by default.

## Data

The eight evaluation datasets come from the UCI Machine Learning Repository; the
development and additional datasets come from the Rdatasets collection. Sources and
licenses are listed in `data/SOURCES.md`. Please cite the original sources when using
these data.

## License

The code is released under the MIT License (see `LICENSE`). The datasets keep the
licenses of their original sources.

## Citation

If you use this code, please cite the paper above (see `CITATION.cff`).
