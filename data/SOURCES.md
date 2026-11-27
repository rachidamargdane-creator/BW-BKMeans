# Data sources

## Evaluation datasets (`data/uci/`)

All eight datasets come from the UCI Machine Learning Repository
(D. Dua and C. Graff, University of California, Irvine), distributed under the
Creative Commons Attribution 4.0 International (CC BY 4.0) license.

| Dataset | Folder / files | UCI page |
|---|---|---|
| Heart Disease (Cleveland) | `heart+disease/processed.cleveland.data` | https://archive.ics.uci.edu/dataset/45 |
| Adult | `adult/adult.data`, `adult/adult.test` | https://archive.ics.uci.edu/dataset/2 |
| Dermatology | `dermatology/dermatology.data` | https://archive.ics.uci.edu/dataset/33 |
| Credit Approval | `credit+approval/crx.data` | https://archive.ics.uci.edu/dataset/27 |
| Hepatitis | `hepatitis/hepatitis.data` | https://archive.ics.uci.edu/dataset/46 |
| Breast Cancer Wisconsin (Diagnostic) | `breast+cancer+wisconsin+diagnostic/wdbc.data` | https://archive.ics.uci.edu/dataset/17 |
| Horse Colic | `horse+colic/horse-colic.data`, `horse+colic/horse-colic.test` | https://archive.ics.uci.edu/dataset/47 |
| Drug Consumption (Quantified) | `drug+consumption+quantified/drug_consumption.data` | https://archive.ics.uci.edu/dataset/373 |

Variable types, removed variables, classes and block definitions are given in
`src/datasets_config.json`.

## Development and additional datasets (`data/rdatasets/`)

CSV files from the Rdatasets collection (V. Arel-Bundock,
https://vincentarelbundock.github.io/Rdatasets/), which redistributes datasets from R
packages; each dataset keeps the license of its original R package.

- Development datasets (used for hyperparameter selection): Arrests, birthwt, crabs,
  CreditCard, heartdisease, hypothyroid, mlc_churn, penguins.
- Additional datasets (never used for tuning): attrition, Chile, credit_data, german,
  HMDA, lending_club, OJ, wa_churn.

`data/hypothyroid.arff`: Thyroid Disease data (Garavan Institute, J. R. Quinlan, 1987),
also available from the UCI Machine Learning Repository.

Block definitions, classes and removed variables are given in `src/data_new.py`.
