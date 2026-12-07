# KD-MOCE

**KD-Tree-seeded multi-objective counterfactual explanations for deep neural credit-scoring models**

This repository contains the pipeline code accompanying our paper. It implements **KD-MOCE**, a multi-objective counterfactual explanation framework for tabular credit-risk models, together with the model-training pipeline and the baselines used in the comparison (Single-CF / Wachter-style search, DiCE and MACE).

> **Scope of this release.** Only source code is included. The datasets, trained model checkpoints, experiment logs and result figures are **not** part of the repository. [Data](#2-data) and [Training](#3-train-the-black-box-models) explain how to recreate the inputs the code expects.

---

## Overview

Given an applicant that a credit model **rejects**, KD-MOCE searches for a small set of counterfactuals (CFs): modified applications that the model would **approve**, while staying close to the original, realistic, and consistent with domain constraints (immutable features stay fixed, actionable features may only move in a sensible direction).

The search is assembled from the following components (all under [`src/cf/kd_moce/`](src/cf/kd_moce)):

| Component | File | Role |
|---|---|---|
| KD-tree seeding | `kdtree_population.py` | Initialises the population from the nearest *approved* training applicants (in the encoded feature space). |
| AcME weights | `acme_weight.py` | Model-agnostic, batch-evaluated feature importance used to weight the objectives. |
| Plausibility (LOF) | `lof.py` | Local Outlier Factor fitted on training data; scores how much of an outlier a CF is. |
| Objectives | `objectives.py` | Validity (hinge loss), weighted proximity, Relative Impact Measure (RIM) and LOF plausibility. |
| Search problem | `problem.py` | Mixed-variable [pymoo](https://pymoo.org) problem with domain constraints (immutable / monotonic features). |
| Generator | `generator.py` | `KDMOCEGenerator`: wires everything together and runs NSGA-II. |

Evaluation (`src/cf/metric_evaluator.py`) reports Validity, Continuous Proximity, Continuous Sparsity, Categorical Sparsity and LOF-based plausibility (LOF-NR).

## Repository layout

```
src/
├── data_processing/
│   ├── preprocess.py          # CreditPreprocessor + per-dataset feature config
│   │                          #   (actionable / immutable features, monotonic "causal rules")
│   ├── domain_preprocess.py   # German Credit domain-specific preprocessing
│   └── utils.py               # data loading, stratified train/valid/test split
├── models/
│   ├── train.py               # Optuna tuning + evaluation + saving (entry point)
│   ├── tunner.py, trainer.py  # tuning / training loops
│   ├── embed_mlp.py           # MLP with categorical embeddings (model explained in the CF experiments)
│   ├── classic_mlp.py         # one-hot MLP baseline
│   ├── tree_models.py         # XGBoost, Random Forest
│   ├── loader.py              # loads saved models / configs / thresholds
│   └── model_wrapper.py       # raw-DataFrame -> probability wrapper used by CF methods
└── cf/
    ├── kd_moce/               # KD-MOCE (our method), see table above
    ├── kd_moce_explainer.py   # KD-MOCE runner on rejected test applicants
    ├── single_cf_explainer.py # Single-CF baseline
    ├── dice_explainer.py      # DiCE baseline (adapter)
    ├── mace_explainer.py      # MACE baseline (SMT-based, via a surrogate model)
    ├── mace_surrogate/        # surrogate training for MACE
    ├── metric_evaluator.py    # CF quality metrics
    ├── run_experiments.py     # multi-seed benchmark across methods
    └── analysis/              # aggregate feature-shift statistics, case-study regeneration
```

## 1. Installation

Python 3.10 or newer is recommended.

```bash
git clone <this-repository-url>
cd KD-MOCE
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

All commands below are run **from the repository root** as modules (`python -m ...`).

## 2. Data

The code supports three public credit datasets. Place one CSV per dataset in `data/` (this folder is git-ignored):

| `--dataset` | File | Label column | Source |
|---|---|---|---|
| `german_credit` | `data/german_credit.csv` | `Class` | UCI Statlog (German Credit) |
| `gmsc` | `data/gmsc.csv` | `target` | Kaggle "Give Me Some Credit" |
| `lending_club` | `data/lendingclub.csv` | `target` | Lending Club public loan data |

**Label convention (all datasets):** `1` = good / approved, `0` = bad / rejected. "Rejected applicants" in the experiments are test samples that the trained model predicts as `0`.

Splits are produced by `src.data_processing.utils.split_data` (stratified 60 / 20 / 20 train / validation / test, `random_state=42`), so results are reproducible given the same CSV.

### Expected columns

The CSVs must already be cleaned into the schemas below (column names are used by the feature configuration in `src/data_processing/preprocess.py`).

- **German Credit** (1000 rows, original 20 attributes with the UCI codes mapped to readable categories): `Status, Duration, History, Purpose, Amount, Savings, Employment, InstallmentRate, PersonalStatus, OtherDebtors, ResidenceSince, Property, Age, OtherPlans, Housing, ExistingCredits, Job, Liable, Telephone, ForeignWorker, Class`. The original UCI labels `{1: good, 2: bad}` are mapped to `{1, 0}`.
- **GMSC**: `target` plus the ten original features (`RevolvingUtilizationOfUnsecuredLines, age, NumberOfTime30-59DaysPastDueNotWorse, DebtRatio, MonthlyIncome, NumberOfOpenCreditLinesAndLoans, NumberOfTimes90DaysLate, NumberRealEstateLoansOrLines, NumberOfTime60-89DaysPastDueNotWorse, NumberOfDependents`) after cleaning. `target = 1` is the *non-delinquent* class, i.e. the inverse of the original `SeriousDlqin2yrs`.
- **Lending Club** (cleaned subset): `log_loan_amnt, term_num, emp_length, log_annual_inc, dti, revol_util, log_revol_bal, credit_hist_months, inst_to_inc_ratio, state_risk_score, home_ownership, purpose_grouped, target`.

Which features are *actionable*, *immutable* or constrained to move in one direction is defined per dataset in the `configs` dictionary of `CreditPreprocessor` (`src/data_processing/preprocess.py`). Edit it there to change the recourse constraints.

## 3. Train the black-box models

`src/models/train.py` tunes a model with Optuna, evaluates it on the test split and stores the artifacts under `outputs/<dataset>/models/`:

```bash
python -m src.models.train --dataset german_credit --model embed_mlp --n-trials 20 --verbose
python -m src.models.train --dataset gmsc          --model embed_mlp --n-trials 20
python -m src.models.train --dataset lending_club  --model embed_mlp --n-trials 20
```

`--model` is one of `embed_mlp` (default), `classic_mlp`, `xgboost`, `random_forest`. Each run writes `<model>_best.pkl`, and updates `best_configs.json` and `eval_results.json` (which also stores the tuned decision threshold) in the same folder.

**All counterfactual experiments explain the `embed_mlp` model**, so train it first for every dataset you want to use. The expected files are:

```
outputs/<dataset>/models/
├── embed_mlp_best.pkl     # state_dict of the tuned EmbedMLP
├── best_configs.json      # tuned hyper-parameters
└── eval_results.json      # test metrics + decision threshold
```

## 4. Generate and evaluate counterfactuals

### KD-MOCE (proposed method)

```bash
python -m src.cf.kd_moce_explainer --dataset german_credit --n-tests 10
```

### Baselines

```bash
python -m src.cf.single_cf_explainer --dataset german_credit --n-tests 10   # Single-CF
python -m src.cf.dice_explainer      --dataset german_credit --n-tests 10   # DiCE
```

MACE encodes the model as an SMT problem for Z3, which does not scale to the full EmbedMLP. A much smaller surrogate network is therefore distilled from the black-box model's output probabilities; train it once per dataset, then run the explainer:

```bash
python -m src.cf.mace_surrogate.train_surrogate --dataset german_credit
python -m src.cf.mace_explainer --dataset german_credit --n-tests 15 --timeout-ms 180000
```

### Multi-seed benchmark

Runs the selected framework(s) on randomly sampled rejected test applicants for several seeds (`42, 456, 789, 1012, 1314`) and prints aggregated metrics:

```bash
python -m src.cf.run_experiments --dataset german_credit --n-tests 10 --n-runs 5 --fw all
```

`--fw` accepts `single_cf`, `dice`, `kd_moce` or `all`; `--n-runs` is capped at the number of seeds (5).

### Feature-shift analysis and case studies

```bash
python -m src.cf.analysis.aggregate_feature_shift --dataset german_credit --n-customers 30
python -m src.cf.analysis.regen_case_study        --dataset german_credit
```

`aggregate_feature_shift` reports how often, and by how much, each feature is changed by KD-MOCE across rejected applicants (CSV + figures written to `outputs/figures/`).

## Minimal API example

```python
from src.data_processing.utils import load_data, split_data, get_target_col
from src.data_processing.preprocess import CreditPreprocessor
from src.models.loader import load_embed_model
from src.models.model_wrapper import EmbedMLPWrapper
from src.cf.kd_moce.generator import KDMOCEGenerator
import pandas as pd
import torch

dataset = "german_credit"
target = get_target_col(dataset)
df = load_data(dataset)
X_train, X_valid, X_test, y_train, y_valid, y_test = split_data(df, target)

pre = CreditPreprocessor(dataset_name=dataset, model_type="embedding").fit(X_train)
device = torch.device("cpu")
model = load_embed_model(dataset, device)
wrapper = EmbedMLPWrapper(model=model, preprocessor=pre, device=device)

gen = KDMOCEGenerator(wrapper, pd.concat([X_train, y_train], axis=1), target_col=target)
cfs = gen.generate(x_rejected=X_test.iloc[0], pop_size=100, n_gen=50, k_neighbors=50, num_cf=3)
```

See `src/cf/kd_moce_explainer.py` for the exact end-to-end usage (including threshold handling and selecting rejected applicants).

## Reproducibility notes

- Data split and benchmark seeds are fixed (see above). Optuna tuning and NSGA-II are stochastic; small differences across hardware and library versions are expected.
- Results depend on the trained checkpoints; retrain with the commands above rather than expecting identical numbers to the paper's tables.
- MACE relies on the Z3 solver and can be slow; use `--timeout-ms` to bound the per-sample time.

## License

Released under the Apache License 2.0; see [LICENSE](LICENSE).
