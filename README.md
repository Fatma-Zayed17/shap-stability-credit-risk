# Stability of SHAP Explanations in Credit-Risk Models

Code, results and paper for the study **"Stability of SHAP Explanations in Credit-Risk Models Across Seeds, Data Splits and Time"** by **Fatma Zayed** and **Dr. Ibrahim Selim** (Faculty of Computers and Artificial Intelligence, University of Sadat City).

The paper is in [`paper/Fatma_Zayed_SHAP_stability_credit_risk.pdf`](paper/Fatma_Zayed_SHAP_stability_credit_risk.pdf).

## What the study asks

Credit-risk models decide who gets a loan, and SHAP is the usual way to explain them: each feature is ranked by its mean absolute attribution. That ranking is treated as a fact about the model, but it is computed from a model that was trained with a particular random seed, on a particular train/test split, on data from a particular period. This study measures how much the ranking moves when only those things change, for XGBoost and LightGBM on three public credit datasets plus a synthetic control.

The four research questions, as implemented in `attribution_stability.py`:

- **RQ1, seed-level stability.** Same data, same split, only the model's random seed changes. How similar are the resulting SHAP importance rankings?
- **RQ2, correlated features.** Do features that are strongly correlated with other features have less stable ranks than features that are not?
- **RQ3, time-level stability.** Retrain on different periods and compare the rankings. For Lending Club the periods are real issue years (2009-2015); for the other datasets they are "pseudo-time" chunks of rows, a control that has no real drift and therefore isolates sample-size noise.
- **RQ4, accuracy vs stability.** Sweep model complexity, then relate AUC to rank stability. Is a more accurate model also a more stable one?

Stability is measured three ways, pairwise across runs: mean Spearman correlation of the importance vectors, top-3 Jaccard overlap of the top features, and top-1 agreement.

## Datasets

| Dataset | Rows used | Features | Default rate | Period |
|---|---|---|---|---|
| German Credit | 1,000 | 20 | 30.0% | split-varied, pseudo-time |
| Give Me Some Credit (GMSC) | 150,000 | 10 | 6.7% | split-varied, pseudo-time |
| Lending Club | 116,252 | 22 | 16.6% | real issue years 2009-2015 |
| Synthetic demo | 6,000 | 7 | 9.5% | pseudo-time |

**German Credit** (Statlog) is fetched by the script itself from OpenML, dataset `credit-g` version 1, with a fallback to the UCI archive copy. No manual download.

**Give Me Some Credit** is the Kaggle competition dataset: <https://www.kaggle.com/competitions/GiveMeSomeCredit/data>. Download `cs-training.csv` and pass it with `--path`. The competition's test file (`cs-test.csv`) is not needed.

**Lending Club** is the Kaggle "All Lending Club loan data" dataset: <https://www.kaggle.com/datasets/wordsforthewise/lending-club>. Download `accepted_2007_to_2018Q4.csv` (the gzipped file works too, after decompression) and pass it with `--path`. The script reads only the columns it needs, keeps loans marked Fully Paid, Charged Off or Default, and caps each issue year at 20,000 loans by random sample.

The synthetic demo is generated inside the script (correlated features, missing values, a logistic default process) and needs no data files. It is a smoke test, not a result to cite.

The raw data files are not redistributed here: they are large and the Kaggle ones carry their own terms. They are excluded by `.gitignore`. Put them wherever you like and point `--path` at them.

## Install and run

Python 3.9 or newer.

```bash
pip install -r requirements.txt
```

The command lines below are the ones in the script's own docstring:

```bash
python attribution_stability.py --data demo --seeds 3
python attribution_stability.py --data german --seeds 30
python attribution_stability.py --data givemecredit --path cs-training.csv --seeds 30
python attribution_stability.py --data lendingclub --path accepted_2007_to_2018Q4.csv --seeds 30
```

Output goes to `results/<dataset>/` by default. Useful flags:

- `--vary-split` changes the train/test split along with the seed (RQ1's second half, and what the `results_vs/` runs do).
- `--outdir results_vs` writes to a separate tree.
- `--seeds`, `--grid-seeds`, `--temporal-seeds`, `--n-shap` set the run counts and how many test rows are used for SHAP.
- `--year-min`, `--year-max`, `--max-per-year` control the Lending Club time window.
- `--skip-grid` skips the accuracy/stability sweep (RQ4).

The reported runs used these settings (each folder's `run_info.json` records the exact configuration):

```bash
python attribution_stability.py --data demo --seeds 10
python attribution_stability.py --data givemecredit --path cs-training.csv --seeds 10
python attribution_stability.py --data lendingclub --path accepted_2007_to_2018Q4.csv --seeds 10
python attribution_stability.py --data german --seeds 30 --vary-split --outdir results_vs
python attribution_stability.py --data givemecredit --path cs-training.csv --seeds 10 --vary-split --outdir results_vs
```

Runs were made with shap 0.54.1, xgboost 3.4.1 and lightgbm 4.6.0. SHAP values and floating-point reductions can shift slightly between library versions, so a rerun may differ in the last digits.

## What is in `results/`

```
results/demo/            synthetic smoke test, 6,000 rows
results/givemecredit/    Give Me Some Credit, 150,000 rows, seed only
results/lendingclub/     Lending Club, 116,252 loans, real issue years
results_vs/german/       German Credit, 30 seeds, split varied
results_vs/givemecredit/ Give Me Some Credit, split varied
```

Every folder holds the same set of files, written by one run:

- `summary.txt` - the headline numbers for that run, one line per research question and model.
- `run_info.json` - the exact configuration (data, path, seeds, row and feature counts, library versions, output directory).
- `seed_stability_summary.csv` - RQ1: mean, minimum and spread of the pairwise Spearman correlation, top-3 Jaccard and top-1 agreement, per model.
- `seed_importance_xgb.csv`, `seed_importance_lgbm.csv` - the full importance matrix, one row per seed.
- `feature_instability_xgb.csv`, `feature_instability_lgbm.csv` - per-feature mean importance, standard deviation, coefficient of variation and rank spread across seeds.
- `feature_correlation_matrix.csv` - the feature-feature correlation matrix used by RQ2.
- `correlation_vs_instability.csv` - RQ2: each feature's maximum absolute correlation against its rank spread and coefficient of variation.
- `temporal_importance.csv` - RQ3: importance per period.
- `temporal_summary.csv` - RQ3: seed-only baseline, between-period and consecutive-period Spearman, and the minimum.
- `temporal_auc.csv` - AUC of the per-period models.
- `temporal_spearman_matrix_xgb.csv`, `temporal_spearman_matrix_lgbm.csv` - RQ3: the full period-by-period Spearman matrix.
- `accuracy_vs_stability.csv` - RQ4: every complexity configuration with its AUC and rank stability.
- `fig1_seed_importance_boxplot.png` - importance distribution per feature across seeds.
- `fig2_corr_vs_instability_xgb.png`, `fig2_corr_vs_instability_lgbm.png` - correlation against instability, per feature.
- `fig3_temporal_stability.png` - the period-by-period stability matrix.
- `fig4_accuracy_vs_stability.png` - AUC against stability across configurations.

## Headline findings

Numbers below are from the paper; the per-run `summary.txt` files in `results/` carry the same figures.

- **Seeds barely matter on real data.** Changing only the random seed leaves the SHAP ranking almost unchanged: mean Spearman 0.977-0.994 across German Credit, Give Me Some Credit and Lending Club.
- **Splits matter more, especially on small data.** When the train/test split changes along with the seed, mean stability falls to 0.893-0.908 on German Credit, whose 1,000 rows leave few training examples. On the much larger Give Me Some Credit it stays at 0.981. A seed-only experiment therefore overstates how reliable an explanation is on small data.
- **Time moves the ranking a lot.** On Lending Club, the mean between-year Spearman is 0.62 for XGBoost (0.63 for LightGBM) against a seed-only baseline of 0.98. Two large, adjacent-enough years, 2012 and 2015 with 20,000 loans each, agree at only 0.71.
- **The pseudo-time control holds.** On Give Me Some Credit, where the "periods" are arbitrary chunks with no real drift, between-period stability stays at 0.91. The drop on Lending Club is drift, not noise from smaller per-period samples.
- **Correlated features fluctuate more but do not change rank more.** Features with a strong correlation partner show a larger coefficient of variation of importance, but not a larger change in rank. Rank stability is the more forgiving view.
- **Accuracy is not a proxy for stability.** Across complexity configurations the relation between AUC and rank stability is inconsistent, from -0.71 on German Credit with split variation to 0.86 on the synthetic demo.

The practical conclusion in the paper: report credit-model explanations with split-level and time-level uncertainty, not seed-level alone, and read them mainly through their top features.

## Explainer video

A 90-second music-only summary of the paper in Egyptian Arabic, with English on-screen text. Watch it directly at https://fatma-zayed17.github.io/shap-explainer-720p.mp4: it plays in the browser from the portfolio site, not inside GitHub. The same film also sits in the repo in two downloadable copies: [video/SHAP_stability_explainer_720p.mp4](video/SHAP_stability_explainer_720p.mp4), a 2.9 MB 720p version, and the full-resolution 1080p original at [video/SHAP_stability_explainer.mp4](video/SHAP_stability_explainer.mp4).

## Repository layout

```
attribution_stability.py   the experiment script, as run
requirements.txt           dependencies
paper/                     the paper (PDF)
video/                     the 90-second explainer video (720p copy and 1080p original)
results/                   seed-only and pseudo-time runs
results_vs/                split-varied runs
```

## Authors

- **Fatma Zayed** - M.Sc. Program in Computer Science (Artificial Intelligence), Faculty of Computers and Artificial Intelligence, University of Sadat City, Egypt.
- **Dr. Ibrahim Selim** - Faculty of Computers and Artificial Intelligence, University of Sadat City, Egypt.

Course research paper, Scientific Writing in English, 2026-2027. Unpublished.
