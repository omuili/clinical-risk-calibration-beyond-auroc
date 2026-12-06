# Comparing Tree-Based and Neural Models for Clinical Risk Prediction

**Discrimination and calibration, before and after post-hoc recalibration.**

CSC606 course project · Olanrewaju Muili · School of Computing Sciences and
Computer Engineering, The University of Southern Mississippi

---

## What this does

Most published comparisons of machine learning against logistic regression for
clinical prediction report only discrimination, usually AUROC. A systematic
review found calibration unaddressed in 56 of 71 such studies. But calibration
is the property a clinician needs: a treatment threshold is stated as a
probability, so a predicted risk of 0.8 has to mean roughly an 80% chance.

This project compares five model families on recent CDC clinical data and
scores each on discrimination **and** calibration, before and after three
post-hoc calibration methods, under one shared protocol.

| | |
| --- | --- |
| **Datasets** | NHANES August 2021–August 2023 (lab-confirmed outcome), BRFSS 2023 (self-reported outcome) |
| **Models** | logistic regression, decision tree, random forest, gradient boosting (XGBoost), multilayer perceptron |
| **Calibration** | none, Platt scaling, isotonic regression, beta calibration |
| **Protocol** | stratified 5-fold CV × 10 seeds, nested hyperparameter tuning on log loss |
| **Measures** | AUROC, AUPRC, ECE, Brier, calibration slope and intercept, log loss, net benefit |

That gives 5 × 4 × 2 = 40 configurations, each with 50 paired estimates.

---

## Quick start

```bash
pip install -r requirements.txt

# Check everything works, offline, in about a minute
python scripts/01_prepare_data.py --datasets synthetic
python scripts/02_run_experiments.py --profile quick
python scripts/03_analyze.py
```

Then the real thing:

```bash
# Downloads ~200 MB from cdc.gov the first time, then caches it
python scripts/01_prepare_data.py --datasets nhanes brfss
python scripts/02_run_experiments.py --profile full
python scripts/03_analyze.py
```

Run the tests first if you want to see the leakage assertions pass:

```bash
python -m pytest tests/ -v
```

---

## The four stages

**`01_prepare_data.py`** downloads the CDC files, merges the NHANES components
on participant id, derives the outcomes, applies inclusion criteria and writes
processed tables plus a per-variable missingness report.

**`02_run_experiments.py`** runs the cross-validation. For each fold it splits
the training part again into a tuning part and a calibration part, tunes
hyperparameters by randomized search, fits the model, then applies all four
calibration maps to the *same* predictions. Saves per-fold metrics, the chosen
hyperparameters, and the individual predictions.

**`03_analyze.py`** computes paired Wilcoxon tests with Holm correction,
writes one table per research question, produces the figures, and writes
`results/findings.md` summarising what was found. It also simulates the
expected-calibration-error floor (RQ6) and the confusion-matrix measures
across thresholds (RQ5), both from the saved predictions.

Nothing in stage 3 refits a model, so you can change a metric or a figure and
re-run it in seconds.

**`04_supplementary.py`** is separate precisely because it *does* refit:
balanced class weighting against no weighting, permutation importance, and
learning curves. It runs a reduced protocol (the `supplementary` profile) and
its results are read qualitatively, so do not present them beside the main
tables as though they came from the same number of folds.

---

## Profiles

| | `smoke` | `quick` | `full` | `supplementary` |
| --- | --- | --- | --- | --- |
| Folds x seeds | 3 x 1 | 3 x 1 | 5 x 10 | 3 x 1 |
| Tuning candidates | none | 5 | 30 | 5 |
| Rows per dataset | 1,500 | 3,000 | all | 15,000 |
| Runtime | seconds | ~1 min | ~80 min | ~10 min |

Use `smoke` or `quick` to check the pipeline, `full` for anything you report.
`supplementary` belongs to stage 4 only. Edit `config/experiment.yaml` to
change any of them.

Every model here is CPU-only: four of the five come from scikit-learn, which
has no GPU support, and XGBoost is not configured to use one. A GPU runtime
will not make any of this faster.

---

## Research questions

**RQ1** Under identical folds and preprocessing, how do the four machine
learning families compare with logistic regression on AUROC and AUPRC? Recent
benchmarks disagree about whether deep learning has overtaken tree ensembles
on tabular data, so the answer is not assumed.

**RQ2** Which families are well calibrated without correction? Recent work
reports random forests as relatively well calibrated and boosted trees as
distorted.

**RQ3** Does recalibration help? A 2026 study of 21 classifiers found that
Platt scaling and isotonic regression can *worsen* proper scores for strong
tabular models. This tests that on clinical data.

**RQ4** Which model and calibration pairing is best overall, and does the
answer agree across the two datasets?

---

## Design decisions worth knowing

**Tuning on log loss, not AUC.** Log loss is a proper scoring rule, so it
rewards calibrated probabilities as well as correct ranking. Selecting on AUC
can prefer a model that ranks well and is badly calibrated, which would
confound the question being asked. The sensitivity analysis is one flag:
`--tuning-metric roc_auc`.

**One base fit per fold, four calibration maps.** All four calibrators are
applied to the same predictions, so the comparison between them is exactly
paired. `tests/test_pipeline.py` asserts that AUROC is identical between raw
and Platt for every fold, which would fail if the model were refitted.

**Equal-frequency bins for ECE.** With a rare outcome, equal-width bins leave
the upper bins nearly empty and the estimate becomes noise. A test confirms
quantile bins give better-populated bins than uniform ones.

**No accuracy, no F1.** Current guidance classifies both as improper for
clinically relevant decision thresholds, so they are not computed anywhere.

**Preprocessing inside every fold.** Imputation, scaling and one-hot category
discovery all learn from data, so they are fitted per fold.
`tests/test_leakage.py` asserts the learned statistics match the training fold
and that corrupting the test rows changes nothing.

---

## If a download fails

NHANES and BRFSS variable names change between cycles. Every variable the
loaders use is listed in `config/datasets.yaml`, so a rename is a config edit,
not a code change. The loaders log exactly which variables were missing and
point at the CDC codebook.

A `403` or a connection error usually means the network blocks `cdc.gov` —
some campus and sandboxed networks do. Google Colab works, and so does a
normal home connection. `--datasets synthetic` exercises the whole pipeline
with no network at all.

---

## Layout

```
config/
  datasets.yaml        variable specs for NHANES and BRFSS -- edit this, not the code
  experiment.yaml      protocol profiles, models, calibrators, metrics
src/calib/
  data/                loaders: nhanes.py, brfss.py, synthetic.py, download.py
  preprocess.py        leakage-safe pipelines
  models.py            the five families and their search spaces
  calibration.py       raw, Platt, isotonic, beta
  metrics.py           discrimination, calibration, clinical utility
  experiment.py        the cross-validation protocol
  analysis.py          paired tests, Holm correction, summary tables
  figures.py           every reported figure
scripts/               01_prepare_data, 02_run_experiments, 03_analyze,
                       04_supplementary, build_notebook
notebooks/             run_in_colab.ipynb
tests/                 test_leakage, test_metrics, test_pipeline
```

---

## Outputs

```
data/processed/   *_X.parquet, *_y.npy, *_meta.json, *_variables.csv
results/          fold_metrics.csv, tuning.csv, predictions.parquet,
                  summary.csv, rq1..rq6 tables, sup_* tables,
                  findings.md, run_meta.json
figures/          reliability diagrams, metric comparisons,
                  discrimination vs calibration, decision curves,
                  calibration effect, ROC curves, confusion matrices,
                  threshold sensitivity, permutation importance,
                  learning curves
```

`results/run_meta.json` records the protocol, library versions and timings, so
a result can be traced back to the exact configuration that produced it.

---

## Data sources

- NHANES, CDC/NCHS. August 2021–August 2023 cycle. Public domain.
- BRFSS, CDC. 2023 annual data. Public domain.

Neither requires registration or credentialed access. Both are de-identified
survey data released for public use.
