#!/usr/bin/env python3
"""Generate notebooks/run_in_colab.ipynb.

The notebook is built from this script rather than edited by hand so that it
stays in step with the package: the cells reference real module members, and
a rename that breaks the notebook breaks this script's output visibly rather
than leaving a stale copy of the code sitting in a JSON file.

    python scripts/build_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parent.parent / "notebooks" / "run_in_colab.ipynb"

cells: list[dict] = []


def md(text: str) -> None:
    cells.append({"cell_type": "markdown", "metadata": {},
                  "source": text.strip("\n").splitlines(keepends=True)})


def code(text: str) -> None:
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": text.strip("\n").splitlines(keepends=True)})


# ---------------------------------------------------------------- title ----
md("""
# Clinical risk prediction: discrimination, calibration and clinical utility

Comparing tree-based and neural models on recent CDC survey data (NHANES
2021–2023 and BRFSS 2023), on whether they rank patients correctly **and**
on whether their predicted probabilities mean what they say.

**CSC606 course project — final submission notebook.**

---

### What this notebook does

It runs the complete study: data preparation, the leakage-safe pipeline,
five model families, four calibration treatments, nested cross-validation,
the statistical comparisons, and every table and figure in the report.

**By default it loads the committed results rather than recomputing them.**
That is deliberate. The reported protocol is 5 folds × 10 seeds with 30
tuning candidates per fit — about 80 minutes on a fast laptop and
considerably longer on Colab's two CPU cores. Loading the committed outputs
means the numbers shown below are exactly the numbers in the report rather
than a smaller run that happens to look similar.

To recompute anything, set the flags in section 6. Every stage writes to
disk, so a disconnection costs only the stage in progress.

### How to run it

Run the cells in order. Only **one** thing needs editing: `GITHUB_REPO` in
the next cell.
""")

# ---------------------------------------------------------------- setup ----
md("""
## 1. Get the code

Set `GITHUB_REPO` to the repository URL before running anything else. If
the notebook is already sitting inside a checkout of the project, it finds
it and skips the clone.
""")

code('''
# ---------------------------------------------------------------------------
# EDIT THIS LINE: the public URL of the project repository.
GITHUB_REPO = ""      # e.g. "https://github.com/your-username/clinical-calibration.git"
# ---------------------------------------------------------------------------

import os
import pathlib
import subprocess
import sys

IN_COLAB = "google.colab" in sys.modules


def find_project_root(start: pathlib.Path) -> pathlib.Path | None:
    """Walk upwards looking for the marker files this project always has."""
    for candidate in [start, *start.parents]:
        if (candidate / "src" / "calib").is_dir() and (candidate / "Makefile").is_file():
            return candidate
    return None


root = find_project_root(pathlib.Path.cwd())

if root is None:
    target = pathlib.Path("clinical-calibration")
    if target.is_dir():
        root = target.resolve()
    elif GITHUB_REPO:
        print(f"cloning {GITHUB_REPO} ...")
        subprocess.run(["git", "clone", "--depth", "1", GITHUB_REPO, str(target)],
                       check=True)
        root = target.resolve()
    else:
        raise SystemExit(
            "No project found and GITHUB_REPO is empty.\\n"
            "Set GITHUB_REPO at the top of this cell to the repository URL, "
            "or upload the project folder and re-run."
        )

os.chdir(root)
sys.path.insert(0, str(root / "src"))
print("project root:", root)
print("contents:", sorted(p.name for p in root.iterdir() if not p.name.startswith(".")))
''')

md("""
## 2. Dependencies

Colab ships numpy, pandas, scikit-learn, scipy, matplotlib and pyarrow.
Only XGBoost and PyYAML need installing. Versions are printed so that a
result can be tied to the environment that produced it.
""")

code('''
%pip install -q xgboost PyYAML

import matplotlib, numpy, pandas, scipy, sklearn, xgboost, yaml

for module in (numpy, pandas, sklearn, scipy, matplotlib, xgboost, yaml):
    print(f"{module.__name__:12s} {getattr(module, '__version__', 'n/a')}")
print(f"{'python':12s} {sys.version.split()[0]}")
''')

# ------------------------------------------------------- implementation ----
md("""
## 3. The implementation

The code lives in `src/calib/` as an installable package rather than in
notebook cells, so that the test suite can import it and so the same code
runs here and from the command line. The cells below print the source of
each component **directly from the imported module**, so what is displayed
is what actually executes — it cannot drift out of date the way a pasted
copy would.

The five components that matter:

| Component | File | What it does |
| --- | --- | --- |
| Preprocessing | `preprocess.py` | imputation, scaling, one-hot encoding, fitted inside each fold |
| Models | `models.py` | the five families and their search spaces |
| Calibrators | `calibration.py` | Platt, isotonic and beta calibration |
| Protocol | `experiment.py` | nested cross-validation and the calibration split |
| Measures | `metrics.py` | discrimination, calibration, utility, threshold measures |
""")

code('''
import inspect

from IPython.display import Code, display

from calib import calibration as calib_mod
from calib import experiment, metrics, models, preprocess


def show(obj, note=""):
    """Print the real source of a function or class, straight from the module."""
    if note:
        print(note)
    display(Code(inspect.getsource(obj), language="python"))
''')

md("""
### 3.1 Leakage-safe preprocessing

Every step that learns from data — median imputation, standardisation,
discovering which categories exist — is inside a scikit-learn `Pipeline`.
The pipeline is fitted within each training fold, so a test fold never
influences the representation. Fitting a scaler on the full dataset before
splitting is the most common silent form of leakage in applied work;
`tests/test_leakage.py` asserts it does not happen here.
""")

code('show(preprocess.build_preprocessor)\nshow(preprocess.make_pipeline)')

md("""
### 3.2 The five model families

One reference model (logistic regression, the clinical standard), three
tree-based models of increasing capacity, and one neural model. Each
carries its own hyperparameter search space, and `role` records what it was
included to test — written before the results were seen.
""")

code('''
show(models.ModelSpec)
print("Registered models and why each is here:\\n")
for name in models.REGISTRY:
    spec = models.get(name)
    print(f"  {spec.label}")
    print(f"      {spec.role}")
    print(f"      search space: {sorted(spec.search_space) or 'none'}")
''')

md("""
### 3.3 Calibration methods

Three post-hoc methods plus `raw`, meaning no correction. Beta calibration
has no scikit-learn implementation and is built here as a logistic
regression on `[log p, −log(1−p)]`, which is the parameterisation from the
original formulation.
""")

code('''
for name in ("raw", "platt", "isotonic", "beta"):
    show(type(calib_mod.get(name)), f"### {calib_mod.LABELS.get(name, name)}")
''')

md("""
### 3.4 The protocol

Nested cross-validation. The outer loop splits into training and test; the
inner loop tunes hyperparameters by randomised search **on log loss**,
a proper scoring rule, rather than on AUROC. Within each training fold a
further slice is held out to fit the calibrators, so no calibrator ever
sees a row the base model trained on, and no model ever sees a test row.

Each base model is fitted **once** per fold and all four calibration
treatments are applied to the same predictions, so differences between
calibrators cannot come from a different base fit.
""")

code('show(experiment.run_dataset)')

md("""
### 3.5 Measures

Four threshold-free groups — discrimination, calibration, overall, clinical
utility — plus the threshold-based confusion-matrix measures.

Those last ones need a word. Accuracy, F1 and the rest require a decision
threshold to be fixed before the model is judged, so the same model earns
different verdicts at different thresholds while its probabilities have not
changed. They are reported here because the literature expects them and
because that dependence is itself one of the study's results — see RQ5.
The conclusions rest on the threshold-free measures.
""")

code('''
show(metrics.expected_calibration_error)
show(metrics.calibration_slope_intercept)
show(metrics.net_benefit)
show(metrics.threshold_metrics)
show(metrics.ece_null_distribution)
''')

# ---------------------------------------------------------------- tests ----
md("""
## 4. Tests

Run before anything else is believed. The suite checks that the metrics
return known answers on cases with a known answer, that no fold leaks, and
that the loaders handle missing codes correctly.

The metric tests use the synthetic generator, which exposes each record's
**true** event probability. Feeding the true probabilities in must produce
near-perfect calibration, and deliberately distorting them must produce a
calibration slope below 1. That is a check no real dataset can provide, and
it is why the synthetic dataset is carried through the whole study rather
than used once and discarded.
""")

code('!python -m pytest tests/ -q')

# ----------------------------------------------------------------- data ----
md("""
## 5. Data

Both datasets are public CDC releases.

**NHANES 2021–2023** — nine component files merged on the participant id.
The outcome is laboratory-confirmed: HbA1c ≥ 6.5%, the ADA diagnostic
threshold. Adults only, and participants without a measured HbA1c are
dropped rather than assumed negative.

**BRFSS 2023** — the annual landline and cellular telephone survey. The
outcome is self-reported diagnosed diabetes. Gestational diabetes and
prediabetes are dropped as ambiguous rather than folded into either class.

Variables that leak the outcome — fasting glucose, insulin, self-reported
diagnosis, and HbA1c itself — are excluded by name in
`config/datasets.yaml`, not by inspection of the results.

The prepared tables are committed, so this cell loads them. Set
`REPREPARE = True` to rebuild from cdc.gov (~200 MB; some networks block it).
""")

code('''
REPREPARE = False     # True re-downloads and rebuilds from cdc.gov

import json
import glob

if REPREPARE:
    !python scripts/01_prepare_data.py --datasets nhanes brfss synthetic

import numpy as np
import pandas as pd

pd.set_option("display.width", 170)
pd.set_option("display.max_columns", 50)

prepared = {}
for meta_path in sorted(glob.glob("data/processed/*_meta.json")):
    meta = json.loads(open(meta_path).read())
    stem = pathlib.Path(meta_path).name.removesuffix("_meta.json")
    prepared[meta["name"]] = {
        "X": pd.read_parquet(f"data/processed/{stem}_X.parquet"),
        "y": np.load(f"data/processed/{stem}_y.npy"),
        "meta": meta,
    }
    print(f"{meta['name']}: {meta['n_rows']:,} rows x {meta['n_features']} features, "
          f"{meta['n_positive']:,} positive ({100 * meta['n_positive'] / meta['n_rows']:.1f}%)")

if not prepared:
    raise SystemExit("No prepared data found. Set REPREPARE = True and re-run.")
''')

md("""
### 5.1 What is in the data

Missingness, class balance and the distribution of every variable. Both
surveys use numeric sentinel codes for "don't know" and "refused" (7/9,
77/99, 777/999 depending on the variable); these are mapped to missing per
variable during preparation, so they are not silently modelled as real
values. Reporting this table is required by the TRIPOD+AI checklist and is
also how data problems get noticed.
""")

code('''
from calib.preprocess import describe

for name, bundle in prepared.items():
    print(f"\\n{'=' * 78}\\n{name}: {bundle['meta'].get('description', '')}\\n")
    display(describe(bundle["X"], bundle["y"], bundle["meta"].get("categorical", [])))
''')

# -------------------------------------------------------------- results ----
md("""
## 6. Results

The reported protocol is `full`: 5 folds × 10 seeds = 50 fits per model per
dataset, each tuning 30 candidates over 3 inner folds. That is 750 base
fits and roughly 80 minutes on a fast laptop.

Leave both flags `False` to use the committed results, which are the ones
in the report. Set `RERUN_EXPERIMENTS = True` to recompute from scratch —
on Colab's two cores expect several hours, and note that every scikit-learn
model here is CPU-only, so a GPU runtime will not help.
""")

code('''
RERUN_EXPERIMENTS = False      # True refits everything (hours)
RERUN_ANALYSIS    = False      # True recomputes tables and figures from saved predictions
PROFILE           = "quick"    # only used when RERUN_EXPERIMENTS is True

if RERUN_EXPERIMENTS:
    !python scripts/02_run_experiments.py --profile {PROFILE}

if RERUN_EXPERIMENTS or RERUN_ANALYSIS:
    !python scripts/03_analyze.py

results = {}
for path in sorted(glob.glob("results/*.csv")):
    results[pathlib.Path(path).stem] = pd.read_csv(path)

run_meta = json.loads(open("results/run_meta.json").read())
print("profile:", run_meta.get("profile"))
print("tables :", ", ".join(sorted(results)))
''')

md("""
### 6.1 Headline table

Every configuration: five model families × four calibration treatments,
averaged over all folds and seeds. `raw` means no post-hoc correction.
""")

code('''
summary = results["summary"]
columns = ["dataset", "model", "calibrator", "roc_auc_mean", "ece_mean",
           "brier_mean", "log_loss_mean", "calibration_slope_mean"]
display(summary[[c for c in columns if c in summary.columns]].round(4))
''')

md("""
### 6.2 RQ1 — does any model beat logistic regression at ranking?

Paired on (seed, fold): every model saw identical rows in identical folds,
so the matched structure is used rather than treating the estimates as
independent. Holm correction within the family.

Read the `exceeds_practical` column alongside the p-value. With 50 paired
folds and tens of thousands of rows the signed-rank test detects
differences far smaller than anything that would change a clinical
decision, so a difference can be real and irrelevant at the same time. The
practical threshold of 0.01 AUROC was fixed before the results were seen.
""")

code('''
rq1 = results["rq1_discrimination"]
columns = ["dataset", "comparison", "mean_diff", "ci_lo", "ci_hi",
           "p_adjusted", "significant", "exceeds_practical"]
display(rq1[rq1["metric"] == "roc_auc"][
    [c for c in columns if c in rq1.columns]].round(4))
''')

md("""
### 6.3 RQ3 — does post-hoc recalibration help?

Negative differences mean the calibration method reduced expected
calibration error. Compare against RQ6 below before reading anything into
a small improvement.
""")

code('''
rq3 = results["rq3_calibration_vs_raw"]
display(rq3[rq3["metric"] == "ece"][
    ["dataset", "comparison", "mean_diff", "ci_lo", "ci_hi",
     "p_adjusted", "significant"]].round(5))
''')

md("""
### 6.4 RQ4 — the best configurations overall

Ranked by log loss, which penalises both bad ranking and bad probabilities,
unlike AUROC which ignores the second entirely.
""")

code('display(results["rq4_best"].round(4))')

md("""
### 6.5 RQ5 — threshold-based measures, and why they are not the answer

The confusion-matrix measures the rubric and the applied literature expect.
Read down the `threshold` column for a single model: accuracy rises towards
the majority-class rate while sensitivity collapses, and the model has not
changed at all between those rows — only the number it is being judged
against.

This is the concrete form of the warning against judging an imbalanced
problem by accuracy, and it is the reason the conclusions of this study
rest on measures that need no threshold.
""")

code('''
rq5 = results.get("rq5_threshold_metrics")
if rq5 is None:
    print("Not available: results/predictions.parquet was not in the repository.")
else:
    columns = ["dataset", "model", "threshold", "accuracy_mean", "sensitivity_mean",
               "specificity_mean", "precision_mean", "f1_mean", "mcc_mean",
               "predicted_positive_rate_mean"]
    display(rq5[rq5["calibrator"] == "raw"][columns].round(3))
''')

md("""
### 6.6 RQ6 — is the calibration error real?

Expected calibration error is positive even for a model whose probabilities
are exactly right: with finite data, the observed rate in a bin differs
from the bin's probability by chance alone. The size of that floor depends
on the fold size, the number of bins and the spread of the predictions, so
it cannot be quoted as a constant.

The floor below is simulated separately for each configuration by drawing
outcomes from the model's own predictions. A model inside its floor is not
detectably miscalibrated, and a difference in ECE between two such models
is not evidence of anything, whatever its p-value.
""")

code('''
rq6 = results.get("rq6_calibration_floor")
if rq6 is None:
    print("Not available: results/predictions.parquet was not in the repository.")
else:
    display(rq6[["dataset", "model", "calibrator", "n", "n_distinct",
                 "ece_observed", "ece_floor_median", "ece_floor_p95",
                 "within_floor"]].round(4))
    inside = int(rq6["within_floor"].sum())
    print(f"\\n{inside} of {len(rq6)} configurations are within the measurement "
          f"floor: their calibration error is indistinguishable from perfect "
          f"at the fold sizes used here.")
''')

md("""
### 6.7 Class imbalance

The outcome is rare: roughly 12% in NHANES and 14% in BRFSS. The usual
remedies are resampling and class weighting, and neither is used in the
main protocol. That is a choice, so it is tested rather than asserted.

`scripts/04_supplementary.py` refits every model with
`class_weight="balanced"` (`scale_pos_weight` for XGBoost) and compares it
against the unweighted model, both arms tuned identically. Read AUROC and
log loss together: re-weighting the classes does not reorder patients, so
discrimination barely moves, while the predicted risks are inflated towards
0.5 and log loss gets worse. The remedy costs the probabilities their
meaning and buys no ability to tell patients apart.

The multilayer perceptron is absent because scikit-learn's `MLPClassifier`
accepts neither `class_weight` nor sample weights, which is worth knowing
in itself.

Run `make supplementary` to regenerate.
""")

code('''
weighting = results.get("sup_class_weighting")
if weighting is None:
    print("Not available. Run: make supplementary")
else:
    pivot = (weighting
             .groupby(["dataset", "model", "weighting"], as_index=False)
             .agg(roc_auc=("roc_auc", "mean"), log_loss=("log_loss", "mean"),
                  slope=("calibration_slope", "mean"),
                  intercept=("calibration_intercept", "mean"),
                  mean_predicted=("mean_predicted", "mean"))
             .pivot_table(index=["dataset", "model"], columns="weighting",
                          values=["roc_auc", "log_loss", "slope",
                                  "intercept", "mean_predicted"]))
    display(pivot.round(4))
''')

# -------------------------------------------------------------- figures ----
md("""
## 7. Figures

Every figure in the report, in order. All are distinguishable by line style
and marker as well as colour, so they survive greyscale printing and are
readable with colour vision deficiency.

1. **Reliability diagrams** — predicted against observed, with bootstrap bands
2. **Metric comparisons** — point and interval per configuration
3. **Discrimination against calibration** — the two axes plotted against each other
4. **Decision curves** — net benefit against threshold, with treat-all and treat-none
5. **Calibration effect** — change in ECE caused by each method
6. **ROC curves** — cross-validated, pooled out-of-fold
7. **Confusion matrices** — at the default threshold and near the outcome rate
8. **Threshold sensitivity** — accuracy, sensitivity and MCC against threshold
9. **Permutation importance** — drop in log loss when a column is shuffled
10. **Learning curves** — training and validation loss against training size
""")

code('''
from IPython.display import Image

figure_paths = sorted(glob.glob("figures/*.png"))
if not figure_paths:
    print("No figures found. Run: python scripts/03_analyze.py")
for path in figure_paths:
    print("\\n" + "=" * 78)
    print(path)
    display(Image(filename=path))
''')

# ------------------------------------------------------------- findings ----
md("""
## 8. Findings

Generated from the tables above by `scripts/03_analyze.py` — every number
is computed, none is typed in. This is the text the report's results
section is built on.
""")

code('print(open("results/findings.md").read())')

md("""
## 9. Reading the output

- **AUROC** measures ranking only. A model can rank well and still be
  unusable as a probability, which is why it cannot be the only measure.
- **Expected calibration error** and the **calibration slope** measure
  whether the probabilities mean what they say. A slope below 1 means the
  predictions are too extreme. Always read ECE against the floor in RQ6.
- **Log loss** penalises bad ranking and bad probabilities together, which
  is why RQ4 ranks on it and why the hyperparameter search optimises it.
- **Net benefit** is the only measure here expressed in clinical terms:
  true positives per patient, after charging for false positives at the
  odds implied by the threshold.
- **Accuracy, F1 and MCC** depend on a threshold chosen before the model is
  judged. They are reported because they are expected, and shown across
  several thresholds so the dependence is visible.
- Confidence intervals that overlap heavily mark differences this study
  cannot resolve at this sample size. Report them as such.

### Reproducing this from a clean machine

```bash
git clone <repository>
cd clinical-calibration
make install
make test           # 64 tests
make check          # offline end-to-end run on synthetic data, ~1 minute
make data           # download and prepare NHANES and BRFSS
make run-full       # the reported protocol
make analyze        # tables and figures
make supplementary  # class weighting, importance, learning curves
```
""")

notebook = {
    "cells": cells,
    "metadata": {
        "colab": {"provenance": [], "toc_visible": True},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}

NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
NOTEBOOK.write_text(json.dumps(notebook, indent=1) + "\n")
print(f"wrote {NOTEBOOK} ({len(cells)} cells)")
