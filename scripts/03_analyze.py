#!/usr/bin/env python3
"""Stage 3: statistics, tables and figures.

    python scripts/03_analyze.py

Reads ``results/fold_metrics.csv`` and ``results/predictions.parquet`` and writes:

    results/summary.csv                mean and 95% interval per configuration
    results/rq1_discrimination.csv     each model against logistic regression
    results/rq2_raw_calibration.csv    uncalibrated calibration by model
    results/rq3_calibration_vs_raw.csv each calibrator against no calibration
    results/rq3b_between_calibrators.csv  calibrators against each other
    results/rq4_best.csv               best configurations by log loss
    results/findings.md                a readable summary of what was found
    figures/*.png                      the five reported figures

Nothing here refits a model: the analysis works from saved per-fold metrics and
saved predictions, so it runs in seconds and can be re-run after changing a
metric or a figure.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from calib import PROJECT_ROOT, load_config, setup_logging  # noqa: E402
from calib import analysis, figures  # noqa: E402
from calib import calibration as calib_mod  # noqa: E402
from calib import models as models_mod  # noqa: E402

LOGGER = logging.getLogger("analyze")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--figures-dir", default="figures")
    parser.add_argument("--config", default="config/experiment.yaml")
    parser.add_argument("--no-figures", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    setup_logging()
    config = load_config(args.config)
    alpha = config.get("analysis", {}).get("alpha", 0.05)

    results_dir = Path(args.results_dir)
    figures_dir = Path(args.figures_dir)
    if not results_dir.is_absolute():
        results_dir = PROJECT_ROOT / results_dir
    if not figures_dir.is_absolute():
        figures_dir = PROJECT_ROOT / figures_dir
    figures_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = results_dir / "fold_metrics.csv"
    if not metrics_path.exists():
        LOGGER.error("%s not found. Run scripts/02_run_experiments.py first.",
                     metrics_path)
        return 1
    results = pd.read_csv(metrics_path)
    LOGGER.info("loaded %d fold-level estimates", len(results))

    # Predictions are needed by RQ5 and RQ6 as well as by the figures, so
    # they are loaded once here rather than again inside make_figures.
    predictions_path = results_dir / "predictions.parquet"
    predictions = None
    if predictions_path.exists():
        predictions = pd.read_parquet(predictions_path)
        LOGGER.info("loaded %d saved predictions", len(predictions))
    else:
        LOGGER.warning("no predictions file; threshold metrics, the "
                       "calibration floor, reliability diagrams, ROC curves "
                       "and decision curves will all be skipped")

    metrics_cfg = config.get("metrics", {})
    tables = analysis.run_all(
        results, alpha=alpha, predictions=predictions,
        thresholds=metrics_cfg.get("classification_thresholds"),
        n_bins=metrics_cfg.get("ece_bins", 10),
        strategy=metrics_cfg.get("ece_strategy", "quantile"),
        floor_sims=metrics_cfg.get("floor_simulations", 200),
    )
    for name, table in tables.items():
        if table.empty:
            continue
        path = results_dir / f"{name}.csv"
        table.to_csv(path, index=False)
        LOGGER.info("wrote %s (%d rows)", path.name, len(table))

    report = write_findings(results, tables, results_dir / "findings.md", alpha)
    LOGGER.info("wrote %s", report.name)

    if not args.no_figures:
        make_figures(results, tables, predictions, figures_dir, config)

    print()
    print((results_dir / "findings.md").read_text())
    return 0


def make_figures(results: pd.DataFrame, tables: dict[str, pd.DataFrame],
                 predictions: pd.DataFrame | None, figures_dir: Path,
                 config: dict) -> None:
    summary = tables["summary"]
    metrics_cfg = config.get("metrics", {})
    n_bins = metrics_cfg.get("ece_bins", 10)
    strategy = metrics_cfg.get("ece_strategy", "quantile")

    try:
        figures.discrimination_vs_calibration(
            summary, figures_dir / "fig3_discrimination_vs_calibration.png")
    except Exception as exc:
        LOGGER.warning("figure 3 failed: %s", exc)

    for metric, filename in (("ece", "fig2a_ece.png"),
                             ("roc_auc", "fig2b_roc_auc.png"),
                             ("calibration_slope", "fig2c_calibration_slope.png")):
        for dataset in summary["dataset"].unique():
            try:
                figures.metric_comparison(
                    summary, metric,
                    figures_dir / f"{dataset}_{filename}", dataset=dataset)
            except Exception as exc:
                LOGGER.warning("figure %s for %s failed: %s", metric, dataset, exc)

    try:
        figures.calibration_effect(results, figures_dir / "fig5_calibration_effect.png")
    except Exception as exc:
        LOGGER.warning("figure 5 failed: %s", exc)

    if predictions is not None:
        bootstrap = config.get("profiles", {}).get("full", {}).get("bootstrap_n", 500)
        for dataset in predictions["dataset"].unique():
            try:
                figures.reliability_grid(
                    predictions, figures_dir / f"{dataset}_fig1_reliability.png",
                    dataset=dataset, n_bins=n_bins, strategy=strategy,
                    n_boot=min(bootstrap, 500))
            except Exception as exc:
                LOGGER.warning("reliability grid for %s failed: %s", dataset, exc)
            try:
                figures.decision_curves(
                    predictions, figures_dir / f"{dataset}_fig4_decision_curves.png",
                    dataset=dataset, calibrator="raw")
            except Exception as exc:
                LOGGER.warning("decision curves for %s failed: %s", dataset, exc)

            # Figures the course rubric names explicitly: ROC curves and
            # confusion matrices. Both are threshold or ranking summaries
            # that the study's primary measures deliberately avoid, so they
            # are reported alongside the argument for avoiding them.
            try:
                figures.roc_curves(
                    predictions, figures_dir / f"{dataset}_fig6_roc.png",
                    dataset=dataset)
            except Exception as exc:
                LOGGER.warning("ROC curves for %s failed: %s", dataset, exc)

            prevalence = float(
                predictions.loc[predictions["dataset"] == dataset, "y_true"].mean())
            for threshold in (0.50, round(prevalence, 2)):
                if not 0 < threshold < 1:
                    continue
                tag = f"{threshold:.2f}".replace(".", "")
                try:
                    figures.confusion_matrices(
                        predictions,
                        figures_dir / f"{dataset}_fig7_confusion_t{tag}.png",
                        dataset=dataset, threshold=threshold)
                except Exception as exc:
                    LOGGER.warning("confusion matrices for %s at %.2f failed: %s",
                                   dataset, threshold, exc)

            if "rq5_threshold_metrics" in tables:
                try:
                    figures.threshold_sensitivity(
                        tables["rq5_threshold_metrics"],
                        figures_dir / f"{dataset}_fig8_threshold_sensitivity.png",
                        dataset=dataset, prevalence=prevalence)
                except Exception as exc:
                    LOGGER.warning("threshold sensitivity for %s failed: %s",
                                   dataset, exc)


def _fmt(value: float, digits: int = 4) -> str:
    return "n/a" if pd.isna(value) else f"{value:.{digits}f}"


def _model_label(name: str) -> str:
    try:
        return models_mod.get(name).label
    except ValueError:
        return name


def write_findings(results: pd.DataFrame, tables: dict[str, pd.DataFrame],
                   path: Path, alpha: float) -> Path:
    """Write a readable summary of the results.

    Deliberately descriptive: it states effect sizes and intervals and leaves
    interpretation to the report. Every claim here is computed, not asserted.
    """
    summary = tables["summary"]
    lines: list[str] = [
        "# Findings",
        "",
        f"Based on {len(results):,} fold-level estimates across "
        f"{results['dataset'].nunique()} dataset(s), "
        f"{results['model'].nunique()} model families and "
        f"{results['calibrator'].nunique()} calibration treatments. "
        f"Comparisons are paired on (seed, fold) and p-values are Holm-corrected "
        f"within each family at alpha = {alpha}.",
        "",
    ]

    for dataset in sorted(results["dataset"].unique()):
        chunk = summary[summary["dataset"] == dataset]
        lines += [f"## {dataset}", ""]

        raw = chunk[chunk["calibrator"] == "raw"].sort_values("roc_auc_mean",
                                                              ascending=False)
        lines += [
            "### Uncalibrated performance",
            "",
            "| Model | ROC AUC (95% CI) | ECE | Brier | Calib. slope |",
            "| --- | --- | --- | --- | --- |",
        ]
        for _, row in raw.iterrows():
            lines.append(
                f"| {_model_label(row['model'])} "
                f"| {_fmt(row.get('roc_auc_mean'), 3)} "
                f"({_fmt(row.get('roc_auc_lo'), 3)}-{_fmt(row.get('roc_auc_hi'), 3)}) "
                f"| {_fmt(row.get('ece_mean'))} "
                f"| {_fmt(row.get('brier_mean'))} "
                f"| {_fmt(row.get('calibration_slope_mean'), 3)} |"
            )
        lines.append("")

        rq1 = tables["rq1_discrimination"]
        rq1 = rq1[(rq1["dataset"] == dataset) & (rq1["metric"] == "roc_auc")]
        if not rq1.empty:
            lines += ["### RQ1: discrimination against logistic regression", ""]
            for _, row in rq1.iterrows():
                if row.get("underpowered", False):
                    verdict = ("test underpowered at this number of folds; "
                               "read the interval, not the p-value")
                else:
                    verdict = "significant" if row["significant"] else "not significant"
                note = ""
                if row["significant"] and not row.get("exceeds_practical", True):
                    note = (f" Below the pre-specified practical threshold of "
                            f"{row['practical_threshold']:.3f}, so statistically "
                            f"detectable but not large enough to matter.")
                lines.append(
                    f"- {row['comparison']}: AUROC difference "
                    f"{row['mean_diff']:+.4f} "
                    f"(95% CI {row['ci_lo']:+.4f} to {row['ci_hi']:+.4f}), "
                    f"adjusted p = {_fmt(row['p_adjusted'], 4)}, {verdict}.{note}"
                )
            lines.append("")
            trivial = rq1[rq1["significant"] & ~rq1["exceeds_practical"]]
            if not trivial.empty:
                lines += [
                    f"> {len(trivial)} of {len(rq1)} differences are significant "
                    f"but smaller than the threshold fixed before the results "
                    f"were seen. With this many paired folds the test detects "
                    f"differences far below the size that would change a "
                    f"decision; read the effect sizes, not the p-values.",
                    "",
                ]
            if rq1.get("underpowered", pd.Series([False])).any():
                lines += [
                    "> The signed-rank test on a handful of folds cannot reach "
                    "significance however large the effect. Run the `full` "
                    "profile before drawing conclusions from the p-values.",
                    "",
                ]

        rq3 = tables["rq3_calibration_vs_raw"]
        rq3 = rq3[(rq3["dataset"] == dataset) & (rq3["metric"] == "ece")]
        if not rq3.empty:
            lines += [
                "### RQ3: effect of recalibration on expected calibration error",
                "",
                "Negative differences mean the method improved calibration.",
                "",
            ]
            for model in sorted(rq3["comparison"].str.split(":").str[0].unique()):
                rows = rq3[rq3["comparison"].str.startswith(f"{model}:")]
                parts = []
                for _, row in rows.iterrows():
                    method = row["comparison"].split()[1]
                    mark = "*" if row["significant"] else ""
                    parts.append(f"{method} {row['mean_diff']:+.4f}{mark}")
                lines.append(f"- {_model_label(model)}: " + ", ".join(parts))
            lines += ["", "(* adjusted p <= alpha)", ""]

        best = tables["rq4_best"]
        best = best[best["dataset"] == dataset]
        if not best.empty:
            lines += [
                "### RQ4: best configurations by log loss",
                "",
                "| Rank | Model | Calibration | Log loss | ROC AUC | ECE |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
            for _, row in best.iterrows():
                lines.append(
                    f"| {int(row['rank'])} | {_model_label(row['model'])} "
                    f"| {calib_mod.LABELS.get(row['calibrator'], row['calibrator'])} "
                    f"| {_fmt(row.get('log_loss_mean'))} "
                    f"| {_fmt(row.get('roc_auc_mean'), 3)} "
                    f"| {_fmt(row.get('ece_mean'))} |"
                )
            lines.append("")

        rq5 = tables.get("rq5_threshold_metrics")
        if rq5 is not None and not rq5.empty:
            chunk5 = rq5[(rq5["dataset"] == dataset) & (rq5["calibrator"] == "raw")]
            if not chunk5.empty:
                # The outcome rate comes from the per-fold metric table,
                # where evaluate() records it; summarize() does not carry it
                # through, and silently falling back to the lowest threshold
                # would label an arbitrary column "near the outcome rate".
                prevalence = float("nan")
                if "prevalence" in results.columns:
                    prevalence = float(
                        results.loc[results["dataset"] == dataset,
                                    "prevalence"].mean())
                available = sorted(chunk5["threshold"].unique())
                high = max(available)
                low = (min(available, key=lambda t: abs(t - prevalence))
                       if np.isfinite(prevalence) else min(available))
                lines += [
                    "### RQ5: threshold-based measures (uncalibrated)",
                    "",
                    f"The same models judged at threshold {high:g}, which "
                    f"software applies by default, and at {low:g}, near the "
                    f"outcome rate. Nothing about the models changes between "
                    f"the two columns; only the threshold does.",
                    "",
                    f"| Model | Acc @{high:g} | Sens @{high:g} | "
                    f"Acc @{low:g} | Sens @{low:g} | MCC @{low:g} |",
                    "| --- | --- | --- | --- | --- | --- |",
                ]
                for model in sorted(chunk5["model"].unique()):
                    rows = chunk5[chunk5["model"] == model].set_index("threshold")
                    def _cell(threshold: float, column: str) -> str:
                        try:
                            return _fmt(rows.loc[threshold, column], 3)
                        except KeyError:
                            return "n/a"
                    lines.append(
                        f"| {_model_label(model)} "
                        f"| {_cell(high, 'accuracy_mean')} "
                        f"| {_cell(high, 'sensitivity_mean')} "
                        f"| {_cell(low, 'accuracy_mean')} "
                        f"| {_cell(low, 'sensitivity_mean')} "
                        f"| {_cell(low, 'mcc_mean')} |"
                    )
                lines.append("")

        rq6 = tables.get("rq6_calibration_floor")
        if rq6 is not None and not rq6.empty:
            chunk6 = rq6[(rq6["dataset"] == dataset) & (rq6["calibrator"] == "raw")]
            if not chunk6.empty:
                lines += [
                    "### RQ6: observed calibration error against the measurement floor",
                    "",
                    "Expected calibration error is positive even for a model "
                    "whose probabilities are exactly right, because bin "
                    "frequencies differ from bin probabilities by chance. The "
                    "floor below is simulated from each model's own "
                    "predictions at the fold size actually used.",
                    "",
                    "| Model | ECE | Floor (median) | Floor (95th) | Distinguishable? |",
                    "| --- | --- | --- | --- | --- |",
                ]
                for _, row in chunk6.sort_values("ece_observed").iterrows():
                    verdict = ("no, within the floor" if row["within_floor"]
                               else "yes, above the floor")
                    lines.append(
                        f"| {_model_label(row['model'])} "
                        f"| {_fmt(row['ece_observed'])} "
                        f"| {_fmt(row['ece_floor_median'])} "
                        f"| {_fmt(row['ece_floor_p95'])} | {verdict} |"
                    )
                degenerate = chunk6[chunk6["n_distinct"] <= 10]
                if not degenerate.empty:
                    parts = [
                        f"{_model_label(row['model'])} "
                        f"({int(round(row['n_distinct']))} values, floor "
                        f"{row['ece_floor_median']:.4f})"
                        for _, row in degenerate.iterrows()
                    ]
                    lines += [
                        "",
                        f"> {', '.join(parts)} emits fewer than ten distinct "
                        f"probabilities. The floor depends on how finely a "
                        f"model spreads its predictions, so for these the "
                        f"comparison is less informative than for the rest, "
                        f"and in the limit a model predicting a single "
                        f"constant has almost no floor at all: asserted "
                        f"certainty leaves no sampling slack to hide behind. "
                        f"Read these rows with that in mind rather than as "
                        f"an error in the simulation.",
                    ]

                n_within = int(chunk6["within_floor"].sum())
                if n_within:
                    lines += [
                        "",
                        f"> {n_within} of {len(chunk6)} uncalibrated models "
                        f"have a calibration error indistinguishable from "
                        f"perfect at this sample size. Differences in ECE "
                        f"between two such models are not evidence of "
                        f"anything, whatever their p-value.",
                    ]
                lines.append("")

    lines += [
        "## How to read this",
        "",
        "- ROC AUC measures ranking only. A model can rank well and still be "
        "unusable as a probability.",
        "- Expected calibration error and the calibration slope measure whether "
        "the probabilities mean what they say. A slope below 1 indicates "
        "predictions that are too extreme.",
        "- Log loss combines both, which is why RQ4 ranks on it.",
        "- Confidence intervals that overlap heavily indicate differences this "
        "study cannot resolve at this sample size; report them as such.",
        "",
    ]

    path.write_text("\n".join(lines))
    return path


if __name__ == "__main__":
    raise SystemExit(main())
