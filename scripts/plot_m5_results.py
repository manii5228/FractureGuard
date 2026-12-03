"""Render the M5 robustness and subgroup figures from saved evaluation tables."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator, PercentFormatter

CONDITION_LABELS = {
    "clean": "Clean",
    "downsample_50": "Half resolution",
    "low_contrast_50": "Half contrast",
    "gaussian_noise_sd10": "Gaussian noise (SD 10)",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("reports/predictions/m5"))
    parser.add_argument("--clean-runtime", default="Kaggle T4")
    parser.add_argument("--degradation-runtime", default="Local CPU")
    args = parser.parse_args()
    results = args.results_dir

    clean = json.loads((results / "m5_test_summary.json").read_text(encoding="utf-8"))
    degraded = pd.read_csv(results / "m5_degradation_metrics.csv").set_index("degradation")
    conditions = list(CONDITION_LABELS)
    if not degraded.index.is_unique or set(degraded.index) != set(conditions[1:]):
        raise ValueError("Expected one metrics row per fixed degradation condition")
    metrics = pd.concat([pd.DataFrame([clean["metrics"]], index=["clean"]), degraded])
    metrics = metrics.loc[conditions]
    labels = [
        f"{CONDITION_LABELS[condition]}\n({runtime})"
        for condition, runtime in zip(
            conditions, [args.clean_runtime] + [args.degradation_runtime] * 3, strict=True
        )
    ]
    figure, axes = plt.subplots(ncols=3, sharey=True, figsize=(11, 4), layout="constrained")
    for axis, field, title in zip(
        axes,
        ["automatic_coverage", "negative_risk", "positive_precision"],
        ["Automatic coverage", "Fractures among negative results", "Positive precision"],
        strict=True,
    ):
        bars = axis.barh(labels, metrics[field], color=["#667585"] + ["#226c80"] * 3)
        axis.set_title(title, fontsize=10)
        if field == "negative_risk":
            axis.set_xlim(0, max(0.12, 1.4 * metrics[field].max()))
            axis.xaxis.set_major_locator(MaxNLocator(nbins=3))
        else:
            axis.set_xlim(0, 1.18)
            axis.set_xticks([0, 0.5, 1])
        axis.spines[["top", "right"]].set_visible(False)
        axis.xaxis.set_major_formatter(PercentFormatter(1))
        axis.bar_label(bars, labels=[f"{value:.1%}" for value in metrics[field]], padding=4)
    axes[0].invert_yaxis()
    figure.suptitle(f"Frozen-policy robustness on {clean['metrics']['studies']} test studies")
    figure.savefig(results / "m5_degradation_metrics.png", dpi=180)
    plt.close(figure)

    subgroups = pd.read_csv(results / "m5_subgroup_metrics.csv")
    eligible = subgroups.loc[subgroups["eligible_for_comparative_claim"]]
    if not eligible.empty:
        labels = [
            f"{row.group.replace('_', ' ')}: {row.value.replace('_', ' ')} (n={row.studies})"
            for row in eligible.itertuples(index=False)
        ]
        figure, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
        bars = axis.barh(labels, eligible["automatic_coverage"], color="#226c80")
        axis.set(xlim=(0, 1.18), title="Clean-test coverage by subgroup")
        axis.set_xticks([0, 0.25, 0.5, 0.75, 1])
        axis.xaxis.set_major_formatter(PercentFormatter(1))
        axis.bar_label(
            bars, labels=[f"{value:.1%}" for value in eligible["automatic_coverage"]], padding=4
        )
        axis.invert_yaxis()
        figure.savefig(results / "m5_subgroup_automatic_coverage.png", dpi=180)
        plt.close(figure)


if __name__ == "__main__":
    main()
