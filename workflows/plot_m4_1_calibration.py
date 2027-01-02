from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    deciles = pd.read_csv("results/tables/m4_1_deciles.csv")
    figure, axes = plt.subplots(1, 3, figsize=(15, 5), sharex=True, sharey=True)
    for axis, cohort in zip(axes, ("metabric", "tcga", "scanb")):
        subset = deciles.loc[deciles["cohort"] == cohort]
        for model, label in (
            ("raw_cross_fitted", "Raw cross-fitted"),
            ("raw_source", "Raw source"),
            ("target_recalibrated_oracle", "Target recalibrated oracle"),
        ):
            model_subset = subset.loc[subset["model"] == model]
            if model_subset.empty:
                continue
            axis.plot(
                model_subset["mean_predicted_risk"],
                model_subset["observed_risk_km"],
                marker="o",
                label=label,
            )
        axis.plot([0, 1], [0, 1], linestyle="--", color="black", alpha=0.5)
        axis.set_title(cohort.upper())
        axis.set_xlabel("Mean predicted 5-year risk")
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("Kaplan-Meier observed 5-year risk")
    axes[0].legend(loc="upper left")
    figure.suptitle("5-year calibration by decile")
    figure.tight_layout()
    output = Path("results/figures")
    output.mkdir(parents=True, exist_ok=True)
    figure.savefig(output / "m4_1_calibration.png", dpi=300)
    plt.close(figure)
    print("Saved results/figures/m4_1_calibration.png")


if __name__ == "__main__":
    main()
