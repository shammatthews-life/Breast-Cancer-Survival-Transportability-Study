from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import yaml

from src.nested_cv import nested_cv
from src.shift import cohort_shift
from src.models import survival_y


def generate_cohort(
    prefix: str,
    patient_count: int,
    gene_count: int,
    seed: int,
    cohort_shift_value: float = 0.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    genes = [f"synthetic_gene_{index:03d}" for index in range(gene_count)]
    expression = rng.normal(
        loc=cohort_shift_value,
        scale=1.0,
        size=(patient_count, gene_count),
    )
    expression = pd.DataFrame(
        expression,
        index=[f"{prefix}_{index:04d}" for index in range(patient_count)],
        columns=genes,
    )

    linear_risk = 0.8 * expression.iloc[:, 0] - 0.5 * expression.iloc[:, 1]
    baseline_time = rng.exponential(scale=1800.0, size=patient_count)
    time = np.maximum(
        30,
        baseline_time * np.exp(-0.004 * linear_risk.to_numpy()),
    )
    event_probability = 1.0 - np.exp(-time / 2600.0)
    event = rng.random(patient_count) < event_probability

    clinical = pd.DataFrame({
        "patient_id": expression.index,
        "time": time,
        "event": event,
        "age": rng.integers(35, 85, patient_count),
        "subgroup": np.where(rng.random(patient_count) < 0.6, "A", "B"),
    })
    return expression, clinical


def main() -> None:
    config = yaml.safe_load(Path("config/config.yaml").read_text())
    horizon = float(config["evaluation_horizon_years"]) * 365.25

    source_expression, source_clinical = generate_cohort(
        "synthetic_source",
        patient_count=240,
        gene_count=40,
        seed=100,
        cohort_shift_value=0.0,
    )
    target_expression, target_clinical = generate_cohort(
        "synthetic_target",
        patient_count=120,
        gene_count=40,
        seed=200,
        cohort_shift_value=0.8,
    )

    y_source = survival_y(source_clinical, horizon=horizon)
    nested_summary = nested_cv(
        source_expression,
        source_clinical,
        y_source,
        horizon=horizon,
        l1_ratios=[0.1, 0.5, 0.9],
        seed=int(config["seed"]),
        outer_folds=5,
        inner_folds=3,
        repeats=2,
        top_features=40,
        use_gpu=True,
    )

    shift = cohort_shift(
        source_expression,
        target_expression,
        harmonization="raw",
        seed=int(config["seed"]),
    )
    c_indices = [result.c_index for result in nested_summary.folds]

    rows = [{
        "dataset": "synthetic_demo",
        "source_patients": len(source_expression),
        "target_patients": len(target_expression),
        "source_events_at_horizon": int(
            (source_clinical["event"] & (source_clinical["time"] <= horizon)).sum()
        ),
        "target_events_at_horizon": int(
            (target_clinical["event"] & (target_clinical["time"] <= horizon)).sum()
        ),
        "mean_outer_uno_c": float(np.mean(c_indices)),
        "cohort_classifier_auc": shift.cohort_classifier_auc,
    }]

    output = Path("results/tables")
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output / "synthetic_demo.csv", index=False)
    print("Synthetic demonstration only - not clinical evidence")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
