from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.clinical_baseline import (
    CLINICAL_NUMERIC,
    CLINICAL_CATEGORICAL,
    build_clinical_pipeline,
    repeated_clinical_cv,
)
from src.models import survival_y


HORIZON_DAYS = 5 * 365.25


def main() -> None:
    clinical = pd.read_csv("data/processed/metabric_clinical.csv")
    y = survival_y(clinical, horizon=HORIZON_DAYS)
    summary = repeated_clinical_cv(
        clinical,
        y,
        horizon=HORIZON_DAYS,
        repeats=5,
        outer_folds=5,
        inner_folds=3,
        seed=42,
    )
    rows = [{
        "repeat": fold.repeat,
        "fold": fold.fold,
        "uno_c_index": fold.uno_c_index,
        "selected_alpha": fold.selected_alpha,
    } for fold in summary.folds]

    output = Path("results/tables")
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(
        output / "m2_2_clinical_folds.csv",
        index=False,
    )
    pd.DataFrame([{
        "mean_uno_c": summary.mean_c_index,
        "std_uno_c": summary.std_c_index,
        "median_uno_c": summary.median_c_index,
        "outer_repeats": 5,
        "outer_folds_completed": len(summary.folds),
        "model": "clinical-only ridge Cox",
        "verification_passed": len(summary.folds) == 25,
    }]).to_csv(output / "m2_2_verified.csv", index=False)

    numeric_columns = [
        column for column in CLINICAL_NUMERIC if column in clinical.columns
    ]
    categorical_columns = [
        column for column in CLINICAL_CATEGORICAL if column in clinical.columns
    ]
    full_pipeline = build_clinical_pipeline(
        10.0,
        numeric_columns,
        categorical_columns,
    )
    X = clinical[numeric_columns + categorical_columns].copy()
    full_pipeline.fit(X, y)
    feature_names = full_pipeline.named_steps["features"].get_feature_names_out()
    coefficients = full_pipeline.named_steps["cox"].coef_
    pd.DataFrame({
        "feature": feature_names,
        "coefficient": coefficients,
        "absolute_coefficient": abs(coefficients),
    }).sort_values(
        "absolute_coefficient",
        ascending=False,
    ).to_csv(output / "m2_2_clinical_coefficients.csv", index=False)

    print(json.dumps({
        "mean_uno_c": summary.mean_c_index,
        "std_uno_c": summary.std_c_index,
        "median_uno_c": summary.median_c_index,
        "outer_folds_completed": len(summary.folds),
    }, indent=2))


if __name__ == "__main__":
    main()
