from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.models import survival_y
from src.random_survival_forest import repeated_rsf_cv


HORIZON_DAYS = 5 * 365.25


def main() -> None:
    expression = pd.read_csv(
        "data/processed/metabric_expression.csv",
        index_col=0,
    )
    shared = pd.read_csv("results/tables/shared_gene_inventory.csv")
    shared_genes = shared["gene_symbol"].tolist()
    expression = expression.loc[
        :,
        expression.columns.intersection(shared_genes),
    ]
    clinical = pd.read_csv("data/processed/metabric_clinical.csv")
    y = survival_y(clinical, horizon=HORIZON_DAYS)

    summary = repeated_rsf_cv(
        expression,
        clinical,
        y,
        horizon=HORIZON_DAYS,
        top_features=500,
        repeats=5,
        outer_folds=5,
        inner_folds=3,
        seed=42,
    )

    fold_rows = [{
        "repeat": fold.repeat,
        "fold": fold.fold,
        "uno_c_index": fold.uno_c_index,
        "selected_n_estimators": fold.selected_n_estimators,
        "selected_max_depth": fold.selected_max_depth,
        "selected_min_samples_leaf": fold.selected_min_samples_leaf,
        "selected_max_features": fold.selected_max_features,
        "feature_count": fold.feature_count,
        "elapsed_seconds": fold.elapsed_seconds,
    } for fold in summary.folds]

    output = Path("results/tables")
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(fold_rows).to_csv(
        output / "m2_5_rsf_folds.csv",
        index=False,
    )
    pd.DataFrame([{
        "mean_uno_c": summary.mean_c_index,
        "std_uno_c": summary.std_c_index,
        "median_uno_c": summary.median_c_index,
        "outer_repeats": 5,
        "outer_folds_completed": len(summary.folds),
        "top_features": 500,
        "shared_gene_count": len(shared_genes),
        "model": "RandomSurvivalForest CPU",
        "verification_passed": len(summary.folds) == 25,
    }]).to_csv(output / "m2_5_verified.csv", index=False)

    summary.feature_importances.groupby("gene")["importance"].mean().sort_values(
        ascending=False,
    ).head(30).rename("mean_importance").reset_index().to_csv(
        output / "m2_5_feature_importance.csv",
        index=False,
    )
    print(json.dumps({
        "mean_uno_c": summary.mean_c_index,
        "std_uno_c": summary.std_c_index,
        "median_uno_c": summary.median_c_index,
        "outer_folds_completed": len(summary.folds),
    }, indent=2))


if __name__ == "__main__":
    main()
