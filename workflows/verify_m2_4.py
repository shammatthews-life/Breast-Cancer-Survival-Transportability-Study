from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.models import survival_y
from src.ridge_expression import repeated_ridge_expression_cv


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

    summary = repeated_ridge_expression_cv(
        expression,
        clinical,
        y,
        horizon=HORIZON_DAYS,
        top_features=500,
        repeats=1,
        outer_folds=5,
        inner_folds=3,
        seed=42,
    )

    fold_rows = [{
        "repeat": fold.repeat,
        "fold": fold.fold,
        "uno_c_index": fold.uno_c_index,
        "selected_alpha": fold.selected_alpha,
        "feature_count": fold.feature_count,
        "convergence_ok": fold.convergence_ok,
    } for fold in summary.folds]

    output = Path("results/tables")
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(fold_rows).to_csv(
        output / "m2_4_ridge_expression_folds.csv",
        index=False,
    )
    pd.DataFrame([{
        "mean_uno_c": summary.mean_c_index,
        "std_uno_c": summary.std_c_index,
        "median_uno_c": summary.median_c_index,
        "outer_repeats": 1,
        "outer_folds_completed": len(summary.folds),
        "top_features": 500,
        "shared_gene_count": len(shared_genes),
        "model": "ridge-Cox expression",
        "verification_passed": (
            len(summary.folds) == 5
            and all(row["convergence_ok"] for row in fold_rows)
        ),
    }]).to_csv(output / "m2_4_verified.csv", index=False)

    print(json.dumps({
        "mean_uno_c": summary.mean_c_index,
        "std_uno_c": summary.std_c_index,
        "median_uno_c": summary.median_c_index,
        "outer_folds_completed": len(summary.folds),
    }, indent=2))


if __name__ == "__main__":
    main()
