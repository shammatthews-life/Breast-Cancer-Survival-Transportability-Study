from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.combined_cox import repeated_combined_cv
from src.models import survival_y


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

    summary = repeated_combined_cv(
        expression,
        clinical,
        y,
        horizon=HORIZON_DAYS,
        top_features=200,
        outer_folds=5,
        inner_folds=3,
        seed=42,
    )
    rows = [{
        "fold": fold.fold,
        "clinical_c_index": fold.clinical_c_index,
        "combined_c_index": fold.combined_c_index,
        "delta_c": fold.delta_c,
        "selected_expression_alpha": fold.selected_expression_alpha,
        "expression_feature_count": fold.expression_feature_count,
        "convergence_ok": fold.convergence_ok,
    } for fold in summary.folds]

    output = Path("results/tables")
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(
        output / "m2_6_combined_folds.csv",
        index=False,
    )
    pd.DataFrame([{
        "mean_clinical_c": summary.mean_clinical_c,
        "mean_combined_c": summary.mean_combined_c,
        "mean_delta_c": summary.mean_delta_c,
        "std_delta_c": summary.std_delta_c,
        "paired_bootstrap_mean": summary.paired_bootstrap_mean,
        "paired_bootstrap_lower": summary.paired_bootstrap_lower,
        "paired_bootstrap_upper": summary.paired_bootstrap_upper,
        "outer_folds_completed": len(summary.folds),
        "top_features": 200,
        "verification_passed": (
            len(summary.folds) == 5
            and all(row["convergence_ok"] for row in rows)
        ),
    }]).to_csv(output / "m2_6_verified.csv", index=False)
    print(json.dumps({
        "mean_clinical_c": summary.mean_clinical_c,
        "mean_combined_c": summary.mean_combined_c,
        "mean_delta_c": summary.mean_delta_c,
        "paired_bootstrap": [
            summary.paired_bootstrap_mean,
            summary.paired_bootstrap_lower,
            summary.paired_bootstrap_upper,
        ],
        "outer_folds_completed": len(summary.folds),
    }, indent=2))


if __name__ == "__main__":
    main()
