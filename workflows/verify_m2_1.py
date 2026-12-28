from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import yaml

from src.data import load_cohort
from src.gpu import gpu_status
from src.models import survival_y
from src.nested_cv import nested_cv


HORIZON_DAYS = 5 * 365.25


def main() -> None:
    config = yaml.safe_load(Path("config/config.yaml").read_text())
    expression, clinical = load_cohort(
        "data/processed/metabric_expression.csv",
        "data/processed/metabric_clinical.csv",
    )
    y = survival_y(clinical, horizon=HORIZON_DAYS)
    summary = nested_cv(
        expression,
        clinical,
        y,
        horizon=HORIZON_DAYS,
        l1_ratios=[0.1, 0.5, 0.9],
        seed=int(config["seed"]),
        outer_folds=5,
        inner_folds=3,
        repeats=1,
        top_features=2000,
        use_gpu=True,
    )

    fold_rows = [{
        "repeat": result.repeat,
        "outer_fold": result.outer_fold,
        "uno_c_index": result.c_index,
        "selected_l1_ratio": result.l1_ratio,
        "selected_alpha": result.selected_alpha,
    } for result in summary.folds]

    output = Path("results/tables")
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(fold_rows).to_csv(
        output / "m2_1_nested_cv_folds.csv",
        index=False,
    )
    pd.DataFrame([{
        "mean_uno_c": summary.mean_c_index,
        "std_uno_c": summary.std_c_index,
        "median_uno_c": summary.median_c_index,
        "gpu_status": summary.gpu_status,
        "outer_repeats_run": 1,
        "outer_folds_completed": len(summary.folds),
        "verification_passed": len(summary.folds) == 5,
    }]).to_csv(output / "m2_1_verified.csv", index=False)

    print(json.dumps({
        "status": "M2.1 real METABRIC 5-fold verification",
        "gpu": gpu_status().__dict__,
        "mean_uno_c": summary.mean_c_index,
        "std_uno_c": summary.std_c_index,
        "median_uno_c": summary.median_c_index,
        "gpu_scaling": summary.gpu_status,
        "folds_completed": len(summary.folds),
    }, indent=2))


if __name__ == "__main__":
    main()
