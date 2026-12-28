from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.models import survival_y
from src.signature_baselines import (
    PAM50_GENES,
    PROLIFERATION_GENES,
    repeated_signature_cv,
)


HORIZON_DAYS = 5 * 365.25


def main() -> None:
    expression = pd.read_csv(
        "data/processed/metabric_expression.csv",
        index_col=0,
    )
    clinical = pd.read_csv("data/processed/metabric_clinical.csv")
    y = survival_y(clinical, horizon=HORIZON_DAYS)

    missing_pam50 = sorted(PAM50_GENES.difference(expression.columns))
    missing_proliferation = sorted(
        PROLIFERATION_GENES.difference(expression.columns)
    )
    if missing_pam50 or missing_proliferation:
        raise RuntimeError(
            "Signature verification failed: "
            f"PAM50 missing={missing_pam50}, "
            f"proliferation missing={missing_proliferation}"
        )

    summaries = repeated_signature_cv(
        expression,
        clinical,
        y,
        horizon=HORIZON_DAYS,
        repeats=5,
        outer_folds=5,
        inner_folds=3,
        seed=42,
    )

    fold_rows = []
    summary_rows = []
    for signature_name, summary in summaries.items():
        summary_rows.append({
            "signature": signature_name,
            "mean_uno_c": summary.mean_c_index,
            "std_uno_c": summary.std_c_index,
            "median_uno_c": summary.median_c_index,
            "outer_repeats": 5,
            "outer_folds_completed": len(summary.folds),
            "verification_passed": len(summary.folds) == 25,
        })
        for fold in summary.folds:
            fold_rows.append({
                "signature": signature_name,
                "repeat": fold.repeat,
                "fold": fold.fold,
                "uno_c_index": fold.uno_c_index,
            })

    output = Path("results/tables")
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(fold_rows).to_csv(
        output / "m2_3_signature_folds.csv",
        index=False,
    )
    pd.DataFrame(summary_rows).to_csv(
        output / "m2_3_verified.csv",
        index=False,
    )
    print(json.dumps(summary_rows, indent=2))


if __name__ == "__main__":
    main()
