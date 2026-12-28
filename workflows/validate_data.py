from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import yaml

from src.data import load_cohort
from src.validation import validate_cohort


def main() -> None:
    config = yaml.safe_load(Path("config/config.yaml").read_text())
    horizon_days = float(config["evaluation_horizon_years"]) * 365.25
    rows = []

    for cohort_name, cohort in config["cohorts"].items():
        expression_path = Path(cohort["expression"])
        clinical_path = Path(cohort["clinical"])
        if not expression_path.exists() or not clinical_path.exists():
            print(f"SKIP {cohort_name}: processed files not yet available")
            continue

        expression, clinical = load_cohort(expression_path, clinical_path)
        result = validate_cohort(
            cohort_name,
            expression,
            clinical,
            horizon_days,
        )
        rows.append({
            "cohort": result.cohort,
            "role": config["cohorts"][cohort_name]["role"],
            "patients": result.patient_count,
            "events_at_horizon": result.event_count,
            "expression_genes": result.expression_genes,
            "missing_expression_ids": result.missing_ids,
            "duplicate_ids": result.duplicate_ids,
        })

    output = Path("results/tables")
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output / "cohort_validation.csv", index=False)
    if rows:
        print(pd.DataFrame(rows).to_string(index=False))
    else:
        print("No processed cohort files found.")


if __name__ == "__main__":
    main()
