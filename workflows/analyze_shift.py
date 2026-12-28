from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import yaml

from src.data import load_cohort
from src.harmonize import harmonize
from src.shift import cohort_shift


def main() -> None:
    config = yaml.safe_load(Path("config/config.yaml").read_text())
    source_config = config["cohorts"]["metabric"]
    source_expression, _ = load_cohort(
        source_config["expression"],
        source_config["clinical"],
    )

    rows = []
    for cohort_name, cohort in config["cohorts"].items():
        if cohort_name == "metabric":
            continue
        expression_path = Path(cohort["expression"])
        clinical_path = Path(cohort["clinical"])
        if not expression_path.exists() or not clinical_path.exists():
            print(f"SKIP {cohort_name}: processed files not yet available")
            continue

        target_expression, _ = load_cohort(expression_path, clinical_path)
        for method in ("raw", "gene_zscore", "within_cohort_gene_zscore", "rank"):
            source_h, target_h = harmonize(
                source_expression,
                target_expression,
                method=method,
            )
            result = cohort_shift(
                source_h,
                target_h,
                harmonization=method,
                seed=int(config["seed"]),
            )
            rows.append({
                "target_cohort": cohort_name,
                "harmonization": result.harmonization,
                "cohort_classifier_auc": result.cohort_classifier_auc,
                "mean_source_risk": result.mean_source_risk,
                "mean_target_risk": result.mean_target_risk,
            })

    output = Path("results/tables")
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output / "cohort_shift.csv", index=False)
    if rows:
        print(pd.DataFrame(rows).to_string(index=False))
    else:
        print("No processed external cohorts were available.")


if __name__ == "__main__":
    main()
