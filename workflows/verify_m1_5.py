from pathlib import Path
import pandas as pd


EXPECTED_COUNTS = {
    "metabric": (1979, 427),
    "tcga": (1057, 98),
    "scanb": (3273, 311),
}


def verify() -> pd.DataFrame:
    tables = Path("results/tables")
    required = (
        "cohort_inventory.csv",
        "complete_patient_flow.csv",
        "shared_gene_inventory.csv",
        "pairwise_gene_intersection.csv",
        "cohort_validation.csv",
    )
    for name in required:
        path = tables / name
        if not path.is_file():
            raise ValueError(f"Missing M1.5 output: {path}")

    inventory = pd.read_csv(tables / "cohort_inventory.csv").set_index("cohort")
    validation = pd.read_csv(tables / "cohort_validation.csv").set_index("cohort")
    shared = pd.read_csv(tables / "shared_gene_inventory.csv")
    pairs = pd.read_csv(tables / "pairwise_gene_intersection.csv")

    if len(shared) == 0:
        raise ValueError("M1.5 shared-gene inventory is empty")
    if len(pairs) != 3:
        raise ValueError("M1.5 pairwise inventory must contain three cohort pairs")

    for cohort, (patient_count, event_count) in EXPECTED_COUNTS.items():
        row = inventory.loc[cohort]
        if int(row["patients"]) != patient_count:
            raise ValueError(f"M1.5 {cohort} patient count mismatch")
        if int(row["events_at_5_years"]) != event_count:
            raise ValueError(f"M1.5 {cohort} event count mismatch")
        if int(validation.loc[cohort, "missing_expression_ids"]) != 0:
            raise ValueError(f"M1.5 {cohort} has missing expression IDs")

    row = pd.DataFrame([{
        "shared_gene_count": len(shared),
        "patient_count_metabric": int(inventory.loc["metabric", "patients"]),
        "patient_count_tcga": int(inventory.loc["tcga", "patients"]),
        "patient_count_scanb": int(inventory.loc["scanb", "patients"]),
        "verification_passed": True,
    }])
    row.to_csv(tables / "m1_5_verified.csv", index=False)
    return row


def main() -> None:
    verified = verify()
    print("M1.5 verification passed")
    print(verified.to_string(index=False))


if __name__ == "__main__":
    main()
