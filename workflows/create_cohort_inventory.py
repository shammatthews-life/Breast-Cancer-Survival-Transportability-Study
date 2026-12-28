from pathlib import Path
import hashlib
import json

import pandas as pd


COHORTS = ("metabric", "tcga", "scanb")
HORIZON_DAYS = 5 * 365.25


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summarize_binary_or_category(clinical: pd.DataFrame, candidates: tuple[str, ...]) -> str:
    for column in candidates:
        if column in clinical.columns:
            non_missing = clinical[column].dropna()
            if len(non_missing):
                values = non_missing.astype(str).str.strip()
                positive = values.str.lower().isin(
                    ("1", "yes", "positive", "pos", "positve", "deceased", "dead")
                )
                if positive.any():
                    return f"{int(positive.sum())} positive"
    return "Not available"


def main() -> None:
    processed = Path("data/processed")
    tables = Path("results/tables")
    tables.mkdir(parents=True, exist_ok=True)

    expressions = {}
    clinicals = {}
    manifests = {}
    for cohort in COHORTS:
        expression_path = processed / f"{cohort}_expression.csv"
        clinical_path = processed / f"{cohort}_clinical.csv"
        manifest_path = processed / f"{cohort}_manifest.json"
        if not expression_path.is_file():
            raise ValueError(f"Missing expression table: {expression_path}")
        if not clinical_path.is_file():
            raise ValueError(f"Missing clinical table: {clinical_path}")

        expressions[cohort] = pd.read_csv(expression_path, index_col=0)
        clinicals[cohort] = pd.read_csv(clinical_path)
        manifests[cohort] = json.loads(
            manifest_path.read_text(encoding="utf-8")
        ) if manifest_path.is_file() else {}

    common_all = set(expressions["metabric"].columns)
    for cohort in COHORTS[1:]:
        common_all.intersection_update(expressions[cohort].columns)
    common_all = sorted(common_all)
    pd.DataFrame({"gene_symbol": common_all}).to_csv(
        tables / "shared_gene_inventory.csv",
        index=False,
    )

    intersection_rows = []
    for left_index, left in enumerate(COHORTS):
        for right in COHORTS[left_index + 1:]:
            shared = expressions[left].columns.intersection(
                expressions[right].columns
            )
            intersection_rows.append({
                "cohort_a": left,
                "cohort_b": right,
                "shared_gene_count": len(shared),
                "cohort_a_gene_count": len(expressions[left].columns),
                "cohort_b_gene_count": len(expressions[right].columns),
                "shared_fraction_cohort_a": len(shared) / len(expressions[left].columns),
                "shared_fraction_cohort_b": len(shared) / len(expressions[right].columns),
            })

    pd.DataFrame(intersection_rows).to_csv(
        tables / "pairwise_gene_intersection.csv",
        index=False,
    )

    cohort_rows = []
    patient_flow_rows = []
    for cohort in COHORTS:
        expression = expressions[cohort]
        clinical = clinicals[cohort]
        common_ids = expression.index.intersection(clinical["patient_id"])

        if not expression.index.is_unique:
            raise ValueError(f"{cohort}: duplicate expression patient IDs")
        if clinical["patient_id"].duplicated().any():
            raise ValueError(f"{cohort}: duplicate clinical patient IDs")
        if len(common_ids) != len(expression) or len(common_ids) != len(clinical):
            raise ValueError(f"{cohort}: expression and clinical IDs do not align")

        event_count = int(clinical["event"].astype(bool).sum())
        median_age = (
            clinical["age"].median()
            if "age" in clinical.columns
            else None
        )
        median_followup = clinical["time"].median()

        cohort_rows.append({
            "cohort": cohort,
            "patients": len(clinical),
            "events_at_5_years": event_count,
            "event_fraction": event_count / len(clinical),
            "median_followup_days": median_followup,
            "median_followup_months": median_followup / 30.4375,
            "median_age": median_age,
            "gene_count": len(expression.columns),
            "age_available": "age" in clinical.columns,
            "er_status_available": any(
                column in clinical.columns
                for column in ("er_status", "er_status_sample")
            ),
            "pgr_status_available": "pgr_status" in clinical.columns
                or "pr_status" in clinical.columns,
            "her2_status_available": "her2_status" in clinical.columns,
            "pam50_subtype_available": "pam50_subtype" in clinical.columns,
            "expression_sha256": sha256(processed / f"{cohort}_expression.csv"),
            "clinical_sha256": sha256(processed / f"{cohort}_clinical.csv"),
        })

        manifest = manifests.get(cohort, {})
        source_count = manifest.get("source_sample_count")
        if source_count is None:
            source_count = len(common_ids)
        replicate_count = manifest.get("technical_replicate_count_removed", 0)
        patient_flow_rows.extend([
            {
                "cohort": cohort,
                "step": "source_sample_records",
                "count": int(source_count),
            },
            {
                "cohort": cohort,
                "step": "primary_unique_expression_clinical_records",
                "count": len(common_ids),
            },
            {
                "cohort": cohort,
                "step": "technical_replicates_removed",
                "count": int(replicate_count),
            },
            {
                "cohort": cohort,
                "step": "eligible_at_five_year_horizon",
                "count": len(clinical),
            },
        ])

    baseline = pd.DataFrame(cohort_rows)
    baseline.to_csv(tables / "cohort_inventory.csv", index=False)
    pd.DataFrame(patient_flow_rows).to_csv(
        tables / "complete_patient_flow.csv",
        index=False,
    )

    missing_report = pd.DataFrame({
        "cohort": COHORTS,
        "patient_count": [len(clinicals[name]) for name in COHORTS],
        "five_year_event_count": [
            int(clinicals[name]["event"].astype(bool).sum())
            for name in COHORTS
        ],
        "common_gene_count_across_all": [len(common_all)] * 3,
        "missing_expression_ids": [
            len(clinicals[name]) - len(
                expressions[name].index.intersection(clinicals[name]["patient_id"])
            )
            for name in COHORTS
        ],
    })
    missing_report.to_csv(tables / "cohort_validation.csv", index=False)

    print(json.dumps({
        "shared_genes_across_all_cohorts": len(common_all),
        "pairwise_intersections": intersection_rows,
        "cohort_baseline": cohort_rows,
    }, indent=2))


if __name__ == "__main__":
    main()
