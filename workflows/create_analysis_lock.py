from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import subprocess

import pandas as pd
import yaml


TAG = "analysis-lock-v1"
OUTPUT = Path("analysis_lock_v1.json")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def source_hashes() -> dict[str, str]:
    rows = {}
    for path in sorted(Path("src").rglob("*.py")):
        rows[path.as_posix()] = sha256(path)
    for path in sorted(Path("workflows").rglob("*.py")):
        rows[path.as_posix()] = sha256(path)
    return rows


def main() -> None:
    tag_commit = git("rev-parse", f"{TAG}^{{commit}}")
    current_head = git("rev-parse", "HEAD")
    if current_head != tag_commit:
        raise RuntimeError(
            "Current HEAD does not match analysis-lock-v1 tag commit. "
            "Generate the lock record only from the exact tagged commit."
        )

    config_path = Path("config/config.yaml")
    protocol_path = Path("PROTOCOL.md")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    cohort_rows = []
    cohort_hashes = {}
    for cohort_name, cohort in config["cohorts"].items():
        expression_path = Path(cohort["expression"])
        clinical_path = Path(cohort["clinical"])
        if not expression_path.is_file() or not clinical_path.is_file():
            raise RuntimeError(
                f"Locked cohort files missing for {cohort_name}: "
                f"{expression_path}, {clinical_path}"
            )
        expression = pd.read_csv(expression_path, index_col=0)
        clinical = pd.read_csv(clinical_path)
        horizon = float(config["evaluation_horizon_years"]) * 365.25
        event_count = int(
            (
                clinical["event"].astype(bool)
                & (clinical["time"].astype(float) <= horizon)
            ).sum()
        )
        cohort_rows.append({
            "cohort": cohort_name,
            "role": cohort["role"],
            "patient_count": len(clinical),
            "event_count_at_5_years": event_count,
            "gene_count": len(expression.columns),
            "expression_sha256": sha256(expression_path),
            "clinical_sha256": sha256(clinical_path),
        })
        cohort_hashes[cohort_name] = {
            "expression": sha256(expression_path),
            "clinical": sha256(clinical_path),
        }

    lock = {
        "lock_version": "analysis-lock-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "tag": TAG,
        "tag_commit": tag_commit,
        "current_head": current_head,
        "repository": "shammatthews-life/Breast-Cancer-Survival-Transportability-Study",
        "primary_horizon_years": float(config["evaluation_horizon_years"]),
        "primary_horizon_days": float(config["evaluation_horizon_years"]) * 365.25,
        "primary_metric": "Uno's concordance index",
        "primary_training_cohort": "metabric",
        "external_cohorts": ["tcga", "scanb"],
        "external_tuning_prohibited": True,
        "config_sha256": sha256(config_path),
        "protocol_sha256": sha256(protocol_path),
        "cohort_data": cohort_rows,
        "cohort_hashes": cohort_hashes,
        "source_hashes": source_hashes(),
        "post_lock_exploratory_analyses": [
            "cohort_classifier_auc",
            "PCA_and_UMAP",
            "subtype_case_mix",
            "source_model_recalibration",
            "target_cohort_ceiling",
            "target_trained_coefficients",
            "risk_score_cohort_interaction",
            "subgroup_C_index",
            "random_gene_control",
            "shuffled_label_control",
            "endpoint_sensitivity",
            "treatment_era_sensitivity",
        ],
        "verification": {
            "tag_exists": True,
            "tag_commit_matches_head": current_head == tag_commit,
            "config_and_protocol_hashes_recorded": True,
            "all_cohort_files_hashes_recorded": True,
            "all_source_files_hashes_recorded": True,
        },
    }
    OUTPUT.write_text(
        json.dumps(lock, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(lock, indent=2))


if __name__ == "__main__":
    main()
