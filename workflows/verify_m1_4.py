from pathlib import Path
import hashlib
import json
import re

import numpy as np
import pandas as pd


HORIZON_DAYS = 5 * 365.25


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify() -> pd.DataFrame:
    processed = Path("data/processed")
    expression_path = processed / "scanb_expression.csv"
    clinical_path = processed / "scanb_clinical.csv"
    manifest_path = processed / "scanb_manifest.json"
    flow_path = Path("results/tables/scanb_patient_flow.csv")

    for path in (
        expression_path,
        clinical_path,
        manifest_path,
        flow_path,
    ):
        if not path.is_file():
            raise ValueError(f"Missing M1.4 output: {path}")

    expression = pd.read_csv(expression_path, index_col=0)
    clinical = pd.read_csv(clinical_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    required = {"patient_id", "time", "event"}
    missing = required.difference(clinical.columns)
    if missing:
        raise ValueError(f"M1.4 clinical table missing columns: {sorted(missing)}")
    if clinical["patient_id"].duplicated().any():
        raise ValueError("M1.4 clinical table contains duplicate patient IDs")
    if expression.index.duplicated().any():
        raise ValueError("M1.4 expression table contains duplicate patient IDs")

    if any(re.search(r"repl$", str(patient), re.IGNORECASE) for patient in expression.index):
        raise ValueError("M1.4 expression still contains technical replicates")
    if any(re.search(r"repl$", str(patient), re.IGNORECASE) for patient in clinical["patient_id"]):
        raise ValueError("M1.4 clinical table still contains technical replicates")

    common = expression.index.intersection(clinical["patient_id"])
    if len(common) != len(clinical) or len(common) != len(expression):
        raise ValueError(
            "M1.4 expression and clinical patient IDs do not align exactly "
            f"(expression={len(expression)}, clinical={len(clinical)}, common={len(common)})"
        )
    if clinical["time"].isna().any() or (clinical["time"] <= 0).any():
        raise ValueError("M1.4 has missing or non-positive follow-up")
    if (clinical["time"] > HORIZON_DAYS).any():
        raise ValueError("M1.4 follow-up was not truncated to 5 years")

    if expression.columns.duplicated().any():
        raise ValueError("M1.4 expression table contains duplicate gene symbols")
    numeric = expression.to_numpy(dtype=float)
    missing_fraction = float(np.isnan(numeric).mean())
    if np.isinf(numeric).any():
        raise ValueError("M1.4 expression contains infinite values")

    if manifest["source_sample_count"] != 3409:
        raise ValueError("M1.4 source sample count is not 3409")
    if manifest["primary_sample_count"] != 3273:
        raise ValueError("M1.4 primary sample count is not 3273")
    if manifest["technical_replicate_count_removed"] != 136:
        raise ValueError("M1.4 replicate count is not 136")
    if manifest["patient_count"] != len(clinical):
        raise ValueError("M1.4 manifest patient count does not match the clinical table")
    if manifest["gene_count"] != len(expression.columns):
        raise ValueError("M1.4 manifest gene count does not match the expression table")
    if manifest["expression_sha256"] != sha256(expression_path):
        raise ValueError("M1.4 expression SHA-256 does not match the manifest")
    if manifest["clinical_sha256"] != sha256(clinical_path):
        raise ValueError("M1.4 clinical SHA-256 does not match the manifest")

    event_count = int(clinical["event"].astype(bool).sum())
    if manifest["event_count_at_5_years"] != event_count:
        raise ValueError("M1.4 manifest event count does not match the clinical table")

    row = {
        "patient_count": len(clinical),
        "event_count_at_5_years": event_count,
        "gene_count": len(expression.columns),
        "missing_expression_fraction": missing_fraction,
        "technical_replicates_removed": 136,
        "expression_sha256": sha256(expression_path),
        "clinical_sha256": sha256(clinical_path),
        "verification_passed": True,
    }
    Path("results/tables").mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(
        "results/tables/m1_4_verified.csv",
        index=False,
    )
    return pd.DataFrame([row])


def main() -> None:
    verified = verify()
    print("M1.4 verification passed")
    print(verified.to_string(index=False))


if __name__ == "__main__":
    main()
