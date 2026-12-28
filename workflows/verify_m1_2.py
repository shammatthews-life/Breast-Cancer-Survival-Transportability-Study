from pathlib import Path
import hashlib
import json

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
    expression_path = processed / "metabric_expression.csv"
    clinical_path = processed / "metabric_clinical.csv"
    manifest_path = processed / "metabric_manifest.json"
    flow_path = Path("results/tables/metabric_patient_flow.csv")

    for path in (
        expression_path,
        clinical_path,
        manifest_path,
        flow_path,
    ):
        if not path.is_file():
            raise ValueError(f"Missing M1.2 output: {path}")

    expression = pd.read_csv(expression_path, index_col=0)
    clinical = pd.read_csv(clinical_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    flow = pd.read_csv(flow_path)

    required = {"patient_id", "time", "event"}
    missing = required.difference(clinical.columns)
    if missing:
        raise ValueError(f"M1.2 clinical table missing columns: {sorted(missing)}")
    if clinical["patient_id"].duplicated().any():
        raise ValueError("M1.2 clinical table contains duplicate patient IDs")
    if expression.index.duplicated().any():
        raise ValueError("M1.2 expression table contains duplicate patient IDs")
    if not expression.index.is_unique:
        raise ValueError("M1.2 expression index is not unique")

    common = expression.index.intersection(clinical["patient_id"])
    if len(common) != len(clinical) or len(common) != len(expression):
        raise ValueError(
            "M1.2 expression and clinical patient IDs do not align exactly "
            f"(expression={len(expression)}, clinical={len(clinical)}, common={len(common)})"
        )

    if clinical["time"].isna().any() or (clinical["time"] <= 0).any():
        raise ValueError("M1.2 has missing or non-positive follow-up")
    if (clinical["time"] > HORIZON_DAYS).any():
        raise ValueError("M1.2 follow-up was not truncated to 5 years")

    event_values = set(clinical["event"].dropna().astype(str).str.lower())
    if not event_values.issubset({"true", "false", "1", "0"}):
        raise ValueError(f"M1.2 has unexpected event values: {event_values}")

    if expression.columns.duplicated().any():
        raise ValueError("M1.2 expression table contains duplicate gene symbols")
    if expression.columns.isna().any():
        raise ValueError("M1.2 expression table contains missing gene symbols")

    numeric = expression.to_numpy(dtype=float)
    missing_fraction = float(np.isnan(numeric).mean())
    if np.isinf(numeric).any():
        raise ValueError("M1.2 expression contains infinite values")

    sex_columns = [
        column for column in clinical.columns
        if "sex" in column.lower()
    ]
    for column in sex_columns:
        male_count = int(clinical[column].astype(str).str.upper().eq("MALE").sum())
        if male_count:
            raise ValueError(f"M1.2 contains {male_count} male patients in {column}")

    if manifest["patient_count"] != len(clinical):
        raise ValueError("M1.2 manifest patient count does not match the clinical table")
    if manifest["gene_count"] != len(expression.columns):
        raise ValueError("M1.2 manifest gene count does not match the expression table")
    if manifest["expression_sha256"] != sha256(expression_path):
        raise ValueError("M1.2 expression SHA-256 does not match the manifest")
    if manifest["clinical_sha256"] != sha256(clinical_path):
        raise ValueError("M1.2 clinical SHA-256 does not match the manifest")

    event_count = int(clinical["event"].astype(bool).sum())
    if manifest["event_count_at_5_years"] != event_count:
        raise ValueError("M1.2 manifest event count does not match the clinical table")

    row = {
        "patient_count": len(clinical),
        "event_count_at_5_years": event_count,
        "gene_count": len(expression.columns),
        "missing_expression_fraction": missing_fraction,
        "expression_sha256": sha256(expression_path),
        "clinical_sha256": sha256(clinical_path),
        "verification_passed": True,
    }

    output = Path("results/tables")
    pd.DataFrame([row]).to_csv(output / "m1_2_verified.csv", index=False)
    return pd.DataFrame([row])


def main() -> None:
    verified = verify()
    print("M1.2 verification passed")
    print(verified.to_string(index=False))


if __name__ == "__main__":
    main()
