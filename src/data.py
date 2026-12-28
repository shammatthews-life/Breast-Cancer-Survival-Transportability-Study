from __future__ import annotations

from pathlib import Path
import pandas as pd


def load_cohort(expression_path: str | Path, clinical_path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    expression = pd.read_csv(expression_path, index_col=0)
    clinical = pd.read_csv(clinical_path)

    if "patient_id" not in clinical.columns:
        raise ValueError("Clinical data must contain 'patient_id'")
    for column in ("time", "event"):
        if column not in clinical.columns:
            raise ValueError(f"Clinical data must contain '{column}'")

    clinical = clinical.loc[
        clinical["time"].notna()
        & (clinical["time"] > 0)
        & clinical["event"].notna()
    ].copy()
    clinical["event"] = clinical["event"].astype(bool)

    common = expression.index.intersection(clinical["patient_id"])
    expression = expression.loc[common]
    clinical = clinical.set_index("patient_id").loc[common]
    return expression, clinical

