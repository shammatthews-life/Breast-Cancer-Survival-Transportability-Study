from __future__ import annotations

from dataclasses import dataclass
import pandas as pd


@dataclass
class CohortValidationResult:
    cohort: str
    patient_count: int
    event_count: int
    expression_genes: int
    missing_ids: int
    duplicate_ids: int


def validate_cohort(
    cohort: str,
    expression: pd.DataFrame,
    clinical: pd.DataFrame,
    horizon_days: float,
) -> CohortValidationResult:
    required = {"patient_id", "time", "event"}
    missing_columns = required.difference(clinical.columns)
    if missing_columns:
        raise ValueError(
            f"{cohort}: missing clinical columns: {sorted(missing_columns)}"
        )

    clean = clinical.loc[
        clinical["patient_id"].notna()
        & clinical["time"].notna()
        & (clinical["time"] > 0)
        & clinical["event"].notna()
    ].copy()
    if clean.empty:
        raise ValueError(f"{cohort}: no eligible patients remain")

    clean["event"] = clean["event"].astype(bool)
    duplicate_ids = int(clean["patient_id"].duplicated().sum())
    if duplicate_ids:
        raise ValueError(
            f"{cohort}: {duplicate_ids} duplicate patient IDs are present"
        )

    common_ids = expression.index.intersection(clean["patient_id"])
    missing_ids = int(len(clean) - len(common_ids))
    if missing_ids:
        clean = clean.loc[clean["patient_id"].isin(common_ids)]

    if clean.empty:
        raise ValueError(f"{cohort}: no patients have matching expression and clinical records")

    event_count = int(
        (
            clean["event"]
            & (clean["time"] <= horizon_days)
        ).sum()
    )
    return CohortValidationResult(
        cohort=cohort,
        patient_count=len(clean),
        event_count=event_count,
        expression_genes=len(expression.columns),
        missing_ids=missing_ids,
        duplicate_ids=duplicate_ids,
    )
