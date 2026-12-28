from __future__ import annotations

from pathlib import Path
import hashlib
import json
import time

import pandas as pd
import requests


API = "https://api.cbioportal.org/api"
STUDY_ID = "brca_metabric"
PROFILE_ID = "brca_metabric_mrna"
HORIZON_DAYS = 5 * 365.25

PATIENT_ATTRIBUTES = [
    "AGE_AT_DIAGNOSIS",
    "BREAST_SURGERY",
    "CHEMOTHERAPY",
    "CLAUDIN_SUBTYPE",
    "COHORT",
    "ER_IHC",
    "HORMONE_THERAPY",
    "LYMPH_NODES_EXAMINED_POSITIVE",
    "NPI",
    "OS_MONTHS",
    "OS_STATUS",
    "RFS_MONTHS",
    "RFS_STATUS",
    "RADIO_THERAPY",
    "SEX",
    "THREEGENE",
    "VITAL_STATUS",
]

SAMPLE_ATTRIBUTES = [
    "CANCER_TYPE",
    "CANCER_TYPE_DETAILED",
    "ER_STATUS",
    "GRADE",
    "HER2_STATUS",
    "PR_STATUS",
    "SAMPLE_TYPE",
    "TUMOR_SIZE",
    "TUMOR_STAGE",
]


def api_get(path: str, timeout: int = 180, retries: int = 4):
    last_error = None
    for attempt in range(retries):
        try:
            response = requests.get(f"{API}/{path}", timeout=timeout)
            response.raise_for_status()
            return response.json()
        except Exception as error:
            last_error = error
            if attempt + 1 < retries:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"API GET failed after {retries} attempts: {last_error}")


def api_post(path: str, body: dict, timeout: int = 600, retries: int = 4):
    last_error = None
    for attempt in range(retries):
        try:
            response = requests.post(
                f"{API}/{path}",
                json=body,
                timeout=timeout,
            )
            response.raise_for_status()
            return response.json()
        except Exception as error:
            last_error = error
            if attempt + 1 < retries:
                time.sleep(3 ** attempt)
    raise RuntimeError(f"API POST failed after {retries} attempts: {last_error}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_clinical(
    clinical_type: str,
    ids: list[str],
    attribute_ids: list[str],
) -> pd.DataFrame:
    rows = []
    batch_size = 400
    for start in range(0, len(ids), batch_size):
        batch = ids[start:start + batch_size]
        body = {
            "attributeIds": attribute_ids,
            "ids": batch,
        }
        response = api_post(
            f"studies/{STUDY_ID}/clinical-data/fetch"
            f"?clinicalDataType={clinical_type}&projection=DETAILED",
            body,
        )
        rows.extend(response)
        print(
            f"Fetched {clinical_type} clinical data "
            f"{min(start + batch_size, len(ids))}/{len(ids)}"
        )
    if not rows:
        raise RuntimeError(f"No {clinical_type} clinical records returned")
    frame = pd.DataFrame(rows)
    column = "patientId" if clinical_type == "PATIENT" else "sampleId"
    pivot = frame.pivot_table(
        index=column,
        columns="clinicalAttributeId",
        values="value",
        aggfunc="first",
    )
    pivot.columns.name = None
    return pivot.reset_index().rename(columns={column: "patient_id" if clinical_type == "PATIENT" else "sample_id"})


def fetch_expression(sample_ids: list[str]) -> pd.DataFrame:
    batches = []
    batch_size = 100
    batch_directory = Path("data/interim/metabric_expression_batches")
    batch_directory.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(sample_ids), batch_size):
        batch = sample_ids[start:start + batch_size]
        batch_path = batch_directory / f"batch_{start // batch_size:04d}.pkl"
        if batch_path.exists():
            pivot = pd.read_pickle(batch_path)
            batches.append(pivot)
            print(
                f"Loaded cached expression "
                f"{min(start + batch_size, len(sample_ids))}/{len(sample_ids)}",
                flush=True,
            )
            continue
        body = {"sampleIds": batch}
        response = api_post(
            f"molecular-profiles/{PROFILE_ID}/molecular-data/fetch"
            "?projection=DETAILED",
            body,
            timeout=600,
        )
        frame = pd.DataFrame(response)
        if frame.empty:
            raise RuntimeError(
                f"Expression batch empty for samples {start + 1}-{start + len(batch)}"
            )
        frame["hugoGeneSymbol"] = frame["gene"].apply(
            lambda value: value.get("hugoGeneSymbol") if isinstance(value, dict) else None
        )
        pivot = frame.pivot_table(
            index="sampleId",
            columns="hugoGeneSymbol",
            values="value",
            aggfunc="first",
        )
        pivot.columns.name = None
        pivot.to_pickle(batch_path)
        batches.append(pivot)
        print(
            f"Fetched expression "
            f"{min(start + batch_size, len(sample_ids))}/{len(sample_ids)}",
            flush=True,
        )

    expression = pd.concat(batches, axis=0)
    expression = expression.groupby(level=0).first()
    duplicate_symbols = expression.columns.duplicated()
    if duplicate_symbols.any():
        expression = expression.loc[:, ~duplicate_symbols]
    return expression


def event_from_status(status: object) -> bool:
    text = str(status).strip().upper()
    return text.startswith("1") or "DECEASED" in text


def main() -> None:
    raw = Path("data/raw/api")
    interim = Path("data/interim")
    processed = Path("data/processed")
    tables = Path("results/tables")
    for directory in (interim, processed, tables):
        directory.mkdir(parents=True, exist_ok=True)

    samples = api_get(
        f"studies/{STUDY_ID}/samples"
        "?projection=DETAILED&pageSize=10000000&pageNumber=0"
    )
    sample_metadata = pd.DataFrame(samples)
    sample_metadata.to_csv(interim / "metabric_sample_metadata.csv", index=False)

    primary_samples = sample_metadata.loc[
        sample_metadata["sampleType"].eq("Primary Solid Tumor")
    ].copy()
    sample_lists = api_get(
        f"studies/{STUDY_ID}/sample-lists"
        "?projection=DETAILED&pageSize=10000000&pageNumber=0"
    )
    metabric_microarray = next(
        (
            item for item in sample_lists
            if item.get("sampleListId") == "brca_metabric_2012"
        ),
        None,
    )
    if metabric_microarray is None:
        raise RuntimeError("Official METABRIC microarray sample list not found")
    sample_ids = sorted(metabric_microarray["sampleIds"])
    patient_ids = sorted(primary_samples["patientId"].dropna().unique().tolist())

    patient_flow = [{
        "step": "source_sample_records",
        "count": len(sample_metadata),
    }]
    patient_flow.append({
        "step": "primary_tumor_samples",
        "count": len(primary_samples),
    })

    patient_clinical_path = interim / "metabric_patient_clinical_api.csv"
    sample_clinical_path = interim / "metabric_sample_clinical_api.csv"
    if patient_clinical_path.exists():
        patient_clinical = pd.read_csv(patient_clinical_path)
        print("Loaded cached patient clinical data", flush=True)
    else:
        patient_clinical = fetch_clinical("PATIENT", patient_ids, PATIENT_ATTRIBUTES)
        patient_clinical.to_csv(patient_clinical_path, index=False)

    if sample_clinical_path.exists():
        sample_clinical = pd.read_csv(sample_clinical_path)
        print("Loaded cached sample clinical data", flush=True)
    else:
        sample_clinical = fetch_clinical("SAMPLE", sample_ids, SAMPLE_ATTRIBUTES)
        sample_clinical.to_csv(sample_clinical_path, index=False)

    if "OS_MONTHS" not in patient_clinical.columns:
        raise RuntimeError("OS_MONTHS was not returned by METABRIC clinical API")
    if "OS_STATUS" not in patient_clinical.columns:
        raise RuntimeError("OS_STATUS was not returned by METABRIC clinical API")

    patient_clinical["patient_id"] = patient_clinical["patient_id"].astype(str)
    patient_clinical["time_days"] = (
        pd.to_numeric(patient_clinical["OS_MONTHS"], errors="coerce") * 30.4375
    )
    patient_clinical["event"] = patient_clinical["OS_STATUS"].map(event_from_status)

    sex_missing = patient_clinical["SEX"].isna() if "SEX" in patient_clinical.columns else pd.Series(False, index=patient_clinical.index)
    sex_male = patient_clinical["SEX"].astype(str).str.upper().eq("MALE") if "SEX" in patient_clinical.columns else pd.Series(False, index=patient_clinical.index)

    eligible = patient_clinical.loc[
        patient_clinical["time_days"].notna()
        & (patient_clinical["time_days"] > 0)
        & ~sex_male
    ].copy()
    patient_flow.append({
        "step": "missing_survival_or_male_excluded",
        "count": len(eligible),
    })

    if "sample_id" not in sample_clinical.columns:
        raise RuntimeError("Sample-to-patient mapping missing")
    # The API response is sample-level, but the pivot helper currently labels
    # it as patient_id. Reconstruct the patient mapping from source sample metadata.
    sample_clinical = sample_clinical.rename(columns={"patient_id": "sample_id"})
    sample_to_patient = primary_samples.set_index("sampleId")["patientId"]
    sample_clinical["patient_id"] = sample_clinical["sample_id"].map(sample_to_patient)

    expression = fetch_expression(sample_ids)
    expression.index = expression.index.map(sample_to_patient)
    expression = expression.groupby(level=0).first()

    # Inner join expression, clinical, and primary-sample eligibility.
    common = expression.index.intersection(eligible["patient_id"])
    expression = expression.loc[common]
    eligible = eligible.loc[
        eligible["patient_id"].isin(common)
    ].copy()

    # Collapse duplicate PAM50/subtype fields into clear output names.
    rename_map = {
        "AGE_AT_DIAGNOSIS": "age",
        "CLAUDIN_SUBTYPE": "pam50_subtype",
        "ER_IHC": "er_status",
        "GRADE": "grade",
        "HORMONE_THERAPY": "hormone_therapy",
        "CHEMOTHERAPY": "chemotherapy",
        "RADIO_THERAPY": "radiotherapy",
        "LYMPH_NODES_EXAMINED_POSITIVE": "lymph_nodes_positive",
        "TUMOR_SIZE": "tumor_size",
        "TUMOR_STAGE": "tumor_stage",
    }

    clinical = eligible[[
        "patient_id",
        "time_days",
        "event",
    ]].rename(columns={
        "time_days": "time",
    }).copy()

    for source, target in rename_map.items():
        if source in patient_clinical.columns:
            values = patient_clinical.set_index("patient_id")[source]
            clinical[target] = clinical["patient_id"].map(values)

    sample_summary = sample_clinical.groupby("patient_id").first().reset_index()
    for source, target in {
        "ER_STATUS": "er_status_sample",
        "HER2_STATUS": "her2_status",
        "GRADE": "grade_sample",
        "PR_STATUS": "pr_status",
        "TUMOR_SIZE": "tumor_size_sample",
        "TUMOR_STAGE": "tumor_stage_sample",
    }.items():
        if source in sample_summary.columns:
            clinical[target] = clinical["patient_id"].map(
                sample_summary.set_index("patient_id")[source]
            )

    # Analysis horizon: clamp follow-up and censor all events after 5 years.
    original_events = clinical["event"].copy()
    original_time = clinical["time"].copy()
    clinical["event"] = (
        original_events.astype(bool)
        & (original_time <= HORIZON_DAYS)
    )
    clinical["time"] = original_time.clip(upper=HORIZON_DAYS)

    patient_flow.append({
        "step": "expression_clinical_inner_join",
        "count": len(clinical),
    })
    patient_flow.append({
        "step": "eligible_at_five_year_horizon",
        "count": len(clinical),
    })

    expression.to_csv(processed / "metabric_expression.csv")
    clinical.to_csv(processed / "metabric_clinical.csv", index=False)
    pd.DataFrame(patient_flow).to_csv(
        tables / "metabric_patient_flow.csv",
        index=False,
    )

    event_count = int(clinical["event"].sum())
    manifest = {
        "cohort": "METABRIC",
        "study_id": STUDY_ID,
        "molecular_profile_id": PROFILE_ID,
        "source": "official cBioPortal REST API",
        "source_sample_count": len(sample_metadata),
        "primary_sample_count": len(primary_samples),
        "patient_count": len(clinical),
        "event_count_at_5_years": event_count,
        "gene_count": len(expression.columns),
        "horizon_days": HORIZON_DAYS,
        "expression_sha256": sha256(processed / "metabric_expression.csv"),
        "clinical_sha256": sha256(processed / "metabric_clinical.csv"),
    }
    (processed / "metabric_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(manifest, indent=2))
    print(pd.DataFrame(patient_flow).to_string(index=False))


if __name__ == "__main__":
    main()
