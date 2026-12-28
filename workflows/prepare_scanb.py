from __future__ import annotations

from pathlib import Path
import csv
import gzip
import hashlib
import json
import re

import pandas as pd


HORIZON_DAYS = 5 * 365.25
RAW = Path("data/raw/scanb")
INTERIM = Path("data/interim/scanb")
PROCESSED = Path("data/processed")
TABLES = Path("results/tables")
EXPRESSION = RAW / (
    "GSE96058_gene_expression_3273_samples_and_136_replicates_transformed.csv.gz"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_characteristics_line(line: str) -> tuple[str, list[str]]:
    fields = next(csv.reader([line], delimiter="\t"), [])
    if len(fields) < 2:
        return "", []
    values = [value.strip().strip('"') for value in fields[1:]]
    first = values[0] if values else ""
    key = first.split(":", 1)[0].strip() if ":" in first else first
    return key, values


def parse_series_matrix(path: Path) -> tuple[list[str], dict[str, dict[str, str]]]:
    titles: list[str] = []
    characteristics: dict[str, dict[str, str]] = {}
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("!Sample_title"):
                fields = next(csv.reader([line], delimiter="\t"), [])
                titles = [
                    value.strip().strip('"')
                    for value in fields[1:]
                ]
                continue
            if line.startswith("!Sample_characteristics_ch1"):
                key, values = parse_characteristics_line(line)
                if not key:
                    continue
                for title, value in zip(titles, values):
                    if title not in characteristics:
                        characteristics[title] = {}
                    value = value.strip()
                    if ":" in value:
                        value = value.split(":", 1)[1].strip()
                    characteristics[title][key] = value
    return titles, characteristics


def event_from_value(value: object) -> bool:
    text = str(value).strip().lower()
    return text in {"1", "true", "deceased", "dead", "event"}


def main() -> None:
    INTERIM.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)

    matrix_paths = sorted(RAW.glob("*series_matrix.txt"))
    if not matrix_paths:
        raise RuntimeError("SCAN-B/GSE96058 series matrices are missing")

    all_titles: list[str] = []
    all_characteristics: dict[str, dict[str, str]] = {}
    for matrix_path in matrix_paths:
        titles, characteristics = parse_series_matrix(matrix_path)
        all_titles.extend(titles)
        all_characteristics.update(characteristics)

    all_titles = list(dict.fromkeys(all_titles))
    replicate_titles = [
        title for title in all_titles
        if re.search(r"repl$", title, flags=re.IGNORECASE)
    ]
    primary_titles = [
        title for title in all_titles
        if title not in replicate_titles
    ]

    if len(all_titles) != 3409:
        raise RuntimeError(
            f"Unexpected SCAN-B sample count: found {len(all_titles)}, expected 3409"
        )
    if len(primary_titles) != 3273:
        raise RuntimeError(
            f"Unexpected SCAN-B primary count: found {len(primary_titles)}, expected 3273"
        )
    if len(replicate_titles) != 136:
        raise RuntimeError(
            f"Unexpected SCAN-B replicate count: found {len(replicate_titles)}, expected 136"
        )

    clinical_rows = []
    for title in primary_titles:
        fields = all_characteristics.get(title, {})
        time_days = fields.get("overall survival days")
        event_value = fields.get("overall survival event")
        clinical_rows.append({
            "patient_id": title,
            "time": pd.to_numeric(time_days, errors="coerce"),
            "event": event_from_value(event_value),
            "age": pd.to_numeric(fields.get("age at diagnosis"), errors="coerce"),
            "tumor_size": pd.to_numeric(fields.get("tumor size"), errors="coerce"),
            "lymph_node_status": fields.get("lymph node status"),
            "lymph_node_group": fields.get("lymph node group"),
            "er_status": fields.get("er status"),
            "pgr_status": fields.get("pgr status"),
            "her2_status": fields.get("her2 status"),
            "ki67_status": fields.get("ki67 status"),
            "nhg": fields.get("nhg"),
            "pam50_subtype": fields.get("pam50 subtype"),
            "endocrine_treated": fields.get("endocrine treated"),
            "chemo_treated": fields.get("chemo treated"),
        })
    clinical = pd.DataFrame(clinical_rows)

    original_time = clinical["time"].copy()
    original_event = clinical["event"].copy()
    clinical = clinical.loc[
        clinical["time"].notna()
        & (clinical["time"] > 0)
    ].copy()
    original_time = original_time.loc[clinical.index]
    original_event = original_event.loc[clinical.index]
    clinical["event"] = (
        original_event.astype(bool)
        & (original_time <= HORIZON_DAYS)
    )
    clinical["time"] = original_time.clip(upper=HORIZON_DAYS)

    if not EXPRESSION.is_file():
        raise RuntimeError(f"Missing SCAN-B expression archive: {EXPRESSION}")

    chunks = []
    primary_set = set(primary_titles)
    used_columns: set[str] | None = None
    for chunk_number, chunk in enumerate(
        pd.read_csv(
            EXPRESSION,
            compression="gzip",
            index_col=0,
            chunksize=500,
            low_memory=False,
        )
    ):
        sample_columns = [
            column for column in chunk.columns
            if str(column) in primary_set
        ]
        selected = chunk.loc[:, sample_columns]
        selected.index = selected.index.astype(str)
        selected = selected.groupby(level=0).first()
        chunks.append(selected)
        if used_columns is None:
            used_columns = set(sample_columns)
        else:
            used_columns.update(sample_columns)
        print(
            f"Read expression chunk {chunk_number + 1}; "
            f"primary columns={len(sample_columns)}",
            flush=True,
        )

    expression = pd.concat(chunks, axis=0)
    expression = expression.loc[:, ~expression.columns.duplicated()]
    expression = expression.groupby(level=0).first()
    expression = expression.transpose()
    expression.index.name = "patient_id"

    common = expression.index.intersection(clinical["patient_id"])
    expression = expression.loc[common]
    clinical = clinical.loc[
        clinical["patient_id"].isin(common)
    ].copy()

    # Preserve exact patient order.
    clinical = (
        clinical.set_index("patient_id")
        .loc[expression.index]
        .reset_index()
    )

    expression.to_csv(PROCESSED / "scanb_expression.csv")
    clinical.to_csv(PROCESSED / "scanb_clinical.csv", index=False)
    pd.DataFrame([
        {"step": "source_records", "count": len(all_titles)},
        {"step": "technical_replicates_removed", "count": len(replicate_titles)},
        {"step": "primary_samples", "count": len(primary_titles)},
        {"step": "missing_or_nonpositive_survival_removed", "count": len(clinical)},
        {"step": "eligible_at_five_year_horizon", "count": len(clinical)},
    ]).to_csv(TABLES / "scanb_patient_flow.csv", index=False)

    manifest = {
        "cohort": "SCAN-B",
        "geo_accession": "GSE96058",
        "source": "NCBI GEO public supplementary data",
        "source_sample_count": len(all_titles),
        "primary_sample_count": len(primary_titles),
        "technical_replicate_count_removed": len(replicate_titles),
        "patient_count": len(clinical),
        "event_count_at_5_years": int(clinical["event"].sum()),
        "gene_count": len(expression.columns),
        "horizon_days": HORIZON_DAYS,
        "expression_transform": "GEO transformed values; no additional transform",
        "expression_sha256": sha256(PROCESSED / "scanb_expression.csv"),
        "clinical_sha256": sha256(PROCESSED / "scanb_clinical.csv"),
    }
    (PROCESSED / "scanb_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
