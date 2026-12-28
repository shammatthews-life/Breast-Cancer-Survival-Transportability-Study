from pathlib import Path

import pandas as pd


def find_file(root: Path, candidates: tuple[str, ...]) -> Path:
    for name in candidates:
        matches = list(root.rglob(name))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"Could not find any of {candidates} below {root}")


def read_expression(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", comment="#")
    gene_column = "Hugo_Symbol" if "Hugo_Symbol" in df.columns else "NAME"
    sample_columns = [
        column for column in df.columns
        if column not in {gene_column, "Entrez_Gene_Id", "gene_id"}
    ]
    df = df.loc[df[gene_column].notna() & (df[gene_column] != ""), [gene_column] + sample_columns]
    df = df.drop_duplicates(gene_column).set_index(gene_column)
    df = df.loc[:, ~df.columns.duplicated()]
    return df.transpose()


def prepare_cohort(cohort: str, expression_names: tuple[str, ...]) -> None:
    root = Path("data/raw") / cohort
    clinical = find_file(
        root,
        (
            "data_clinical_patient.txt",
            "data_clinical.txt",
            "data_clinical_patient.tsv",
        ),
    )
    expression = find_file(root, expression_names)

    expression_df = read_expression(expression)
    expression_df.index = expression_df.index.str.replace(r"-01.*$", "", regex=True)
    expression_df = expression_df.groupby(level=0).first()

    clinical_df = pd.read_csv(clinical, sep="\t", comment="#")
    lower = {column.lower(): column for column in clinical_df.columns}

    def get_column(*names: str) -> str | None:
        for name in names:
            if name.lower() in lower:
                return lower[name.lower()]
        return None

    id_column = get_column("PATIENT_ID", "Patient ID", "Sample Identifier")
    time_column = get_column("OS_MONTHS", "Overall Survival (Months)", "months")
    event_column = get_column("OS_STATUS", "Overall Survival Status", "vital_status")
    if id_column is None:
        raise ValueError(f"Could not identify patient ID column in {clinical}")
    if time_column is None:
        raise ValueError(f"Could not identify overall-survival time in {clinical}")
    if event_column is None:
        raise ValueError(f"Could not identify overall-survival event in {clinical}")

    output = pd.DataFrame({
        "patient_id": clinical_df[id_column].astype(str),
        "time": pd.to_numeric(clinical_df[time_column].astype(str).str.extract(r"([0-9.]+)", expand=False), errors="coerce") * 30.4375,
        "event": clinical_df[event_column].astype(str).str.upper().str.startswith("1") |
                 clinical_df[event_column].astype(str).str.upper().str.contains("DECEASED"),
    })

    age = get_column("AGE", "Age")
    stage = get_column("AJCC_PATHOLOGIC_STAGE", "Stage")
    grade = get_column("GRADE", "Tumor Grade")
    er = get_column("ER_STATUS_BY_IHC", "ER_STATUS")
    her2 = get_column("HER2_STATUS", "HER2_STATUS_BY_IHC")
    subtype = get_column("PAM50_SUBTYPE", "CLAUDIN_SUBTYPE")
    optional = {
        "age": age,
        "stage": stage,
        "grade": grade,
        "er_status": er,
        "her2_status": her2,
        "pam50_subtype": subtype,
    }
    for name, source in optional.items():
        if source is not None:
            output[name] = clinical_df[source].to_numpy()

    processed = Path("data/processed")
    processed.mkdir(parents=True, exist_ok=True)
    common = expression_df.index.intersection(output["patient_id"])
    expression_df.loc[common].to_csv(processed / f"{cohort}_expression.csv")
    output.loc[output["patient_id"].isin(common)].to_csv(processed / f"{cohort}_clinical.csv", index=False)
    print(f"Prepared {cohort}: {len(common)} patients")


def main() -> None:
    prepare_cohort("metabric", ("data_expression.txt", "data_mrna_illumina_microarray.txt"))
    prepare_cohort("tcga", ("data_mrna_seq_v2_rsem.txt", "data_RNA_Seq_v2_mRNA_median_Zscores.txt"))


if __name__ == "__main__":
    main()
