from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import csv
import re
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxnetSurvivalAnalysis

from src.calibration import (
    bootstrap_calibration,
    calibration_deciles,
    calibration_metrics,
    target_recalibration,
)
from src.data import load_cohort
from src.models import survival_y


HORIZON_DAYS = 5 * 365.25
TOP_FEATURES = 500
L1_RATIO = 0.9
ALPHA = 0.04084238652674522


def survival_arrays(clinical: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    time = clinical["time"].astype(float).to_numpy()
    event = clinical["event"].astype(bool).to_numpy()
    return time, event


def event_from_status(value: object) -> bool:
    text = str(value).strip().upper()
    return text.startswith("1") or "DECEASED" in text


def load_original_clinical(cohort: str) -> pd.DataFrame:
    processed = pd.read_csv(f"data/processed/{cohort}_clinical.csv")
    if cohort in {"metabric", "tcga"}:
        path = Path(f"data/interim/{cohort}_patient_clinical_api.csv")
        raw = pd.read_csv(path)
        time = pd.to_numeric(raw["OS_MONTHS"], errors="coerce") * 30.4375
        event = raw["OS_STATUS"].map(event_from_status)
        original = pd.DataFrame({
            "patient_id": raw["patient_id"].astype(str),
            "time": time,
            "event": event,
        })
    else:
        titles = []
        characteristics = {}
        all_titles = []
        for path in sorted(Path("data/raw/scanb").glob("*series_matrix.txt")):
            with path.open("r", encoding="utf-8") as stream:
                for line in stream:
                    if line.startswith("!Sample_title"):
                        fields = next(csv.reader([line], delimiter="\t"), [])
                        titles = [
                            value.strip().strip('"')
                            for value in fields[1:]
                        ]
                        all_titles.extend(titles)
                    elif line.startswith("!Sample_characteristics_ch1"):
                        fields = next(csv.reader([line], delimiter="\t"), [])
                        values = [
                            value.strip().strip('"')
                            for value in fields[1:]
                        ]
                        first = values[0] if values else ""
                        key = first.split(":", 1)[0].strip() if ":" in first else first
                        for title, value in zip(titles, values):
                            if title not in characteristics:
                                characteristics[title] = {}
                            value = value.split(":", 1)[1].strip() if ":" in value else value
                            characteristics[title][key] = value
        rows = []
        for title in all_titles:
            fields = characteristics.get(title, {})
            if re.search(r"repl$", title, flags=re.IGNORECASE):
                continue
            rows.append({
                "patient_id": title,
                "time": pd.to_numeric(fields.get("overall survival days"), errors="coerce"),
                "event": event_from_status(fields.get("overall survival event")),
            })
        original = pd.DataFrame(rows)
    return processed[["patient_id"]].merge(
        original,
        on="patient_id",
        how="left",
        validate="one_to_one",
    )


def source_gene_list(
    metabric_expression: pd.DataFrame,
    tcga_expression: pd.DataFrame,
) -> pd.Index:
    shared = metabric_expression.columns.intersection(tcga_expression.columns)
    metabric_shared = metabric_expression.loc[:, shared]
    variances = metabric_shared.to_numpy(dtype=float).var(axis=0)
    top_indices = np.argsort(variances)[-TOP_FEATURES:]
    return metabric_shared.columns[top_indices]


def source_model_fit(
    metabric_expression: pd.DataFrame,
    metabric_clinical: pd.DataFrame,
    train_genes: pd.Index,
) -> tuple[CoxnetSurvivalAnalysis, SimpleImputer, StandardScaler]:
    selected = metabric_expression.loc[:, train_genes]
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    train_imputed = imputer.fit_transform(selected)
    train_h1 = scaler.fit_transform(train_imputed)
    y_train = survival_y(metabric_clinical, horizon=HORIZON_DAYS)
    model = CoxnetSurvivalAnalysis(
        l1_ratio=L1_RATIO,
        alphas=np.asarray([ALPHA]),
        fit_baseline_model=True,
    )
    model.fit(train_h1, y_train)
    return model, imputer, scaler


def predicted_survival(
    model: CoxnetSurvivalAnalysis,
    matrix: np.ndarray,
) -> np.ndarray:
    functions = model.predict_survival_function(
        matrix,
        alpha=ALPHA,
    )
    return np.asarray([
        float(function(HORIZON_DAYS))
        for function in functions
    ])


def internal_cross_fitted_predictions(
    metabric_expression: pd.DataFrame,
    metabric_clinical: pd.DataFrame,
    train_genes: pd.Index,
) -> np.ndarray:
    expression = metabric_expression.loc[:, train_genes]
    event = metabric_clinical["event"].to_numpy(dtype=bool)
    y = survival_y(metabric_clinical, horizon=HORIZON_DAYS)
    predictions = np.full(len(expression), np.nan)
    outer = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )
    for train_index, test_index in outer.split(expression, event):
        imputer = SimpleImputer(strategy="median")
        train_imputed = imputer.fit_transform(expression.iloc[train_index])
        test_imputed = imputer.transform(expression.iloc[test_index])
        scaler = StandardScaler()
        train_h1 = scaler.fit_transform(train_imputed)
        test_h1 = scaler.transform(test_imputed)
        model = CoxnetSurvivalAnalysis(
            l1_ratio=L1_RATIO,
            alphas=np.asarray([ALPHA]),
            fit_baseline_model=True,
        )
        model.fit(train_h1, y[train_index])
        predictions[test_index] = predicted_survival(model, test_h1)
    if np.isnan(predictions).any():
        raise RuntimeError("Internal cross-fitted predictions contain missing values")
    return predictions


def external_predictions(
    metabric_expression: pd.DataFrame,
    metabric_clinical: pd.DataFrame,
    target_expression: pd.DataFrame,
    target_clinical: pd.DataFrame,
    train_genes: pd.Index,
    missing_gene_rule: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    source_model, source_imputer, source_scaler = source_model_fit(
        metabric_expression,
        metabric_clinical,
        train_genes,
    )
    target_selected = target_expression.loc[
        :,
        target_expression.columns.intersection(train_genes),
    ]
    target_h1 = np.zeros((len(target_selected), TOP_FEATURES))
    present_genes = train_genes.intersection(target_selected.columns)
    present_positions = [
        int(np.where(train_genes.to_numpy() == gene)[0][0])
        for gene in present_genes
    ]
    target_scaler = StandardScaler()
    target_h1[:, present_positions] = target_scaler.fit_transform(
        target_selected.loc[:, present_genes]
    )
    if missing_gene_rule:
        target_h1[:, [index for index in range(TOP_FEATURES) if index not in present_positions]] = 0.0
    source_risk = source_model.predict(target_h1)
    source_survival = predicted_survival(source_model, target_h1)
    return source_survival, source_risk, target_h1


def main() -> None:
    metabric_expression, metabric_clinical = load_cohort(
        "data/processed/metabric_expression.csv",
        "data/processed/metabric_clinical.csv",
    )
    tcga_expression, tcga_clinical = load_cohort(
        "data/processed/tcga_expression.csv",
        "data/processed/tcga_clinical.csv",
    )
    scanb_expression, scanb_clinical = load_cohort(
        "data/processed/scanb_expression.csv",
        "data/processed/scanb_clinical.csv",
    )
    train_genes = source_gene_list(metabric_expression, tcga_expression)

    internal_survival = internal_cross_fitted_predictions(
        metabric_expression,
        metabric_clinical,
        train_genes,
    )
    internal_original = load_original_clinical("metabric")
    internal_time = internal_original["time"].to_numpy(dtype=float)
    internal_event = internal_original["event"].to_numpy(dtype=bool)
    internal_calibration = calibration_metrics(
        internal_survival,
        internal_time,
        internal_event,
        HORIZON_DAYS,
    )
    internal_deciles = calibration_deciles(
        internal_survival,
        internal_time,
        internal_event,
        HORIZON_DAYS,
    )
    internal_deciles["cohort"] = "metabric"
    internal_deciles["model"] = "raw_cross_fitted"

    calibration_rows = [{
        "cohort": "metabric",
        "model": "raw_cross_fitted",
        "calibration_slope": internal_calibration.calibration_slope,
        "calibration_intercept": internal_calibration.calibration_intercept,
        "calibration_in_large": internal_calibration.calibration_in_large,
        "eligible_count": internal_calibration.eligible_count,
        "weighted_event_count": internal_calibration.weighted_event_count,
        **{
            f"bootstrap_{key}": value
            for key, value in bootstrap_calibration(
                internal_survival,
                internal_time,
                internal_event,
                HORIZON_DAYS,
                samples=1000,
                seed=42,
            ).items()
        },
    }]
    decile_rows = [internal_deciles]
    recalibration_rows = []

    for cohort_name, target_expression, target_clinical, missing_rule in (
        ("tcga", tcga_expression, tcga_clinical, False),
        ("scanb", scanb_expression, scanb_clinical, True),
    ):
        raw_survival, source_risk, _ = external_predictions(
            metabric_expression,
            metabric_clinical,
            target_expression,
            target_clinical,
            train_genes,
            missing_rule,
        )
        target_original = load_original_clinical(cohort_name)
        target_time = target_original["time"].to_numpy(dtype=float)
        target_event = target_original["event"].to_numpy(dtype=bool)
        raw_calibration = calibration_metrics(
            raw_survival,
            target_time,
            target_event,
            HORIZON_DAYS,
        )
        calibration_rows.append({
            "cohort": cohort_name,
            "model": "raw_source",
            "calibration_slope": raw_calibration.calibration_slope,
            "calibration_intercept": raw_calibration.calibration_intercept,
            "calibration_in_large": raw_calibration.calibration_in_large,
            "eligible_count": raw_calibration.eligible_count,
            "weighted_event_count": raw_calibration.weighted_event_count,
            **{
                f"bootstrap_{key}": value
                for key, value in bootstrap_calibration(
                    raw_survival,
                    target_time,
                    target_event,
                    HORIZON_DAYS,
                    samples=1000,
                    seed=42,
                ).items()
            },
        })
        raw_deciles = calibration_deciles(
            raw_survival,
            target_time,
            target_event,
            HORIZON_DAYS,
        )
        raw_deciles["cohort"] = cohort_name
        raw_deciles["model"] = "raw_source"
        decile_rows.append(raw_deciles)

        recal_survival, recal_slope, recal_loglik = target_recalibration(
            source_risk,
            target_time,
            target_event,
            HORIZON_DAYS,
        )
        recal_calibration = calibration_metrics(
            recal_survival,
            target_time,
            target_event,
            HORIZON_DAYS,
        )
        calibration_rows.append({
            "cohort": cohort_name,
            "model": "target_recalibrated_oracle",
            "calibration_slope": recal_calibration.calibration_slope,
            "calibration_intercept": recal_calibration.calibration_intercept,
            "calibration_in_large": recal_calibration.calibration_in_large,
            "eligible_count": recal_calibration.eligible_count,
            "weighted_event_count": recal_calibration.weighted_event_count,
        })
        recal_deciles = calibration_deciles(
            recal_survival,
            target_time,
            target_event,
            HORIZON_DAYS,
        )
        recal_deciles["cohort"] = cohort_name
        recal_deciles["model"] = "target_recalibrated_oracle"
        decile_rows.append(recal_deciles)
        recalibration_rows.append({
            "cohort": cohort_name,
            "source_risk_coefficient": recal_slope,
            "target_log_likelihood": recal_loglik,
            "label": "target_outcome_recalibrated_oracle",
        })

    output = Path("results/tables")
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(calibration_rows).to_csv(
        output / "m4_1_calibration.csv",
        index=False,
    )
    pd.concat(decile_rows, ignore_index=True).to_csv(
        output / "m4_1_deciles.csv",
        index=False,
    )
    pd.DataFrame(recalibration_rows).to_csv(
        output / "m4_1_recalibration.csv",
        index=False,
    )
    print(json.dumps(calibration_rows, indent=2))


if __name__ == "__main__":
    main()
