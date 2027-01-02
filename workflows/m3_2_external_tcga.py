from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sksurv.linear_model import CoxPHSurvivalAnalysis, CoxnetSurvivalAnalysis
from sksurv.metrics import concordance_index_ipcw

from src.combined_cox import paired_bootstrap_delta
from src.data import load_cohort
from src.evaluate import bootstrap_uno_c
from src.models import survival_y
from src.nested_cv import nested_cv


HORIZON_DAYS = 5 * 365.25
TOP_FEATURES = 500


def stage_to_number(value: object) -> float:
    text = str(value).strip().upper()
    if "IV" in text:
        return 4.0
    if "III" in text:
        return 3.0
    if "II" in text:
        return 2.0
    if "I" in text:
        return 1.0
    try:
        return float(text)
    except ValueError:
        return np.nan


def nodal_to_number(value: object) -> float:
    text = str(value).strip().upper()
    if "N3" in text:
        return 3.0
    if "N2" in text:
        return 2.0
    if "N1" in text:
        return 1.0
    if "N0" in text:
        return 0.0
    try:
        return float(text)
    except ValueError:
        return np.nan


def map_pam50(value: object) -> str:
    text = str(value).strip().upper()
    if "LUMA" in text or "LUMINAL A" in text:
        return "LumA"
    if "LUMB" in text or "LUMINAL B" in text:
        return "LumB"
    if "HER2" in text:
        return "Her2"
    if "BASAL" in text:
        return "Basal"
    if "NORMAL" in text:
        return "Normal"
    if "CLAUDIN" in text:
        return "claudin-low"
    return "Unknown"


def fit_clinical_only(
    metabric_clinical: pd.DataFrame,
    tcga_clinical: pd.DataFrame,
) -> np.ndarray:
    train = pd.DataFrame({
        "age": metabric_clinical["age"],
        "stage": metabric_clinical["tumor_stage_sample"],
        "nodes": metabric_clinical["lymph_nodes_positive"],
    })
    test = pd.DataFrame({
        "age": tcga_clinical["age"],
        "stage": tcga_clinical["tumor_stage"].map(stage_to_number),
        "nodes": tcga_clinical["nodal_stage"].map(nodal_to_number),
    })
    train = train.apply(pd.to_numeric, errors="coerce")
    test = test.apply(pd.to_numeric, errors="coerce")
    train = train.fillna(train.median())
    test = test.fillna(train.median())
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train)
    test_scaled = scaler.transform(test)
    model = CoxPHSurvivalAnalysis(alpha=10.0, ties="efron")
    model.fit(train_scaled, survival_y(metabric_clinical, HORIZON_DAYS))
    return model.predict(test_scaled)


def fit_subtype_only(
    metabric_clinical: pd.DataFrame,
    tcga_clinical: pd.DataFrame,
) -> np.ndarray:
    train = pd.get_dummies(
        metabric_clinical["pam50_subtype"].astype(str),
        prefix="subtype",
        dtype=float,
    )
    test = pd.get_dummies(
        tcga_clinical["pam50_subtype"].map(map_pam50),
        prefix="subtype",
        dtype=float,
    )
    train, test = train.align(test, join="outer", axis=1, fill_value=0)
    model = CoxPHSurvivalAnalysis(alpha=10.0, ties="efron")
    model.fit(train.to_numpy(), survival_y(metabric_clinical, HORIZON_DAYS))
    return model.predict(test.to_numpy())


def main() -> None:
    metabric_expression, metabric_clinical = load_cohort(
        "data/processed/metabric_expression.csv",
        "data/processed/metabric_clinical.csv",
    )
    tcga_expression, tcga_clinical = load_cohort(
        "data/processed/tcga_expression.csv",
        "data/processed/tcga_clinical.csv",
    )
    shared = metabric_expression.columns.intersection(tcga_expression.columns)
    metabric_expression = metabric_expression.loc[:, shared]
    tcga_expression = tcga_expression.loc[:, shared]

    y_train = survival_y(metabric_clinical, horizon=HORIZON_DAYS)
    y_test = survival_y(tcga_clinical, horizon=HORIZON_DAYS)
    tcga_events_at_horizon = int(
        (
            tcga_clinical["event"].astype(bool)
            & (tcga_clinical["time"].astype(float) <= HORIZON_DAYS)
        ).sum()
    )

    cv_summary = nested_cv(
        metabric_expression,
        metabric_clinical,
        y_train,
        horizon=HORIZON_DAYS,
        l1_ratios=[0.1, 0.5, 0.9],
        seed=42,
        outer_folds=5,
        inner_folds=3,
        repeats=1,
        top_features=TOP_FEATURES,
        use_gpu=True,
    )
    selected_ratio = float(np.median([
        result.l1_ratio for result in cv_summary.folds
    ]))
    selected_alpha = float(np.median([
        result.selected_alpha for result in cv_summary.folds
    ]))

    variances = metabric_expression.to_numpy(dtype=float).var(axis=0)
    top_indices = np.argsort(variances)[-TOP_FEATURES:]
    train_genes = metabric_expression.columns[top_indices]
    metabric_selected = metabric_expression.loc[:, train_genes]
    tcga_selected = tcga_expression.loc[:, train_genes]

    train_imputer = SimpleImputer(strategy="median")
    train_scaler = StandardScaler()
    target_scaler = StandardScaler()
    train_imputed = train_imputer.fit_transform(metabric_selected)
    train_h1 = train_scaler.fit_transform(train_imputed)
    target_h1 = target_scaler.fit_transform(tcga_selected)

    expression_model = CoxnetSurvivalAnalysis(
        l1_ratio=selected_ratio,
        alphas=np.asarray([selected_alpha]),
        fit_baseline_model=True,
    )
    expression_model.fit(train_h1, y_train)
    expression_risk = expression_model.predict(target_h1)

    clinical_risk = fit_clinical_only(metabric_clinical, tcga_clinical)
    subtype_risk = fit_subtype_only(metabric_clinical, tcga_clinical)

    expression_c = concordance_index_ipcw(
        y_train,
        y_test,
        expression_risk,
        tau=HORIZON_DAYS,
    )[0]
    clinical_c = concordance_index_ipcw(
        y_train,
        y_test,
        clinical_risk,
        tau=HORIZON_DAYS,
    )[0]
    subtype_c = concordance_index_ipcw(
        y_train,
        y_test,
        subtype_risk,
        tau=HORIZON_DAYS,
    )[0]

    expression_ci = bootstrap_uno_c(
        y_train,
        y_test,
        expression_risk,
        tau=HORIZON_DAYS,
        samples=1000,
        seed=42,
    )
    clinical_ci = bootstrap_uno_c(
        y_train,
        y_test,
        clinical_risk,
        tau=HORIZON_DAYS,
        samples=1000,
        seed=42,
    )
    delta_mean, delta_lower, delta_upper = paired_bootstrap_delta(
        y_train,
        y_test,
        clinical_risk,
        expression_risk,
        tau=HORIZON_DAYS,
        samples=1000,
        seed=42,
    )

    output = Path("results/tables")
    output.mkdir(parents=True, exist_ok=True)
    rows = [{
        "cohort": "tcga",
        "model": "elastic_net_expression_h1",
        "uno_c": expression_c,
        "bootstrap_mean": expression_ci["mean"],
        "bootstrap_lower": expression_ci["lower"],
        "bootstrap_upper": expression_ci["upper"],
        "selected_l1_ratio": selected_ratio,
        "selected_alpha": selected_alpha,
        "top_features": TOP_FEATURES,
        "patient_count": len(tcga_clinical),
        "event_count_at_5_years": tcga_events_at_horizon,
    }, {
        "cohort": "tcga",
        "model": "clinical_only",
        "uno_c": clinical_c,
        "bootstrap_mean": clinical_ci["mean"],
        "bootstrap_lower": clinical_ci["lower"],
        "bootstrap_upper": clinical_ci["upper"],
        "patient_count": len(tcga_clinical),
        "event_count_at_5_years": tcga_events_at_horizon,
    }, {
        "cohort": "tcga",
        "model": "pam50_subtype",
        "uno_c": subtype_c,
        "patient_count": len(tcga_clinical),
        "event_count_at_5_years": tcga_events_at_horizon,
    }]
    pd.DataFrame(rows).to_csv(
        output / "m3_2_tcga_external.csv",
        index=False,
    )
    lock = {
        "external_cohort": "tcga",
        "evaluation_horizon_days": HORIZON_DAYS,
        "primary_harmonization": "H1_within_cohort_gene_zscore",
        "selected_l1_ratio": selected_ratio,
        "selected_alpha": selected_alpha,
        "top_features": TOP_FEATURES,
        "expression_c_index": expression_c,
        "clinical_c_index": clinical_c,
        "subtype_c_index": subtype_c,
        "paired_delta_mean": delta_mean,
        "paired_delta_lower": delta_lower,
        "paired_delta_upper": delta_upper,
        "patient_count": len(tcga_clinical),
        "event_count_at_5_years": tcga_events_at_horizon,
        "external_evaluation_completed_once": True,
    }
    (output / "m3_2_lock.json").write_text(
        json.dumps(lock, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(lock, indent=2))


if __name__ == "__main__":
    main()
