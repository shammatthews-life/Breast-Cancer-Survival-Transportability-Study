from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxPHSurvivalAnalysis, CoxnetSurvivalAnalysis
from sksurv.metrics import concordance_index_ipcw

from src.combined_cox import paired_bootstrap_delta
from src.data import load_cohort
from src.evaluate import bootstrap_uno_c
from src.models import survival_y


HORIZON_DAYS = 5 * 365.25
TOP_FEATURES = 500
SELECTED_L1_RATIO = 0.9
SELECTED_ALPHA = 0.04084238652674522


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


def lymph_node_number(value: object) -> float:
    text = str(value).strip().upper()
    if "POSITIVE" in text or "NODEPOSITIVE" in text:
        return 1.0
    if "NEGATIVE" in text or "NODENEGATIVE" in text:
        return 0.0
    try:
        return float(text)
    except ValueError:
        return np.nan


def fit_clinical_only(
    metabric_clinical: pd.DataFrame,
    scanb_clinical: pd.DataFrame,
) -> np.ndarray:
    train = pd.DataFrame({
        "age": metabric_clinical["age"],
        "tumor_size": metabric_clinical["tumor_size_sample"],
        "nodes": metabric_clinical["lymph_nodes_positive"],
    })
    test = pd.DataFrame({
        "age": scanb_clinical["age"],
        "tumor_size": scanb_clinical["tumor_size"],
        "nodes": scanb_clinical["lymph_node_status"].map(lymph_node_number),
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
    scanb_clinical: pd.DataFrame,
) -> np.ndarray:
    train = pd.get_dummies(
        metabric_clinical["pam50_subtype"].astype(str),
        prefix="subtype",
        dtype=float,
    )
    test = pd.get_dummies(
        scanb_clinical["pam50_subtype"].map(map_pam50),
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
    tcga_expression, _ = load_cohort(
        "data/processed/tcga_expression.csv",
        "data/processed/tcga_clinical.csv",
    )
    scanb_expression, scanb_clinical = load_cohort(
        "data/processed/scanb_expression.csv",
        "data/processed/scanb_clinical.csv",
    )
    frozen_shared = metabric_expression.columns.intersection(
        tcga_expression.columns
    )
    frozen_metabric = metabric_expression.loc[:, frozen_shared]
    frozen_variances = frozen_metabric.to_numpy(dtype=float).var(axis=0)
    frozen_top_indices = np.argsort(frozen_variances)[-TOP_FEATURES:]
    train_genes = frozen_metabric.columns[frozen_top_indices]
    missing_in_scanb = train_genes.difference(scanb_expression.columns)
    metabric_expression = metabric_expression.loc[:, train_genes]
    scanb_expression = scanb_expression.loc[
        :,
        scanb_expression.columns.intersection(train_genes),
    ]

    y_train = survival_y(metabric_clinical, horizon=HORIZON_DAYS)
    y_test = survival_y(scanb_clinical, horizon=HORIZON_DAYS)
    scanb_events_at_horizon = int(
        (
            scanb_clinical["event"].astype(bool)
            & (scanb_clinical["time"].astype(float) <= HORIZON_DAYS)
        ).sum()
    )

    metabric_selected = metabric_expression
    scanb_selected = scanb_expression

    train_imputer = SimpleImputer(strategy="median")
    train_scaler = StandardScaler()
    target_scaler = StandardScaler()
    train_imputed = train_imputer.fit_transform(metabric_selected)
    train_h1 = train_scaler.fit_transform(train_imputed)
    target_h1 = np.zeros((len(scanb_selected), TOP_FEATURES))
    present_genes = train_genes.intersection(scanb_selected.columns)
    present_positions = [
        int(np.where(train_genes.to_numpy() == gene)[0][0])
        for gene in present_genes
    ]
    target_h1[:, present_positions] = target_scaler.fit_transform(
        scanb_selected.loc[:, present_genes]
    )

    expression_model = CoxnetSurvivalAnalysis(
        l1_ratio=SELECTED_L1_RATIO,
        alphas=np.asarray([SELECTED_ALPHA]),
        fit_baseline_model=True,
    )
    expression_model.fit(train_h1, y_train)
    expression_risk = expression_model.predict(target_h1)

    clinical_risk = fit_clinical_only(metabric_clinical, scanb_clinical)
    subtype_risk = fit_subtype_only(metabric_clinical, scanb_clinical)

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
        "cohort": "scanb",
        "model": "elastic_net_expression_h1",
        "uno_c": expression_c,
        "bootstrap_mean": expression_ci["mean"],
        "bootstrap_lower": expression_ci["lower"],
        "bootstrap_upper": expression_ci["upper"],
        "selected_l1_ratio": SELECTED_L1_RATIO,
        "selected_alpha": SELECTED_ALPHA,
        "top_features": TOP_FEATURES,
        "patient_count": len(scanb_clinical),
        "event_count_at_5_years": scanb_events_at_horizon,
    }, {
        "cohort": "scanb",
        "model": "clinical_only",
        "uno_c": clinical_c,
        "bootstrap_mean": clinical_ci["mean"],
        "bootstrap_lower": clinical_ci["lower"],
        "bootstrap_upper": clinical_ci["upper"],
        "patient_count": len(scanb_clinical),
        "event_count_at_5_years": scanb_events_at_horizon,
    }, {
        "cohort": "scanb",
        "model": "pam50_subtype",
        "uno_c": subtype_c,
        "patient_count": len(scanb_clinical),
        "event_count_at_5_years": scanb_events_at_horizon,
    }]
    pd.DataFrame(rows).to_csv(
        output / "m3_3_scanb_external.csv",
        index=False,
    )
    lock = {
        "external_cohort": "scanb",
        "evaluation_horizon_days": HORIZON_DAYS,
        "primary_harmonization": "H1_within_cohort_gene_zscore",
        "selected_l1_ratio": SELECTED_L1_RATIO,
        "selected_alpha": SELECTED_ALPHA,
        "top_features": TOP_FEATURES,
        "expression_c_index": expression_c,
        "clinical_c_index": clinical_c,
        "subtype_c_index": subtype_c,
        "paired_delta_mean": delta_mean,
        "paired_delta_lower": delta_lower,
        "paired_delta_upper": delta_upper,
        "patient_count": len(scanb_clinical),
        "event_count_at_5_years": scanb_events_at_horizon,
        "external_evaluation_completed_once": True,
        "source_frozen_model": "M3.2 analysis-lock-v3",
        "missing_frozen_genes_in_scanb": int(len(missing_in_scanb)),
        "missing_gene_handling": "set_to_zero_in_H1_target_zscore_matrix",
    }
    (output / "m3_3_lock.json").write_text(
        json.dumps(lock, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(lock, indent=2))


if __name__ == "__main__":
    main()
