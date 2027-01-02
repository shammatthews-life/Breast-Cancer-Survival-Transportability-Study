from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.metrics import concordance_index_ipcw

from src.data import load_cohort
from src.evaluate import bootstrap_uno_c
from src.models import survival_y


HORIZON_DAYS = 5 * 365.25
TOP_FEATURES = 500
L1_RATIO = 0.9
ALPHA = 0.04084238652674522


def fit_frozen_direction(
    source_expression: pd.DataFrame,
    source_clinical: pd.DataFrame,
    target_expression: pd.DataFrame,
    target_clinical: pd.DataFrame,
) -> dict:
    shared = source_expression.columns.intersection(target_expression.columns)
    source_expression = source_expression.loc[:, shared]
    target_expression = target_expression.loc[:, shared]
    source_y = survival_y(source_clinical, horizon=HORIZON_DAYS)
    target_y = survival_y(target_clinical, horizon=HORIZON_DAYS)

    variances = source_expression.to_numpy(dtype=float).var(axis=0)
    top_indices = np.argsort(variances)[-TOP_FEATURES:]
    train_genes = source_expression.columns[top_indices]
    source_selected = source_expression.loc[:, train_genes]
    target_selected = target_expression.loc[:, train_genes]

    imputer = SimpleImputer(strategy="median")
    source_scaler = StandardScaler()
    target_scaler = StandardScaler()
    target_imputer = SimpleImputer(strategy="median")
    source_imputed = imputer.fit_transform(source_selected)
    source_h1 = source_scaler.fit_transform(source_imputed)
    target_h1 = target_scaler.fit_transform(target_selected)
    target_h1 = target_imputer.fit_transform(target_h1)

    model = CoxnetSurvivalAnalysis(
        l1_ratio=L1_RATIO,
        alphas=np.asarray([ALPHA]),
        fit_baseline_model=True,
    )
    model.fit(source_h1, source_y)
    risk = model.predict(target_h1)
    c_index = concordance_index_ipcw(
        source_y,
        target_y,
        risk,
        tau=HORIZON_DAYS,
    )[0]
    ci = bootstrap_uno_c(
        source_y,
        target_y,
        risk,
        tau=HORIZON_DAYS,
        samples=1000,
        seed=42,
    )
    event_count = int(
        (
            target_clinical["event"].astype(bool)
            & (target_clinical["time"].astype(float) <= HORIZON_DAYS)
        ).sum()
    )
    return {
        "uno_c": float(c_index),
        "bootstrap_mean": ci["mean"],
        "bootstrap_lower": ci["lower"],
        "bootstrap_upper": ci["upper"],
        "source_patients": len(source_clinical),
        "target_patients": len(target_clinical),
        "target_events_at_5_years": event_count,
        "shared_genes": len(shared),
        "top_features": TOP_FEATURES,
        "l1_ratio": L1_RATIO,
        "alpha": ALPHA,
    }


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

    rows = []
    tcga_to_metabric = fit_frozen_direction(
        tcga_expression,
        tcga_clinical,
        metabric_expression,
        metabric_clinical,
    )
    rows.append({
        "direction": "tcga_to_metabric",
        "source": "tcga",
        "target": "metabric",
        **tcga_to_metabric,
    })

    scanb_to_metabric = fit_frozen_direction(
        scanb_expression,
        scanb_clinical,
        metabric_expression,
        metabric_clinical,
    )
    rows.append({
        "direction": "scanb_to_metabric",
        "source": "scanb",
        "target": "metabric",
        **scanb_to_metabric,
    })

    output = Path("results/tables")
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(
        output / "m3_4_reverse_external.csv",
        index=False,
    )
    (output / "m3_4_lock.json").write_text(
        json.dumps({
            "fixed_l1_ratio": L1_RATIO,
            "fixed_alpha": ALPHA,
            "top_features": TOP_FEATURES,
            "horizon_days": HORIZON_DAYS,
            "directions": rows,
            "external_evaluation_completed_once": True,
        }, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
