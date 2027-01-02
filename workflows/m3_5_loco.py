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


def h1_zscore(expression: pd.DataFrame) -> np.ndarray:
    scaler = StandardScaler()
    return scaler.fit_transform(expression)


def fit_loco(
    source_a_expression: pd.DataFrame,
    source_a_clinical: pd.DataFrame,
    source_b_expression: pd.DataFrame,
    source_b_clinical: pd.DataFrame,
    target_expression: pd.DataFrame,
    target_clinical: pd.DataFrame,
) -> dict:
    shared = source_a_expression.columns.intersection(
        source_b_expression.columns
    ).intersection(target_expression.columns)
    source_a_expression = source_a_expression.loc[:, shared]
    source_b_expression = source_b_expression.loc[:, shared]
    target_expression = target_expression.loc[:, shared]

    source_a_h1 = h1_zscore(source_a_expression)
    source_b_h1 = h1_zscore(source_b_expression)
    source_h1 = np.vstack([source_a_h1, source_b_h1])
    source_y = np.concatenate([
        survival_y(source_a_clinical, horizon=HORIZON_DAYS),
        survival_y(source_b_clinical, horizon=HORIZON_DAYS),
    ])
    target_y = survival_y(target_clinical, horizon=HORIZON_DAYS)

    variances = np.nanvar(source_h1, axis=0)
    top_indices = np.argsort(variances)[-TOP_FEATURES:]
    source_h1 = source_h1[:, top_indices]
    target_h1 = h1_zscore(target_expression)
    target_h1 = target_h1[:, top_indices]

    imputer = SimpleImputer(strategy="median")
    source_h1 = imputer.fit_transform(source_h1)
    target_h1 = imputer.transform(target_h1)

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
        "target_patients": len(target_clinical),
        "target_events_at_5_years": event_count,
        "shared_genes": len(shared),
        "top_features": TOP_FEATURES,
        "l1_ratio": L1_RATIO,
        "alpha": ALPHA,
    }


def main() -> None:
    expressions = {}
    clinicals = {}
    for name, expression_path, clinical_path in (
        ("metabric", "data/processed/metabric_expression.csv", "data/processed/metabric_clinical.csv"),
        ("tcga", "data/processed/tcga_expression.csv", "data/processed/tcga_clinical.csv"),
        ("scanb", "data/processed/scanb_expression.csv", "data/processed/scanb_clinical.csv"),
    ):
        expression, clinical = load_cohort(expression_path, clinical_path)
        expressions[name] = expression
        clinicals[name] = clinical

    directions = [
        ("metabric_tcga_to_scanb", "metabric", "tcga", "scanb"),
        ("metabric_scanb_to_tcga", "metabric", "scanb", "tcga"),
        ("tcga_scanb_to_metabric", "tcga", "scanb", "metabric"),
    ]
    rows = []
    for direction, source_a, source_b, target in directions:
        result = fit_loco(
            expressions[source_a],
            clinicals[source_a],
            expressions[source_b],
            clinicals[source_b],
            expressions[target],
            clinicals[target],
        )
        rows.append({
            "direction": direction,
            "source_a": source_a,
            "source_b": source_b,
            "target": target,
            **result,
        })

    output = Path("results/tables")
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(
        output / "m3_5_loco.csv",
        index=False,
    )
    (output / "m3_5_lock.json").write_text(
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
