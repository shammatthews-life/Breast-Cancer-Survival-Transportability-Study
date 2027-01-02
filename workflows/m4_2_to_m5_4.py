from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sksurv.metrics import cumulative_dynamic_auc

from src.calibration import (
    censoring_weights,
    target_recalibration,
)
from src.combined_cox import paired_bootstrap_delta
from src.data import load_cohort
from src.models import survival_y
from src.shift import cohort_shift
from workflows.m3_2_external_tcga import (
    fit_clinical_only,
    nodal_to_number,
    stage_to_number,
)
from workflows.m4_1_calibration import (
    external_predictions,
    load_original_clinical,
    source_gene_list,
    source_model_fit,
)


HORIZON_DAYS = 5 * 365.25
THREE_YEARS = 3 * 365.25


def ipcw_brier(
    predicted_survival: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    tau: float,
) -> tuple[float, float]:
    eligible, weights, status = censoring_weights(time, event, tau)
    predicted = predicted_survival[eligible]
    status = status[eligible]
    weights = weights[eligible]
    brier = np.average(
        (predicted - status) ** 2,
        weights=weights,
    )
    km = KaplanMeierFitter()
    km.fit(time, event_observed=event)
    null_survival = float(km.predict(tau))
    null_brier = np.average(
        (null_survival - status) ** 2,
        weights=weights,
    )
    return float(brier), float(null_brier)


def time_dependent_auc(
    y_train,
    y_test,
    risk: np.ndarray,
    times: list[float],
) -> list[float]:
    auc, mean_auc = cumulative_dynamic_auc(
        y_train,
        y_test,
        risk,
        times,
    )
    return [float(value) for value in auc]


def net_benefit(
    predicted_risk: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    threshold: float,
) -> float:
    eligible = (time > 0) & ((event.astype(bool) & (time <= HORIZON_DAYS)) | (time >= HORIZON_DAYS))
    status = event.astype(bool) & (time <= HORIZON_DAYS)
    pred_positive = predicted_risk >= threshold
    tp = (pred_positive & status & eligible).sum()
    fp = (pred_positive & ~status & eligible).sum()
    n = eligible.sum()
    if n == 0:
        return float("nan")
    return float(tp / n - fp / n * threshold / (1 - threshold))


def case_mix_table(
    cohorts: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    rows = []
    for cohort_name, clinical in cohorts.items():
        row = {"cohort": cohort_name, "patients": len(clinical)}
        for column in (
            "age",
            "tumor_size",
            "tumor_size_sample",
            "tumor_stage_sample",
            "tumor_stage",
            "nodal_stage",
            "lymph_nodes_positive",
            "grade_sample",
            "nhg",
            "er_status",
            "er_status_sample",
            "her2_status",
            "pam50_subtype",
        ):
            if column not in clinical.columns:
                continue
            values = clinical[column].dropna()
            if values.empty:
                continue
            numeric = pd.to_numeric(values, errors="coerce")
            if numeric.notna().mean() > 0.8:
                row[f"{column}_mean"] = float(numeric.mean())
                row[f"{column}_median"] = float(numeric.median())
            else:
                row[f"{column}_top_category"] = str(values.astype(str).value_counts().index[0])
        rows.append(row)
    return pd.DataFrame(rows)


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

    output = Path("results/tables")
    output.mkdir(parents=True, exist_ok=True)
    figure_output = Path("results/figures")
    figure_output.mkdir(parents=True, exist_ok=True)

    brier_rows = []
    auc_rows = []
    paired_rows = []
    km_rows = []
    dca_rows = []
    diagnostic_rows = []
    shift_rows = []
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
        original = load_original_clinical(cohort_name)
        time = original["time"].to_numpy(dtype=float)
        event = original["event"].to_numpy(dtype=bool)

        brier, null_brier = ipcw_brier(
            raw_survival,
            time,
            event,
            HORIZON_DAYS,
        )
        brier_rows.append({
            "cohort": cohort_name,
            "model": "raw_source",
            "ipcw_brier": brier,
            "null_brier": null_brier,
            "brier_improvement": null_brier - brier,
            "horizon_days": HORIZON_DAYS,
        })

        y_train = survival_y(metabric_clinical, horizon=HORIZON_DAYS)
        y_test = survival_y(target_clinical, horizon=HORIZON_DAYS)
        auc_values = time_dependent_auc(
            y_train,
            y_test,
            source_risk,
            [THREE_YEARS, HORIZON_DAYS - 1e-6],
        )
        for horizon, auc_value in zip(
            (THREE_YEARS, HORIZON_DAYS),
            auc_values,
        ):
            auc_rows.append({
                "cohort": cohort_name,
                "horizon_days": horizon,
                "time_dependent_auc": auc_value,
            })

        if cohort_name == "tcga":
            clinical_risk = fit_clinical_only(
                metabric_clinical,
                tcga_clinical,
            )
            delta_mean, delta_lower, delta_upper = paired_bootstrap_delta(
                y_train,
                y_test,
                clinical_risk,
                source_risk,
                tau=HORIZON_DAYS,
                samples=1000,
                seed=42,
            )
            paired_rows.append({
                "cohort": cohort_name,
                "paired_delta_mean": delta_mean,
                "paired_delta_lower": delta_lower,
                "paired_delta_upper": delta_upper,
                "model_a": "clinical_only",
                "model_b": "expression",
            })

            source_model, source_imputer, source_scaler = source_model_fit(
                metabric_expression,
                metabric_clinical,
                train_genes,
            )
            source_train = source_imputer.fit_transform(
                metabric_expression.loc[:, train_genes]
            )
            source_train_h1 = source_scaler.fit_transform(source_train)
            source_train_risk = source_model.predict(source_train_h1)
            thresholds = np.quantile(source_train_risk, [1 / 3, 2 / 3])
            target_group = np.digitize(source_risk, thresholds)
            km = multivariate_logrank_test(
                time,
                target_group,
                event,
            )
            km_rows.append({
                "cohort": cohort_name,
                "logrank_statistic": float(km.test_statistic),
                "logrank_pvalue": float(km.p_value),
                "low_n": int((target_group == 0).sum()),
                "mid_n": int((target_group == 1).sum()),
                "high_n": int((target_group == 2).sum()),
            })

            predicted_risk = 1.0 - raw_survival
            for threshold in np.linspace(0.1, 0.5, 9):
                dca_rows.append({
                    "cohort": cohort_name,
                    "threshold": float(threshold),
                    "net_benefit": net_benefit(
                        predicted_risk,
                        time,
                        event,
                        float(threshold),
                    ),
                })

            diagnostic_frame = pd.DataFrame({
                "source_risk": source_risk,
                "age": tcga_clinical["age"].to_numpy(),
                "stage": tcga_clinical["tumor_stage"].map(stage_to_number),
                "nodes": tcga_clinical["nodal_stage"].map(nodal_to_number),
                "time": tcga_clinical["time"].to_numpy(),
                "event": tcga_clinical["event"].astype(bool).to_numpy(),
            }).dropna()
            cox = CoxPHFitter(penalizer=0.1)
            cox.fit(
                diagnostic_frame,
                duration_col="time",
                event_col="event",
                show_progress=False,
            )
            diagnostic_rows.append({
                "cohort": cohort_name,
                "source_risk_hazard_ratio": float(np.exp(cox.params_.loc["source_risk"])),
                "source_risk_pvalue": float(cox.summary.loc["source_risk", "p"]),
                "source_risk_coefficient": float(cox.params_.loc["source_risk"]),
            })

        shift_result = cohort_shift(
            metabric_expression,
            target_expression,
            harmonization="raw",
            seed=42,
        )
        shift_rows.append({
            "target_cohort": cohort_name,
            "cohort_classifier_auc": shift_result.cohort_classifier_auc,
            "mean_source_risk": shift_result.mean_source_risk,
            "mean_target_risk": shift_result.mean_target_risk,
        })

        recal_survival, recal_slope, recal_loglik = target_recalibration(
            source_risk,
            time,
            event,
            HORIZON_DAYS,
        )
        recalibration_rows.append({
            "cohort": cohort_name,
            "source_risk_coefficient": recal_slope,
            "target_log_likelihood": recal_loglik,
            "label": "target_outcome_recalibrated_oracle",
        })

    pd.DataFrame(brier_rows).to_csv(output / "m4_2_brier.csv", index=False)
    pd.DataFrame(auc_rows).to_csv(output / "m4_3_auc.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(output / "m4_4_paired_delta.csv", index=False)
    pd.DataFrame(km_rows).to_csv(output / "m4_5_km.csv", index=False)
    pd.DataFrame(dca_rows).to_csv(output / "m4_5_dca.csv", index=False)
    pd.DataFrame(diagnostic_rows).to_csv(output / "m4_6_cox_diagnostics.csv", index=False)
    pd.DataFrame(shift_rows).to_csv(output / "m5_1_shift.csv", index=False)
    pd.DataFrame(recalibration_rows).to_csv(output / "m5_4_recalibration.csv", index=False)

    shared = metabric_expression.columns.intersection(
        tcga_expression.columns
    ).intersection(scanb_expression.columns)
    combined = pd.concat([
        metabric_expression.loc[:, shared].assign(cohort="metabric"),
        tcga_expression.loc[:, shared].assign(cohort="tcga"),
        scanb_expression.loc[:, shared].assign(cohort="scanb"),
    ], axis=0)
    pca_matrix = combined.drop(columns="cohort").to_numpy(dtype=float)
    pca_matrix = SimpleImputer(strategy="median").fit_transform(pca_matrix)
    pca_matrix = StandardScaler().fit_transform(pca_matrix)
    pca = PCA(n_components=2, random_state=42)
    pca_values = pca.fit_transform(pca_matrix)
    pca_frame = pd.DataFrame({
        "cohort": combined["cohort"].to_numpy(),
        "pc1": pca_values[:, 0],
        "pc2": pca_values[:, 1],
    })
    pca_frame.to_csv(output / "m5_2_pca.csv", index=False)

    case_mix = case_mix_table({
        "metabric": metabric_clinical,
        "tcga": tcga_clinical,
        "scanb": scanb_clinical,
    })
    case_mix.to_csv(output / "m5_3_case_mix.csv", index=False)

    print(json.dumps({
        "brier": brier_rows,
        "auc": auc_rows,
        "paired": paired_rows,
        "km": km_rows,
        "dca_rows": len(dca_rows),
        "diagnostics": diagnostic_rows,
        "shift": shift_rows,
        "recalibration": recalibration_rows,
        "pca_variance": pca.explained_variance_ratio_.tolist(),
        "case_mix": case_mix.to_dict(orient="records"),
    }, indent=2))


if __name__ == "__main__":
    main()
