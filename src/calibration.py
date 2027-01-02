from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from scipy.optimize import minimize
from scipy.special import expit


@dataclass
class CalibrationResult:
    calibration_slope: float
    calibration_intercept: float
    calibration_in_large: float
    eligible_count: int
    weighted_event_count: float


def _logit(value: np.ndarray) -> np.ndarray:
    clipped = np.clip(value, 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped))


def censoring_weights(
    time: np.ndarray,
    event: np.ndarray,
    tau: float,
) -> tuple[np.ndarray, np.ndarray]:
    censoring = KaplanMeierFitter()
    censoring.fit(time, event_observed=1 - event)
    event_before_tau = event.astype(bool) & (time <= tau)
    censor_after_tau = (~event.astype(bool)) & (time >= tau)
    event_after_tau = event.astype(bool) & (time > tau)
    eligible = event_before_tau | censor_after_tau | event_after_tau
    status = event_before_tau.astype(float)
    weights = np.zeros(len(time), dtype=float)

    event_g = np.asarray(
        censoring.predict(time[event_before_tau]),
        dtype=float,
    ).reshape(-1)
    after_g = float(censoring.predict(tau))
    weights[event_before_tau] = 1.0 / np.clip(event_g, 1e-6, 1.0)
    weights[censor_after_tau] = 1.0 / np.clip(after_g, 1e-6, 1.0)
    weights[event_after_tau] = 1.0 / np.clip(after_g, 1e-6, 1.0)
    return eligible, weights, status


def weighted_logistic(
    status: np.ndarray,
    predictor: np.ndarray,
    weights: np.ndarray,
    offset: np.ndarray | None = None,
    slope: bool = True,
) -> tuple[float, float]:
    if offset is None:
        offset = np.zeros(len(status))

    def objective(beta: np.ndarray) -> float:
        if slope:
            eta = beta[0] + beta[1] * predictor + offset
        else:
            eta = beta[0] + offset
        loglik = weights * (
            status * eta
            - np.logaddexp(0.0, eta)
        )
        return -float(loglik.sum())

    initial = np.asarray([0.0, 1.0]) if slope else np.asarray([0.0])
    fit = minimize(
        objective,
        initial,
        method="L-BFGS-B",
        bounds=[(-20.0, 20.0)] * len(initial),
        options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-8},
    )
    if not fit.success:
        raise RuntimeError(f"Weighted logistic calibration failed: {fit.message}")
    if slope:
        return float(fit.x[0]), float(fit.x[1])
    return float(fit.x[0]), 0.0


def calibration_metrics(
    predicted_survival: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    tau: float,
) -> CalibrationResult:
    predicted_risk = 1.0 - np.clip(predicted_survival, 1e-6, 1 - 1e-6)
    logit_risk = _logit(predicted_risk)
    eligible, weights, status = censoring_weights(time, event, tau)
    eligible_indices = np.where(eligible)[0]
    status = status[eligible_indices]
    weights = weights[eligible_indices]
    predictor = logit_risk[eligible_indices]

    intercept, slope = weighted_logistic(
        status,
        predictor,
        weights,
        slope=True,
    )
    in_large_intercept, _ = weighted_logistic(
        status,
        predictor,
        weights,
        offset=predictor,
        slope=False,
    )
    return CalibrationResult(
        calibration_slope=slope,
        calibration_intercept=intercept,
        calibration_in_large=in_large_intercept,
        eligible_count=int(eligible.sum()),
        weighted_event_count=float((weights * status).sum()),
    )


def calibration_deciles(
    predicted_survival: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    tau: float,
) -> pd.DataFrame:
    predicted_risk = 1.0 - np.clip(predicted_survival, 1e-6, 1 - 1e-6)
    deciles = pd.qcut(
        predicted_risk,
        q=10,
        labels=False,
        duplicates="drop",
    )
    rows = []
    for decile in sorted(pd.unique(deciles)):
        mask = deciles == decile
        km = KaplanMeierFitter()
        km.fit(time[mask], event_observed=event[mask])
        observed_risk = 1.0 - float(km.predict(tau))
        rows.append({
            "decile": int(decile) + 1,
            "n": int(mask.sum()),
            "mean_predicted_risk": float(predicted_risk[mask].mean()),
            "observed_risk_km": observed_risk,
        })
    return pd.DataFrame(rows)


def bootstrap_calibration(
    predicted_survival: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    tau: float,
    samples: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    slope_values = []
    in_large_values = []
    n = len(predicted_survival)
    for _ in range(samples):
        indices = rng.integers(0, n, n)
        try:
            result = calibration_metrics(
                predicted_survival[indices],
                time[indices],
                event[indices],
                tau,
            )
            slope_values.append(result.calibration_slope)
            in_large_values.append(result.calibration_in_large)
        except Exception:
            continue
    slope_values = np.asarray(slope_values)
    in_large_values = np.asarray(in_large_values)
    if slope_values.size == 0:
        return {
            "slope_mean": float("nan"),
            "slope_lower": float("nan"),
            "slope_upper": float("nan"),
            "in_large_mean": float("nan"),
            "in_large_lower": float("nan"),
            "in_large_upper": float("nan"),
        }
    return {
        "slope_mean": float(slope_values.mean()),
        "slope_lower": float(np.percentile(slope_values, 2.5)),
        "slope_upper": float(np.percentile(slope_values, 97.5)),
        "in_large_mean": float(in_large_values.mean()),
        "in_large_lower": float(np.percentile(in_large_values, 2.5)),
        "in_large_upper": float(np.percentile(in_large_values, 97.5)),
    }


def target_recalibration(
    source_risk: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    tau: float,
) -> tuple[np.ndarray, float, float]:
    from lifelines import CoxPHFitter

    frame = pd.DataFrame({
        "source_risk": source_risk,
        "time": time,
        "event": event.astype(bool),
    })
    model = CoxPHFitter(penalizer=0.0)
    model.fit(frame, duration_col="time", event_col="event")
    survival_table = model.predict_survival_function(frame)
    if isinstance(survival_table, pd.DataFrame):
        timeline = survival_table.index.union(pd.Index([tau]))
        survival_table = survival_table.reindex(timeline).sort_index().ffill().bfill()
        predicted_survival = survival_table.loc[tau].to_numpy(dtype=float)
    else:
        predicted_survival = np.asarray([
            float(function(tau))
            for function in survival_table
        ])
    return predicted_survival, float(model.params_.loc["source_risk"]), float(model.log_likelihood_)
