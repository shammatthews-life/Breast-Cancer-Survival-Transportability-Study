from __future__ import annotations

import numpy as np
import pandas as pd
from sksurv.metrics import concordance_index_ipcw


def uno_c_index(y_train, y_test, risk, tau: float) -> float:
    return float(concordance_index_ipcw(y_train, y_test, risk, tau=tau)[0])


def bootstrap_uno_c(
    y_train,
    y_test,
    risk,
    tau: float,
    samples: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    estimates = []
    n = len(risk)
    for _ in range(samples):
        indices = rng.integers(0, n, n)
        try:
            estimates.append(uno_c_index(y_train, y_test[indices], risk[indices], tau))
        except Exception:
            continue
    estimates = np.asarray(estimates)
    if estimates.size == 0:
        return {"mean": float("nan"), "lower": float("nan"), "upper": float("nan")}
    return {
        "mean": float(estimates.mean()),
        "lower": float(np.percentile(estimates, 2.5)),
        "upper": float(np.percentile(estimates, 97.5)),
    }


def event_counts(clinical: pd.DataFrame, horizon: float) -> tuple[int, int]:
    truncated = clinical.copy()
    truncated["time"] = truncated["time"].clip(upper=horizon)
    event_count = int((truncated["event"] & (truncated["time"] <= horizon)).sum())
    return len(truncated), event_count
