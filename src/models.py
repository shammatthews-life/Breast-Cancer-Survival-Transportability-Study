from __future__ import annotations

from sksurv.linear_model import CoxPHSurvivalAnalysis, CoxnetSurvivalAnalysis
from sksurv.util import Surv

import pandas as pd


def survival_y(clinical: pd.DataFrame, horizon: float | None = None):
    time = clinical["time"].astype(float).copy()
    event = clinical["event"].astype(bool).copy()
    if horizon is not None:
        event = event & (time <= horizon)
        time = time.clip(upper=horizon)
    return Surv.from_arrays(event=event.to_numpy(), time=time.to_numpy())


def elastic_net(l1_ratio: float = 0.5, alpha_min_ratio: float = 0.01) -> CoxnetSurvivalAnalysis:
    return CoxnetSurvivalAnalysis(
        l1_ratio=l1_ratio,
        alpha_min_ratio=alpha_min_ratio,
        fit_baseline_model=True,
    )


def ridge_cox() -> CoxPHSurvivalAnalysis:
    return CoxPHSurvivalAnalysis(alpha=1.0)
