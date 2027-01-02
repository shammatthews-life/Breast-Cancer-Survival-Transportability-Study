from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


@dataclass
class CohortShiftResult:
    source: str
    target: str
    harmonization: str
    cohort_classifier_auc: float
    mean_source_risk: float
    mean_target_risk: float


def cohort_shift(
    source_expression: pd.DataFrame,
    target_expression: pd.DataFrame,
    harmonization: str,
    seed: int = 42,
) -> CohortShiftResult:
    shared = source_expression.columns.intersection(target_expression.columns)
    if len(shared) == 0:
        raise ValueError("No shared genes are available for cohort-shift analysis")

    source = source_expression.loc[:, shared]
    target = target_expression.loc[:, shared]
    X = np.vstack([
        source.to_numpy(dtype=float),
        target.to_numpy(dtype=float),
    ])
    y = np.concatenate([
        np.zeros(len(source), dtype=int),
        np.ones(len(target), dtype=int),
    ])

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("classifier", LogisticRegression(
            C=1.0,
            max_iter=1000,
            random_state=seed,
        )),
    ])
    folds = max(2, min(5, int(min(np.bincount(y)))))
    cross_validation = StratifiedKFold(
        n_splits=folds,
        shuffle=True,
        random_state=seed,
    )
    probability = cross_val_predict(
        pipeline,
        X,
        y,
        cv=cross_validation,
        method="predict_proba",
    )[:, 1]

    pipeline.fit(X, y)
    source_probability = pipeline.predict_proba(source.to_numpy(dtype=float))[:, 1]
    target_probability = pipeline.predict_proba(target.to_numpy(dtype=float))[:, 1]
    return CohortShiftResult(
        source="source",
        target="target",
        harmonization=harmonization,
        cohort_classifier_auc=float(roc_auc_score(y, probability)),
        mean_source_risk=float(source_probability.mean()),
        mean_target_risk=float(target_probability.mean()),
    )
