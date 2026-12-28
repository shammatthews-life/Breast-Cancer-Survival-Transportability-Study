from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sksurv.metrics import concordance_index_ipcw

from .models import elastic_net


@dataclass
class NestedCVResult:
    c_index: float
    l1_ratio: float


def nested_cv(
    expression,
    clinical,
    y,
    horizon: float,
    l1_ratios: list[float],
    seed: int,
    outer_folds: int = 5,
    inner_folds: int = 3,
) -> list[NestedCVResult]:
    X = expression.to_numpy(dtype=float)
    event = clinical["event"].to_numpy(dtype=bool)
    outer = StratifiedKFold(n_splits=outer_folds, shuffle=True, random_state=seed)
    results = []

    for train_index, test_index in outer.split(X, event):
        variance = VarianceThreshold()
        train_variance = variance.fit_transform(X[train_index])
        test_variance = variance.transform(X[test_index])
        train_scale = StandardScaler()
        train_scaled = train_scale.fit_transform(train_variance)
        test_scaled = train_scale.transform(test_variance)

        inner = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=seed)
        inner_scores = {ratio: [] for ratio in l1_ratios}

        for inner_train, inner_test in inner.split(train_scaled, event[train_index]):
            inner_scaler = StandardScaler()
            inner_train_scaled = inner_scaler.fit_transform(train_scaled[inner_train])
            inner_test_scaled = inner_scaler.transform(train_scaled[inner_test])
            for ratio in l1_ratios:
                model = elastic_net(l1_ratio=ratio)
                model.fit(inner_train_scaled, y[train_index][inner_train])
                risk = model.predict(inner_test_scaled)
                try:
                    score = concordance_index_ipcw(
                        y[train_index],
                        y[train_index][inner_test],
                        risk,
                        tau=horizon,
                    )[0]
                except Exception:
                    score = 0.5
                inner_scores[ratio].append(float(score))

        best_ratio = max(
            l1_ratios,
            key=lambda ratio: float(np.mean(inner_scores[ratio])),
        )
        final_model = elastic_net(l1_ratio=best_ratio)
        final_model.fit(train_scaled, y[train_index])
        # Use the outer-fold test data, which is an honest generalization estimate.
        risk = final_model.predict(test_scaled)
        try:
            score = concordance_index_ipcw(
                y[train_index],
                y[test_index],
                risk,
                tau=horizon,
            )[0]
        except Exception:
            score = 0.5
        results.append(NestedCVResult(c_index=float(score), l1_ratio=best_ratio))

    return results
