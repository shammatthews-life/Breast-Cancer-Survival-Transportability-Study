from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from lifelines import CoxPHFitter
from lifelines.exceptions import ConvergenceError
from sksurv.metrics import concordance_index_ipcw


@dataclass
class RidgeFoldResult:
    repeat: int
    fold: int
    uno_c_index: float
    selected_alpha: float
    feature_count: int
    convergence_ok: bool


@dataclass
class RidgeSummary:
    folds: list[RidgeFoldResult]
    mean_c_index: float
    std_c_index: float
    median_c_index: float


def repeated_ridge_expression_cv(
    expression: pd.DataFrame,
    clinical: pd.DataFrame,
    y,
    horizon: float,
    top_features: int = 2000,
    repeats: int = 5,
    outer_folds: int = 5,
    inner_folds: int = 3,
    seed: int = 42,
) -> RidgeSummary:
    X = expression.to_numpy(dtype=float)
    event = clinical["event"].to_numpy(dtype=bool)
    alphas = [0.1, 1.0, 10.0]
    folds = []

    for repeat_index in range(repeats):
        repeat_seed = seed + repeat_index
        outer = StratifiedKFold(
            n_splits=outer_folds,
            shuffle=True,
            random_state=repeat_seed,
        )
        for fold_index, (train_index, test_index) in enumerate(
            outer.split(X, event),
            start=1,
        ):
            imputer = SimpleImputer(strategy="median")
            train_imputed = imputer.fit_transform(X[train_index])
            test_imputed = imputer.transform(X[test_index])

            variances = np.nanvar(train_imputed, axis=0)
            feature_count = min(top_features, train_imputed.shape[1])
            top_indices = np.argsort(variances)[-feature_count:]
            train_variance = train_imputed[:, top_indices]
            test_variance = test_imputed[:, top_indices]

            scaler = StandardScaler()
            train_scaled = scaler.fit_transform(train_variance)
            test_scaled = scaler.transform(test_variance)

            inner = StratifiedKFold(
                n_splits=inner_folds,
                shuffle=True,
                random_state=repeat_seed,
            )
            inner_scores = {alpha: [] for alpha in alphas}

            for inner_train, inner_test in inner.split(
                train_scaled,
                event[train_index],
            ):
                inner_scaler = StandardScaler()
                inner_train_scaled = inner_scaler.fit_transform(
                    train_scaled[inner_train]
                )
                inner_test_scaled = inner_scaler.transform(
                    train_scaled[inner_test]
                )

                for alpha in alphas:
                    model = CoxPHFitter(
                        penalizer=float(alpha),
                        l1_ratio=0.0,
                    )
                    try:
                        inner_frame = pd.DataFrame(
                            inner_train_scaled,
                            columns=[f"gene_{index}" for index in range(inner_train_scaled.shape[1])],
                        )
                        inner_frame["time"] = y[train_index]["time"][inner_train]
                        inner_frame["event"] = y[train_index]["event"][inner_train]
                        model.fit(
                            inner_frame,
                            duration_col="time",
                            event_col="event",
                            show_progress=False,
                        )
                        test_frame = pd.DataFrame(
                            inner_test_scaled,
                            columns=[f"gene_{index}" for index in range(inner_test_scaled.shape[1])],
                        )
                        risk = model.predict_partial_hazard(test_frame).to_numpy().ravel()
                        score = concordance_index_ipcw(
                            y[train_index],
                            y[train_index][inner_test],
                            risk,
                            tau=horizon,
                        )[0]
                    except (
                        ArithmeticError,
                        FloatingPointError,
                        ValueError,
                        ConvergenceError,
                    ):
                        score = 0.5
                    inner_scores[alpha].append(float(score))

            best_alpha = max(
                alphas,
                key=lambda alpha: float(np.mean(inner_scores[alpha])),
            )
            model = CoxPHFitter(
                penalizer=float(best_alpha),
                l1_ratio=0.0,
            )
            try:
                train_frame = pd.DataFrame(
                    train_scaled,
                    columns=[f"gene_{index}" for index in range(train_scaled.shape[1])],
                )
                train_frame["time"] = y[train_index]["time"]
                train_frame["event"] = y[train_index]["event"]
                model.fit(
                    train_frame,
                    duration_col="time",
                    event_col="event",
                    show_progress=False,
                )
                test_frame = pd.DataFrame(
                    test_scaled,
                    columns=[f"gene_{index}" for index in range(test_scaled.shape[1])],
                )
                risk = model.predict_partial_hazard(test_frame).to_numpy().ravel()
                score = concordance_index_ipcw(
                    y[train_index],
                    y[test_index],
                    risk,
                    tau=horizon,
                )[0]
                convergence_ok = True
            except (
                ArithmeticError,
                FloatingPointError,
                ValueError,
                ConvergenceError,
            ):
                score = 0.5
                convergence_ok = False

            folds.append(RidgeFoldResult(
                repeat=repeat_index + 1,
                fold=fold_index,
                uno_c_index=float(score),
                selected_alpha=float(best_alpha),
                feature_count=int(feature_count),
                convergence_ok=convergence_ok,
            ))

    values = np.asarray([fold.uno_c_index for fold in folds])
    return RidgeSummary(
        folds=folds,
        mean_c_index=float(values.mean()),
        std_c_index=float(values.std(ddof=1)),
        median_c_index=float(np.median(values)),
    )
