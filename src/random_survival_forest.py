from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sksurv.ensemble import RandomSurvivalForest
from sksurv.metrics import concordance_index_ipcw


@dataclass
class RSFFoldResult:
    repeat: int
    fold: int
    uno_c_index: float
    selected_n_estimators: int
    selected_max_depth: int | None
    selected_min_samples_leaf: int
    selected_max_features: str
    feature_count: int
    elapsed_seconds: float


@dataclass
class RSFSummary:
    folds: list[RSFFoldResult]
    mean_c_index: float
    std_c_index: float
    median_c_index: float
    feature_importances: pd.DataFrame


def repeated_rsf_cv(
    expression: pd.DataFrame,
    clinical: pd.DataFrame,
    y,
    horizon: float,
    top_features: int = 500,
    repeats: int = 1,
    outer_folds: int = 5,
    inner_folds: int = 3,
    seed: int = 42,
) -> RSFSummary:
    X = expression.to_numpy(dtype=float)
    event = clinical["event"].to_numpy(dtype=bool)
    feature_names = expression.columns.to_numpy(dtype=str)
    grid = [
        {
            "n_estimators": 100,
            "max_depth": None,
            "min_samples_leaf": 3,
            "max_features": "sqrt",
        },
        {
            "n_estimators": 150,
            "max_depth": None,
            "min_samples_leaf": 3,
            "max_features": "sqrt",
        },
        {
            "n_estimators": 100,
            "max_depth": 5,
            "min_samples_leaf": 3,
            "max_features": "sqrt",
        },
        {
            "n_estimators": 150,
            "max_depth": 5,
            "min_samples_leaf": 3,
            "max_features": "sqrt",
        },
    ]
    folds = []
    importance_rows = []

    import time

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
            start = time.time()
            imputer = SimpleImputer(strategy="median")
            train_imputed = imputer.fit_transform(X[train_index])
            test_imputed = imputer.transform(X[test_index])

            variances = np.nanvar(train_imputed, axis=0)
            feature_count = min(top_features, train_imputed.shape[1])
            top_indices = np.argsort(variances)[-feature_count:]
            train_variance = train_imputed[:, top_indices]
            test_variance = test_imputed[:, top_indices]
            selected_gene_names = feature_names[top_indices]

            scaler = StandardScaler()
            train_scaled = scaler.fit_transform(train_variance)
            test_scaled = scaler.transform(test_variance)

            inner = StratifiedKFold(
                n_splits=inner_folds,
                shuffle=True,
                random_state=repeat_seed,
            )
            inner_scores = {
                tuple(sorted(config.items())): []
                for config in grid
            }

            for inner_train, inner_test in inner.split(
                train_scaled,
                event[train_index],
            ):
                for config in grid:
                    model = RandomSurvivalForest(
                        **config,
                        bootstrap=True,
                        n_jobs=-1,
                        random_state=repeat_seed,
                    )
                    try:
                        model.fit(
                            train_scaled[inner_train],
                            y[train_index][inner_train],
                        )
                        risk = model.predict(train_scaled[inner_test])
                        score = concordance_index_ipcw(
                            y[train_index],
                            y[train_index][inner_test],
                            risk,
                            tau=horizon,
                        )[0]
                    except (ArithmeticError, FloatingPointError, ValueError):
                        score = 0.5
                    inner_scores[tuple(sorted(config.items()))].append(
                        float(score)
                    )

            best_config = max(
                grid,
                key=lambda config: float(np.mean(
                    inner_scores[tuple(sorted(config.items()))]
                )),
            )
            model = RandomSurvivalForest(
                **best_config,
                bootstrap=True,
                n_jobs=-1,
                random_state=repeat_seed,
            )
            model.fit(train_scaled, y[train_index])
            risk = model.predict(test_scaled)
            try:
                score = concordance_index_ipcw(
                    y[train_index],
                    y[test_index],
                    risk,
                    tau=horizon,
                )[0]
            except Exception:
                score = 0.5

            original_c = float(score)
            top20_indices = np.argsort(
                variances[top_indices]
            )[-20:]
            rng = np.random.default_rng(repeat_seed + fold_index)
            for local_index in top20_indices:
                gene = selected_gene_names[local_index]
                permuted_test = test_scaled.copy()
                permuted_test[:, local_index] = rng.permutation(
                    permuted_test[:, local_index]
                )
                permuted_risk = model.predict(permuted_test)
                try:
                    permuted_c = concordance_index_ipcw(
                        y[train_index],
                        y[test_index],
                        permuted_risk,
                        tau=horizon,
                    )[0]
                except Exception:
                    permuted_c = 0.5
                importance_rows.append({
                    "repeat": repeat_index + 1,
                    "fold": fold_index,
                    "gene": gene,
                    "importance": float(original_c - permuted_c),
                    "selected_n_estimators": best_config["n_estimators"],
                    "selected_max_depth": best_config["max_depth"],
                })

            folds.append(RSFFoldResult(
                repeat=repeat_index + 1,
                fold=fold_index,
                uno_c_index=float(score),
                selected_n_estimators=int(best_config["n_estimators"]),
                selected_max_depth=best_config["max_depth"],
                selected_min_samples_leaf=int(best_config["min_samples_leaf"]),
                selected_max_features=str(best_config["max_features"]),
                feature_count=int(feature_count),
                elapsed_seconds=float(time.time() - start),
            ))

    values = np.asarray([fold.uno_c_index for fold in folds])
    return RSFSummary(
        folds=folds,
        mean_c_index=float(values.mean()),
        std_c_index=float(values.std(ddof=1)),
        median_c_index=float(np.median(values)),
        feature_importances=pd.DataFrame(importance_rows),
    )
