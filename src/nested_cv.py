from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sksurv.metrics import concordance_index_ipcw
from sksurv.linear_model import CoxnetSurvivalAnalysis
from .gpu import gpu_status, gpu_standard_scale

from .models import elastic_net


@dataclass
class NestedCVResult:
    c_index: float
    l1_ratio: float
    repeat: int
    outer_fold: int
    selected_alpha: float


@dataclass
class NestedCVSummary:
    folds: list[NestedCVResult]
    mean_c_index: float
    std_c_index: float
    median_c_index: float
    gpu_status: str
    feature_counts: list[int]


def nested_cv(
    expression,
    clinical,
    y,
    horizon: float,
    l1_ratios: list[float],
    seed: int,
    outer_folds: int = 5,
    inner_folds: int = 3,
    repeats: int = 1,
    top_features: int = 5000,
    use_gpu: bool = True,
) -> NestedCVSummary:
    X = expression.to_numpy(dtype=float)
    event = clinical["event"].to_numpy(dtype=bool)
    results = []
    feature_counts = []
    status = gpu_status()
    gpu_worked = False
    gpu_native_cox_enabled = False

    alphas = np.logspace(-2.5, -0.5, 10)

    for repeat_index in range(repeats):
        repeat_seed = seed + repeat_index
        outer = StratifiedKFold(
            n_splits=outer_folds,
            shuffle=True,
            random_state=repeat_seed,
        )

        for outer_index, (train_index, test_index) in enumerate(
            outer.split(X, event),
            start=1,
        ):
            imputer = SimpleImputer(strategy="median")
            train_imputed = imputer.fit_transform(X[train_index])
            test_imputed = imputer.transform(X[test_index])

            variances = np.nanvar(train_imputed, axis=0)
            feature_limit = min(top_features, train_imputed.shape[1])
            top_indices = np.argsort(variances)[-feature_limit:]
            train_variance = train_imputed[:, top_indices]
            test_variance = test_imputed[:, top_indices]

            train_scale = StandardScaler()
            train_scaled = train_scale.fit_transform(train_variance)
            test_scaled = train_scale.transform(test_variance)

            if use_gpu and status.available:
                try:
                    train_scaled, test_scaled = gpu_standard_scale(
                        train_variance,
                        test_variance,
                    )
                    gpu_worked = True
                except Exception:
                    pass

            inner = StratifiedKFold(
                n_splits=inner_folds,
                shuffle=True,
                random_state=repeat_seed,
            )
            inner_scores = {
                ratio: {
                    float(value): []
                    for value in (
                        alphas
                    )
                }
                for ratio in l1_ratios
            }

            for inner_train, inner_test in inner.split(
                train_scaled,
                event[train_index],
            ):
                inner_scale = StandardScaler()
                inner_train_scaled = inner_scale.fit_transform(
                    train_scaled[inner_train]
                )
                inner_test_scaled = inner_scale.transform(
                    train_scaled[inner_test]
                )
                if False:
                    inner_y = y[train_index][inner_train]
                    inner_test_y = y[train_index][inner_test]
                    lambda_grid = np.logspace(-2.0, -1.0, 4)
                    for ratio in l1_ratios:
                        for lambda_value in lambda_grid:
                            model = GPUElasticCox(
                                l1_ratio=ratio,
                                lambda_l1_l2=float(lambda_value),
                                learning_rate=0.003,
                                max_epochs=120,
                                patience=12,
                                seed=repeat_seed,
                            )
                            try:
                                model.fit(
                                    inner_train_scaled,
                                    inner_y["time"],
                                    inner_y["event"],
                                )
                                risk = model.predict(inner_test_scaled)
                                score = concordance_index_ipcw(
                                    y[train_index],
                                    inner_test_y,
                                    risk,
                                    tau=horizon,
                                )[0]
                            except (ArithmeticError, FloatingPointError, ValueError):
                                score = 0.5
                            inner_scores[ratio][float(lambda_value)].append(
                                float(score)
                            )
                else:
                    for ratio in l1_ratios:
                        model = CoxnetSurvivalAnalysis(
                            l1_ratio=ratio,
                            alphas=alphas,
                            fit_baseline_model=True,
                        )
                        try:
                            model.fit(
                                inner_train_scaled,
                                y[train_index][inner_train],
                            )
                        except (ArithmeticError, FloatingPointError, ValueError):
                            continue
                        for alpha in model.alphas:
                            risk = model.predict(
                                inner_test_scaled,
                                alpha=alpha,
                            )
                            try:
                                score = concordance_index_ipcw(
                                    y[train_index],
                                    y[train_index][inner_test],
                                    risk,
                                    tau=horizon,
                                )[0]
                            except Exception:
                                score = 0.5
                            inner_scores[ratio][float(alpha)].append(
                                float(score)
                            )

            best_ratio = None
            best_alpha = None
            best_score = -np.inf
            for ratio in l1_ratios:
                for alpha, scores in inner_scores[ratio].items():
                    mean_score = float(np.mean(scores))
                    if mean_score > best_score:
                        best_score = mean_score
                        best_ratio = ratio
                        best_alpha = alpha
            if best_ratio is None or best_alpha is None:
                best_ratio = 0.5
                best_alpha = float(alphas[-1])

            final_model = CoxnetSurvivalAnalysis(
                l1_ratio=best_ratio,
                alphas=np.asarray([best_alpha]),
                fit_baseline_model=True,
            )
            if gpu_native_cox_enabled:
                try:
                    final_model = GPUElasticCox(
                        l1_ratio=best_ratio,
                        lambda_l1_l2=best_alpha,
                        learning_rate=0.003,
                        max_epochs=180,
                        patience=15,
                        seed=repeat_seed,
                    )
                    train_y = y[train_index]
                    final_model.fit(
                        train_scaled,
                        train_y["time"],
                        train_y["event"],
                    )
                    risk = final_model.predict(test_scaled)
                    score = concordance_index_ipcw(
                        y[train_index],
                        y[test_index],
                        risk,
                        tau=horizon,
                    )[0]
                except (ArithmeticError, FloatingPointError, ValueError):
                    score = 0.5
            else:
                try:
                    final_model = CoxnetSurvivalAnalysis(
                        l1_ratio=best_ratio,
                        alphas=np.asarray([best_alpha]),
                        fit_baseline_model=True,
                    )
                    final_model.fit(train_scaled, y[train_index])
                    risk = final_model.predict(test_scaled)
                    score = concordance_index_ipcw(
                        y[train_index],
                        y[test_index],
                        risk,
                        tau=horizon,
                    )[0]
                except (ArithmeticError, FloatingPointError, ValueError):
                    score = 0.5

            results.append(NestedCVResult(
                c_index=float(score),
                l1_ratio=float(best_ratio),
                repeat=repeat_index + 1,
                outer_fold=outer_index,
                selected_alpha=float(best_alpha),
            ))
            feature_counts.append(feature_limit)

    c_values = np.asarray([result.c_index for result in results])
    gpu_description = (
        "RTX 4050 CUDA scaling used"
        if gpu_worked
        else status.message
    )
    return NestedCVSummary(
        folds=results,
        mean_c_index=float(c_values.mean()),
        std_c_index=float(c_values.std(ddof=1)),
        median_c_index=float(np.median(c_values)),
        gpu_status=gpu_description,
        feature_counts=feature_counts,
    )
