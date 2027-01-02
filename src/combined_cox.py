from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_ipcw


CLINICAL_NUMERIC = [
    "age",
    "lymph_nodes_positive",
    "tumor_size_sample",
    "tumor_stage_sample",
    "grade_sample",
]

CLINICAL_CATEGORICAL = [
    "er_status",
    "her2_status",
    "pr_status",
]


@dataclass
class CombinedFoldResult:
    fold: int
    clinical_c_index: float
    combined_c_index: float
    delta_c: float
    selected_expression_alpha: float
    expression_feature_count: int
    convergence_ok: bool


@dataclass
class CombinedSummary:
    folds: list[CombinedFoldResult]
    mean_clinical_c: float
    mean_combined_c: float
    mean_delta_c: float
    std_delta_c: float
    paired_bootstrap_mean: float
    paired_bootstrap_lower: float
    paired_bootstrap_upper: float


def _clinical_preprocessor(
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> ColumnTransformer:
    transformers = []
    if numeric_columns:
        transformers.append((
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            numeric_columns,
        ))
    if categorical_columns:
        transformers.append((
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            categorical_columns,
        ))
    return ColumnTransformer(transformers)


def _fit_clinical_only(
    clinical_train: pd.DataFrame,
    clinical_test: pd.DataFrame,
    y_train,
    numeric_columns: list[str],
    categorical_columns: list[str],
    alpha: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    preprocessor = _clinical_preprocessor(
        numeric_columns,
        categorical_columns,
    )
    train_matrix = preprocessor.fit_transform(clinical_train)
    test_matrix = preprocessor.transform(clinical_test)
    model = CoxPHSurvivalAnalysis(
        alpha=alpha,
        ties="efron",
        n_iter=100,
        tol=1e-7,
    )
    model.fit(train_matrix, y_train)
    return model.predict(train_matrix), model.predict(test_matrix)


def _fit_combined(
    clinical_train: pd.DataFrame,
    clinical_test: pd.DataFrame,
    expression_train: np.ndarray,
    expression_test: np.ndarray,
    y_train,
    numeric_columns: list[str],
    categorical_columns: list[str],
    expression_alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    preprocessor = _clinical_preprocessor(
        numeric_columns,
        categorical_columns,
    )
    clinical_train_matrix = preprocessor.fit_transform(clinical_train)
    clinical_test_matrix = preprocessor.transform(clinical_test)

    expression_scaler = StandardScaler()
    expression_train_scaled = expression_scaler.fit_transform(expression_train)
    expression_test_scaled = expression_scaler.transform(expression_test)

    train_matrix = np.hstack([
        clinical_train_matrix,
        expression_train_scaled,
    ])
    test_matrix = np.hstack([
        clinical_test_matrix,
        expression_test_scaled,
    ])
    alpha_vector = np.concatenate([
        np.zeros(clinical_train_matrix.shape[1]),
        np.full(expression_train_scaled.shape[1], expression_alpha),
    ])
    model = CoxPHSurvivalAnalysis(
        alpha=alpha_vector,
        ties="efron",
        n_iter=100,
        tol=1e-7,
    )
    model.fit(train_matrix, y_train)
    return model.predict(train_matrix), model.predict(test_matrix)


def paired_bootstrap_delta(
    y_train,
    y_test,
    clinical_risk: np.ndarray,
    combined_risk: np.ndarray,
    tau: float,
    samples: int = 1000,
    seed: int = 42,
    return_distribution: bool = False,
):
    rng = np.random.default_rng(seed)
    deltas = []
    n = len(y_test)
    for _ in range(samples):
        indices = rng.integers(0, n, n)
        try:
            clinical_c = concordance_index_ipcw(
                y_train,
                y_test[indices],
                clinical_risk[indices],
                tau=tau,
            )[0]
            combined_c = concordance_index_ipcw(
                y_train,
                y_test[indices],
                combined_risk[indices],
                tau=tau,
            )[0]
            deltas.append(float(combined_c - clinical_c))
        except Exception:
            continue
    deltas = np.asarray(deltas)
    if deltas.size == 0:
        result = (float("nan"), float("nan"), float("nan"))
        return (*result, deltas) if return_distribution else result
    result = (
        float(deltas.mean()),
        float(np.percentile(deltas, 2.5)),
        float(np.percentile(deltas, 97.5)),
    )
    return (*result, deltas) if return_distribution else result


def repeated_combined_cv(
    expression: pd.DataFrame,
    clinical: pd.DataFrame,
    y,
    horizon: float,
    top_features: int = 200,
    outer_folds: int = 5,
    inner_folds: int = 3,
    seed: int = 42,
) -> CombinedSummary:
    expression_matrix = expression.to_numpy(dtype=float)
    event = clinical["event"].to_numpy(dtype=bool)
    numeric_columns = [
        column for column in CLINICAL_NUMERIC if column in clinical.columns
    ]
    categorical_columns = [
        column for column in CLINICAL_CATEGORICAL if column in clinical.columns
    ]
    clinical_features = clinical[numeric_columns + categorical_columns].copy()
    alphas = [0.1, 1.0, 10.0]
    folds = []

    outer = StratifiedKFold(
        n_splits=outer_folds,
        shuffle=True,
        random_state=seed,
    )
    bootstrap_distributions = []

    for fold_index, (train_index, test_index) in enumerate(
        outer.split(expression_matrix, event),
        start=1,
    ):
        imputer = SimpleImputer(strategy="median")
        train_imputed = imputer.fit_transform(expression_matrix[train_index])
        test_imputed = imputer.transform(expression_matrix[test_index])
        variances = np.nanvar(train_imputed, axis=0)
        feature_count = min(top_features, train_imputed.shape[1])
        top_indices = np.argsort(variances)[-feature_count:]
        train_expression = train_imputed[:, top_indices]
        test_expression = test_imputed[:, top_indices]

        inner = StratifiedKFold(
            n_splits=inner_folds,
            shuffle=True,
            random_state=seed,
        )
        inner_scores = {alpha: [] for alpha in alphas}

        for inner_train, inner_test in inner.split(
            train_expression,
            event[train_index],
        ):
            inner_scaler = StandardScaler()
            inner_train_expression = inner_scaler.fit_transform(
                train_expression[inner_train]
            )
            inner_test_expression = inner_scaler.transform(
                train_expression[inner_test]
            )
            for alpha in alphas:
                try:
                    _, inner_risk = _fit_combined(
                        clinical_features.iloc[train_index].iloc[inner_train],
                        clinical_features.iloc[train_index].iloc[inner_test],
                        inner_train_expression,
                        inner_test_expression,
                        y[train_index][inner_train],
                        numeric_columns,
                        categorical_columns,
                        expression_alpha=alpha,
                    )
                    score = concordance_index_ipcw(
                        y[train_index],
                        y[train_index][inner_test],
                        inner_risk,
                        tau=horizon,
                    )[0]
                except (ArithmeticError, FloatingPointError, ValueError):
                    score = 0.5
                inner_scores[alpha].append(float(score))

        best_alpha = max(
            alphas,
            key=lambda alpha: float(np.mean(inner_scores[alpha])),
        )
        try:
            _, clinical_risk = _fit_clinical_only(
                clinical_features.iloc[train_index],
                clinical_features.iloc[test_index],
                y[train_index],
                numeric_columns,
                categorical_columns,
                alpha=10.0,
            )
            _, combined_risk = _fit_combined(
                clinical_features.iloc[train_index],
                clinical_features.iloc[test_index],
                train_expression,
                test_expression,
                y[train_index],
                numeric_columns,
                categorical_columns,
                expression_alpha=best_alpha,
            )
            clinical_c = concordance_index_ipcw(
                y[train_index],
                y[test_index],
                clinical_risk,
                tau=horizon,
            )[0]
            combined_c = concordance_index_ipcw(
                y[train_index],
                y[test_index],
                combined_risk,
                tau=horizon,
            )[0]
            convergence_ok = True
        except (ArithmeticError, FloatingPointError, ValueError):
            clinical_c = 0.5
            combined_c = 0.5
            convergence_ok = False
            clinical_risk = np.full(len(test_index), 0.5)
            combined_risk = np.full(len(test_index), 0.5)

        _, _, _, fold_bootstrap = paired_bootstrap_delta(
            y[train_index],
            y[test_index],
            clinical_risk,
            combined_risk,
            tau=horizon,
            samples=1000,
            seed=seed + fold_index,
            return_distribution=True,
        )
        bootstrap_distributions.append(fold_bootstrap)
        folds.append(CombinedFoldResult(
            fold=fold_index,
            clinical_c_index=float(clinical_c),
            combined_c_index=float(combined_c),
            delta_c=float(combined_c - clinical_c),
            selected_expression_alpha=float(best_alpha),
            expression_feature_count=int(feature_count),
            convergence_ok=convergence_ok,
        ))

    all_bootstrap = np.concatenate(bootstrap_distributions)
    boot_mean = float(all_bootstrap.mean())
    boot_lower = float(np.percentile(all_bootstrap, 2.5))
    boot_upper = float(np.percentile(all_bootstrap, 97.5))
    clinical_values = np.asarray([fold.clinical_c_index for fold in folds])
    combined_values = np.asarray([fold.combined_c_index for fold in folds])
    delta_values = combined_values - clinical_values
    return CombinedSummary(
        folds=folds,
        mean_clinical_c=float(clinical_values.mean()),
        mean_combined_c=float(combined_values.mean()),
        mean_delta_c=float(delta_values.mean()),
        std_delta_c=float(delta_values.std(ddof=1)),
        paired_bootstrap_mean=boot_mean,
        paired_bootstrap_lower=boot_lower,
        paired_bootstrap_upper=boot_upper,
    )
