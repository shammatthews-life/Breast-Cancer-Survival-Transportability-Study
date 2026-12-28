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


@dataclass
class ClinicalFoldResult:
    repeat: int
    fold: int
    uno_c_index: float
    selected_alpha: float


@dataclass
class ClinicalBaselineSummary:
    folds: list[ClinicalFoldResult]
    mean_c_index: float
    std_c_index: float
    median_c_index: float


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


def _available_clinical_columns(clinical: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric = [column for column in CLINICAL_NUMERIC if column in clinical.columns]
    categorical = [
        column for column in CLINICAL_CATEGORICAL if column in clinical.columns
    ]
    return numeric, categorical


def build_clinical_pipeline(
    alpha: float,
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> Pipeline:
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    transformers = []
    if numeric_columns:
        transformers.append(("numeric", numeric_pipeline, numeric_columns))
    if categorical_columns:
        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )
    return Pipeline([
        ("features", ColumnTransformer(transformers)),
        ("cox", CoxPHSurvivalAnalysis(alpha=alpha)),
    ])


def repeated_clinical_cv(
    clinical: pd.DataFrame,
    y,
    horizon: float,
    repeats: int = 5,
    outer_folds: int = 5,
    inner_folds: int = 3,
    seed: int = 42,
) -> ClinicalBaselineSummary:
    numeric_columns, categorical_columns = _available_clinical_columns(clinical)
    X = clinical[numeric_columns + categorical_columns].copy()
    event = clinical["event"].to_numpy(dtype=bool)
    alphas = [0.001, 0.01, 0.1, 1.0, 10.0]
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
            inner = StratifiedKFold(
                n_splits=inner_folds,
                shuffle=True,
                random_state=repeat_seed,
            )
            inner_scores = {alpha: [] for alpha in alphas}

            for inner_train, inner_test in inner.split(
                X.iloc[train_index],
                event[train_index],
            ):
                for alpha in alphas:
                    pipeline = build_clinical_pipeline(
                        alpha,
                        numeric_columns,
                        categorical_columns,
                    )
                    try:
                        pipeline.fit(
                            X.iloc[train_index].iloc[inner_train],
                            y[train_index][inner_train],
                        )
                        risk = pipeline.predict(
                            X.iloc[train_index].iloc[inner_test]
                        )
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
                        np.linalg.LinAlgError,
                    ):
                        score = 0.5
                    inner_scores[alpha].append(float(score))

            best_alpha = max(
                alphas,
                key=lambda alpha: float(np.mean(inner_scores[alpha]))
            )
            pipeline = build_clinical_pipeline(
                best_alpha,
                numeric_columns,
                categorical_columns,
            )
            pipeline.fit(X.iloc[train_index], y[train_index])
            risk = pipeline.predict(X.iloc[test_index])
            try:
                score = concordance_index_ipcw(
                    y[train_index],
                    y[test_index],
                    risk,
                    tau=horizon,
                )[0]
            except Exception:
                score = 0.5

            folds.append(ClinicalFoldResult(
                repeat=repeat_index + 1,
                fold=fold_index,
                uno_c_index=float(score),
                selected_alpha=float(best_alpha),
            ))

    values = np.asarray([fold.uno_c_index for fold in folds])
    return ClinicalBaselineSummary(
        folds=folds,
        mean_c_index=float(values.mean()),
        std_c_index=float(values.std(ddof=1)),
        median_c_index=float(np.median(values)),
    )
