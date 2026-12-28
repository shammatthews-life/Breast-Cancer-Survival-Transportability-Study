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


PAM50_GENES = {
    "ACTR3B", "ANLN", "BAG1", "BCL2", "BIRC5", "CCNB1", "CCNE1",
    "CDC20", "CDC6", "CDH3", "CENPF", "CEP55", "CXXC5", "EGFR",
    "ERBB2", "FGFR4", "FOXA1", "FOXC1", "GPR160", "GRB7", "KIF2C",
    "KRT14", "KRT17", "KRT5", "MAPT", "MDM2", "MIA", "MYBL2",
    "MYC", "NAT1", "ORC6", "PGR", "PHGDH", "PTTG1", "RRM2",
    "SFRP1", "SLC39A6", "TMEM45B", "TYMS", "UBE2C", "UBE2T",
}

PROLIFERATION_GENES = {
    "MKI67", "AURKA", "BIRC5", "CCNB1", "MYBL2", "PCNA",
}


@dataclass
class SignatureFoldResult:
    repeat: int
    fold: int
    signature: str
    uno_c_index: float


@dataclass
class SignatureSummary:
    folds: list[SignatureFoldResult]
    mean_c_index: float
    std_c_index: float
    median_c_index: float


def proliferation_score(expression: pd.DataFrame) -> pd.DataFrame:
    available = sorted(PROLIFERATION_GENES.intersection(expression.columns))
    if len(available) != len(PROLIFERATION_GENES):
        missing = sorted(PROLIFERATION_GENES.difference(expression.columns))
        raise ValueError(f"Missing proliferation signature genes: {missing}")
    values = expression.loc[:, available].astype(float)
    score = values.sub(values.mean(axis=0), axis=1).div(
        values.std(axis=0).replace(0, np.nan),
        axis=1,
    ).mean(axis=1)
    return pd.DataFrame({
        "proliferation_score": score,
    })


def _subtype_pipeline(alpha: float) -> Pipeline:
    transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return Pipeline([
        ("features", ColumnTransformer([
            ("subtype", transformer, ["pam50_subtype"]),
        ])),
        ("cox", CoxPHSurvivalAnalysis(alpha=alpha)),
    ])


def repeated_signature_cv(
    expression: pd.DataFrame,
    clinical: pd.DataFrame,
    y,
    horizon: float,
    repeats: int = 5,
    outer_folds: int = 5,
    inner_folds: int = 3,
    seed: int = 42,
) -> dict[str, SignatureSummary]:
    event = clinical["event"].to_numpy(dtype=bool)

    clinical = clinical.set_index("patient_id").loc[expression.index].reset_index()
    event = clinical["event"].to_numpy(dtype=bool)
    subtype = (
        clinical[["pam50_subtype"]].copy()
    )
    subtype["pam50_subtype"] = subtype["pam50_subtype"].astype(str)
    nc_mask = subtype["pam50_subtype"].str.upper().eq("NC")
    subtype.loc[nc_mask, "pam50_subtype"] = "Unknown"

    proliferation = proliferation_score(expression)

    outputs = {}
    for signature_name, features in (
        ("pam50_subtype", subtype),
        ("proliferation_score", proliferation),
    ):
        folds = []
        for repeat_index in range(repeats):
            repeat_seed = seed + repeat_index
            outer = StratifiedKFold(
                n_splits=outer_folds,
                shuffle=True,
                random_state=repeat_seed,
            )
            for fold_index, (train_index, test_index) in enumerate(
                outer.split(features, event),
                start=1,
            ):
                if signature_name == "pam50_subtype":
                    train_features = features.iloc[train_index]
                    test_features = features.iloc[test_index]
                    pipeline = _subtype_pipeline(alpha=10.0)
                else:
                    train_features = features.iloc[train_index].copy()
                    test_features = features.iloc[test_index].copy()
                    inner_scale = StandardScaler()
                    train_values = inner_scale.fit_transform(train_features)
                    test_values = inner_scale.transform(test_features)
                    train_features = pd.DataFrame(
                        train_values,
                        index=train_features.index,
                        columns=train_features.columns,
                    )
                    test_features = pd.DataFrame(
                        test_values,
                        index=test_features.index,
                        columns=test_features.columns,
                    )
                    pipeline = Pipeline([
                        ("cox", CoxPHSurvivalAnalysis(alpha=10.0)),
                    ])

                try:
                    pipeline.fit(train_features, y[train_index])
                    risk = pipeline.predict(test_features)
                    score = concordance_index_ipcw(
                        y[train_index],
                        y[test_index],
                        risk,
                        tau=horizon,
                    )[0]
                except (ArithmeticError, FloatingPointError, ValueError):
                    score = 0.5

                folds.append(SignatureFoldResult(
                    repeat=repeat_index + 1,
                    fold=fold_index,
                    signature=signature_name,
                    uno_c_index=float(score),
                ))

        values = np.asarray([fold.uno_c_index for fold in folds])
        outputs[signature_name] = SignatureSummary(
            folds=folds,
            mean_c_index=float(values.mean()),
            std_c_index=float(values.std(ddof=1)),
            median_c_index=float(np.median(values)),
        )

    return outputs
