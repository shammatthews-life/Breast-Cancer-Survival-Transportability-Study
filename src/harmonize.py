from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def intersect_genes(train_expression: pd.DataFrame, target_expression: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    genes = train_expression.columns.intersection(target_expression.columns)
    if genes.empty:
        raise ValueError("No genes are shared between the cohorts")
    return train_expression.loc[:, genes], target_expression.loc[:, genes]


def gene_zscore(train_expression: pd.DataFrame, target_expression: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    scaler = StandardScaler()
    train_scaled = pd.DataFrame(
        scaler.fit_transform(train_expression),
        index=train_expression.index,
        columns=train_expression.columns,
    )
    target_scaled = pd.DataFrame(
        scaler.transform(target_expression),
        index=target_expression.index,
        columns=target_expression.columns,
    )
    return train_scaled, target_scaled


def rank_normalize(expression: pd.DataFrame) -> pd.DataFrame:
    ranked = expression.rank(axis=1, method="average", pct=True)
    scaler = StandardScaler()
    ranked = pd.DataFrame(
        scaler.fit_transform(ranked),
        index=ranked.index,
        columns=ranked.columns,
    )
    return ranked


def harmonize(train_expression: pd.DataFrame, target_expression: pd.DataFrame, method: str = "raw") -> tuple[pd.DataFrame, pd.DataFrame]:
    train_expression, target_expression = intersect_genes(train_expression, target_expression)
    if method == "raw":
        return train_expression, target_expression
    if method == "gene_zscore":
        return gene_zscore(train_expression, target_expression)
    if method == "rank":
        train_ranked = rank_normalize(train_expression)
        target_ranked = rank_normalize(target_expression)
        return train_ranked, target_ranked
    if method == "within_cohort_gene_zscore":
        train_scaled = (train_expression - train_expression.mean()) / train_expression.std(ddof=0).replace(0, np.nan)
        target_scaled = (target_expression - target_expression.mean()) / target_expression.std(ddof=0).replace(0, np.nan)
        return train_scaled.fillna(0), target_scaled.fillna(0)
    raise ValueError(f"Unknown harmonization method: {method}")
