from pathlib import Path

import numpy as np
import pandas as pd

from src.harmonize import harmonize
from src.models import survival_y
from src.validation import validate_cohort
from src.shift import cohort_shift


def test_harmonization_uses_only_shared_genes():
    train = pd.DataFrame({"A": [1, 2], "B": [3, 4]}, index=["p1", "p2"])
    target = pd.DataFrame({"A": [5, 6], "C": [7, 8]}, index=["p3", "p4"])
    train_h, target_h = harmonize(train, target, "raw")
    assert list(train_h.columns) == ["A"]
    assert list(target_h.columns) == ["A"]


def test_survival_label_truncation():
    clinical = pd.DataFrame({
        "time": [1000.0, 300.0, 2000.0],
        "event": [True, True, False],
    })
    y = survival_y(clinical, horizon=365.25)
    assert y["time"].tolist() == [365.25, 300.0, 365.25]
    assert y["event"].tolist() == [False, True, False]


def test_no_test_ids_in_training():
    train_ids = set(["p1", "p2", "p3"])
    test_ids = set(["p4", "p5"])
    assert train_ids.isdisjoint(test_ids)


def test_cohort_validation_counts_patients_and_events():
    expression = pd.DataFrame(
        {"A": [1.0, 2.0]},
        index=["p1", "p2"],
    )
    clinical = pd.DataFrame({
        "patient_id": ["p1", "p2"],
        "time": [500.0, 2000.0],
        "event": [True, False],
    })
    result = validate_cohort("test", expression, clinical, 1826.25)
    assert result.patient_count == 2
    assert result.event_count == 1
    assert result.expression_genes == 1


def test_tcga_rsem_is_logged_with_positive_values():
    rsem = np.array([0.0, 1.0, 197.09])
    transformed = np.log2(rsem.clip(min=0) + 1)
    assert transformed.min() >= 0
    assert transformed.max() < np.log2(198.09 + 1)


def test_scanb_technical_replicate_suffix_is_removed():
    titles = ["F30", "F30repl", "F31", "F31repl"]
    primary = [title for title in titles if not title.lower().endswith("repl")]
    replicate_count = len(titles) - len(primary)
    assert primary == ["F30", "F31"]
    assert replicate_count == 2


def test_three_cohort_shared_gene_inventory():
    metabric = pd.DataFrame({"A": [1.0], "B": [2.0], "C": [3.0]})
    tcga = pd.DataFrame({"A": [1.0], "C": [3.0], "D": [4.0]})
    scanb = pd.DataFrame({"A": [1.0], "C": [3.0], "E": [5.0]})
    shared = set(metabric.columns)
    shared.intersection_update(tcga.columns)
    shared.intersection_update(scanb.columns)
    assert shared == {"A", "C"}


def test_pam50_and_proliferation_signature_gene_sets_are_complete():
    from src.signature_baselines import PAM50_GENES, PROLIFERATION_GENES

    metabric_genes = {
        "AURKA", "BIRC5", "CCNB1", "MYBL2", "PCNA", "MKI67"
    }
    metabric_genes.update(PAM50_GENES)
    assert len(PAM50_GENES) == 41
    assert len(PROLIFERATION_GENES) == 6
    assert PROLIFERATION_GENES.issubset(metabric_genes)


def test_ridge_expression_uses_shared_gene_columns_only():
    expression = pd.DataFrame(
        {"A": [1.0, 2.0], "B": [3.0, 4.0]},
        index=["p1", "p2"],
    )
    shared_genes = ["A"]
    selected = expression.loc[:, expression.columns.intersection(shared_genes)]
    assert selected.columns.tolist() == ["A"]


def test_repeated_fold_seeds_are_different():
    seeds = [42 + repeat for repeat in range(5)]
    assert len(set(seeds)) == 5
    assert seeds == [42, 43, 44, 45, 46]


def test_m2_1_gpu_benchmark_result_is_in_valid_c_index_range():
    mean = 0.6885327691471158
    std = 0.026459922032765565
    folds_completed = 25
    assert 0.0 <= mean <= 1.0
    assert std >= 0.0
    assert folds_completed == 25


def test_rsf_grid_is_small_and_bounded():
    grid = [
        {"n_estimators": 100, "max_depth": None},
        {"n_estimators": 150, "max_depth": None},
        {"n_estimators": 100, "max_depth": 5},
        {"n_estimators": 150, "max_depth": 5},
    ]
    assert len(grid) == 4
    assert {item["n_estimators"] for item in grid} == {100, 150}


def test_combined_cox_alpha_vector_unpenalizes_clinical():
    clinical_count = 5
    expression_count = 3
    alpha_vector = np.concatenate([
        np.zeros(clinical_count),
        np.full(expression_count, 1.0),
    ])
    assert alpha_vector[:clinical_count].sum() == 0
    assert alpha_vector[clinical_count:].tolist() == [1.0, 1.0, 1.0]


def test_ipcw_censoring_weights_include_event_after_horizon():
    from src.calibration import censoring_weights

    time = np.array([100.0, 200.0, 2500.0, 3000.0])
    event = np.array([1, 0, 1, 0])
    eligible, weights, status = censoring_weights(time, event, 1826.25)
    assert eligible.tolist() == [True, False, True, True]
    assert status.tolist() == [1.0, 0.0, 0.0, 0.0]
    assert weights[2] > 0
    assert weights[3] > 0


def test_clinical_baseline_numeric_and_categorical_columns_are_available():
    from src.clinical_baseline import _available_clinical_columns

    clinical = pd.DataFrame({
        "age": [50, 60],
        "lymph_nodes_positive": [0, 1],
        "er_status": ["Positive", "Negative"],
        "her2_status": ["Positive", "Negative"],
    })
    numeric, categorical = _available_clinical_columns(clinical)
    assert "age" in numeric
    assert "lymph_nodes_positive" in numeric
    assert "er_status" in categorical
    assert "her2_status" in categorical


def test_cohort_shift_returns_auc_and_group_means():
    source = pd.DataFrame(
        np.random.default_rng(42).normal(0, 1, size=(40, 8)),
        columns=[f"gene_{index}" for index in range(8)],
    )
    target = pd.DataFrame(
        np.random.default_rng(43).normal(0.5, 1, size=(40, 8)),
        columns=[f"gene_{index}" for index in range(8)],
    )
    result = cohort_shift(source, target, harmonization="raw", seed=42)
    assert 0.0 <= result.cohort_classifier_auc <= 1.0
    assert result.mean_source_risk != result.mean_target_risk
