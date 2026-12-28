# Breast Cancer Survival Transportability Project

## Purpose

This repository implements a publication-grade study of whether breast-cancer gene-expression survival models transfer across cohorts. The central question is:

> Do models trained on METABRIC predict 5-year overall survival in TCGA-BRCA and SCAN-B, and why does performance change?

## Decisions

- **Primary task:** overall-survival prediction with Cox models
- **Primary training cohort:** METABRIC
- **Primary external cohorts:** TCGA-BRCA and SCAN-B
- **Primary horizon:** 5 years
- **Primary metric:** Uno's concordance index
- **Primary model:** elastic-net Cox
- **Secondary task:** PAM50 subtype classification with PAM50 genes removed

## Confirmatory analyses

The protocol prespecifies elastic-net Cox, ridge Cox, clinical-only Cox, PAM50 subtype Cox, and a combined expression-plus-clinical model. It compares raw expression, within-cohort gene scaling, rank normalization, and reference-frozen scaling.

The external evaluation is not used for tuning. Data-dependent preprocessing and hyperparameters are learned only within nested training folds.

## Failure analysis

The repository plans cohort-classifier AUC, PCA by cohort, subtype and ER/HER2 case-mix comparisons, target-cohort ceiling performance, recalibration, coefficient-shift checks, subgroup analysis, shuffled-label controls, and random-gene controls.

## Publication reporting

The final manuscript should include TRIPOD+AI, a patient-flow diagram, event counts at 5 years, feature stability, bootstrap confidence intervals, calibration, Brier score, decision-curve analysis, and a limitations section.

## Eight-week plan

1. Protocol, data download, QC, and patient flow
2. Harmonization and cohort-shift analysis
3. Nested cross-validation and leakage controls
4. Analysis lock and external validation
5. Reverse direction, LOCO, and failure decomposition
6. Subgroups and sensitivity analyses
7. Manuscript and reporting checklists
8. Peer review, revision, preprint, and code release
