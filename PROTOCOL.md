# Preregistration: Breast Cancer Survival Transportability

**Title:** Transportability of gene-expression survival models across breast cancer cohorts: a prespecified benchmark and failure analysis

**Protocol version:** 1.0
**Primary horizon:** 5 years
**Primary metric:** Uno's concordance index at 5 years
**Primary training cohort:** METABRIC
**Primary external cohorts:** TCGA-BRCA and SCAN-B/GSE96058

## 1. Scientific hypothesis

An elastic-net Cox model trained on METABRIC will discriminate 5-year overall survival more accurately than a clinical-only Cox model, and performance will be evaluated separately in TCGA-BRCA and SCAN-B. External failure is a primary scientific outcome, not a tuning target.

## 2. Prespecified models

1. Clinical-only Cox
2. PAM50 subtype Cox
3. Ridge Cox
4. Elastic-net Cox
5. Elastic-net Cox plus clinical covariates
6. Random survival forest, exploratory only

No additional model is included in the primary confirmatory analysis.

## 3. Prespecified harmonization arms

1. H0: raw log-expression
2. H1: within-cohort gene z-score
3. H2: per-sample rank normalization followed by per-gene z-score
4. H5: reference-frozen scaling using METABRIC training statistics

ComBat is excluded from the primary external-test procedure. A ComBat arm would be transductive and therefore explicitly exploratory.

## 4. Eligibility and exclusions

- Female, primary breast tumor unless a cohort table is missing sex or tumor origin
- Unique patient or primary sample only
- Positive known survival time
- Known overall-survival event status
- Exclude technical replicate IDs and duplicate tumor samples
- Exclude missing or non-positive follow-up

## 5. Internal validation

Use repeated stratified 5-fold outer cross-validation and 3-fold inner cross-validation. Outer folds preserve event status. Every variance filter, scaler, feature selection step, and model parameter choice is learned inside the training fold.

The tuning grid is fixed in `config/config.yaml`. L1 ratio and regularization strength are the only elastic-net hyperparameters tuned internally.

## 6. External lock

Before external validation:

1. Freeze code and configuration.
2. Record a data inventory and excluded-patient counts.
3. Run nested cross-validation on the METABRIC training cohort.
4. Create an analysis-lock git tag or dated archive.
5. Only then evaluate TCGA-BRCA and SCAN-B once.

TCGA-BRCA and SCAN-B may not be used to tune harmonization, model coefficients, feature lists, or thresholds.

## 7. Success and interpretation

Useful is prespecified as an external Uno C-index confidence interval excluding 0.5 **and** improved paired discrimination over the clinical-only model. If neither condition holds, the failure-decomposition analysis becomes the main result.

Report confidence intervals and event counts. Avoid claims based on point estimates alone.

## 8. Confirmatory outcomes

- Uno C-index at 5 years
- Increment over clinical-only Cox model
- 5-year calibration slope and calibration-in-the-large
- 5-year IPCW Brier score
- Time-dependent AUC at 3 and 5 years
- Kaplan-Meier tertiles using training-derived thresholds

## 9. Exploratory failure decomposition

- Cohort-classifier AUC
- PCA by cohort
- Subtype, ER, and HER2 distribution shift
- Source model recalibration
- Target-cohort ceiling model
- Source features with target-trained coefficients
- Risk-score cohort interaction
- Subgroup C-index
- Random-gene, shuffled-label, and leakage controls

## 10. Reporting

Include a patient flow diagram, baseline table, TRIPOD+AI checklist, PROBAST self-audit, REMARK checklist, feature stability, code availability, and all limitations.

## 11. Limitations to state

Retrospective observational cohorts, platform and batch differences, treatment-era confounding, endpoint heterogeneity, limited event counts, and absence of prospective clinical utility.

