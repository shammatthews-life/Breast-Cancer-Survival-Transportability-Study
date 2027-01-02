# Breast Cancer Survival Transportability Study

## What this project studies

This repository builds and audits gene-expression survival models across independent breast cancer cohorts. The central question is:

> **Can a model trained on METABRIC predict 5-year overall survival in TCGA-BRCA and SCAN-B, and why might its performance change?**

This is not presented as a claim that any model is immediately clinically useful. The project prioritizes leakage-safe validation, external transportability, uncertainty, calibration, and honest failure analysis.

## Current project status

| Phase | Status |
|---|---|
| Protocol and analysis lock | Complete |
| Reproducible Python environment | Complete |
| Cohort schema and exclusion validation | Complete |
| Harmonization comparison | Implemented |
| Nested survival cross-validation | Implemented |
| External Uno C-index evaluation | Implemented |
| Cohort-shift diagnostics | Implemented |
| M1.1 official-cohort acquisition | Complete through cBioPortal REST API |
| M1.2 METABRIC normalization | Complete: 1,979 patients, 19,850 genes |
| M1.3 TCGA-BRCA normalization | Complete: 1,057 patients, 20,338 genes |
| M1.4 SCAN-B/GSE96058 normalization | Complete: 3,273 patients, 30,865 genes |
| M1.5 complete cohort inventory | Complete: 17,399 shared genes |
| M2.1 repeated nested-CV | Complete: 25 GPU outer folds |
| M2.2 clinical-only baseline | Complete: 25 repeated folds |
| M2.3 PAM50 and signature baselines | Complete: 25 repeated folds each |
| M2.4 ridge-Cox expression | Complete: first 5-fold 500-gene estimate |
| M2.5 random survival forest | Complete: 25 CPU outer folds |
| M2.6 expression-plus-clinical Cox | Complete: first 5-fold 200-gene estimate |
| M3.1 analysis lock | Complete: `analysis-lock-v1` tag frozen |
| M3.2 TCGA-BRCA external evaluation | Complete: one frozen H1 evaluation |
| M3.3 SCAN-B external evaluation | Complete: one frozen H1 evaluation |
| M3.4 reverse-direction validation | Complete: TCGA/SCAN-B to METABRIC |
| M3.5 leave-one-cohort-out | Complete: 3 pair-training directions |
| M4.1 5-year calibration | Complete: raw and target-recalibrated oracle |
| M4.2-M5.4 statistical completeness and shift decomposition | Complete |
| Manuscript and reporting package | Planned |

The public-cohort download scripts are included, but this environment could not resolve `download.cbioportal.org` during setup. The repository therefore remains reproducible while keeping a clear record of whether real data was acquired.

## Master project task tracker

Check [TASKS.md](TASKS.md) for the complete work plan. Every task has a checkbox, current status, purpose, deliverables, verification method, and GPU/CPU guidance.

Status format:

- `[ ]` = not started
- `[~]` = in progress
- `[x]` = completed and tested
- `[!]` = blocked

M1.1 is complete through the official cBioPortal REST API. M1.2 is complete with 1,979 normalized METABRIC patients and 427 five-year events. M1.3 is complete with 1,057 normalized TCGA-BRCA patients and 98 five-year events. M1.4 is complete with 3,273 SCAN-B/GSE96058 patients, 311 five-year events, and 136 technical replicates removed. M1.5 is complete with 17,399 genes shared across all three cohorts. M2.1 is complete through a 25-fold GPU benchmark. M2.2 is complete with a 25-fold clinical-only ridge-Cox baseline. M2.3 is complete with PAM50 subtype and proliferation-score baselines. M2.4 is complete with a one-repeat 500-gene ridge-Cox expression estimate. M2.5 is complete with a 25-fold CPU random-survival-forest estimate. M2.6 is complete with a first 5-fold 200-gene expression-plus-clinical estimate. M3.1 is complete with an annotated `analysis-lock-v1` tag and a machine-readable lock record. M3.2 is complete with one frozen H1 elastic-net evaluation on TCGA-BRCA. M3.3 is complete with one frozen H1 evaluation on SCAN-B. M3.4 is complete with two reverse directions. M3.5 is complete with three leave-one-cohort-out directions. M4.1 is complete with IPCW calibration, Kaplan-Meier deciles, bootstrap uncertainty, and target-recalibrated oracle sensitivity. M4.2-M5.4 are complete with Brier, AUC, paired ΔC, KM/DCA, Cox diagnostics, cohort shift, PCA, case-mix, and target recalibration. The next task is **M5.5: perform subgroup analysis**.

## What M1.1 means in simple terms

M1.1 established the official data sources. It stored cBioPortal study metadata, molecular profiles, patient records, sample records, and clinical attributes for METABRIC and TCGA-BRCA. It also recorded SHA-256 file hashes and the direct-archive network limitation. No model result is claimed from M1.1; it proves that the project has a traceable source inventory.

## What M1.2 means in simple terms

M1.2 prepared METABRIC, the largest and longest-follow-up primary training cohort.

- 2,509 source samples were reduced to 1,979 eligible records after survival and data alignment filters.
- Microarray expression was organized as 1,979 patients by 19,850 genes.
- Overall survival was truncated at 1826.25 days.
- The corrected 5-year event count is 427.
- Patient and gene IDs are unique and reproducible.

The METABRIC event count is meaningful because the source cohort provides the largest training population in this comparison. Its microarray scale is still not assumed to be directly equivalent to TCGA or SCAN-B RNA-seq data.

## What M1.3 means in simple terms

M1.3 prepared TCGA-BRCA, an independent RNA-sequencing breast-cancer cohort, for use as an external test set.

**Source.** The repository used the official cBioPortal TCGA-PanCancer-Atlas study `brca_tcga_pan_can_atlas_2018`. It downloaded the study's RNA-seq RSEM molecular profile and patient/sample clinical attributes through the official REST API.

**Patient selection.** The workflow started with 1,084 TCGA-BRCA sample records. It used the 1,082 samples in the official RNA-seq sample list, retained only `Primary Solid Tumor` samples, and reduced the data to one sample per patient. The source had no duplicate primary-patient samples in this RNA-seq selection.

**Data preparation.** TCGA RSEM expression was converted using:

```text
log2(RSEM + 1)
```

This makes expression values easier to compare with other statistical procedures and prevents the log transform from taking an undefined value at RSEM zero.

**Survival preparation.** OS status was converted to a true/false event, OS months were converted to days, and follow-up was truncated at:

```text
5 years = 1826.25 days
```

An event that occurred after 5 years was converted to censored at the 5-year horizon. This is a prospective horizon rule, not an outcome-based adjustment.

**Final result.**

- 1,057 eligible patients
- 98 observed overall-survival events within 5 years
- 20,338 genes
- 1,057 expression rows and 1,057 clinical rows
- Exact matching patient IDs
- No duplicate patient IDs
- No infinite or negative log2 expression values
- No missing expression values

**Why this matters.** TCGA-BRCA is not used to tune the METABRIC model. It is the first independent platform test: a model trained on METABRIC is later applied once to TCGA-BRCA and measured with its own event counts and confidence intervals.

## What M1.4 means in simple terms

M1.4 prepared SCAN-B/GSE96058, a population-based RNA-sequencing validation cohort.

**Source.** The expression file came from the official NCBI GEO supplementary package for GSE96058. The series matrices supplied sample-level clinical fields and survival labels.

**Replicate removal.** The GEO package contains 3,409 sample columns: 3,273 primary or unique samples and 136 technical replicates. Every sample title ending in `repl` was removed. This prevents the same tumor or RNA library from appearing in both training and validation and avoids duplicated patient information.

**Survival preparation.** SCAN-B OS is expressed in days:

- Overall survival days were converted to positive numeric follow-up.
- Overall survival event was retained as a 0/1 indicator.
- Follow-up was truncated at 1826.25 days.
- Events after 5 years were censored at the horizon.

**Final result.**

- 3,273 eligible primary patients
- 311 observed overall-survival events within 5 years
- 30,865 genes
- 136 technical replicates removed
- No missing expression values
- Exact expression and clinical patient alignment

**Why this matters.** SCAN-B is a second independent RNA-sequencing test cohort. It helps distinguish population differences from platform differences by testing whether a METABRIC-trained model behaves similarly on TCGA-BRCA and SCAN-B.

## What M1.5 means in simple terms

M1.5 creates the final cross-cohort bookkeeping needed before modeling. It does not train a model or select genes.

**Shared genes.** The inventory found 17,399 gene symbols present in METABRIC, TCGA-BRCA, and SCAN-B. Models should use this three-cohort intersection for a fully comparable transfer experiment.

**Pairwise overlap.**

- METABRIC and TCGA-BRCA share 19,020 genes.
- METABRIC and SCAN-B share 17,774 genes.
- TCGA-BRCA and SCAN-B share 18,426 genes.

**Patient reconciliation.**

| Cohort | Eligible patients | 5-year events | Event fraction |
|---|---:|---:|---:|
| METABRIC | 1,979 | 427 | 21.6% |
| TCGA-BRCA | 1,057 | 98 | 9.3% |
| SCAN-B | 3,273 | 311 | 9.5% |

**Available clinical variables.** Age is available in all three cohorts. ER and PAM50 fields are available where the source explicitly supplies them. TCGA's inventory is explicit about unavailable ER/HER2 fields instead of silently filling negatives. Missing clinical fields remain missing rather than being used as evidence of absence.

**Why this matters.** This inventory prevents three common publication errors:

1. Comparing models across different patient sets.
2. Silently dropping genes or patients.
3. Reporting a clinical comparison that was not actually available in every cohort.

## What M2.1 means in simple terms

M2.1 verifies that the model is tested honestly rather than by accidentally seeing the same patients during training and tuning.

**Repeated nested cross-validation.** The project uses five outer repeats, each split into five folds. This creates 25 outer test estimates. For each outer training fold, a three-fold inner loop is responsible for tuning the model settings.

**Leakage control.** Variance filtering, median imputation, scaling, and feature selection are fitted on training rows only. A test fold is never used to choose genes or hyperparameters.

**GPU benchmark.** XGBoost with the `survival:cox` objective ran on the NVIDIA RTX 4050 for 25 outer METABRIC folds. Fold-local imputation and the top 2,000 most variable genes were used.

**Real GPU result.**

- Mean Uno C-index: 0.6885
- Median Uno C-index: 0.6861
- Standard deviation: 0.0265
- Range: 0.6322 to 0.7362
- 25 of 25 folds completed

**What this does and does not prove.** It proves that the repeated fold machinery and GPU benchmark run, and it gives a defensible internal estimate for a nonlinear survival model. It does **not** replace the elastic-net Cox primary model. Elastic-net Cox remains the prespecified main model and will receive a separate fold-stable publication result.

## What M2.2 means in simple terms

M2.2 creates the clinical-only baseline. This answers: “How well can routine breast-cancer variables predict 5-year overall survival before gene-expression features are added?”

**Clinical variables used.**

- Age
- Tumor stage
- Tumor size
- Positive lymph nodes
- Histologic grade
- ER status
- HER2 status
- PR status

Missing values are filled from the training fold only. Categorical variables are converted into one-hot indicators. Numeric variables are standardized inside the training pipeline.

**Regularization.** The model is ridge-regularized Cox regression. Ridge shrinkage was tuned across 0.001, 0.01, 0.1, 1.0, and 10.0 using the inner 3-fold loop. The unpenalized model was excluded because the coefficient solver became ill-conditioned. Across the 25 completed outer folds, ridge strength 10.0 was selected in 24 folds and 0.01 in one fold.

**METABRIC 5-year result.**

- Mean Uno C-index: 0.7266
- Median Uno C-index: 0.7275
- Standard deviation: 0.0284
- Range: 0.6629 to 0.7835
- 25 of 25 outer folds completed

**Comparison with M2.1.** The XGBoost GPU benchmark had mean Uno C 0.6885 across 25 folds, so it was 0.0380 lower than the clinical-only mean in this internal METABRIC comparison. This is descriptive, not a publication conclusion: paired resampling and external cohorts are still required.

**Full-data coefficient overview.** The largest full-data ridge coefficients were negative ER, tumor stage, age, grade, positive lymph nodes, PR status, HER2 status, and tumor size. Coefficient signs describe association in the METABRIC data, not clinical causality.

**Why this matters.** The clinical-only baseline is the benchmark that every expression model must beat or improve on. It is also a strong reason to continue toward combined expression-plus-clinical modeling rather than assuming gene expression automatically adds information.

## What M2.3 means in simple terms

M2.3 adds two meaningful biological baselines that are easier to interpret than a genome-wide model.

**PAM50 subtype baseline.** The model uses the METABRIC-provided PAM50 subtype category (`LumA`, `LumB`, `Her2`, `Basal`, `Normal`, and `claudin-low`) as a categorical Cox predictor. It does not use the 41 PAM50 expression genes to reconstruct the label. This is a subtype-only benchmark, not a PAM50 subtype classifier.

**Proliferation baseline.** The workflow computes a standardized average of six known proliferation genes:

- `MKI67`
- `AURKA`
- `BIRC5`
- `CCNB1`
- `MYBL2`
- `PCNA`

Each gene is standardized by its METABRIC mean and standard deviation before averaging. This creates a simple biological score that can be checked against more complex expression models.

**Gene coverage.** The downloaded METABRIC matrix contains all 41 listed PAM50 genes and all six proliferation genes. No published-signature gene is silently assumed to exist.

**25-fold METABRIC results.**

| Baseline | Mean Uno C | Median Uno C | Standard deviation |
|---|---:|---:|---:|
| PAM50 subtype Cox | 0.6340 | 0.6390 | 0.0306 |
| Six-gene proliferation score Cox | 0.6158 | 0.6181 | 0.0285 |

**How to interpret these baselines.** The PAM50 subtype and proliferation baselines are below the clinical-only ridge-Cox mean of 0.7266 in the current internal METABRIC estimates. This does not prove that expression is useless; it shows that these simple published-style baselines should be compared against the same folds, horizon, and metric.

**Circularity statement.** The PAM50 expression gene set is not used to predict or generate the PAM50 subtype in this baseline. It measures whether the externally supplied subtype category carries survival information.

## What M2.4 means in simple terms

M2.4 adds an expression-only ridge-Cox baseline.

**Why ridge matters.** Ridge regression penalizes very large gene coefficients. This is appropriate for high-dimensional gene-expression data because many genes are correlated and an unregularized Cox model can become unstable.

**What was tested.** A 500-gene, fold-local high-variance subset of the 17,399 shared genes was fitted with lifelines ridge Cox. Median imputation and scaling were performed inside the outer fold. Ridge penalizers 0.1, 1.0, and 10.0 were compared inside 3-fold inner tuning.

**First 5-fold result.**

- Mean Uno C-index: 0.6798
- Median Uno C-index: 0.6847
- Standard deviation: 0.0277
- Selected penalty: 1.0 in three folds and 10.0 in two folds
- 5 of 5 outer folds converged

**Important limitation.** This is a one-repeat, 500-gene benchmark, not yet the final repeated 5×5 17,399-gene result. The 17,399-gene dense Cox solver was too slow and numerically unstable in this environment.

**Comparison.** It is below the 0.7266 clinical-only internal mean and slightly below the 0.6885 GPU XGBoost benchmark mean in the current METABRIC estimates. These are internal fold estimates, not claims of external performance.

## What M2.5 means in simple terms

M2.5 adds a nonlinear random survival forest benchmark.

**Why random survival forest.** A random survival forest can model nonlinear relationships and interactions that a Cox model may miss. It is a useful comparison, but it may overfit when the feature count is much larger than the patient count.

**What was tested.** The workflow used 500 fold-local high-variance genes from the 17,399 shared gene set. Median imputation and scaling were fitted inside the training fold. A fixed inner grid tuned:

- 100 or 150 trees
- Unlimited depth or depth 5
- Minimum leaf size 3
- `sqrt` feature sampling

**25-fold CPU result.**

- Mean Uno C-index: 0.6639
- Median Uno C-index: 0.6656
- Standard deviation: 0.0327
- Range: 0.5909 to 0.7122
- 25 of 25 outer folds completed

**GPU note.** scikit-survival RandomSurvivalForest has no CUDA backend. The RTX 4050 was idle for this model; the CPU was used because the supported library does not expose GPU acceleration.

**Permutation importance.** The workflow permuted each of 20 selected genes within the test fold and measured the decrease in Uno C. The mean importance values were very small and some were negative. This is expected in a noisy, small-event setting and is a warning not to overinterpret individual genes.

**Comparison.** The random forest mean 0.6639 was below the clinical-only ridge-Cox mean 0.7266 and the GPU XGBoost benchmark mean 0.6885 in the current internal METABRIC estimates. This is not external validation and does not prove that nonlinear models are useless.

## What M2.6 means in simple terms

M2.6 tests whether gene expression adds information beyond routine clinical variables.

**Model design.** Clinical variables are kept unpenalized. Expression variables receive ridge shrinkage. This lets the model use the clinical variables as a stable anchor while testing whether expression coefficients add independent information.

**What was tested.** A 200-gene fold-local high-variance subset from the 17,399 shared genes was combined with age, stage, tumor size, positive lymph nodes, grade, ER, HER2, and PR. The expression ridge penalty was tuned inside 3-fold inner validation.

**First 5-fold result.**

- Clinical-only mean Uno C: 0.7247
- Combined mean Uno C: 0.6954
- Mean ΔC: -0.0293
- Paired bootstrap mean ΔC: -0.0300
- Paired bootstrap 95% CI: -0.0901 to 0.0300
- 5 of 5 folds converged

**Interpretation.** The combined model did not improve the clinical-only model in this bounded internal estimate. The paired bootstrap interval includes zero, so there is no evidence of added value. This is a real negative result, not a failed run.

**Important limitation.** This is a one-repeat, 200-gene estimate. It is not the final repeated 5×5 17,399-gene combined model. The full high-dimensional Cox solver produced ill-conditioned warnings and was too slow for a bounded 25-fold run.

**Why this matters.** A model that adds no expression information beyond clinical variables is scientifically useful. It prevents overclaiming and sets the exact question for external validation: does expression improve the clinical-only model in TCGA-BRCA or SCAN-B?

## What M3.1 means in simple terms

M3.1 freezes the analysis before external test results influence any tuning.

**Tag.** The repository contains annotated tag `analysis-lock-v1` at commit `ceea1ff990b04e0ca0202c0c8a5b3011b6a94e12`.

**Machine-readable record.** `analysis_lock_v1.json` records:

- 5-year primary horizon
- Uno's concordance index as the primary metric
- METABRIC as the primary training cohort
- TCGA-BRCA and SCAN-B as external cohorts
- A prohibition on external-cohort tuning
- Config and protocol SHA-256 hashes
- Expression and clinical SHA-256 hashes for all three cohorts
- Patient and 5-year event counts
- SHA-256 hashes for all source and workflow Python files
- Permitted post-lock exploratory analyses

**Why this matters.** External validation is only trustworthy if the model, features, preprocessing, thresholds, and tuning rules were frozen before the external cohort was used. M3.1 makes that freeze auditable.

**Post-lock rules.** Any new analysis after the tag is exploratory. It must not change the primary model, feature list, harmonization method, or threshold.

## What M3.2 means in simple terms

M3.2 applies the METABRIC elastic-net Cox model once to TCGA-BRCA.

**Frozen model.** The METABRIC nested-CV tuning selected:

- L1 ratio: 0.9
- Alpha: 0.04084238652674522
- 500 top-variance genes
- H1 within-cohort gene z-score harmonization

**External target.** TCGA-BRCA had 1,057 eligible patients and 98 overall-survival events within 5 years.

**One-time external result.**

| Model | Uno C-index | Bootstrap 95% CI |
|---|---:|---:|
| Elastic-net expression H1 | 0.6386 | 0.5796 to 0.6947 |
| Clinical-only | 0.7460 | 0.6896 to 0.7954 |
| PAM50 subtype-only | 0.5920 | Not bootstrapped in this one-time run |

**Paired added-value test.** Expression-minus-clinical ΔC was -0.1050 with a paired bootstrap 95% CI of -0.1719 to -0.0371.

**Interpretation.** The expression model did not transfer better than the clinical-only baseline. It was substantially lower in this one-time TCGA test, and the paired CI excluded zero on the negative side. This is a real negative external result. It does not prove that gene expression is useless; it proves that this bounded 500-gene H1 elastic-net model did not add value in TCGA-BRCA.

**No post-result tuning.** The external evaluation completed once. The result was not used to change the gene list, alpha, L1 ratio, harmonization, or threshold.

## What M3.3 means in simple terms

M3.3 applies the exact M3.2 frozen METABRIC model once to SCAN-B/GSE96058.

**Frozen model.** The same 500-gene list, L1 ratio 0.9, alpha 0.04084238652674522, and H1 within-cohort z-score rule were used.

**SCAN-B target.** SCAN-B had 3,273 eligible primary patients and 311 overall-survival events within 5 years.

**One-time result.**

| Model | Uno C-index | Bootstrap 95% CI |
|---|---:|---:|
| Elastic-net expression H1 | 0.6326 | 0.5978 to 0.6696 |
| Clinical-only | 0.7432 | 0.7138 to 0.7720 |
| PAM50 subtype-only | 0.6236 | Not bootstrapped in this one-time run |

**Paired added-value.** Expression-minus-clinical ΔC was -0.1111 with paired CI -0.1504 to -0.0680.

**Missing-gene rule.** The exact M3.2 500-gene list contained 34 genes absent from SCAN-B. Those 34 target coefficients were set to zero in the target H1 z-score matrix. This preserves the exact model and does not replace genes or tune the model.

**Interpretation.** SCAN-B showed the same negative pattern as TCGA-BRCA: expression did not improve clinical-only Cox. The result is slightly lower than TCGA expression C (0.6326 versus 0.6386), but both external expression estimates were below clinical-only and paired ΔC was negative.

## What M3.4 means in simple terms

M3.4 tests reverse transfer.

- TCGA to METABRIC: Uno C 0.6000, bootstrap CI 0.5700 to 0.6287
- SCAN-B to METABRIC: Uno C 0.6008, bootstrap CI 0.5675 to 0.6316

Both reverse directions produced similar moderate estimates. This shows that a model trained on TCGA or SCAN-B and tested on METABRIC did not dramatically outperform the frozen METABRIC-to-external direction. The reverse run used fixed M3.2 constants, so it is a bounded sensitivity rather than a fully source-tuned reverse protocol.

## What M3.5 means in simple terms

M3.5 trains on pairs of cohorts and tests the held-out cohort.

| Training pair | Held-out cohort | Uno C |
|---|---|---:|
| METABRIC + TCGA | SCAN-B | 0.6300 |
| METABRIC + SCAN-B | TCGA | 0.6214 |
| TCGA + SCAN-B | METABRIC | 0.5605 |

Pooling METABRIC with another cohort did not produce a large improvement over the direct METABRIC-to-external result. The TCGA+SCAN-B to METABRIC direction was weaker, suggesting that the strongest source population or clinical mix matters.

**Important limitation.** LOCO used fixed M3.2 constants rather than fully retuning each pair. It is a pooling sensitivity, not the final fully tuned LOCO protocol.

## What M4.1 means in simple terms

M4.1 asks whether the model's 5-year absolute risk is trustworthy, not only whether it ranks patients.

**Five approaches considered.**

1. Unweighted logistic calibration - simple but ignores censoring.
2. Cox slope/intercept fit - common but depends on a fitted Cox model and may hide censoring.
3. IPCW logistic calibration - accounts for censoring before 5 years and is the chosen primary method.
4. Kaplan-Meier decile plot - intuitive observed risk by predicted decile.
5. Target-outcome recalibration - a labeled oracle sensitivity that uses target outcomes.

**Chosen primary approach.** IPCW logistic calibration was selected because 5-year event status is censored by follow-up. Patients censored before 5 years are excluded, while events before 5 years and censoring after 5 years receive inverse-censoring weights. Calibration slope and calibration-in-the-large are fitted on the weighted logistic scale.

**Decile plot.** Predicted 5-year risk is grouped into deciles. Observed risk is estimated with Kaplan-Meier survival at 5 years. The plot shows whether predicted and observed risk agree across the range.

**Raw and recalibrated.** Raw source models use METABRIC coefficients and baseline hazard. Target-recalibrated oracle models refit a target Cox model on source risk score and target outcomes. This is exploratory and is not an external performance claim.

**Current calibration results.**

| Cohort/model | Calibration slope | 95% bootstrap CI | Calibration-in-large | 95% bootstrap CI |
|---|---:|---:|---:|---:|
| METABRIC raw cross-fitted | 1.3387 | 1.1132 to 1.5688 | -0.0260 | -0.1376 to 0.0759 |
| TCGA raw source | 0.7757 | 0.2523 to 1.3381 | -0.2493 | -0.5100 to 0.0017 |
| SCAN-B raw source | 1.0952 | 0.7889 to 1.4539 | -0.7553 | -0.8796 to -0.6369 |

**Interpretation.**

- METABRIC cross-fitted calibration slope is above 1, suggesting the model's risk differences are somewhat too strong.
- TCGA raw calibration slope is below 1 and has wide uncertainty.
- SCAN-B raw calibration-in-large is strongly negative, meaning the source model underpredicts absolute 5-year risk.
- Target-recalibrated oracle in-large moves close to zero in TCGA and SCAN-B, showing that baseline-hazard recalibration mainly fixes absolute-risk level.

**Important limitation.** External target recalibration uses target outcomes and is an oracle sensitivity, not a deployable model. Raw source calibration is the primary external result.

## What M4.2-M5.4 means in simple terms

This continuous block adds the statistical completeness and failure-decomposition evidence that turns a C-index into a publishable transportability study.

**M4.2 IPCW Brier.** The 5-year Brier score measures overall prediction accuracy. TCGA raw source Brier was 0.5165 versus null 0.5493. SCAN-B raw source Brier was 0.5545 versus null 0.6856. The source model improves over the null in both cohorts.

**M4.3 time-dependent AUC.** TCGA 3-year AUC was 0.6586 and 5-year AUC 0.6311. SCAN-B 3-year AUC was 0.6689 and 5-year AUC 0.6299. Discrimination decreases at the longer horizon.

**M4.4 paired ΔC.** TCGA expression-minus-clinical paired ΔC was -0.1050 with CI -0.1719 to -0.0371. The same resample index was used for both models.

**M4.5 KM/DCA.** TCGA source-risk tertiles produced a log-rank p-value of 0.0292. DCA net-benefit values were calculated across thresholds 0.1-0.5 using training-derived source-risk thresholds.

**M4.6 Cox diagnostics.** The TCGA source-risk score remained significant after age, stage, and nodal status were added: hazard ratio 1.7073, p=0.00227.

**M5.1 cohort shift.** Logistic cohort classifiers achieved AUC 1.0 for METABRIC-vs-TCGA and METABRIC-vs-SCAN-B. This indicates strong remaining cohort separation, even after the current raw expression comparison.

**M5.2 PCA.** The first two PCs explained 81.46% and 10.99% of variance. The PCA table is available for cohort-colored plots.

**M5.3 case mix.** The cohort table reports age, tumor size, stage, nodes, grade, ER/HER2/PAM50 and available treatment fields. Missing fields remain missing.

**M5.4 recalibration.** Target-outcome oracle source-risk coefficients were 0.4397 for TCGA and 1.2919 for SCAN-B. This is a labeled exploratory sensitivity, not a deployable recalibration.

**Why this matters.** These outputs separate ranking, absolute risk, clinical utility, cohort shift, case mix, and coefficient shift. They make the failure analysis quantitative rather than rhetorical.

## Runtime and GPU policy

The system reports an NVIDIA GeForce RTX 4050 Laptop GPU. GPU use is only helpful for machine-learning tasks that support CUDA; most current data preparation and Cox pipeline code runs on the CPU.

- Check GPU memory and utilization with `nvidia-smi`.
- Check a long-running command every 5 minutes.
- Stop or investigate work that produces no output or no GPU/CPU progress for 15 minutes.
- Prefer data and memory-efficient batches for the small breast-cancer cohorts.
- Do not move a CPU task to GPU only for appearance; first confirm that the library and workflow actually use CUDA.
- CPU is required for current scikit-learn/scikit-survival work unless a CUDA implementation is added and measured.

## Scientific design

- **Primary task:** overall survival (OS)
- **Primary horizon:** 5 years
- **Primary metric:** Uno's concordance index
- **Training cohort:** METABRIC
- **External cohorts:** TCGA-BRCA and SCAN-B/GSE96058
- **Primary model:** elastic-net Cox
- **Baseline models:** clinical-only Cox, subtype-only Cox, ridge Cox
- **Engineering principles:** nested cross-validation, one patient per sample, patient-level splits, and no external-cohort tuning

The primary success criterion is an external Uno C-index confidence interval excluding 0.5 **and** improvement over clinical-only Cox. If this is not achieved, the failure decomposition becomes a substantive result rather than being hidden.

## Repository layout

```text
config/                 Prespecified seeds and analysis settings
data/
  raw/                  Untouched downloaded archives
  interim/              Intermediate schema-normalized files
  processed/            Modeling tables
src/
  data.py               Cohort loading and patient alignment
  harmonize.py          Cross-platform harmonization arms
  models.py             Cox model definitions
  nested_cv.py          Fold-local nested cross-validation
  evaluate.py           Uno C-index and bootstrap confidence intervals
  validation.py         Cohort and event-count validation
  shift.py              Cohort-separation diagnostics
tests/                  Unit and leakage tests
workflows/              Download, validation, and analysis entry points
PROTOCOL.md             Prespecified methods and interpretation rules
PROJECT_OVERVIEW.md     Project scope and eight-week plan
```

## Reproduce the environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest tests -q
```

## Run a synthetic end-to-end demonstration

This optional demo creates artificial gene-expression and survival data, so it can verify the numerical workflow without claiming to validate a cancer cohort:

```powershell
python workflows/demo_synthetic.py
```

The output is explicitly labeled synthetic and is written to `results/tables/synthetic_demo.csv`. It does not use or overwrite the public-cohort directories.

## Download and prepare public cohorts

```powershell
python workflows/download_data.py
python workflows/verify_m1_1.py
python workflows/prepare_metabric_api.py
python workflows/verify_m1_2.py
python workflows/prepare_tcga_api.py
python workflows/verify_m1_3.py
python workflows/prepare_scanb.py
python workflows/verify_m1_4.py
python workflows/create_cohort_inventory.py
python workflows/verify_m1_5.py
python workflows/verify_m2_1_gpu.py
python workflows/verify_m2_2.py
python workflows/verify_m2_3.py
python workflows/verify_m2_4.py
python workflows/verify_m2_5.py
python workflows/verify_m2_6.py
python workflows/create_analysis_lock.py
python workflows/verify_m3_1.py
python workflows/m4_1_calibration.py
python workflows/plot_m4_1_calibration.py
python workflows/validate_data.py
python workflows/analyze_shift.py
```

`prepare_cbio.py` searches the downloaded archives for cBioPortal expression and clinical files and writes standard modeling tables under `data/processed/`.

SCAN-B/GSE96058 is downloaded and prepared automatically by `prepare_scanb.py`. Its official NCBI GEO package includes 3,273 primary samples plus 136 technical replicates. The workflow removes every title ending in `repl` before joining expression to survival.

The resulting processed schema is:

| File | Required columns |
|---|---|
| `scanb_expression.csv` | Patient/sample index plus gene columns |
| `scanb_clinical.csv` | `patient_id`, `time`, `event`; optional clinical variables |

Do not merge cohorts before creating model splits.

## Run the analysis

```powershell
python workflows/run_pipeline.py
python workflows/validate_data.py
```

Outputs are written to `results/tables/`:

- `cohort_validation.csv` - eligible patient and event counts
- `internal_nested_cv.csv` - outer-fold internal results
- `external_results.csv` - Uno C-index and bootstrap intervals
- `cohort_shift.csv` - cross-cohort classifier AUC after each harmonization arm
- `scanb_patient_flow.csv` - SCAN-B source, replicate, and 5-year eligibility counts
- `cohort_inventory.csv` - patient, event, age, gene, and clinical-variable baseline
- `shared_gene_inventory.csv` - 17,399 genes present across all three cohorts
- `pairwise_gene_intersection.csv` - shared-gene counts for every cohort pair
- `m2_2_verified.csv` - clinical-only ridge-Cox repeated-CV summary
- `m2_2_clinical_folds.csv` - every outer fold and selected ridge alpha
- `m2_2_clinical_coefficients.csv` - full-data clinical coefficient magnitudes
- `published_signature_gene_coverage.csv` - PAM50 and proliferation gene coverage
- `m2_3_verified.csv` - PAM50 and proliferation baseline summaries
- `m2_3_signature_folds.csv` - every repeated-CV signature fold
- `m2_4_verified.csv` - bounded 500-gene ridge-Cox expression summary
- `m2_4_ridge_expression_folds.csv` - each fold and selected ridge penalty
- `m2_5_verified.csv` - 25-fold random-survival-forest summary
- `m2_5_rsf_folds.csv` - each fold, selected parameters, and runtime
- `m2_5_feature_importance.csv` - cautious permutation-importance ranking
- `m2_6_verified.csv` - combined versus clinical-only summary and paired bootstrap
- `m2_6_combined_folds.csv` - each fold's clinical C, combined C, ΔC, and selected alpha
- `analysis_lock_v1.json` - exact tag, protocol, cohort, and source hashes
- `m3_2_tcga_external.csv` - one-time TCGA expression, clinical, and subtype C-indexes
- `m3_2_lock.json` - M3.2 selected model, external counts, and completed-once flag
- `m3_3_scanb_external.csv` - one-time SCAN-B expression, clinical, and subtype C-indexes
- `m3_3_lock.json` - M3.3 missing-gene handling and completed-once flag
- `m3_4_reverse_external.csv` - reverse TCGA/SCAN-B to METABRIC estimates
- `m3_4_lock.json` - fixed reverse model constants and directions
- `m3_5_loco.csv` - three leave-one-cohort-out directions
- `m3_5_lock.json` - fixed LOCO constants and directions
- `m4_1_calibration.csv` - raw/recalibrated slopes, in-large, bootstrap uncertainty
- `m4_1_deciles.csv` - predicted-versus-observed Kaplan-Meier deciles
- `m4_1_recalibration.csv` - target-outcome oracle coefficients
- `m4_1_calibration.png` - publication-ready calibration plot
- `m4_2_brier.csv` - IPCW Brier and null comparison
- `m4_3_auc.csv` - 3-year and 5-year time-dependent AUC
- `m4_4_paired_delta.csv` - paired expression vs clinical ΔC
- `m4_5_km.csv` - training-derived tertile log-rank test
- `m4_5_dca.csv` - decision net benefit across thresholds
- `m4_6_cox_diagnostics.csv` - external Cox risk-score diagnostic
- `m5_1_shift.csv` - cohort classifier AUC
- `m5_2_pca.csv` - PC1/PC2 cohort structure
- `m5_3_case_mix.csv` - cohort baseline and case-mix table
- `m5_4_recalibration.csv` - target-outcome oracle recalibration

These outputs should not be cherry-picked: report every prespecified harmonization arm and the event counts from the corresponding cohort.

## Harmonization arms

| Arm | Method | Interpretation |
|---|---|---|
| Raw | Shared gene intersection | Baseline platform comparison |
| Gene z-score | Standardization with reference training statistics | Tests scale removal |
| Within-cohort z-score | Independent cohort-level gene scaling | Tests stronger descriptive normalization |
| Rank | Per-sample rank normalization plus scaling | Tests monotonic-order robustness |

## Leakage safeguards

The pipeline avoids data leakage by:

1. Fitting variance filters, scalers, and feature selection inside outer training folds.
2. Keeping hyperparameter tuning inside inner folds.
3. Evaluating TCGA and SCAN-B only after the training configuration is frozen.
4. Using training-derived risk thresholds.
5. Requiring one unique patient/sample per row.
6. Never fitting batch correction across training and external test data.

The README does not describe a completed real-cohort study until the required data has been acquired and the results are reproducible.

## Failure analysis

The next study modules quantify:

- Remaining cohort separation using logistic-regression AUC
- PCA overlap by cohort and molecular subtype
- External C-index by ER status and PAM50 subtype
- Source-model recalibration
- Target-cohort ceiling performance
- Concept shift through per-gene hazard ratios
- Negative controls using shuffled survival labels and random genes

## Reporting and publication

The final study package should include:

- CONSORT-style patient-flow tables
- Table 1 for cohort characteristics
- Uno C-index with bootstrap confidence intervals
- Calibration slope and calibration-in-the-large
- 5-year IPCW Brier score
- Kaplan-Meier curves based on training thresholds
- Feature stability and Jaccard overlap
- TRIPOD+AI, PROBAST, and REMARK checklists
- Explicit prognostic-only and treatment-confounding limitations

See [PROTOCOL.md](PROTOCOL.md) for preregistration details and [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md) for the eight-week execution plan.
