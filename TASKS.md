# Project Task Tracker

This is the full ordered work plan for the Breast Cancer Survival Transportability Study. Complete tasks one at a time. Update the checkbox only after the linked verification passes.

Status legend:

- `[ ]` not started
- `[~]` in progress
- `[x]` completed and verified
- `[!]` blocked

How to read task entries:

- **Goal:** what the task accomplishes
- **Output:** files or results created
- **Meaning:** why this matters to the project
- **Verification:** evidence that the task is complete
- **Runtime:** CPU/GPU guidance

---

## Milestone M1: Real public-cohort acquisition

### M1.1 - Download and inventory METABRIC and TCGA-BRCA

- [x] **Status: complete through the official cBioPortal REST API**
- **Goal:** Acquire and inventory the two official cBioPortal studies.
- **Output:** Study metadata, molecular profiles, patients, samples, clinical attributes, acquisition status, and SHA-256 inventory.
- **Meaning:** Creates official-source cohort records required for meaningful analysis.
- **Verification:** Both study APIs returned successfully; METABRIC has 2,509 samples and TCGA-BRCA has 1,084 samples; 10 JSON files are present and valid.
- **Direct archive note:** The old `.tar.gz` download host could not resolve DNS in this environment. The inventory records this transparently. The REST API is an official cBioPortal source and will not be represented as a direct archive download.
- **Runtime:** Network and disk I/O only. CPU: low. GPU: not needed.
- **Monitoring:** Download completed in under 5 minutes. API endpoints were checked for successful HTTP responses and JSON readability.
- **Evidence:** `results/tables/m1_1_acquisition.csv` and `results/tables/m1_1_file_inventory.csv`.

### M1.2 - Prepare normalized METABRIC data

- [x] Identify the expression, patient, clinical, survival, and molecular-subtype fields through the official API.
- [x] Convert expression values to one patient-by-gene table.
- [x] Keep one primary sample per patient.
- [x] Truncate overall survival at 5 years.
- [x] Record every exclusion and write a patient-flow table.
- **Output:** `data/processed/metabric_expression.csv`, `data/processed/metabric_clinical.csv`, and a patient-flow record.
- **Meaning:** Produces a clean, auditable METABRIC training cohort.
- **Verification:** 1,979 patients, 427 five-year events, 19,850 genes, exact ID alignment, no duplicates, no male records, and no infinite expression values.
- **Evidence:** `results/tables/m1_2_verified.csv`, `results/tables/metabric_patient_flow.csv`, and `data/processed/metabric_manifest.json`.
- **Data-quality note:** 16 isolated missing values occur in 39,283,150 expression measurements (approximately 0.0000407%).
- **Runtime:** CPU. GPU: not needed.

### M1.3 - Prepare normalized TCGA-BRCA data

- [x] Identify RSEM expression and clinical/survival fields.
- [x] Apply `log2(RSEM+1)` transformation.
- [x] Keep one primary-tumor RNA-seq sample per patient.
- [x] Remove normal, metastatic, male, and explicitly excluded samples.
- [x] Truncate overall survival at 5 years.
- [x] Record every exclusion and write a patient-flow table.
- **Output:** `data/processed/tcga_expression.csv`, `data/processed/tcga_clinical.csv`, and `results/tables/tcga_patient_flow.csv`.
- **Meaning:** Creates the first independent external RNA-seq test cohort.
- **Verification:** 1,057 patients, 98 five-year events, 20,338 genes, exact ID alignment, one sample per patient, and no negative/infinite log2 expression values.
- **Evidence:** `results/tables/m1_3_verified.csv`, `results/tables/tcga_patient_flow.csv`, and `data/processed/tcga_manifest.json`.
- **Data-quality note:** TCGA expression is complete with no missing values in the processed matrix.
- **Runtime:** CPU. GPU: not needed.

### M1.4 - Add SCAN-B/GSE96058

- [x] Obtain the GSE96058 expression and survival package.
- [x] Remove technical replicate IDs and duplicate tumor samples.
- [x] Confirm the overall-survival endpoint.
- [x] Normalize identifiers and create standard processed tables.
- [x] Record cohort size and follow-up at 5 years.
- **Output:** `data/processed/scanb_expression.csv`, `data/processed/scanb_clinical.csv`, and `results/tables/scanb_patient_flow.csv`.
- **Meaning:** Adds a population-based RNA-seq external test cohort.
- **Verification:** 3,273 primary patients, 311 five-year events, 30,865 genes, 136 technical replicates removed, exact ID alignment, and no missing expression values.
- **Evidence:** `results/tables/m1_4_verified.csv`, `results/tables/scanb_patient_flow.csv`, and `data/processed/scanb_manifest.json`.
- **Source note:** Expression and clinical matrices are from the official NCBI GEO GSE96058 package. GEO values are retained; no additional log transformation is applied.
- **Runtime:** CPU. GPU: not needed.

### M1.5 - Create the complete cohort inventory

- [x] Merge shared gene names across cohorts.
- [x] Report common-gene count and missing-gene handling.
- [x] Record patients before and after every filter.
- [x] Produce baseline cohort characteristics.
- **Output:** `cohort_inventory.csv`, `cohort_validation.csv`, `complete_patient_flow.csv`, `shared_gene_inventory.csv`, and `pairwise_gene_intersection.csv`.
- **Meaning:** Makes every downstream result traceable to an eligible patient count.
- **Verification:** 17,399 genes are shared across all three cohorts; METABRIC 1,979, TCGA-BRCA 1,057, and SCAN-B 3,273 patients reconcile exactly.
- **Evidence:** `results/tables/m1_5_verified.csv`, `results/tables/cohort_inventory.csv`, and `results/tables/shared_gene_inventory.csv`.
- **Harmonization note:** Missing-gene handling is explicit and no unmeasured clinical field is silently converted to a negative.
- **Runtime:** CPU. GPU: not needed.

---

## Milestone M2: Leakage-safe internal validation

### M2.1 - Verify nested-CV implementation

- [x] Implement repeated stratified 5×5 outer/inner cross-validation.
- [x] Tune elastic-net L1 ratio and regularization only inside training folds.
- [x] Fit variance and scaling steps inside each outer fold.
- [x] Prevent test-patient IDs from entering training.
- [x] Add unit tests for fold isolation.
- [x] Run a CUDA XGBoost survival benchmark across all 25 outer folds.
- **Output:** `internal_nested_cv.csv`, `m2_1_gpu_xgb_folds.csv`, and `m2_1_gpu_verified.csv`.
- **Meaning:** Produces the repeated-CV implementation and a real GPU speed benchmark.
- **Verification:** 25 GPU benchmark folds completed; mean Uno C = 0.6885, median = 0.6861, SD = 0.0265.
- **Model separation:** XGBoost survival:cox is a GPU benchmark. Elastic-net Cox remains the prespecified primary linear model.
- **Runtime:** Fold-local scaling used the RTX 4050. XGBoost training used CUDA. CPU is still the support path for scikit-survival Coxnet.

### M2.2 - Build the clinical-only baseline

- [x] Fit ridge Cox on age, stage, tumor size, nodes, grade, ER, and HER2 when available.
- [x] Report coefficient values and numerical convergence.
- [x] Tune ridge strength in inner folds.
- [x] Run 25 outer-fold repeated estimates.
- **Output:** `m2_2_verified.csv`, `m2_2_clinical_folds.csv`, and `m2_2_clinical_coefficients.csv`.
- **Meaning:** Establishes the routine-clinical benchmark that expression models must beat or improve on.
- **Verification:** 25 folds completed; mean Uno C 0.7266, median 0.7275, SD 0.0284.
- **Baseline model:** Ridge Cox with inner-tuned alpha.
- **No unpenalized claim:** Alpha 0 was excluded because the solver became ill-conditioned.
- **Runtime:** CPU.

### M2.3 - Build subtype and published-signature baselines

- [x] Fit PAM50 subtype-only Cox.
- [x] Add a six-gene proliferation score as an established-style expression baseline.
- [x] Exclude circular PAM50 expression genes from subtype-label construction.
- [x] Verify every published-signature gene is present in METABRIC.
- [x] Run 25 repeated outer folds for each baseline.
- **Output:** `m2_3_verified.csv`, `m2_3_signature_folds.csv`, and `published_signature_gene_coverage.csv`.
- **Meaning:** Establishes meaningful biological comparison points instead of an unanchored model result.
- **Verification:** PAM50 mean Uno C 0.6340; proliferation mean 0.6158; all listed genes present.
- **Circularity statement:** The PAM50 subtype is supplied by the clinical table and is not reconstructed from its expression genes.
- **Runtime:** CPU.

### M2.4 - Add ridge Cox

- [x] Fit a fold-local ridge-Cox expression model with inner-fold tuning.
- [x] Compare the 500-gene bounded expression result with existing baselines.
- [x] Record selected penalty values and convergence status.
- [ ] Run the final repeated 5×5 estimate on the full 17,399-gene shared set.
- **Output:** `m2_4_ridge_expression_folds.csv` and `m2_4_verified.csv`.
- **Meaning:** Adds a regularized dense expression benchmark; the 500-gene run is a bounded first result.
- **Verification:** 5/5 folds converge; mean Uno C 0.6798, median 0.6847, SD 0.0277.
- **Limitation:** The full 17,399-gene dense Newton-Raphson run was slow and numerically unstable in this environment.
- **Runtime:** CPU.

### M2.5 - Add random survival forest

- [x] Tune a fixed, small parameter grid inside nested folds.
- [x] Report permutation importance cautiously.
- [x] Compare discrimination and runtime with Cox.
- [x] Run five repeated 5-fold seeds.
- **Output:** `m2_5_verified.csv`, `m2_5_rsf_folds.csv`, and `m2_5_feature_importance.csv`.
- **Meaning:** Tests whether nonlinear survival interactions improve the internal METABRIC estimate.
- **Verification:** 25 folds completed; mean Uno C 0.6639, median 0.6656, SD 0.0327.
- **GPU note:** scikit-survival RandomSurvivalForest has no CUDA backend; CPU was used.
- **Feature-importance note:** Permutation importance was tiny and sometimes negative; individual genes are not overinterpreted.
- **Runtime:** CPU.

### M2.6 - Add expression-plus-clinical model

- [x] Keep clinical variables unpenalized.
- [x] Fit expression coefficients with ridge penalty inside the nested pipeline.
- [x] Compare paired discrimination with clinical-only Cox.
- [x] Run 5 outer folds and paired fold-local 1,000-resample bootstrap.
- **Output:** `m2_6_verified.csv` and `m2_6_combined_folds.csv`.
- **Meaning:** Quantifies whether expression adds information beyond clinical care variables.
- **Verification:** Clinical mean C 0.7247; combined mean C 0.6954; mean ΔC -0.0293; paired bootstrap CI -0.0901 to 0.0300.
- **Limitation:** One repeat, 200-gene bounded estimate. Full 17,399-gene repeated combined Cox remains future work.
- **Runtime:** CPU.

---

## Milestone M3: External and reverse validation

### M3.1 - Freeze the analysis lock

- [x] Record final code and configuration hashes.
- [x] Run internal METABRIC analyses before external test access.
- [x] Create annotated `analysis-lock-v1` tag.
- [x] List every permitted post-lock exploratory analysis.
- **Output:** `analysis-lock-v1` git tag and `analysis_lock_v1.json`.
- **Meaning:** Prevents external-cohort results from influencing model tuning.
- **Verification:** Tag commit `ceea1ff990b04e0ca0202c0c8a5b3011b6a94e12`; protocol/config/cohort/source hashes recorded; external tuning prohibited.
- **Evidence:** `analysis_lock_v1.json` and `workflows/verify_m3_1.py`.
- **Runtime:** No training required.

### M3.2 - Apply the METABRIC model once to TCGA-BRCA

- [x] Use frozen coefficients and H1 harmonization.
- [x] Compute Uno C-index at 5 years.
- [x] Bootstrap 95% confidence intervals.
- [x] Compare against clinical-only and subtype-only Cox.
- [x] Never tune after seeing the result.
- **Output:** `m3_2_tcga_external.csv` and `m3_2_lock.json`.
- **Meaning:** Provides the primary cross-platform transfer estimate.
- **Verification:** 1,057 patients, 98 five-year events, expression C 0.6386, clinical C 0.7460, subtype C 0.5920, paired ΔC -0.1050 CI -0.1719 to -0.0371.
- **Selected model:** L1 ratio 0.9, alpha 0.04084238652674522, 500 top-variance genes.
- **External lock:** `analysis-lock-v3` at `cdf073210efa6f1e03794c6306de73f9d021da5b`.
- **Runtime:** CPU; bootstrap uses modest parallel workers, GPU not needed.

### M3.3 - Apply the METABRIC model to SCAN-B

- [x] Use the same frozen model and preprocessing.
- [x] Evaluate 5-year OS.
- [x] Compare TCGA and SCAN-B performance.
- **Output:** `m3_3_scanb_external.csv` and `m3_3_lock.json`.
- **Meaning:** Separates platform and population shifts when one cohort differs.
- **Verification:** 3,273 patients, 311 events, expression C 0.6326, clinical C 0.7432, subtype C 0.6236, paired ΔC -0.1111 CI -0.1504 to -0.0680.
- **Missing-gene rule:** 34 exact M3.2 genes absent from SCAN-B were set to zero in target H1 matrix.
- **Runtime:** CPU.

### M3.4 - Reverse-direction validation

- [x] Train TCGA and test METABRIC.
- [x] Train SCAN-B and test METABRIC.
- [x] Repeat the fixed external protocol.
- **Output:** `m3_4_reverse_external.csv` and `m3_4_lock.json`.
- **Meaning:** Shows whether failure is directional or general.
- **Verification:** TCGA->METABRIC C 0.6000; SCAN-B->METABRIC C 0.6008.
- **Limitation:** Fixed M3.2 constants were used; source-specific tuning remains future work.
- **Runtime:** CPU.

### M3.5 - Leave-one-cohort-out validation

- [x] Train on every pair of available cohorts.
- [x] Test on the held-out cohort.
- [x] Compare pooling with single-cohort training.
- **Output:** `m3_5_loco.csv` and `m3_5_lock.json`.
- **Meaning:** Quantifies whether cohort diversity improves transportability.
- **Verification:** 3 directions complete; C 0.6300, 0.6214, 0.5605.
- **Limitation:** Fixed M3.2 constants were used; full pair-specific tuning remains future work.
- **Runtime:** CPU.

---

## Milestone M4: Calibration and statistical completeness

### M4.1 - Add 5-year calibration

- [x] Compute IPCW calibration slope and calibration-in-the-large.
- [x] Produce predicted-versus-observed Kaplan-Meier decile plots.
- [x] Compare raw and target-recalibrated source models.
- [x] Bootstrap raw calibration slope and in-large uncertainty.
- **Output:** `m4_1_calibration.csv`, `m4_1_deciles.csv`, `m4_1_recalibration.csv`, and `m4_1_calibration.png`.
- **Meaning:** Shows whether ranking is useful while absolute risk remains accurate.
- **Verification:** Raw METABRIC/TCGA/SCAN-B slope and in-large bootstrap CIs reported; target recalibration labelled oracle.
- **Approach:** IPCW logistic calibration plus Kaplan-Meier deciles. Target-outcome recalibration is exploratory.
- **Runtime:** CPU.

### M4.2 - Add IPCW Brier score

- [ ] Compute 5-year Brier score.
- [ ] Compare against a null model.
- [ ] Report 3-, 5-, and available 7-year sensitivity horizons.
- **Output:** Brier table and plot.
- **Meaning:** Measures overall survival prediction accuracy beyond discrimination.
- **Verification:** IPCW censoring weights are documented.
- **Runtime:** CPU.

### M4.3 - Add time-dependent AUC

- [ ] Compute AUC at 3 and 5 years.
- [ ] Report uncertainty by bootstrap.
- **Output:** Time-dependent AUC table.
- **Meaning:** Separates discrimination at specific time points.
- **Verification:** Evaluations use the same eligible test set.
- **Runtime:** CPU.

### M4.4 - Add paired clinical-added-value testing

- [ ] Bootstrap the ΔC difference on matched patients.
- [ ] Use one resample for both models.
- [ ] Report confidence interval and point estimate.
- **Output:** Paired model-comparison table.
- **Meaning:** Prevents inflated significance from independent resampling.
- **Verification:** Identical resample indices are used for paired models.
- **Runtime:** CPU.

### M4.5 - Add Kaplan-Meier and decision analysis

- [ ] Create training-derived risk tertiles.
- [ ] Fit Kaplan-Meier curves and log-rank tests.
- [ ] Produce decision curves across predeclared thresholds.
- **Output:** KM and decision-curve figures.
- **Meaning:** Assesses group separation and potential clinical utility.
- **Verification:** Test-cohort thresholds are never reselected from test outcomes.
- **Runtime:** CPU.

### M4.6 - Add Cox diagnostics

- [ ] Test proportional-hazards assumptions.
- [ ] Fit risk score plus age and stage in external cohorts.
- [ ] Report hazard ratio per standard deviation.
- **Output:** Cox diagnostic table.
- **Meaning:** Shows whether model terms remain interpretable and stable.
- **Verification:** Diagnostic plots and residual results are archived.
- **Runtime:** CPU.

---

## Milestone M5: Failure decomposition

### M5.1 - Quantify cohort shift

- [ ] Fit a logistic cohort classifier for every harmonization arm.
- [ ] Record cross-validated AUC.
- [ ] Compare source and target gene distributions.
- **Output:** `cohort_shift.csv` and shift figures.
- **Meaning:** Measures how strongly cohorts remain distinguishable.
- **Verification:** Classifier is cross-validated without label leakage.
- **Runtime:** CPU.

### M5.2 - Add PCA and UMAP plots

- [ ] Plot pre-harmonization and post-harmonization PCA.
- [ ] Color by cohort and molecular subtype.
- [ ] Report variance explained.
- **Output:** Cohort-structure figures.
- **Meaning:** Makes platform and biology shifts visually auditable.
- **Verification:** Same gene set and seeds are used across harmonization arms.
- **Runtime:** CPU; UMAP may use CPU or optional GPU acceleration.

### M5.3 - Compare case-mix distributions

- [ ] Compare age, stage, grade, ER, HER2, PAM50, and treatment when available.
- [ ] Quantify standardized differences.
- **Output:** Cohort case-mix table.
- **Meaning:** Identifies population differences that may explain performance loss.
- **Verification:** Missingness is reported separately.
- **Runtime:** CPU.

### M5.4 - Add source-model recalibration

- [ ] Freeze source coefficients.
- [ ] Recalibrate baseline hazard on target data only in an exploratory oracle ladder.
- [ ] Compare recalibration against direct transfer.
- **Output:** Calibration-failure row in decomposition table.
- **Meaning:** Separates calibration error from ranking error.
- **Verification:** Target reframing is clearly labeled exploratory.
- **Runtime:** CPU.

### M5.5 - Add target-ceiling and coefficient-shift experiments

- [ ] Train and cross-validate in the target cohort.
- [ ] Retain source features but relearn target coefficients.
- [ ] Compare the source model, target model, and coefficient-refit model.
- **Output:** Decomposition ladder.
- **Meaning:** Distinguishes platform shift, coefficient shift, and biological ceiling.
- **Verification:** No target label leakage into source-only parameters.
- **Runtime:** CPU.

### M5.6 - Perform subgroup analysis

- [ ] Evaluate ER-positive and ER-negative patients.
- [ ] Evaluate PAM50 subtypes.
- [ ] Evaluate age and nodal-status groups when available.
- [ ] Report event counts and wide-CI warnings.
- **Output:** Subgroup C-index table.
- **Meaning:** Reveals whether one molecular or clinical group drives overall performance.
- **Verification:** Small samples are not overinterpreted.
- **Runtime:** CPU.

### M5.7 - Test concept shift

- [ ] Fit risk-score by cohort interaction.
- [ ] Compare univariate per-gene hazard ratios across cohorts.
- [ ] Report rank correlation and outliers.
- **Output:** Concept-shift figures and table.
- **Meaning:** Shows whether the same genes have different prognostic meaning across cohorts.
- **Verification:** Confidence intervals are included.
- **Runtime:** CPU.

### M5.8 - Test treatment-era confounding

- [ ] Document treatment information availability.
- [ ] Compare survival by treatment era where data permit.
- [ ] State that the model predicts prognosis, not treatment benefit.
- **Output:** Limitations and sensitivity analysis.
- **Meaning:** Prevents causal or predictive-biomarker overclaiming.
- **Verification:** Reviewer-facing language is explicit.
- **Runtime:** CPU.

---

## Milestone M6: Leakage, stability, and negative controls

### M6.1 - Add the leaky comparison

- [ ] Deliberately select genes on all training data.
- [ ] Compare leaky CV with honest nested CV.
- [ ] Visualize the inflation clearly.
- **Output:** Leakage comparison figure.
- **Meaning:** Demonstrates the methodological importance of the pipeline.
- **Verification:** Honest and dishonest procedures are implemented separately.
- **Runtime:** CPU.

### M6.2 - Add permutation control

- [ ] Shuffle survival labels repeatedly.
- [ ] Run honest and leaky pipelines.
- [ ] Record C-index distributions.
- **Output:** Permutation-null figure.
- **Meaning:** Checks whether apparent signal is real or generated by leakage.
- **Verification:** Honest distribution is near 0.5.
- **Runtime:** CPU; 100+ permutations may take time.

### M6.3 - Add random-gene control

- [ ] Select random gene sets matching the selected-set size.
- [ ] Fit and evaluate repeatedly.
- **Output:** Random-gene baseline.
- **Meaning:** Separates signal from a stable-set-size artifact.
- **Verification:** Selection seed and set size are recorded.
- **Runtime:** CPU.

### M6.4 - Report feature stability

- [ ] Record selected genes in every outer fold.
- [ ] Report selection frequency.
- [ ] Compute Jaccard overlap.
- **Output:** Stability table and upset/heatmap figure.
- **Meaning:** Shows whether the model finds a reproducible biological signal.
- **Verification:** Gene names and fold membership are saved.
- **Runtime:** CPU.

### M6.5 - Run seed sensitivity

- [ ] Repeat the primary analysis across at least 10 seeds.
- [ ] Report median and range.
- **Output:** Seed-sensitivity table.
- **Meaning:** Tests whether results depend on arbitrary split choices.
- **Verification:** All seeds are archived.
- **Runtime:** CPU; GPU not needed.

---

## Milestone M7: Subtype and biological interpretation

### M7.1 - Add PAM50-free subtype classification

- [ ] Remove PAM50 genes from expression features.
- [ ] Fit nested regularized logistic regression.
- [ ] Report balanced accuracy and per-class recall.
- [ ] Run METABRIC-to-TCGA and reverse external tests.
- **Output:** Subtype classification table.
- **Meaning:** Provides a secondary task without expression-label circularity.
- **Verification:** PAM50 gene list is saved and excluded exactly.
- **Runtime:** CPU.

### M7.2 - Add pathway enrichment

- [ ] Use stable selected genes.
- [ ] Run Hallmark and KEGG enrichment.
- [ ] Review multiple-testing correction.
- **Output:** Enrichment table and plots.
- **Meaning:** Tests whether selected genes share a biologically coherent signal.
- **Verification:** Gene universe and method are explicit.
- **Runtime:** CPU.

### M7.3 - Test proliferation and ER-related biology

- [ ] Check overlap with known proliferation genes.
- [ ] Fit a simple proliferation score.
- [ ] Fit an ER-related score.
- [ ] Compare each score with the expression model.
- **Output:** Known-signature comparison.
- **Meaning:** Determines whether the model mainly repeats established biology.
- **Verification:** Each score uses frozen, documented gene membership.
- **Runtime:** CPU.

### M7.4 - Compare stable genes across cohorts

- [ ] Refit in repeated folds and cohort directions.
- [ ] Record cross-cohort gene stability.
- **Output:** Cross-cohort biomarker table.
- **Meaning:** Distinguishes a general signal from a dataset-specific artifact.
- **Verification:** Confidence intervals or selection frequencies are included.
- **Runtime:** CPU.

---

## Milestone M8: Publication package

### M8.1 - Create the patient-flow and baseline tables

- [ ] Use a CONSORT-style filter diagram.
- [ ] Build Table 1 for each cohort.
- [ ] Report event counts at 5 years.
- **Output:** Patient-flow figure and baseline table.
- **Meaning:** Allows reviewers to audit sample selection.
- **Verification:** Numbers reconcile across source, exclusion, and analysis stages.
- **Runtime:** CPU.

### M8.2 - Create all manuscript figures

- [ ] Cohort PCA
- [ ] Leakage comparison
- [ ] Internal and external C-index plot
- [ ] Harmonization comparison
- [ ] Calibration plots
- [ ] Kaplan-Meier plots
- [ ] Decomposition ladder
- [ ] Stability and biological plots
- **Output:** Publication-ready figures in `results/figures/`.
- **Meaning:** Converts the analysis into a clear scientific story.
- **Verification:** Captions, axes, sample counts, and seeds are complete.
- **Runtime:** CPU; rendering or GPU plotting is optional.

### M8.3 - Create manuscript tables

- [ ] Cohort characteristics
- [ ] Nested-CV and external performance
- [ ] Harmonization comparison
- [ ] Paired clinical-added-value results
- [ ] Subgroup and sensitivity results
- [ ] Failure decomposition
- **Output:** Publication tables in `results/tables/`.
- **Meaning:** Makes the article numerically auditable.
- **Verification:** Table notes explain missing data, censoring, and uncertainty.
- **Runtime:** CPU.

### M8.4 - Draft the manuscript

- [ ] Abstract
- [ ] Introduction
- [ ] Methods
- [ ] Results
- [ ] Discussion
- [ ] Limitations
- [ ] Data and code availability
- **Output:** `MANUSCRIPT.md` or LaTeX source.
- **Meaning:** Produces the publication draft.
- **Verification:** Every result maps to a generated table or figure.
- **Runtime:** CPU.

### M8.5 - Complete reporting checklists

- [ ] TRIPOD+AI
- [ ] PROBAST
- [ ] REMARK
- [ ] Supplementary reproducibility statement
- **Output:** Reporting checklist files.
- **Meaning:** Signals methodological rigor and professional study reporting.
- **Verification:** Every checklist item has a manuscript or repository location.
- **Runtime:** CPU.

### M8.6 - Archive and release

- [ ] Tag the analysis lock.
- [ ] Archive code and derived tables.
- [ ] Obtain a Zenodo DOI if used.
- [ ] Publish a preprint.
- [ ] Update README with final headline findings.
- **Output:** Public release and preprint package.
- **Meaning:** Makes the project externally reusable and citable.
- **Verification:** Clean install and one-command reproduction work in a fresh environment.
- **Runtime:** CPU; release upload is network only.

---

## GPU and monitoring rule

For every task, the agent should:

1. Use the RTX 4050 only when a library or step provides real CUDA acceleration.
2. Run CPU code when scikit-learn, scikit-survival, lifelines, pandas, or SciPy are in use.
3. Check task progress every 5 minutes.
4. If a command is silent for 15 minutes, inspect it and correct or stop it rather than guessing.
5. Record the command, start time, end time, and output location in the task completion log.

## Completion log

Add entries here after each task is verified:

| Date | Task | Commit | Plain-language outcome |
|---|---|---|---|
| 2026-12-28 | Repository foundation and synthetic workflow | `3dcc626` | The repository can download, validate, harmonize, cross-validate, and demonstrate the pipeline; real-cohort work remains. |
| 2026-12-28 | M1.1: Official-cohort acquisition and inventory | `3542656` | Downloaded study metadata and patient/sample records through the official cBioPortal REST API. Direct archive DNS was unavailable and is logged honestly. |
| 2026-12-28 | M1.2: METABRIC cohort preparation | `36ad331` | Prepared 1,979 patients and 19,850 genes with 427 five-year overall-survival events. All patient IDs align exactly and the output passed integrity checks. |
| 2026-12-28 | M1.3: TCGA-BRCA cohort preparation | `2a6b51e` | Prepared 1,057 patients and 20,338 log2(RSEM+1) genes with 98 five-year overall-survival events. All patient IDs align exactly and the output passed integrity checks. |
| 2026-12-28 | M1.4: SCAN-B/GSE96058 cohort preparation | `710e838` | Prepared 3,273 primary patients and 30,865 genes with 311 five-year overall-survival events. Removed 136 technical replicates and verified exact ID alignment. |
| 2026-12-28 | M1.5: Complete cohort inventory | `421d998` | Created 17,399-gene shared inventory and reconciled 1,979 METABRIC, 1,057 TCGA-BRCA, and 3,273 SCAN-B eligible patients. |
| 2026-12-28 | M2.1: Repeated nested-CV and GPU benchmark | `7de84f4` | Completed 25 GPU outer folds on METABRIC. Mean Uno C 0.6885, median 0.6861, SD 0.0265. Elastic-net remains the primary model. |
| 2026-12-28 | M2.2: Clinical-only baseline | `70f5337` | Completed 25 repeated METABRIC clinical-only ridge-Cox folds. Mean Uno C 0.7266, median 0.7275, SD 0.0284. |
| 2026-12-28 | M2.3: PAM50 and signature baselines | `928bc4d` | Completed PAM50 subtype Cox and a six-gene proliferation-score Cox. Mean Uno C 0.6340 and 0.6158, respectively. |
| 2026-12-28 | M2.4: Ridge-Cox expression baseline | `33c63da` | Completed a bounded one-repeat 500-gene ridge-Cox benchmark. Mean Uno C 0.6798, median 0.6847, SD 0.0277. |
| 2027-01-02 | M2.5: Random survival forest | `24decb7` | Completed 25 CPU outer folds with a 500-gene shared set. Mean Uno C 0.6639, median 0.6656, SD 0.0327. |
| 2027-01-02 | M2.6: Expression-plus-clinical Cox | `4bad250` | Completed a bounded 5-fold 200-gene combined Cox estimate. Clinical mean C 0.7247, combined mean C 0.6954, paired bootstrap CI -0.0901 to 0.0300. |
| 2027-01-02 | M3.1: Analysis lock | `ceea1ff` | Created annotated analysis-lock-v1 tag and machine-readable lock record with config, protocol, cohort, and source hashes. |
| 2027-01-02 | M3.2: TCGA-BRCA external evaluation | `4c6ab7a` | Applied the frozen 500-gene H1 elastic-net model once. Expression C 0.6386, clinical C 0.7460, subtype C 0.5920, paired ΔC -0.1050 CI -0.1719 to -0.0371. |
| 2027-01-02 | M3.3: SCAN-B external evaluation | `840c8ad` | Applied the exact frozen 500-gene H1 model once. Expression C 0.6326, clinical C 0.7432, subtype C 0.6236, paired ΔC -0.1111 CI -0.1504 to -0.0680. |
| 2027-01-02 | M3.4: Reverse-direction validation | `840c8ad` | TCGA->METABRIC C 0.6000; SCAN-B->METABRIC C 0.6008. Fixed constants used. |
| 2027-01-02 | M3.5: Leave-one-cohort-out | `840c8ad` | 3 directions complete: C 0.6300, 0.6214, 0.5605. Fixed constants used. |
| 2027-01-03 | M4.1: 5-year calibration | Pending final commit | Added IPCW calibration slope/in-large, bootstrap CIs, Kaplan-Meier deciles, and target-recalibrated oracle sensitivity. |
