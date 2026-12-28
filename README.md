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
| Manuscript and reporting package | Planned |

The public-cohort download scripts are included, but this environment could not resolve `download.cbioportal.org` during setup. The repository therefore remains reproducible while keeping a clear record of whether real data was acquired.

## Master project task tracker

Check [TASKS.md](TASKS.md) for the complete work plan. Every task has a checkbox, current status, purpose, deliverables, verification method, and GPU/CPU guidance.

Status format:

- `[ ]` = not started
- `[~]` = in progress
- `[x]` = completed and tested
- `[!]` = blocked

M1.1 is complete through the official cBioPortal REST API. M1.2 is complete with 1,979 normalized METABRIC patients and 427 five-year events. M1.3 is complete with 1,057 normalized TCGA-BRCA patients and 98 five-year events. M1.4 is complete with 3,273 SCAN-B/GSE96058 patients, 311 five-year events, and 136 technical replicates removed. The next task is **M1.5: create the complete cohort inventory**.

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
