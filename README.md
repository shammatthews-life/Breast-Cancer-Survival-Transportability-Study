# Breast Cancer Survival Transportability Study

## Study question

How do gene-expression survival models trained on METABRIC transport to TCGA-BRCA and SCAN-B, and what explains a performance gap?

The primary outcome is **overall survival through 5 years**. The primary metric is Uno's concordance index. A pre-specified protocol and analysis-lock workflow are included so that external-cohort results are not used for post hoc tuning.

## Repository layout

```text
config/                 YAML configuration
data/{raw,interim,processed}/
src/                    data, harmonization, training, evaluation modules
tests/                  leakage and utility tests
workflows/              reproducible pipeline entry points
notebooks/              exploratory work only
results/{tables,figures}/
PROTOCOL.md             preregistration and reporting plan
environment.yml         conda environment
requirements.txt        pip environment
```

## Quick start

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python workflows/download_data.py
python workflows/validate_data.py
python workflows/run_pipeline.py
python -m pytest tests
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Data acquisition

The download workflow retrieves the METABRIC and TCGA-PanCancer-Atlas archives from cBioPortal. Raw archives are stored in `data/raw/` and are never edited.

SCAN-B/GSE96058 is optional and requires an explicit data source or GEO package. `download_data.py` documents the expected file layout and does not silently substitute another cohort.

Expected processed naming:

- `data/processed/metabric_expression.csv`
- `data/processed/metabric_clinical.csv`
- `data/processed/tcga_expression.csv`
- `data/processed/tcga_clinical.csv`
- `data/processed/scanb_expression.csv`
- `data/processed/scanb_clinical.csv`

Expression files use patient or sample rows and genes as columns. Clinical files use `patient_id`, `time`, `event`, and where available `age`, `stage`, `grade`, `er_status`, `her2_status`, `pam50_subtype`, `treatment`.

## Reproducibility rules

1. Never select genes, tune models, or compute harmonization parameters using external test outcomes.
2. Put all data-dependent preprocessing in a fold-local pipeline.
3. Keep only one primary tumor sample per patient.
4. Use training-derived risk thresholds only.
5. Freeze the analysis before touching external test cohorts.
6. Report Uno's C at 5 years as primary; do not report Harrell's C for the primary claim.
7. Label all post-lock analyses exploratory.

## Modeling scope

- Primary model: elastic-net Cox
- Baselines: clinical-only Cox, PAM50 subtype Cox, published-signature Cox, ridge Cox
- Optional low-dimensional and non-linear models
- Harmonization arms: raw, within-gene z-score, rank normalization, reference-frozen scaling

The included code is intentionally conservative and data-schema tolerant. All results must be reviewed against patient flow and event counts before publication.

