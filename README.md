# Hybrid Deep Autoencoder–Random Forest for Network Intrusion Detection

Research implementation accompanying Isaac Ayisah's MSc thesis, *A Hybrid Deep Autoencoder–Random Forest Framework for Anomaly Detection and Multiclass Threat Classification in Network Traffic* (KNUST).

## Overview

The study uses CICIDS2017 flow-level CSV data to evaluate two related tasks:

1. **Anomaly scoring:** a Deep Autoencoder (DAE), trained on BENIGN traffic, generates continuous reconstruction error and a validation-calibrated binary anomaly indicator.
2. **Known-class multiclass classification:** a Random Forest (RF) classifies 15 CICIDS2017 traffic categories. A controlled four-way ablation tests whether DAE-derived features add predictive value.

This is an **offline benchmark experiment**, not a validated real-time IDS or a test of generalisation to completely unseen attack families.

## Experimental design reported in the thesis

- Eight source CSV files; 2,830,743 initial records, 2,823,723 retained after quarantine of conflicting feature-label groups.
- Group-aware train/validation/test partitioning targeting 70/15/15, with identical feature fingerprints kept together; outer split seed 42.
- 67 retained numerical predictors, with imputation and scaling fitted on training data only.
- DAE: 67 → 64 → 32 → 16 → 32 → 64 → 67, trained on approximately 200,000 BENIGN training observations; primary anomaly threshold is the 95th percentile of BENIGN validation reconstruction error.
- RF: 100 trees, Gini criterion, maximum depth 22, minimum leaf size 2, `max_features=sqrt`, bootstrap sampling and balanced class weights; approximately 400,000 eligible training observations per seed, excluding DAE fitting rows.
- RF ablations: `RF_67`, `RF_67_plus_RE`, `RF_67_plus_flag`, `RF_67_plus_RE_plus_flag`.
- Repeated experimental seeds: 7, 21, 42, 77, 123, with the same outer data partition.
- Evaluation: multiclass macro-F1 (primary), weighted-F1, accuracy, balanced accuracy, class-level metrics; DAE attack recall, specificity, ROC-AUC; paired exact McNemar tests with Holm adjustment. McNemar tests paired correctness, **not** macro-F1.

The thesis reports that reconstruction-error augmentation increased mean test macro-F1 from 76.19% to 78.09% (1.90 percentage points). The exploratory seed-level macro-F1 comparison was not statistically significant (reported p = 0.082). These are **reported thesis results**, not outputs independently reproduced by this repository documentation.

## Repository layout

The thesis appendices contain four scripts. When publishing, place the actual `.py` files under `scripts/` and adapt the names below to the files uploaded:

| Appendix | Role | Suggested script name |
|---|---|---|
| A | Train DAE, calibrate threshold and evaluate anomaly detection | `10_cicids2017_deep_autoencoder_train_calibrate.py` |
| B | Train standalone RF, compare class weighting and evaluate | `11_cicids2017_random_forest_baseline.py` |
| C | Four-way DAE–RF feature ablation and paired tests | `12_cicids2017_hybrid_ablation.py` |
| D | Orchestrate five-seed runs and aggregate results | `13_cicids2017_repeated_seed_orchestration.py` (rename to actual filename) |

**Prerequisites not contained in Appendices A–D:** The scripts assume integrity-corrected, group-partitioned and scaled `.npy` arrays and a label mapping CSV already exist. The appendix references an upstream preprocessing script (`08c_cicids2017_integrity_corrected_preprocessing.py`), but its full source is **not** included in these four appendices. To make the repository fully reproducible, publish the preprocessing/partitioning scripts and document their invocation, or provide a verified preprocessing pipeline separately.

## Setup

Use a Python environment compatible with TensorFlow and scikit-learn (versions must be tested against the uploaded code):

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate
python -m pip install -r requirements.txt
```

See [DATASET.md](DATASET.md) for the official CICIDS2017 source and the eight CSV names. Do not commit raw dataset files or generated model artifacts unless distribution rights and size constraints have been checked.

## Expected preprocessed inputs

The scripts expect a prepared data directory containing:

```text
dataset/preprocessed_scaled_seed42_integrity_corrected/
  X_train_scaled.npy
  y_train.npy
  X_validation_scaled.npy
  y_validation.npy
  X_test_scaled.npy
  y_test.npy
  cicids2017_label_mapping.csv

dataset/materialized_group_splits_seed42/
  train.csv
```

The `train.csv` must contain `Label` and `_feature_group_id`, aligned row-for-row with `X_train_scaled.npy` and `y_train.npy`. Arrays must contain 67 features and encoded labels 0–14. The scripts perform consistency checks and stop if expected files or indices are missing.

## Execution order

Run the preprocessing pipeline **first**. The appendix scripts then follow this dependency chain:

1. DAE training/calibration creates `deep_autoencoder.keras`, `dae_training_row_indices.npy` and `dae_threshold_calibration.csv`.
2. RF baseline consumes the DAE training indices and creates RF training-sample indices and RF models (including `random_forest_class_weight_balanced.joblib`).
3. Hybrid ablation consumes the DAE model, threshold, DAE indices, RF indices and balanced baseline model.
4. The repeated-seed orchestrator calls stages 1–3 for seeds 7, 21, 42, 77 and 123, and aggregates metrics.

**Example commands (adjust paths and actual script filenames):**

```bash
python scripts/10_cicids2017_deep_autoencoder_train_calibrate.py --data-dir dataset/preprocessed_scaled_seed42_integrity_corrected --train-metadata-file dataset/materialized_group_splits_seed42/train.csv --output-dir models/dae_seed7 --seed 7
python scripts/11_cicids2017_random_forest_baseline.py --data-dir dataset/preprocessed_scaled_seed42_integrity_corrected --dae-training-indices models/dae_seed7/dae_training_row_indices.npy --output-dir models/rf_seed7 --seed 7
python scripts/12_cicids2017_hybrid_ablation.py --data-dir dataset/preprocessed_scaled_seed42_integrity_corrected --dae-model models/dae_seed7/deep_autoencoder.keras --dae-training-indices models/dae_seed7/dae_training_row_indices.npy --dae-threshold-file models/dae_seed7/dae_threshold_calibration.csv --rf-training-sample-indices models/rf_seed7/rf_training_sample_row_indices.npy --baseline-rf-model models/rf_seed7/random_forest_class_weight_balanced.joblib --output-dir models/hybrid_seed7
```

The appendix D orchestrator uses defaults referring to `scripts/10_...`, `11_...`, and `12_...`; use `--plan-only` to inspect planned runs before training. It may reuse seed-42 pilot artifacts only if their manifests exist. **Check and correct any indentation/transcription issues when transferring appendix code into executable `.py` files.** These commands are documentation based on the appendix, not a verified end-to-end run.

## Reproducibility and limitations

- Maintain the same outer partition and validation-only selection protocol to compare reported runs.
- Five seeds quantify training/sampling variability conditional on one fixed partition, not uncertainty across independently sampled datasets.
- Rare classes have very low support; interpret per-class estimates cautiously.
- The DAE does not establish zero-day detection, and the RF predicts among known training labels.
- Do not treat a significant McNemar accuracy comparison as a significant macro-F1 improvement.

## Citation and data source

Dataset: Canadian Institute for Cybersecurity, University of New Brunswick, [CICIDS2017](https://www.unb.ca/cic/datasets/ids-2017.html). Cite the dataset and its accompanying publication according to your institution's requirements.

Research: Isaac Ayisah, MSc thesis, Kwame Nkrumah University of Science and Technology, 2026. Add a persistent thesis URL/DOI once available.

## License

**Not specified.** Before making this repository public, select a code license only if you have the right to license all included code, and keep third-party data subject to the original provider's terms.
