#!/usr/bin/env python3
"""CICIDS2017 DAE-RF hybrid ablation using leakage-controlled DAE features.

Four pre-specified configurations are evaluated on identical validation/test rows:
  1) 67 original features (loads Stage 11 class_weight='balanced' baseline)
  2) 67 + reconstruction error
  3) 67 + anomaly flag
  4) 67 + reconstruction error + anomaly flag

The exact Stage 11 RF training sample is reused. The script verifies that none of
its rows overlaps the DAE training indices. The 95th-percentile threshold is
read from the DAE validation calibration CSV, not selected from test data.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import shutil
import sys
import time
import traceback
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.stats import binomtest
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    classification_report, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)

LABEL_NAMES = [
    "BENIGN", "Bot", "DDoS", "DoS GoldenEye", "DoS Hulk",
    "DoS Slowhttptest", "DoS slowloris", "FTP-Patator", "Heartbleed",
    "Infiltration", "PortScan", "SSH-Patator", "Web Attack - Brute Force",
    "Web Attack - SQL Injection", "Web Attack - XSS",
]
LABEL_IDS = list(range(15))
CHUNK = 8192


def log(msg: str, path: Path) -> None:
    print(msg, flush=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(msg + "\n")


def load_npy(path: Path, ndim: int, label: str):
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    if arr.ndim != ndim:
        raise ValueError(f"{label} must be {ndim}D; got shape {arr.shape}")
    return arr


def get_threshold(path: Path, percentile: float) -> float:
    if not path.exists():
        raise FileNotFoundError(f"DAE threshold calibration file not found: {path}")
    df = pd.read_csv(path)
    required = {"validation_benign_percentile", "threshold"}
    if not required.issubset(df.columns):
        raise ValueError(f"Threshold CSV must contain columns {sorted(required)}")
    row = df[np.isclose(pd.to_numeric(df["validation_benign_percentile"], errors="coerce"), percentile)]
    if row.empty:
        raise ValueError(f"No {percentile:g}th-percentile row in {path}")
    if "primary_threshold" in row.columns:
        primary = row["primary_threshold"].astype(str).str.lower().isin(["true", "1"])
        if not primary.any():
            raise ValueError(f"The {percentile:g}th percentile is not marked primary in {path}")
    value = float(row.iloc[0]["threshold"])
    if not np.isfinite(value):
        raise ValueError("Threshold is not finite")
    return value


def dae_features(model, X, threshold: float, label: str, log_path: Path):
    """Return [reconstruction MSE, thresholded anomaly flag] for an array/memmap."""
    n = int(X.shape[0])
    out = np.empty((n, 2), dtype=np.float32)
    for start in range(0, n, CHUNK):
        end = min(start + CHUNK, n)
        xb = np.array(X[start:end], dtype=np.float32, copy=True)
        reconstructed = model.predict(xb, batch_size=CHUNK, verbose=0)
        reconstructed = np.asarray(reconstructed, dtype=np.float32)
        if reconstructed.shape != xb.shape:
            raise ValueError(f"DAE output shape mismatch for {label}: {reconstructed.shape} vs {xb.shape}")
        err = np.mean(np.square(xb - reconstructed), axis=1, dtype=np.float32)
        out[start:end, 0] = err
        out[start:end, 1] = (err > threshold).astype(np.float32)
        if end == n or (start // CHUNK + 1) % 20 == 0:
            log(f"  DAE scoring {label}: {end:,}/{n:,}", log_path)
        del xb, reconstructed, err
    if not np.isfinite(out).all():
        raise ValueError(f"Non-finite DAE-derived features generated for {label}")
    return out


def predict_in_batches(model, X, label: str, log_path: Path):
    n = int(X.shape[0])
    pred = np.empty(n, dtype=np.int16)
    p_attack = np.empty(n, dtype=np.float32)
    classes = np.asarray(model.classes_)
    benign_pos = np.flatnonzero(classes == 0)
    if benign_pos.size != 1:
        raise ValueError(f"Model classes do not contain exactly one BENIGN class code 0: {classes}")
    for start in range(0, n, CHUNK):
        end = min(start + CHUNK, n)
        xb = np.array(X[start:end], dtype=np.float32, copy=True)
        pred[start:end] = model.predict(xb).astype(np.int16, copy=False)
        proba = model.predict_proba(xb)
        p_attack[start:end] = 1.0 - proba[:, int(benign_pos[0])]
        if end == n or (start // CHUNK + 1) % 20 == 0:
            log(f"  Predicting {label}: {end:,}/{n:,}", log_path)
        del xb, proba
    return pred, p_attack


def metric_row(y_true, y_pred, p_attack, variant: str) -> dict:
    y_true = np.asarray(y_true, dtype=np.int16)
    y_pred = np.asarray(y_pred, dtype=np.int16)
    yt_bin = (y_true != 0).astype(np.int8)
    yp_bin = (y_pred != 0).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(yt_bin, yp_bin, labels=[0, 1]).ravel()
    return {
        "variant": variant,
        "rows": int(len(y_true)),
        # Explicitly multiclass metrics (15 original traffic labels).
        "multiclass_accuracy": float(accuracy_score(y_true, y_pred)),
        "multiclass_balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "multiclass_macro_precision": float(precision_score(y_true, y_pred, labels=LABEL_IDS, average="macro", zero_division=0)),
        "multiclass_macro_recall": float(recall_score(y_true, y_pred, labels=LABEL_IDS, average="macro", zero_division=0)),
        "multiclass_macro_f1": float(f1_score(y_true, y_pred, labels=LABEL_IDS, average="macro", zero_division=0)),
        "multiclass_weighted_precision": float(precision_score(y_true, y_pred, labels=LABEL_IDS, average="weighted", zero_division=0)),
        "multiclass_weighted_recall": float(recall_score(y_true, y_pred, labels=LABEL_IDS, average="weighted", zero_division=0)),
        "multiclass_weighted_f1": float(f1_score(y_true, y_pred, labels=LABEL_IDS, average="weighted", zero_division=0)),
        # Separate binary BENIGN-vs-ATTACK metrics.
        "binary_accuracy": float(accuracy_score(yt_bin, yp_bin)),
        "binary_balanced_accuracy": float(balanced_accuracy_score(yt_bin, yp_bin)),
        "binary_attack_precision": float(precision_score(yt_bin, yp_bin, zero_division=0)),
        "binary_attack_recall": float(recall_score(yt_bin, yp_bin, zero_division=0)),
        "binary_benign_specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "binary_benign_false_positive_rate": float(fp / (tn + fp)) if tn + fp else 0.0,
        "binary_attack_f1": float(f1_score(yt_bin, yp_bin, zero_division=0)),
        "binary_roc_auc": float(roc_auc_score(yt_bin, p_attack)),
        "binary_average_precision": float(average_precision_score(yt_bin, p_attack)),
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
    }


def holm_adjust(pvalues):
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues), dtype=float)
    running = 0.0
    m = len(pvalues)
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(pvalues[idx]))
        running = max(running, val)
        adjusted[idx] = running
    return adjusted


def mcnemar_table(y_true, predictions: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    names = list(predictions)
    for a, b in combinations(names, 2):
        ca = np.asarray(predictions[a]) == y_true
        cb = np.asarray(predictions[b]) == y_true
        a_correct_b_wrong = int(np.sum(ca & ~cb))
        a_wrong_b_correct = int(np.sum(~ca & cb))
        discordant = a_correct_b_wrong + a_wrong_b_correct
        p = 1.0 if discordant == 0 else float(binomtest(
            min(a_correct_b_wrong, a_wrong_b_correct), discordant, 0.5,
            alternative="two-sided"
        ).pvalue)
        rows.append({
            "model_a": a, "model_b": b,
            "a_correct_b_wrong": a_correct_b_wrong,
            "a_wrong_b_correct": a_wrong_b_correct,
            "discordant_pairs": discordant,
            "mcnemar_exact_p_value": p,
            "test_interpretation": "paired correctness comparison for multiclass predictions",
        })
    if rows:
        adj = holm_adjust([r["mcnemar_exact_p_value"] for r in rows])
        for row, p_adj in zip(rows, adj):
            row["holm_adjusted_p_value"] = float(p_adj)
    return pd.DataFrame(rows)


def stratified_validation_sample(y, max_per_class=1000, seed=42):
    rng = np.random.default_rng(seed)
    parts = []
    y = np.asarray(y)
    for cls in LABEL_IDS:
        idx = np.flatnonzero(y == cls)
        if idx.size:
            take = min(max_per_class, idx.size)
            parts.append(rng.choice(idx, size=take, replace=False))
    return np.concatenate(parts).astype(np.int64) if parts else np.empty(0, dtype=np.int64)


def dae_permutation_importance(model, X_val_both, y_val, log_path: Path, repeats=3):
    """Permutation importance for just the two DAE features on a stratified validation sample."""
    idx = stratified_validation_sample(y_val, max_per_class=1000, seed=42)
    Xs = np.array(X_val_both[idx], dtype=np.float32, copy=True)
    ys = np.asarray(y_val[idx], dtype=np.int16)
    base_pred = model.predict(Xs).astype(np.int16)
    baseline = float(f1_score(ys, base_pred, labels=LABEL_IDS, average="macro", zero_division=0))
    rows = []
    rng = np.random.default_rng(420)
    for col, name in [(67, "reconstruction_error"), (68, "anomaly_flag")]:
        scores = []
        for rep in range(repeats):
            xp = Xs.copy()
            xp[:, col] = xp[rng.permutation(len(xp)), col]
            yp = model.predict(xp).astype(np.int16)
            score = float(f1_score(ys, yp, labels=LABEL_IDS, average="macro", zero_division=0))
            scores.append(score)
            log(f"  Permutation importance {name}: repeat {rep + 1}/{repeats}, macro-F1={score:.6f}", log_path)
            del xp, yp
        rows.append({
            "feature": name,
            "validation_sample_rows": int(len(ys)),
            "validation_sample_macro_f1_baseline": baseline,
            "permuted_macro_f1_mean": float(np.mean(scores)),
            "permuted_macro_f1_sd": float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
            "mean_macro_f1_decrease": float(baseline - np.mean(scores)),
            "permutation_repeats": repeats,
        })
    return pd.DataFrame(rows)


def main() -> int:
    p = argparse.ArgumentParser(description="Leakage-controlled DAE-RF four-configuration ablation")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--dae-model", required=True)
    p.add_argument("--dae-training-indices", required=True)
    p.add_argument("--dae-threshold-file", required=True)
    p.add_argument("--rf-training-sample-indices", required=True)
    p.add_argument("--baseline-rf-model", required=True, help="Stage 11 selected class_weight='balanced' model")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--threshold-percentile", type=float, default=95.0)
    p.add_argument("--n-jobs", type=int, default=4)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    data_dir = Path(args.data_dir).resolve()
    dae_model_path = Path(args.dae_model).resolve()
    dae_idx_path = Path(args.dae_training_indices).resolve()
    threshold_path = Path(args.dae_threshold_file).resolve()
    rf_idx_path = Path(args.rf_training_sample_indices).resolve()
    baseline_path = Path(args.baseline_rf_model).resolve()
    out = Path(args.output_dir).resolve()
    if out.exists() and any(out.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output directory is not empty: {out}. Choose a new folder or use --overwrite.")
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "hybrid_ablation_log.txt"
    if log_path.exists():
        log_path.unlink()

    started = time.time()
    try:
        log("CICIDS2017 DAE-RF HYBRID ABLATION (LEAKAGE-CONTROLLED)", log_path)
        log(f"Preprocessed arrays: {data_dir}", log_path)
        log(f"DAE model: {dae_model_path}", log_path)
        log(f"Baseline RF model: {baseline_path}", log_path)
        log(f"Output: {out}", log_path)
        log("Ablations: 67; 67+RE; 67+flag; 67+RE+flag", log_path)

        Xtr = load_npy(data_dir / "X_train_scaled.npy", 2, "X_train_scaled.npy")
        ytr = load_npy(data_dir / "y_train.npy", 1, "y_train.npy")
        Xva = load_npy(data_dir / "X_validation_scaled.npy", 2, "X_validation_scaled.npy")
        yva = load_npy(data_dir / "y_validation.npy", 1, "y_validation.npy")
        Xte = load_npy(data_dir / "X_test_scaled.npy", 2, "X_test_scaled.npy")
        yte = load_npy(data_dir / "y_test.npy", 1, "y_test.npy")
        dae_idx = np.load(dae_idx_path, allow_pickle=False).astype(np.int64, copy=False)
        rf_idx = np.load(rf_idx_path, allow_pickle=False).astype(np.int64, copy=False)

        if any(x.shape[1] != 67 for x in (Xtr, Xva, Xte)):
            raise ValueError(f"Expected 67 features; got {Xtr.shape}, {Xva.shape}, {Xte.shape}")
        if not (len(Xtr) == len(ytr) and len(Xva) == len(yva) and len(Xte) == len(yte)):
            raise ValueError("Feature and label row counts are inconsistent.")
        for name, y in [("train", ytr), ("validation", yva), ("test", yte)]:
            if not np.array_equal(np.unique(y), LABEL_IDS):
                raise ValueError(f"{name} labels do not contain exactly codes 0..14: {np.unique(y)}")
        if dae_idx.ndim != 1 or rf_idx.ndim != 1:
            raise ValueError("Training row index files must be one-dimensional.")
        if len(np.unique(dae_idx)) != len(dae_idx) or len(np.unique(rf_idx)) != len(rf_idx):
            raise ValueError("Training index files contain duplicate row indices.")
        if np.any(dae_idx < 0) or np.any(dae_idx >= len(ytr)) or np.any(rf_idx < 0) or np.any(rf_idx >= len(ytr)):
            raise ValueError("Training index is outside the training partition.")
        overlap = np.intersect1d(dae_idx, rf_idx, assume_unique=False)
        if overlap.size:
            raise ValueError(f"Leakage check failed: {overlap.size} RF training rows were used to train the DAE.")
        if not np.all(np.asarray(ytr[dae_idx]) == 0):
            raise ValueError("DAE training indices include non-BENIGN rows.")
        if not np.all(np.asarray(ytr[rf_idx]) >= 0):
            raise ValueError("Invalid RF sample labels.")
        if not np.array_equal(np.unique(np.asarray(ytr[rf_idx])), LABEL_IDS):
            raise ValueError("RF sample does not contain all 15 classes; review Stage 11 sample.")

        threshold = get_threshold(threshold_path, args.threshold_percentile)
        baseline = joblib.load(baseline_path)
        if getattr(baseline, "n_features_in_", None) != 67:
            raise ValueError("Baseline RF model must have been trained on exactly 67 features.")
        base_params = baseline.get_params(deep=False)
        if base_params.get("class_weight") != "balanced":
            raise ValueError("Expected Stage 11 baseline selected with class_weight='balanced'.")
        log(f"Rows: train={len(ytr):,}; validation={len(yva):,}; test={len(yte):,}", log_path)
        log(f"RF training sample={len(rf_idx):,}; DAE training rows={len(dae_idx):,}; overlap=0", log_path)
        log(f"DAE threshold ({args.threshold_percentile:g}th benign-validation percentile)={threshold:.12g}", log_path)

        # TensorFlow is needed only to load and use the trained DAE.
        import tensorflow as tf
        dae = tf.keras.models.load_model(dae_model_path, compile=False)
        if int(dae.input_shape[-1]) != 67 or int(dae.output_shape[-1]) != 67:
            raise ValueError(f"DAE input/output dimensions must be 67: {dae.input_shape}, {dae.output_shape}")

        log("Stage A: creating out-of-sample DAE features for RF training sample...", log_path)
        Xrf_base = np.array(Xtr[rf_idx], dtype=np.float32, copy=True)
        yrf = np.array(ytr[rf_idx], dtype=np.int16, copy=True)
        feat_train = dae_features(dae, Xrf_base, threshold, "RF training sample", log_path)
        np.save(out / "dae_features_rf_training_sample.npy", feat_train, allow_pickle=False)

        log("Stage B: scoring all validation and test rows with the frozen DAE...", log_path)
        feat_val = dae_features(dae, Xva, threshold, "validation", log_path)
        feat_test = dae_features(dae, Xte, threshold, "test", log_path)
        np.save(out / "dae_features_validation.npy", feat_val, allow_pickle=False)
        np.save(out / "dae_features_test.npy", feat_test, allow_pickle=False)
        del dae
        tf.keras.backend.clear_session()
        gc.collect()

        # Allocate augmented matrices one at a time to keep peak RAM controlled.
        Xva_base = np.asarray(Xva, dtype=np.float32)
        Xte_base = np.asarray(Xte, dtype=np.float32)
        Xva_re = np.column_stack((Xva_base, feat_val[:, 0]))
        Xva_flag = np.column_stack((Xva_base, feat_val[:, 1]))
        Xva_both = np.column_stack((Xva_base, feat_val))
        Xte_re = np.column_stack((Xte_base, feat_test[:, 0]))
        Xte_flag = np.column_stack((Xte_base, feat_test[:, 1]))
        Xte_both = np.column_stack((Xte_base, feat_test))
        Xrf_re = np.column_stack((Xrf_base, feat_train[:, 0]))
        Xrf_flag = np.column_stack((Xrf_base, feat_train[:, 1]))
        Xrf_both = np.column_stack((Xrf_base, feat_train))

        models = {"RF_67": baseline}
        validation_predictions = {}
        validation_probabilities = {}
        test_predictions = {}
        test_probabilities = {}
        validation_metrics = []
        test_metrics = []

        log("Stage C: validation prediction for the 67-feature baseline...", log_path)
        pv, pva = predict_in_batches(baseline, Xva_base, "validation RF_67", log_path)
        validation_predictions["RF_67"] = pv
        validation_probabilities["RF_67"] = pva
        validation_metrics.append(metric_row(yva, pv, pva, "RF_67"))

        log("Stage D: fitting three DAE-augmented Random Forest ablations...", log_path)
        variants = [
            ("RF_67_plus_RE", Xrf_re, Xva_re, Xte_re),
            ("RF_67_plus_flag", Xrf_flag, Xva_flag, Xte_flag),
            ("RF_67_plus_RE_plus_flag", Xrf_both, Xva_both, Xte_both),
        ]
        for name, Xfit, Xval, Xtest in variants:
            log(f"  Fitting {name} on the same {len(yrf):,} RF rows...", log_path)
            model = RandomForestClassifier(
                n_estimators=int(base_params.get("n_estimators", 100)),
                criterion=base_params.get("criterion", "gini"),
                max_depth=base_params.get("max_depth", 22),
                min_samples_split=base_params.get("min_samples_split", 2),
                min_samples_leaf=base_params.get("min_samples_leaf", 2),
                max_features=base_params.get("max_features", "sqrt"),
                bootstrap=base_params.get("bootstrap", True),
                class_weight="balanced",
                random_state=int(base_params.get("random_state", 42)),
                n_jobs=args.n_jobs,
                verbose=0,
            )
            t0 = time.time()
            model.fit(Xfit, yrf)
            fit_seconds = time.time() - t0
            log(f"    Fit completed in {fit_seconds:.1f}s", log_path)
            model_path = out / f"{name}.joblib"
            joblib.dump(model, model_path, compress=2)
            models[name] = model
            vpred, vp = predict_in_batches(model, Xval, f"validation {name}", log_path)
            validation_predictions[name] = vpred
            validation_probabilities[name] = vp
            row = metric_row(yva, vpred, vp, name)
            row["fit_seconds"] = round(fit_seconds, 3)
            validation_metrics.append(row)
            del Xfit, model
            gc.collect()

        val_df = pd.DataFrame(validation_metrics)
        val_df.to_csv(out / "hybrid_ablation_validation_metrics.csv", index=False)
        selected_variant = str(val_df.sort_values("multiclass_macro_f1", ascending=False).iloc[0]["variant"])
        log(f"Selected configuration using validation multiclass macro-F1: {selected_variant}", log_path)

        # Test is used only now for the four pre-specified ablations; no test-driven tuning.
        log("Stage E: evaluating all four locked ablations on the held-out test partition...", log_path)
        # Rebuild base predictions and then score each of the other three.
        for name, model in models.items():
            if name == "RF_67":
                Xeval = Xte_base
            elif name == "RF_67_plus_RE":
                Xeval = Xte_re
            elif name == "RF_67_plus_flag":
                Xeval = Xte_flag
            else:
                Xeval = Xte_both
            tpred, tp = predict_in_batches(model, Xeval, f"test {name}", log_path)
            test_predictions[name] = tpred
            test_probabilities[name] = tp
            test_metrics.append(metric_row(yte, tpred, tp, name))
            pd.DataFrame(classification_report(
                yte, tpred, labels=LABEL_IDS, target_names=LABEL_NAMES,
                output_dict=True, zero_division=0
            )).T.to_csv(out / f"{name}_test_classification_report.csv", index=True)
            pd.DataFrame(confusion_matrix(yte, tpred, labels=LABEL_IDS),
                         index=LABEL_NAMES, columns=LABEL_NAMES).to_csv(out / f"{name}_test_confusion_matrix.csv")
            np.save(out / f"{name}_test_predictions.npy", tpred, allow_pickle=False)

        test_df = pd.DataFrame(test_metrics)
        test_df.to_csv(out / "hybrid_ablation_test_metrics.csv", index=False)
        mcnemar_table(np.asarray(yte), test_predictions).to_csv(out / "hybrid_ablation_mcnemar_exact.csv", index=False)

        # DAE-derived feature importance (impurity and validation permutation).
        imp_rows = []
        importance_columns = {
            "RF_67_plus_RE": [("reconstruction_error", 67)],
            "RF_67_plus_flag": [("anomaly_flag", 67)],
            "RF_67_plus_RE_plus_flag": [("reconstruction_error", 67), ("anomaly_flag", 68)],
        }
        for name, feature_specs in importance_columns.items():
            model = models[name]
            for feat_name, col in feature_specs:
                imp_rows.append({
                    "model_variant": name, "feature": feat_name,
                    "impurity_feature_importance": float(model.feature_importances_[col]),
                })
        pd.DataFrame(imp_rows).to_csv(out / "hybrid_dae_feature_impurity_importance.csv", index=False)
        permutation_df = dae_permutation_importance(models["RF_67_plus_RE_plus_flag"], Xva_both, yva, log_path, repeats=3)
        permutation_df.to_csv(out / "hybrid_dae_feature_validation_permutation_importance.csv", index=False)

        # Save selected model explicitly based on validation only.
        joblib.dump(models[selected_variant], out / "hybrid_selected_model_by_validation_macro_f1.joblib", compress=2)
        np.save(out / "hybrid_selected_test_predictions.npy", test_predictions[selected_variant], allow_pickle=False)

        manifest = {
            "data_directory": str(data_dir),
            "dae_model": str(dae_model_path),
            "dae_training_indices": str(dae_idx_path),
            "rf_training_sample_indices": str(rf_idx_path),
            "baseline_rf_model": str(baseline_path),
            "rows": {"train": int(len(ytr)), "rf_training_sample": int(len(yrf)), "validation": int(len(yva)), "test": int(len(yte))},
            "features": {"base": 67, "with_one_dae_feature": 68, "with_both_dae_features": 69},
            "threshold_percentile": float(args.threshold_percentile),
            "threshold_value": float(threshold),
            "dae_training_rows_excluded_from_rf_sample": int(len(dae_idx)),
            "dae_rf_training_index_overlap": int(overlap.size),
            "rf_sample_method": "exact row indices from Stage 11 proportional stratified sample; no resampling",
            "class_weight": "balanced for all four configurations",
            "rf_hyperparameters": {k: (v if isinstance(v, (str, int, float, bool, type(None))) else str(v)) for k, v in base_params.items()},
            "ablation_variants": ["RF_67", "RF_67_plus_RE", "RF_67_plus_flag", "RF_67_plus_RE_plus_flag"],
            "selected_variant_by_validation_multiclass_macro_f1": selected_variant,
            "test_used_for_model_selection": False,
            "validation_metrics": validation_metrics,
            "test_metrics": test_metrics,
            "checks": {
                "same_rf_training_indices_all_variants": True,
                "dae_training_rows_excluded_from_rf_training": True,
                "same_validation_and_test_rows_all_variants": True,
                "threshold_from_benign_validation_only": True,
                "test_used_for_threshold_calibration": False,
            },
            "python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
            "elapsed_seconds": round(time.time() - started, 3),
        }
        (out / "hybrid_ablation_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        log("HYBRID ABLATION FINISHED", log_path)
        log(f"Validation-selected variant: {selected_variant}", log_path)
        log(f"Test results: {out / 'hybrid_ablation_test_metrics.csv'}", log_path)
        log(f"Pairwise McNemar results: {out / 'hybrid_ablation_mcnemar_exact.csv'}", log_path)
        log(f"DAE feature importances: {out / 'hybrid_dae_feature_impurity_importance.csv'}", log_path)
        log(f"Elapsed: {time.time() - started:.1f}s", log_path)
        return 0
    except Exception as exc:
        log(f"ERROR: {type(exc).__name__}: {exc}", log_path)
        log(traceback.format_exc(), log_path)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
