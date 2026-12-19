#!/usr/bin/env python3
"""CICIDS2017 standalone Random Forest baseline with DAE row exclusion.

- Uses the integrity-corrected, training-only-scaled 67-feature arrays.
- Excludes every DAE training row from RF fitting to prevent in-sample DAE
  reconstruction-feature leakage in the subsequent hybrid experiment.
- Draws one reproducible, proportionally stratified RF training sample shared
  by class_weight=None and class_weight='balanced' comparisons.
- Chooses class weighting using validation macro-F1 only, then evaluates the
  selected model once on the held-out test set.
- Does not alter source arrays, DAE model, threshold, or split assignments.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

LABEL_NAMES = [
    "BENIGN", "Bot", "DDoS", "DoS GoldenEye", "DoS Hulk",
    "DoS Slowhttptest", "DoS slowloris", "FTP-Patator", "Heartbleed",
    "Infiltration", "PortScan", "SSH-Patator", "Web Attack - Brute Force",
    "Web Attack - SQL Injection", "Web Attack - XSS",
]


def log(msg: str, log_path: Path | None = None) -> None:
    print(msg, flush=True)
    if log_path is not None:
        with log_path.open("a", encoding="utf-8") as f:
            f.write(msg + "\n")


def load_array(path: Path, expected_ndim: int, name: str) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Missing {name}: {path}")
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    if arr.ndim != expected_ndim:
        raise ValueError(f"{name} must be {expected_ndim}D; got shape {arr.shape}")
    return arr


def proportional_stratified_indices(y: np.ndarray, eligible_mask: np.ndarray,
                                    sample_size: int, seed: int) -> tuple[np.ndarray, dict]:
    eligible = np.flatnonzero(eligible_mask)
    if eligible.size == 0:
        raise ValueError("No eligible RF training rows remain after DAE row exclusion.")
    target = min(int(sample_size), int(eligible.size))
    labels, counts = np.unique(np.asarray(y[eligible]), return_counts=True)
    if len(labels) < 2:
        raise ValueError("RF training pool contains fewer than two classes.")

    # Largest-remainder allocation preserves the eligible pool's class mix.
    raw = counts.astype(np.float64) * target / eligible.size
    alloc = np.floor(raw).astype(np.int64)
    alloc = np.minimum(alloc, counts)
    remaining = target - int(alloc.sum())
    if remaining > 0:
        order = np.argsort(-(raw - alloc), kind="stable")
        for j in order:
            if remaining == 0:
                break
            if alloc[j] < counts[j]:
                alloc[j] += 1
                remaining -= 1
    if remaining:
        for j in np.argsort(-counts):
            take = min(remaining, int(counts[j] - alloc[j]))
            alloc[j] += take
            remaining -= take
            if remaining == 0:
                break
    rng = np.random.default_rng(seed)
    selected_parts = []
    allocation = {}
    for label, count, take in zip(labels, counts, alloc):
        class_idx = eligible[np.asarray(y[eligible]) == label]
        if take:
            picked = rng.choice(class_idx, size=int(take), replace=False)
            selected_parts.append(picked.astype(np.int64, copy=False))
        allocation[str(int(label))] = {
            "label_name": LABEL_NAMES[int(label)] if 0 <= int(label) < len(LABEL_NAMES) else str(label),
            "eligible_rows": int(count),
            "sampled_rows": int(take),
        }
    selected = np.concatenate(selected_parts)
    rng.shuffle(selected)
    return selected, allocation


def batch_predict(model, X: np.ndarray, chunk_size: int, label: str,
                  log_path: Path) -> np.ndarray:
    n = int(X.shape[0])
    pred = np.empty(n, dtype=np.int16)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        # A writable chunk avoids downstream array writeability surprises.
        xb = np.array(X[start:end], dtype=np.float32, copy=True)
        pred[start:end] = model.predict(xb).astype(np.int16, copy=False)
        if end == n or (start // chunk_size + 1) % 5 == 0:
            log(f"  {label}: predicted {end:,}/{n:,} rows", log_path)
        del xb
    return pred


def metric_row(y_true: np.ndarray, y_pred: np.ndarray, name: str) -> dict:
    return {
        "configuration": name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "weighted_recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    yt = (y_true != 0).astype(np.int8)
    yp = (y_pred != 0).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(yt, yp)),
        "precision_attack": float(precision_score(yt, yp, zero_division=0)),
        "recall_attack": float(recall_score(yt, yp, zero_division=0)),
        "specificity_benign": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "false_positive_rate_benign": float(fp / (tn + fp)) if (tn + fp) else 0.0,
        "f1_attack": float(f1_score(yt, yp, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Standalone Random Forest baseline for corrected CICIDS2017 arrays")
    p.add_argument("--data-dir", required=True, help="Folder containing preprocessed .npy arrays")
    p.add_argument("--dae-training-indices", required=True, help="dae_training_row_indices.npy from Stage 10")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--sample-size", type=int, default=400_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--trees", type=int, default=100)
    p.add_argument("--max-depth", type=int, default=22)
    p.add_argument("--min-samples-leaf", type=int, default=2)
    p.add_argument("--n-jobs", type=int, default=4)
    p.add_argument("--predict-chunk-size", type=int, default=25_000)
    args = p.parse_args()

    data_dir = Path(args.data_dir).resolve()
    idx_path = Path(args.dae_training_indices).resolve()
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "rf_training_log.txt"
    if log_path.exists():
        log_path.unlink()

    started = time.time()
    log("CICIDS2017 STANDALONE RANDOM FOREST BASELINE", log_path)
    log(f"Data directory: {data_dir}", log_path)
    log(f"DAE training indices: {idx_path}", log_path)
    log(f"Output directory: {out}", log_path)
    log(f"Seed={args.seed}; sample_size={args.sample_size:,}; trees={args.trees}; max_depth={args.max_depth}; min_leaf={args.min_samples_leaf}; n_jobs={args.n_jobs}", log_path)
    log("The DAE's 200,000 training rows will be excluded from RF fitting.", log_path)

    try:
        Xtr = load_array(data_dir / "X_train_scaled.npy", 2, "X_train_scaled.npy")
        ytr = load_array(data_dir / "y_train.npy", 1, "y_train.npy")
        Xva = load_array(data_dir / "X_validation_scaled.npy", 2, "X_validation_scaled.npy")
        yva = load_array(data_dir / "y_validation.npy", 1, "y_validation.npy")
        Xte = load_array(data_dir / "X_test_scaled.npy", 2, "X_test_scaled.npy")
        yte = load_array(data_dir / "y_test.npy", 1, "y_test.npy")
        dae_idx = np.load(idx_path, allow_pickle=False).astype(np.int64, copy=False)

        if Xtr.shape[1] != 67 or Xva.shape[1] != 67 or Xte.shape[1] != 67:
            raise ValueError(f"Expected 67 features in all partitions; got train={Xtr.shape}, val={Xva.shape}, test={Xte.shape}")
        if Xtr.shape[0] != ytr.shape[0] or Xva.shape[0] != yva.shape[0] or Xte.shape[0] != yte.shape[0]:
            raise ValueError("Feature/label row counts do not match.")
        if not np.array_equal(np.unique(ytr), np.arange(15)):
            raise ValueError(f"Unexpected training labels: {np.unique(ytr)}")
        if not np.array_equal(np.unique(yva), np.arange(15)):
            raise ValueError(f"Unexpected validation labels: {np.unique(yva)}")
        if not np.array_equal(np.unique(yte), np.arange(15)):
            raise ValueError(f"Unexpected test labels: {np.unique(yte)}")
        if dae_idx.ndim != 1 or np.any(dae_idx < 0) or np.any(dae_idx >= len(ytr)):
            raise ValueError("DAE training indices are malformed or outside the train partition.")
        if np.unique(dae_idx).size != dae_idx.size:
            raise ValueError("DAE training index file contains duplicate row indices.")
        if not np.all(np.asarray(ytr[dae_idx]) == 0):
            raise ValueError("DAE training indices include non-BENIGN rows; refusing RF fit.")

        eligible_mask = np.ones(len(ytr), dtype=bool)
        eligible_mask[dae_idx] = False
        eligible_rows = int(eligible_mask.sum())
        log(f"Shapes: train={Xtr.shape}, validation={Xva.shape}, test={Xte.shape}", log_path)
        log(f"DAE training rows excluded: {len(dae_idx):,}; eligible RF rows: {eligible_rows:,}", log_path)
        log(f"Validation rows: {len(yva):,}; test rows held out: {len(yte):,}", log_path)

        sample_idx, allocation = proportional_stratified_indices(ytr, eligible_mask, args.sample_size, args.seed)
        Xsample = np.array(Xtr[sample_idx], dtype=np.float32, copy=True)
        ysample = np.array(ytr[sample_idx], dtype=np.int16, copy=True)
        sample_count = pd.DataFrame([
            {"class_code": int(k), "class_name": v["label_name"], "eligible_training_rows": v["eligible_rows"], "rf_sample_rows": v["sampled_rows"]}
            for k, v in sorted(allocation.items(), key=lambda kv: int(kv[0]))
        ])
        sample_count.to_csv(out / "rf_training_sample_class_counts.csv", index=False)
        np.save(out / "rf_training_sample_row_indices.npy", sample_idx, allow_pickle=False)
        log(f"Selected reproducible RF sample: {len(sample_idx):,} rows; feature shape={Xsample.shape}", log_path)

        configs = [("none", None), ("balanced", "balanced")]
        validation_rows = []
        model_paths = {}
        for suffix, class_weight in configs:
            log(f"Stage: fitting RF class_weight={class_weight}", log_path)
            model = RandomForestClassifier(
                n_estimators=args.trees,
                criterion="gini",
                max_depth=args.max_depth,
                min_samples_split=2,
                min_samples_leaf=args.min_samples_leaf,
                max_features="sqrt",
                bootstrap=True,
                class_weight=class_weight,
                random_state=args.seed,
                n_jobs=args.n_jobs,
                verbose=0,
            )
            fit_start = time.time()
            model.fit(Xsample, ysample)
            fit_seconds = time.time() - fit_start
            log(f"  Fit completed in {fit_seconds:.1f}s", log_path)
            val_pred = batch_predict(model, Xva, args.predict_chunk_size, f"validation ({suffix})", log_path)
            row = metric_row(np.asarray(yva), val_pred, f"class_weight_{suffix}")
            row["fit_seconds"] = round(fit_seconds, 3)
            validation_rows.append(row)
            pd.DataFrame(classification_report(
                np.asarray(yva), val_pred, labels=list(range(15)), target_names=LABEL_NAMES,
                output_dict=True, zero_division=0
            )).T.to_csv(out / f"rf_validation_classification_report_{suffix}.csv", index=True)
            pd.DataFrame(confusion_matrix(np.asarray(yva), val_pred, labels=list(range(15))),
                         index=LABEL_NAMES, columns=LABEL_NAMES).to_csv(out / f"rf_validation_confusion_matrix_{suffix}.csv")
            model_path = out / f"random_forest_class_weight_{suffix}.joblib"
            joblib.dump(model, model_path, compress=2)
            model_paths[suffix] = str(model_path)
            log(f"  Saved model: {model_path}", log_path)
            del model, val_pred
            gc.collect()

        val_df = pd.DataFrame(validation_rows)
        val_df.to_csv(out / "rf_validation_model_comparison.csv", index=False)
        # Model selection is based only on validation macro-F1. Test data are
        # not used for selecting weighting or other hyperparameters.
        best_idx = int(val_df["macro_f1"].to_numpy().argmax())
        best_row = validation_rows[best_idx]
        best_suffix = "none" if best_row["configuration"].endswith("none") else "balanced"
        selected_path = Path(model_paths[best_suffix])
        log(f"Selected class_weight={best_suffix} using validation macro-F1={best_row['macro_f1']:.6f}", log_path)
        selected_model = joblib.load(selected_path)

        test_pred = batch_predict(selected_model, Xte, args.predict_chunk_size, "test", log_path)
        test_row = metric_row(np.asarray(yte), test_pred, f"selected_class_weight_{best_suffix}")
        test_row.update(binary_metrics(np.asarray(yte), test_pred))
        pd.DataFrame([test_row]).to_csv(out / "rf_selected_test_metrics.csv", index=False)
        pd.DataFrame(classification_report(
            np.asarray(yte), test_pred, labels=list(range(15)), target_names=LABEL_NAMES,
            output_dict=True, zero_division=0
        )).T.to_csv(out / "rf_selected_test_classification_report.csv", index=True)
        pd.DataFrame(confusion_matrix(np.asarray(yte), test_pred, labels=list(range(15))),
                     index=LABEL_NAMES, columns=LABEL_NAMES).to_csv(out / "rf_selected_test_confusion_matrix.csv")
        np.save(out / "rf_selected_test_predictions.npy", test_pred, allow_pickle=False)

        manifest = {
            "data_directory": str(data_dir),
            "dae_training_indices_file": str(idx_path),
            "train_rows_total": int(len(ytr)),
            "dae_training_rows_excluded": int(len(dae_idx)),
            "rf_eligible_training_rows": eligible_rows,
            "rf_sample_rows": int(len(sample_idx)),
            "rf_sample_seed": int(args.seed),
            "rf_sample_method": "proportional stratified random sample without replacement from training rows after excluding all DAE training row indices",
            "rf_sample_class_counts": allocation,
            "feature_count": int(Xtr.shape[1]),
            "validation_rows": int(len(yva)),
            "test_rows": int(len(yte)),
            "model_hyperparameters": {
                "n_estimators": args.trees, "criterion": "gini", "max_depth": args.max_depth,
                "min_samples_leaf": args.min_samples_leaf, "max_features": "sqrt",
                "bootstrap": True, "n_jobs": args.n_jobs, "random_state": args.seed,
            },
            "class_weight_comparison": [None, "balanced"],
            "selected_class_weight_by_validation_macro_f1": best_suffix,
            "validation_comparison": validation_rows,
            "selected_test_metrics": test_row,
            "test_used_for_model_selection": False,
            "model_paths": model_paths,
            "selected_model_path": str(selected_path),
            "python": platform.python_version(),
            "numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
            "elapsed_seconds": round(time.time() - started, 3),
        }
        (out / "rf_run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        log("RANDOM FOREST BASELINE FINISHED", log_path)
        log(f"Selected weighting: {best_suffix}", log_path)
        log(f"Test accuracy={test_row['accuracy']:.6f}; macro-F1={test_row['macro_f1']:.6f}; weighted-F1={test_row['weighted_f1']:.6f}", log_path)
        log(f"Binary test detection: recall={test_row['recall_attack']:.6f}; specificity={test_row['specificity_benign']:.6f}; F1={test_row['f1_attack']:.6f}", log_path)
        log(f"Outputs: {out}", log_path)
        return 0
    except Exception as exc:
        log(f"ERROR: {type(exc).__name__}: {exc}", log_path)
        log(traceback.format_exc(), log_path)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
