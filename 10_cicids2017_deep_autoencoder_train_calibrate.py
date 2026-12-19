#!/usr/bin/env python3
"""CICIDS2017 Deep Autoencoder training and anomaly-threshold calibration.

Designed for the integrity-corrected, 67-feature scaled arrays produced by
08c_cicids2017_integrity_corrected_preprocessing.py.

Important leakage controls:
- The DAE is trained on BENIGN training rows only.
- DAE training examples are selected by complete _feature_group_id groups,
  never by individual rows. This avoids leaving exact duplicates in the RF
  training set after the selected DAE training rows are excluded later.
- Thresholds are calibrated only from BENIGN validation reconstruction errors.
- The test partition is used only for final evaluation.
- Exact DAE training row indices are exported for exclusion from later RF fit.

The candidate CSV and scaled arrays are read-only inputs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sqlite3
import sys
import time
import traceback
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


DEFAULT_PERCENTILES = [90.0, 95.0, 99.0]
EXPECTED_FEATURES = 67


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def say(message: str = "") -> None:
    print(message, flush=True)


def read_label_mapping(path: Path) -> tuple[dict[str, int], dict[int, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Label mapping file not found: {path}")
    df = pd.read_csv(path)
    required = {"class_code", "Label"}
    if not required.issubset(df.columns):
        raise ValueError(
            f"Label mapping must contain columns {sorted(required)}; found {list(df.columns)}"
        )
    label_to_code: dict[str, int] = {}
    code_to_label: dict[int, str] = {}
    for row in df[["class_code", "Label"]].itertuples(index=False, name=None):
        code, label = int(row[0]), str(row[1])
        if label in label_to_code or code in code_to_label:
            raise ValueError("Duplicate class code or label in label mapping")
        label_to_code[label] = code
        code_to_label[code] = label
    if "BENIGN" not in label_to_code or label_to_code["BENIGN"] != 0:
        raise ValueError("Expected BENIGN to have class_code 0")
    return label_to_code, code_to_label


def build_group_index(
    metadata_file: Path,
    sqlite_file: Path,
    label_to_code: dict[str, int],
    chunksize: int,
) -> tuple[int, int, int]:
    """Create disk-backed row counts for each complete feature group."""
    if sqlite_file.exists():
        sqlite_file.unlink()
    connection = sqlite3.connect(str(sqlite_file))
    try:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=NORMAL")
        connection.execute(
            """CREATE TABLE feature_groups (
                group_id TEXT PRIMARY KEY,
                label TEXT NOT NULL,
                row_count INTEGER NOT NULL,
                label_conflict INTEGER NOT NULL DEFAULT 0
            )"""
        )
        total_rows = 0
        chunk_number = 0
        usecols = ["Label", "_feature_group_id"]
        for chunk in pd.read_csv(
            metadata_file,
            usecols=usecols,
            dtype={"Label": "string", "_feature_group_id": "string"},
            keep_default_na=False,
            chunksize=chunksize,
            low_memory=False,
        ):
            chunk_number += 1
            if chunk["Label"].eq("").any() or chunk["_feature_group_id"].eq("").any():
                raise ValueError(f"Blank label/group ID detected in metadata chunk {chunk_number}")
            unknown = set(chunk["Label"].unique()) - set(label_to_code)
            if unknown:
                raise ValueError(f"Unknown labels in training metadata: {sorted(unknown)}")
            grouped = (
                chunk.groupby(["_feature_group_id", "Label"], sort=False, dropna=False)
                .size()
                .reset_index(name="row_count")
            )
            records = [
                (str(group_id), str(label), int(count))
                for group_id, label, count in grouped.itertuples(index=False, name=None)
            ]
            connection.executemany(
                """INSERT INTO feature_groups(group_id,label,row_count,label_conflict)
                   VALUES(?,?,?,0)
                   ON CONFLICT(group_id) DO UPDATE SET
                     row_count = feature_groups.row_count + excluded.row_count,
                     label_conflict = CASE
                       WHEN feature_groups.label <> excluded.label THEN 1
                       ELSE feature_groups.label_conflict END""",
                records,
            )
            connection.commit()
            total_rows += len(chunk)
            if chunk_number % 5 == 0 or len(chunk) < chunksize:
                say(f"  Metadata chunks: {chunk_number}; rows indexed: {total_rows:,}")

        total_groups = connection.execute(
            "SELECT COUNT(*) FROM feature_groups"
        ).fetchone()[0]
        conflicts = connection.execute(
            "SELECT COUNT(*) FROM feature_groups WHERE label_conflict <> 0"
        ).fetchone()[0]
        if conflicts:
            raise ValueError(
                f"{conflicts:,} feature groups map to multiple labels in train metadata; stop and investigate"
            )
        benign_groups = connection.execute(
            "SELECT COUNT(*) FROM feature_groups WHERE label = 'BENIGN'"
        ).fetchone()[0]
        return int(total_rows), int(total_groups), int(benign_groups)
    finally:
        connection.close()


def choose_benign_groups(
    sqlite_file: Path, target_rows: int, seed: int
) -> tuple[set[str], pd.DataFrame, int]:
    """Select deterministic whole BENIGN feature groups near target_rows."""
    connection = sqlite3.connect(str(sqlite_file))
    try:
        groups = pd.read_sql_query(
            "SELECT group_id, row_count FROM feature_groups WHERE label='BENIGN' ORDER BY group_id",
            connection,
        )
    finally:
        connection.close()
    if groups.empty:
        raise ValueError("No BENIGN feature groups were found in training metadata")

    sizes = groups["row_count"].to_numpy(dtype=np.int64)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(groups))
    chosen_positions: list[int] = []
    chosen_rows = 0
    for position in order:
        if chosen_rows >= target_rows:
            break
        chosen_positions.append(int(position))
        chosen_rows += int(sizes[position])

    if not chosen_positions:
        raise ValueError("Unable to select benign feature groups")
    chosen = groups.iloc[chosen_positions].copy().reset_index(drop=True)
    selected_ids = set(chosen["group_id"].astype(str).tolist())
    return selected_ids, chosen, int(chosen_rows)


def map_selected_group_rows_and_verify_order(
    metadata_file: Path,
    y_train: np.ndarray,
    label_to_code: dict[str, int],
    selected_group_ids: set[str],
    expected_selected_rows: int,
    chunksize: int,
    output_indices_file: Path,
) -> np.ndarray:
    """Check CSV/NPY row-order label identity and return all rows in sampled groups."""
    indices = np.empty(expected_selected_rows, dtype=np.int64)
    written = 0
    offset = 0
    chunk_number = 0
    for chunk in pd.read_csv(
        metadata_file,
        usecols=["Label", "_feature_group_id"],
        dtype={"Label": "string", "_feature_group_id": "string"},
        keep_default_na=False,
        chunksize=chunksize,
        low_memory=False,
    ):
        chunk_number += 1
        encoded = chunk["Label"].map(label_to_code)
        if encoded.isna().any():
            raise ValueError(f"Unmapped labels found while checking row order in chunk {chunk_number}")
        encoded_values = encoded.to_numpy(dtype=np.int16, copy=False)
        end = offset + len(chunk)
        if end > len(y_train):
            raise ValueError("Training metadata has more rows than y_train.npy")
        expected_labels = np.asarray(y_train[offset:end], dtype=np.int16)
        if not np.array_equal(encoded_values, expected_labels):
            raise ValueError(
                "Row-order mismatch: Label values in train.csv do not align with y_train.npy. "
                "Do not use these sample indices until the cause is resolved."
            )

        mask = chunk["_feature_group_id"].isin(selected_group_ids).to_numpy(dtype=bool)
        local_indices = np.flatnonzero(mask).astype(np.int64, copy=False) + offset
        if len(local_indices):
            next_written = written + len(local_indices)
            if next_written > expected_selected_rows:
                raise ValueError("Selected row count exceeded the group-index estimate")
            indices[written:next_written] = local_indices
            written = next_written
        offset = end
        if chunk_number % 5 == 0 or len(chunk) < chunksize:
            say(f"  Row-alignment scan: {offset:,}/{len(y_train):,}; selected rows: {written:,}")

    if offset != len(y_train):
        raise ValueError(
            f"Training metadata rows ({offset:,}) do not match y_train rows ({len(y_train):,})"
        )
    if written != expected_selected_rows:
        raise ValueError(
            f"Selected group rows ({written:,}) do not match expected count ({expected_selected_rows:,})"
        )
    if written == 0:
        raise ValueError("No DAE training rows were selected")
    np.save(output_indices_file, indices)
    return indices


def sample_indices(indices: np.ndarray, maximum: int, seed: int) -> np.ndarray:
    if maximum <= 0 or len(indices) <= maximum:
        return np.asarray(indices, dtype=np.int64)
    rng = np.random.default_rng(seed)
    selected = rng.choice(indices, size=maximum, replace=False)
    return np.sort(selected.astype(np.int64, copy=False))


def score_reconstruction_errors(model, matrix: np.ndarray, row_indices: np.ndarray | None,
                                batch_size: int, name: str) -> np.ndarray:
    """Compute row-wise MSE using batches; matrix can be a memory-mapped NPY."""
    import tensorflow as tf  # local import keeps non-model helpers lightweight

    if row_indices is None:
        total = len(matrix)
        index_source = None
    else:
        row_indices = np.asarray(row_indices, dtype=np.int64)
        total = len(row_indices)
        index_source = row_indices
    errors = np.empty(total, dtype=np.float32)
    cursor = 0
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        if index_source is None:
            batch = np.asarray(matrix[start:end], dtype=np.float32)
        else:
            batch = np.asarray(matrix[index_source[start:end]], dtype=np.float32)
        if not np.isfinite(batch).all():
            raise ValueError(f"Non-finite scaled values found during {name} scoring, rows {start}:{end}")
        reconstructed = model(batch, training=False).numpy()
        difference = batch.astype(np.float64) - reconstructed.astype(np.float64)
        batch_errors = np.mean(np.square(difference), axis=1)
        if not np.isfinite(batch_errors).all():
            raise ValueError(f"Non-finite reconstruction errors found during {name} scoring")
        errors[start:end] = batch_errors.astype(np.float32)
        cursor = end
        if cursor % (batch_size * 20) == 0 or cursor == total:
            say(f"  {name}: scored {cursor:,}/{total:,} rows")
    return errors


def safe_divide(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train benign-only CICIDS2017 Deep Autoencoder and calibrate anomaly thresholds"
    )
    parser.add_argument("--data-dir", required=True,
                        help="Directory containing the six integrity-corrected .npy arrays and label mapping CSV")
    parser.add_argument("--train-metadata-file", required=True,
                        help="Materialised train.csv containing Label and _feature_group_id, in exactly the same row order as X_train/y_train")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-benign-train-rows", type=int, default=200000,
                        help="Target number of benign training rows; whole feature groups are selected, so actual count may be slightly higher (default 200000)")
    parser.add_argument("--max-benign-validation-rows", type=int, default=100000,
                        help="Rows used for early stopping validation; 0 means use all benign validation rows (default 100000)")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--inference-batch-size", type=int, default=8192)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--percentiles", type=float, nargs="+", default=DEFAULT_PERCENTILES)
    parser.add_argument("--primary-percentile", type=float, default=95.0)
    parser.add_argument("--chunksize", type=int, default=50000)
    parser.add_argument("--early-stopping-patience", type=int, default=8)
    parser.add_argument("--reduce-lr-patience", type=int, default=4)
    parser.add_argument("--intra-op-threads", type=int, default=0,
                        help="0 leaves TensorFlow default; otherwise set CPU intra-op threads")
    parser.add_argument("--inter-op-threads", type=int, default=0,
                        help="0 leaves TensorFlow default; otherwise set CPU inter-op threads")
    args = parser.parse_args()

    out_dir = Path(args.output_dir).resolve()
    log_path = out_dir / "dae_training_calibration_log.txt"
    out_dir.mkdir(parents=True, exist_ok=True)
    if any(out_dir.iterdir()):
        raise SystemExit(
            f"Output directory is not empty: {out_dir}\nChoose a new empty output directory to avoid overwriting prior results."
        )

    log_handle = open(log_path, "w", encoding="utf-8", newline="\n")
    original_stdout = sys.stdout
    sys.stdout = Tee(original_stdout, log_handle)
    start_time = time.time()
    sqlite_file = out_dir / "_dae_group_sample_index.sqlite"
    try:
        say("CICIDS2017 DEEP AUTOENCODER TRAINING AND THRESHOLD CALIBRATION")
        data_dir = Path(args.data_dir).resolve()
        metadata_file = Path(args.train_metadata_file).resolve()
        paths = {
            "X_train": data_dir / "X_train_scaled.npy",
            "y_train": data_dir / "y_train.npy",
            "X_validation": data_dir / "X_validation_scaled.npy",
            "y_validation": data_dir / "y_validation.npy",
            "X_test": data_dir / "X_test_scaled.npy",
            "y_test": data_dir / "y_test.npy",
            "label_mapping": data_dir / "cicids2017_label_mapping.csv",
        }
        for name, path in paths.items():
            if not path.exists():
                raise FileNotFoundError(f"Required {name} file not found: {path}")
        if not metadata_file.exists():
            raise FileNotFoundError(f"Training metadata CSV not found: {metadata_file}")
        if args.max_benign_train_rows <= 0:
            raise ValueError("--max-benign-train-rows must be greater than zero")
        if args.batch_size <= 0 or args.inference_batch_size <= 0 or args.epochs <= 0:
            raise ValueError("Batch sizes and epochs must be positive")
        if not args.percentiles or any(p <= 0 or p >= 100 for p in args.percentiles):
            raise ValueError("Threshold percentiles must be between 0 and 100")
        percentiles = sorted(set(float(p) for p in args.percentiles))
        if args.primary_percentile not in percentiles:
            raise ValueError("Primary percentile must be included in --percentiles")

        label_to_code, code_to_label = read_label_mapping(paths["label_mapping"])
        # Import TensorFlow before the full metadata scan so an incompatible or
        # missing TensorFlow installation fails quickly rather than after minutes
        # of indexing work.
        try:
            import tensorflow as tf
        except Exception as exc:
            raise RuntimeError(
                "TensorFlow could not be imported in this Python environment. "
                "Check it first with: python -c \"import tensorflow as tf; print(tf.__version__)\". "
                "Install a TensorFlow build compatible with this Python version, then rerun. "
                f"Original import error: {type(exc).__name__}: {exc}"
            ) from exc
        if args.intra_op_threads > 0:
            tf.config.threading.set_intra_op_parallelism_threads(args.intra_op_threads)
        if args.inter_op_threads > 0:
            tf.config.threading.set_inter_op_parallelism_threads(args.inter_op_threads)
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(args.seed)
        try:
            tf.config.experimental.enable_op_determinism()
        except Exception as exc:
            say(f"WARNING: TensorFlow deterministic-op mode not enabled: {exc}")

        say(f"Data directory: {data_dir}")
        say(f"Training metadata: {metadata_file}")
        say(f"Output directory: {out_dir}")
        say(f"Target DAE benign training rows: {args.max_benign_train_rows:,} (whole feature groups)")
        say(f"Threshold percentiles: {percentiles}; primary={args.primary_percentile:g}th")

        X_train = np.load(paths["X_train"], mmap_mode="r")
        y_train = np.load(paths["y_train"], mmap_mode="r")
        X_val = np.load(paths["X_validation"], mmap_mode="r")
        y_val = np.load(paths["y_validation"], mmap_mode="r")
        X_test = np.load(paths["X_test"], mmap_mode="r")
        y_test = np.load(paths["y_test"], mmap_mode="r")

        for name, X, y in [
            ("train", X_train, y_train),
            ("validation", X_val, y_val),
            ("test", X_test, y_test),
        ]:
            if X.ndim != 2 or y.ndim != 1 or len(X) != len(y):
                raise ValueError(f"Invalid array shapes for {name}: X={X.shape}, y={y.shape}")
            if X.shape[1] != EXPECTED_FEATURES:
                raise ValueError(
                    f"Expected {EXPECTED_FEATURES} corrected features, but {name} has {X.shape[1]}. "
                    "Check that you are using preprocessed_scaled_seed42_integrity_corrected."
                )
            if not set(np.unique(np.asarray(y, dtype=np.int16))).issubset(set(code_to_label)):
                raise ValueError(f"Unknown encoded class values found in y_{name}")
        if len(X_train) < 1000 or len(X_val) < 100 or len(X_test) < 100:
            raise ValueError("One or more input partitions are unexpectedly small")
        say(f"Array shapes: train={X_train.shape}, validation={X_val.shape}, test={X_test.shape}")
        say(f"BENIGN rows: train={int(np.sum(y_train == 0)):,}; validation={int(np.sum(y_val == 0)):,}; test={int(np.sum(y_test == 0)):,}")

        say("Stage A: indexing training feature groups and verifying CSV/NPY label row order...")
        indexed_rows, indexed_groups, benign_group_count = build_group_index(
            metadata_file, sqlite_file, label_to_code, args.chunksize
        )
        if indexed_rows != len(y_train):
            raise ValueError(f"Training metadata has {indexed_rows:,} rows; y_train has {len(y_train):,}")
        say(f"Training rows indexed: {indexed_rows:,}; feature groups: {indexed_groups:,}; benign groups: {benign_group_count:,}")

        say("Stage B: selecting a reproducible sample of COMPLETE BENIGN feature groups...")
        selected_ids, selected_groups_df, selected_group_rows = choose_benign_groups(
            sqlite_file, args.max_benign_train_rows, args.seed
        )
        say(f"Selected benign feature groups: {len(selected_ids):,}; rows: {selected_group_rows:,}")
        indices_file = out_dir / "dae_training_row_indices.npy"
        train_indices = map_selected_group_rows_and_verify_order(
            metadata_file, y_train, label_to_code, selected_ids,
            selected_group_rows, args.chunksize, indices_file
        )
        if not np.all(np.asarray(y_train[train_indices], dtype=np.int16) == 0):
            raise ValueError("Selected DAE training rows include non-BENIGN labels")
        selected_groups_df.to_csv(out_dir / "dae_training_group_ids.csv", index=False)
        say("Verified: every selected group is BENIGN and CSV row order matches y_train.npy.")
        say("These full groups must be excluded from later RF training to avoid DAE in-sample features.")

        # Select validation rows only for early stopping. Threshold calibration below
        # uses ALL benign validation rows, not this optional early-stopping subset.
        val_benign_indices = np.flatnonzero(np.asarray(y_val) == 0).astype(np.int64)
        if len(val_benign_indices) == 0:
            raise ValueError("No BENIGN rows exist in validation partition")
        val_early_indices = sample_indices(
            val_benign_indices, args.max_benign_validation_rows, args.seed + 1
        )
        X_fit = np.asarray(X_train[train_indices], dtype=np.float32)
        X_val_early = np.asarray(X_val[val_early_indices], dtype=np.float32)
        if not np.isfinite(X_fit).all() or not np.isfinite(X_val_early).all():
            raise ValueError("Non-finite values found in scaled DAE training or early-stopping arrays")
        say(f"Training matrix: {X_fit.shape}; early-stopping benign validation matrix: {X_val_early.shape}")

        say("Stage C: building and training the Deep Autoencoder...")
        inputs = tf.keras.Input(shape=(EXPECTED_FEATURES,), name="scaled_flow_features")
        x = tf.keras.layers.Dense(64, activation="relu", kernel_initializer="he_normal", name="encoder_dense_64")(inputs)
        x = tf.keras.layers.Dense(32, activation="relu", kernel_initializer="he_normal", name="encoder_dense_32")(x)
        latent = tf.keras.layers.Dense(16, activation="relu", kernel_initializer="he_normal", name="bottleneck_16")(x)
        x = tf.keras.layers.Dense(32, activation="relu", kernel_initializer="he_normal", name="decoder_dense_32")(latent)
        x = tf.keras.layers.Dense(64, activation="relu", kernel_initializer="he_normal", name="decoder_dense_64")(x)
        outputs = tf.keras.layers.Dense(EXPECTED_FEATURES, activation="linear", name="reconstruction_output")(x)
        model = tf.keras.Model(inputs=inputs, outputs=outputs, name="CICIDS2017_Deep_Autoencoder")
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate),
            loss="mse",
            metrics=[tf.keras.metrics.MeanAbsoluteError(name="mae")],
        )
        summary_lines: list[str] = []
        model.summary(print_fn=summary_lines.append)
        (out_dir / "dae_model_summary.txt").write_text("\n".join(summary_lines), encoding="utf-8")

        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=args.early_stopping_patience,
                restore_best_weights=True, min_delta=1e-6, verbose=1,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=args.reduce_lr_patience,
                min_lr=1e-6, verbose=1,
            ),
            tf.keras.callbacks.CSVLogger(str(out_dir / "dae_training_history.csv"), append=False),
            tf.keras.callbacks.TerminateOnNaN(),
        ]
        history = model.fit(
            X_fit, X_fit,
            validation_data=(X_val_early, X_val_early),
            epochs=args.epochs,
            batch_size=args.batch_size,
            shuffle=True,
            callbacks=callbacks,
            verbose=2,
        )
        model_path = out_dir / "deep_autoencoder.keras"
        model.save(model_path)
        say(f"DAE model saved: {model_path}")

        say("Stage D: calibrating thresholds on ALL BENIGN validation rows...")
        val_errors = score_reconstruction_errors(
            model, X_val, val_benign_indices, args.inference_batch_size,
            "BENIGN validation calibration",
        )
        np.save(out_dir / "validation_benign_row_indices.npy", val_benign_indices)
        np.save(out_dir / "validation_benign_reconstruction_errors.npy", val_errors)
        thresholds = {
            float(p): float(np.percentile(val_errors, p)) for p in percentiles
        }
        threshold_rows = []
        for percentile, threshold in thresholds.items():
            val_fpr = float(np.mean(val_errors > threshold))
            threshold_rows.append({
                "validation_benign_percentile": percentile,
                "threshold": threshold,
                "validation_benign_rows": int(len(val_errors)),
                "validation_benign_false_positives": int(np.sum(val_errors > threshold)),
                "validation_benign_false_positive_rate": val_fpr,
                "primary_threshold": bool(percentile == args.primary_percentile),
            })
        pd.DataFrame(threshold_rows).to_csv(out_dir / "dae_threshold_calibration.csv", index=False)
        with open(out_dir / "dae_thresholds.json", "w", encoding="utf-8") as f:
            json.dump({str(k): v for k, v in thresholds.items()}, f, indent=2)
        for p, t in thresholds.items():
            say(f"  {p:g}th percentile threshold: {t:.10g}; validation benign FPR={np.mean(val_errors > t):.4%}")

        say("Stage E: scoring the untouched test partition...")
        test_errors = score_reconstruction_errors(
            model, X_test, None, args.inference_batch_size, "Test"
        )
        np.save(out_dir / "test_reconstruction_errors.npy", test_errors)
        y_test_binary = (np.asarray(y_test, dtype=np.int16) != 0).astype(np.int8)
        try:
            from sklearn.metrics import roc_auc_score, average_precision_score
            roc_auc = float(roc_auc_score(y_test_binary, test_errors))
            average_precision = float(average_precision_score(y_test_binary, test_errors))
        except Exception as exc:
            say(f"WARNING: ROC-AUC/AP calculation unavailable: {exc}")
            roc_auc, average_precision = None, None

        binary_rows = []
        class_rows = []
        confusion_rows = []
        y_test_codes = np.asarray(y_test, dtype=np.int16)
        for percentile, threshold in thresholds.items():
            predicted_attack = test_errors > threshold
            tp = int(np.sum(predicted_attack & (y_test_binary == 1)))
            fp = int(np.sum(predicted_attack & (y_test_binary == 0)))
            tn = int(np.sum((~predicted_attack) & (y_test_binary == 0)))
            fn = int(np.sum((~predicted_attack) & (y_test_binary == 1)))
            precision = safe_divide(tp, tp + fp)
            recall = safe_divide(tp, tp + fn)
            specificity = safe_divide(tn, tn + fp)
            f1 = safe_divide(2 * precision * recall, precision + recall)
            accuracy = safe_divide(tp + tn, tp + tn + fp + fn)
            balanced_accuracy = (recall + specificity) / 2.0
            binary_rows.append({
                "threshold_percentile": percentile,
                "threshold": threshold,
                "test_rows": int(len(y_test_binary)),
                "accuracy": accuracy,
                "precision_attack": precision,
                "recall_attack": recall,
                "specificity_benign": specificity,
                "false_positive_rate_benign": 1.0 - specificity,
                "f1_attack": f1,
                "balanced_accuracy": balanced_accuracy,
                "roc_auc_score_reconstruction_error": roc_auc,
                "average_precision_reconstruction_error": average_precision,
                "TP": tp, "FP": fp, "TN": tn, "FN": fn,
                "primary_threshold": bool(percentile == args.primary_percentile),
            })
            confusion_rows.append({
                "threshold_percentile": percentile, "threshold": threshold,
                "TN": tn, "FP": fp, "FN": fn, "TP": tp,
            })
            for class_code, class_name in sorted(code_to_label.items()):
                mask = y_test_codes == class_code
                support = int(mask.sum())
                detected = int(np.sum(predicted_attack[mask]))
                rate = safe_divide(detected, support)
                class_rows.append({
                    "threshold_percentile": percentile,
                    "threshold": threshold,
                    "class_code": class_code,
                    "class_name": class_name,
                    "test_support": support,
                    "detected_as_anomaly": detected,
                    "detection_rate_or_benign_FPR": rate,
                    "metric_interpretation": "benign_false_positive_rate" if class_code == 0 else "attack_detection_rate",
                })

        pd.DataFrame(binary_rows).to_csv(out_dir / "dae_binary_test_metrics_by_threshold.csv", index=False)
        pd.DataFrame(class_rows).to_csv(out_dir / "dae_test_detection_rates_by_class.csv", index=False)
        pd.DataFrame(confusion_rows).to_csv(out_dir / "dae_test_confusion_matrices.csv", index=False)

        # Plot is optional; numerical reports remain authoritative.
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            hist_df = pd.read_csv(out_dir / "dae_training_history.csv")
            if {"loss", "val_loss"}.issubset(hist_df.columns):
                plt.figure(figsize=(8, 5))
                plt.plot(hist_df["loss"], label="Training loss")
                plt.plot(hist_df["val_loss"], label="Validation loss")
                plt.xlabel("Epoch")
                plt.ylabel("Mean squared error")
                plt.title("CICIDS2017 Deep Autoencoder Training History")
                plt.legend()
                plt.tight_layout()
                plt.savefig(out_dir / "dae_training_loss_curve.png", dpi=160)
                plt.close()
        except Exception as exc:
            say(f"WARNING: Training-curve plot not created: {exc}")

        best_epoch = int(np.argmin(history.history.get("val_loss", [np.inf])) + 1)
        actual_epochs = len(history.history.get("loss", []))
        primary_row = next(r for r in binary_rows if r["primary_threshold"])
        manifest = {
            "input_data_directory": str(data_dir),
            "training_metadata_file": str(metadata_file),
            "rows": {"train": int(len(X_train)), "validation": int(len(X_val)), "test": int(len(X_test))},
            "features": int(X_train.shape[1]),
            "classes": {str(k): v for k, v in sorted(code_to_label.items())},
            "seed": int(args.seed),
            "dae_training": {
                "training_rows_target": int(args.max_benign_train_rows),
                "training_rows_actual_whole_groups": int(len(train_indices)),
                "training_feature_groups": int(len(selected_ids)),
                "selected_only_benign": True,
                "selection_unit": "complete _feature_group_id groups",
                "exclude_dae_training_row_indices_from_later_rf_training": True,
                "validation_early_stopping_rows": int(len(val_early_indices)),
                "validation_threshold_calibration_rows": int(len(val_benign_indices)),
                "epochs_requested": int(args.epochs),
                "epochs_completed": int(actual_epochs),
                "best_validation_epoch": best_epoch,
                "batch_size": int(args.batch_size),
                "learning_rate_initial": float(args.learning_rate),
                "architecture": [67, 64, 32, 16, 32, 64, 67],
                "hidden_activation": "ReLU",
                "output_activation": "linear",
                "loss": "mean_squared_error",
            },
            "threshold_calibration": {
                "calibration_partition": "validation",
                "calibration_labels": "BENIGN only",
                "percentiles": thresholds,
                "primary_percentile": float(args.primary_percentile),
                "primary_threshold": float(thresholds[float(args.primary_percentile)]),
            },
            "test_evaluation": {
                "test_used_for_training_or_threshold_calibration": False,
                "binary_roc_auc": roc_auc,
                "binary_average_precision": average_precision,
                "primary_threshold_metrics": primary_row,
            },
            "files": {
                "model": "deep_autoencoder.keras",
                "training_history": "dae_training_history.csv",
                "dae_training_row_indices": "dae_training_row_indices.npy",
                "dae_training_groups": "dae_training_group_ids.csv",
                "threshold_calibration": "dae_threshold_calibration.csv",
                "binary_test_metrics": "dae_binary_test_metrics_by_threshold.csv",
                "per_class_detection": "dae_test_detection_rates_by_class.csv",
                "test_errors": "test_reconstruction_errors.npy",
                "validation_benign_errors": "validation_benign_reconstruction_errors.npy",
            },
            "versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "tensorflow": tf.__version__,
            },
            "elapsed_seconds": round(time.time() - start_time, 2),
        }
        with open(out_dir / "dae_run_manifest.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        say("DAE TRAINING AND CALIBRATION FINISHED")
        say(f"Epochs completed: {actual_epochs}; best validation epoch: {best_epoch}")
        say(f"Primary threshold ({args.primary_percentile:g}th percentile): {thresholds[float(args.primary_percentile)]:.10g}")
        say(f"Test binary ROC-AUC: {roc_auc}; Average precision: {average_precision}")
        say("Primary-threshold test metrics:")
        for key in ["accuracy", "precision_attack", "recall_attack", "specificity_benign", "f1_attack", "balanced_accuracy", "TP", "FP", "TN", "FN"]:
            say(f"  {key}: {primary_row[key]}")
        say(f"Outputs saved in: {out_dir}")
        say("IMPORTANT: Exclude every row in dae_training_row_indices.npy from later RF training.")
        say("The selected DAE training examples were sampled by complete feature groups.")
        say(f"Elapsed: {time.time() - start_time:.1f} seconds")
        return 0
    except Exception as exc:
        say(f"ERROR: {type(exc).__name__}: {exc}")
        say(traceback.format_exc())
        return 1
    finally:
        try:
            if sqlite_file.exists():
                sqlite_file.unlink()
        except Exception as cleanup_exc:
            say(f"WARNING: temporary SQLite cleanup failed: {cleanup_exc}")
        sys.stdout = original_stdout
        log_handle.close()


if __name__ == "__main__":
    raise SystemExit(main())
