#!/usr/bin/env python3
"""Run five-seed CICIDS2017 DAE/RF/hybrid experiments on a fixed group-aware split.

For each seed, sequentially runs the existing, tested Stage 10, Stage 11 and
Stage 12 scripts.  Seed 42 can reuse the already completed pilot run.  All
models use the same locked group-aware train/validation/test partitions and the
same integrity-corrected 67-feature arrays.  DAE-training rows are excluded
from RF training by the Stage 11/12 scripts.

This estimates run-to-run variability conditional on the fixed seed-42 outer
split; it does not estimate variability across independently sampled outer
train/test partitions.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

DEFAULT_SEEDS = [7, 21, 42, 77, 123]
VARIANTS = ["RF_67", "RF_67_plus_RE", "RF_67_plus_flag", "RF_67_plus_RE_plus_flag"]
METRICS = [
    "multiclass_accuracy", "multiclass_balanced_accuracy",
    "multiclass_macro_precision", "multiclass_macro_recall",
    "multiclass_macro_f1", "multiclass_weighted_f1",
    "binary_accuracy", "binary_balanced_accuracy",
    "binary_attack_precision", "binary_attack_recall",
    "binary_benign_specificity", "binary_benign_false_positive_rate",
    "binary_attack_f1", "binary_roc_auc", "binary_average_precision",
]


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def log(message: str, log_path: Path) -> None:
    print(message, flush=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(message + "\n")


def load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Required manifest not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        obj = json.load(handle)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return obj


def run_command(command: list[str], cwd: Path, log_path: Path, stage_label: str) -> None:
    log(f"\n[{stage_label}] Running: {' '.join(command)}", log_path)
    # Stream the child process output so the user sees progress and can tell
    # that a long TensorFlow/Random Forest run is still active.
    with subprocess.Popen(
        command, cwd=str(cwd), stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, encoding="utf-8",
        errors="replace", bufsize=1,
    ) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(line)
        code = proc.wait()
    if code != 0:
        raise RuntimeError(f"{stage_label} failed with exit code {code}. See {log_path}")


def verify_completed_seed(seed: int, dae_dir: Path, rf_dir: Path, hybrid_dir: Path) -> dict:
    dae = load_json(dae_dir / "dae_run_manifest.json")
    rf = load_json(rf_dir / "rf_run_manifest.json")
    hybrid = load_json(hybrid_dir / "hybrid_ablation_manifest.json")
    if int(dae.get("seed", -1)) != seed:
        raise ValueError(f"DAE manifest seed mismatch for seed {seed}: {dae.get('seed')}")
    if int(rf.get("rf_sample_seed", -1)) != seed:
        raise ValueError(f"RF sample seed mismatch for seed {seed}: {rf.get('rf_sample_seed')}")
    if int(rf.get("model_hyperparameters", {}).get("random_state", -1)) != seed:
        raise ValueError(f"RF model seed mismatch for seed {seed}")
    if int(dae.get("features", -1)) != 67 or int(rf.get("feature_count", -1)) != 67:
        raise ValueError(f"Feature count mismatch for seed {seed}; expected 67")
    if int(rf.get("rf_sample_rows", -1)) != 400000:
        raise ValueError(f"RF sample size mismatch for seed {seed}; expected 400000")
    # Stage 12 records this value as "dae_rf_training_index_overlap".
    # The earlier orchestrator mistakenly looked for "dae_training_index_overlap",
    # which is not a Stage 12 manifest key and caused a false failure (-1).
    # Independently recompute the overlap from the saved row-index arrays as well.
    import numpy as np

    dae_index_path = Path(hybrid.get("dae_training_indices", dae_dir / "dae_training_row_indices.npy"))
    rf_index_path = Path(hybrid.get("rf_training_sample_indices", rf_dir / "rf_training_sample_row_indices.npy"))
    if not dae_index_path.is_file():
        raise FileNotFoundError(f"DAE training-index file not found for seed {seed}: {dae_index_path}")
    if not rf_index_path.is_file():
        raise FileNotFoundError(f"RF training-index file not found for seed {seed}: {rf_index_path}")
    dae_indices = np.load(dae_index_path, mmap_mode="r", allow_pickle=False)
    rf_indices = np.load(rf_index_path, mmap_mode="r", allow_pickle=False)
    if dae_indices.ndim != 1 or rf_indices.ndim != 1:
        raise ValueError(f"Training-index arrays are not one-dimensional for seed {seed}")
    actual_overlap = int(np.intersect1d(dae_indices, rf_indices, assume_unique=True).size)
    reported_overlap = hybrid.get("dae_rf_training_index_overlap", hybrid.get("dae_training_index_overlap"))
    if reported_overlap is None:
        raise ValueError(f"Hybrid manifest has no DAE/RF overlap field for seed {seed}")
    if int(reported_overlap) != actual_overlap:
        raise ValueError(
            f"DAE/RF overlap manifest mismatch for seed {seed}: "
            f"manifest={reported_overlap}, recomputed={actual_overlap}"
        )
    if actual_overlap != 0:
        raise ValueError(f"DAE/RF training overlap is not zero for seed {seed}: {actual_overlap}")
    checks = hybrid.get("checks", {})
    required_true = [
        "same_rf_training_indices_all_variants",
        "dae_training_rows_excluded_from_rf_training",
        "same_validation_and_test_rows_all_variants",
        "threshold_from_benign_validation_only",
        "test_used_for_threshold_calibration",
    ]
    for name in required_true:
        expected = False if name == "test_used_for_threshold_calibration" else True
        if checks.get(name) is not expected:
            raise ValueError(f"Hybrid integrity check {name} failed for seed {seed}: {checks.get(name)}")
    if hybrid.get("selected_variant_by_validation_multiclass_macro_f1") not in VARIANTS:
        raise ValueError(f"Unknown validation-selected hybrid variant for seed {seed}")
    test_rows = hybrid.get("test_metrics", [])
    found = {r.get("variant") for r in test_rows}
    if found != set(VARIANTS):
        raise ValueError(f"Hybrid test metrics are incomplete for seed {seed}: {found}")
    return {"dae": dae, "rf": rf, "hybrid": hybrid}


def make_seed_commands(
    seed: int, root: Path, seed_root: Path, data_dir: Path,
    train_metadata: Path, dae_script: Path, rf_script: Path,
    hybrid_script: Path, rf_sample_size: int, trees: int, n_jobs: int,
) -> tuple[Path, Path, Path, list[tuple[str, list[str], Path]]]:
    dae_dir = seed_root / "dae"
    rf_dir = seed_root / "rf"
    hybrid_dir = seed_root / "hybrid"
    py = sys.executable
    dae_cmd = [
        py, "-u", str(dae_script), "--data-dir", str(data_dir),
        "--train-metadata-file", str(train_metadata), "--output-dir", str(dae_dir),
        "--max-benign-train-rows", "200000", "--max-benign-validation-rows", "100000",
        "--batch-size", "256", "--epochs", "50", "--learning-rate", "0.001",
        "--seed", str(seed), "--percentiles", "90", "95", "99",
        "--primary-percentile", "95", "--chunksize", "50000",
        "--early-stopping-patience", "8", "--reduce-lr-patience", "4",
    ]
    rf_cmd = [
        py, "-u", str(rf_script), "--data-dir", str(data_dir),
        "--dae-training-indices", str(dae_dir / "dae_training_row_indices.npy"),
        "--output-dir", str(rf_dir), "--sample-size", str(rf_sample_size),
        "--seed", str(seed), "--trees", str(trees), "--max-depth", "22",
        "--min-samples-leaf", "2", "--n-jobs", str(n_jobs),
    ]
    hybrid_cmd = [
        py, "-u", str(hybrid_script), "--data-dir", str(data_dir),
        "--dae-model", str(dae_dir / "deep_autoencoder.keras"),
        "--dae-training-indices", str(dae_dir / "dae_training_row_indices.npy"),
        "--dae-threshold-file", str(dae_dir / "dae_threshold_calibration.csv"),
        "--rf-training-sample-indices", str(rf_dir / "rf_training_sample_row_indices.npy"),
        # Use the balanced RF model for every ablation to keep class weighting
        # constant across seeds and feature variants. Stage 11 saves both models.
        "--baseline-rf-model", str(rf_dir / "random_forest_class_weight_balanced.joblib"),
        "--output-dir", str(hybrid_dir), "--threshold-percentile", "95",
        "--n-jobs", str(n_jobs),
    ]
    return dae_dir, rf_dir, hybrid_dir, [
        ("Stage 10 DAE training and calibration", dae_cmd, dae_dir / "dae_run_manifest.json"),
        ("Stage 11 RF sampling and class-weight comparison", rf_cmd, rf_dir / "rf_run_manifest.json"),
        ("Stage 12 four-way hybrid ablation", hybrid_cmd, hybrid_dir / "hybrid_ablation_manifest.json"),
    ]


def collect_results(seed_records: list[dict], out: Path, log_path: Path) -> None:
    all_rows: list[dict] = []
    dae_rows: list[dict] = []
    mcnemar_rows: list[dict] = []
    selected_rows: list[dict] = []
    for record in seed_records:
        seed = int(record["seed"])
        dae = record["manifests"]["dae"]
        hybrid = record["manifests"]["hybrid"]
        primary = dae.get("test_evaluation", {}).get("primary_threshold_metrics", {})
        threshold = dae.get("threshold_calibration", {}).get("primary_threshold")
        dae_rows.append({
            "seed": seed,
            "threshold_percentile": dae.get("threshold_calibration", {}).get("primary_percentile"),
            "threshold": threshold,
            "epochs_completed": dae.get("dae_training", {}).get("epochs_completed"),
            "best_validation_epoch": dae.get("dae_training", {}).get("best_validation_epoch"),
            "test_accuracy": primary.get("accuracy"),
            "test_attack_precision": primary.get("precision_attack"),
            "test_attack_recall": primary.get("recall_attack"),
            "test_benign_specificity": primary.get("specificity_benign"),
            "test_attack_f1": primary.get("f1_attack"),
            "test_balanced_accuracy": primary.get("balanced_accuracy"),
            "test_roc_auc": dae.get("test_evaluation", {}).get("binary_roc_auc"),
            "test_average_precision": dae.get("test_evaluation", {}).get("binary_average_precision"),
        })
        val_by_variant = {r["variant"]: r for r in hybrid.get("validation_metrics", [])}
        test_by_variant = {r["variant"]: r for r in hybrid.get("test_metrics", [])}
        selected_variant = hybrid["selected_variant_by_validation_multiclass_macro_f1"]
        selected_val = val_by_variant[selected_variant]
        selected_test = test_by_variant[selected_variant]
        selected_rows.append({
            "seed": seed,
            "selected_variant_by_validation_macro_f1": selected_variant,
            "validation_macro_f1": selected_val.get("multiclass_macro_f1"),
            "test_macro_f1_of_validation_selected_variant": selected_test.get("multiclass_macro_f1"),
            "test_accuracy_of_validation_selected_variant": selected_test.get("multiclass_accuracy"),
            "test_weighted_f1_of_validation_selected_variant": selected_test.get("multiclass_weighted_f1"),
        })
        for variant in VARIANTS:
            row = {"seed": seed, "variant": variant}
            row["validation_macro_f1"] = val_by_variant[variant].get("multiclass_macro_f1")
            row.update({f"test_{k}": v for k, v in test_by_variant[variant].items() if k != "variant"})
            all_rows.append(row)
        mc_path = Path(record["hybrid_dir"]) / "hybrid_ablation_mcnemar_exact.csv"
        if mc_path.exists():
            import pandas as pd
            mc = pd.read_csv(mc_path)
            mc.insert(0, "seed", seed)
            mcnemar_rows.extend(mc.to_dict(orient="records"))

    import pandas as pd
    all_df = pd.DataFrame(all_rows)
    dae_df = pd.DataFrame(dae_rows)
    selected_df = pd.DataFrame(selected_rows)
    all_df.to_csv(out / "repeated_seed_ablation_metrics_by_seed.csv", index=False)
    dae_df.to_csv(out / "repeated_seed_dae_metrics_by_seed.csv", index=False)
    selected_df.to_csv(out / "repeated_seed_validation_selected_variant.csv", index=False)
    if mcnemar_rows:
        pd.DataFrame(mcnemar_rows).to_csv(out / "repeated_seed_mcnemar_by_seed.csv", index=False)

    summary_rows = []
    metric_fields = [f"test_{m}" for m in METRICS]
    for variant, group in all_df.groupby("variant", sort=False):
        row = {"variant": variant, "n_seeds": int(group["seed"].nunique())}
        for metric in metric_fields:
            if metric not in group:
                continue
            vals = pd.to_numeric(group[metric], errors="coerce").dropna().to_numpy(dtype=float)
            row[f"{metric}_mean"] = float(vals.mean()) if len(vals) else None
            row[f"{metric}_sd"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        summary_rows.append(row)
    pd.DataFrame(summary_rows).to_csv(out / "repeated_seed_ablation_mean_sd.csv", index=False)

    dae_summary = {}
    for column in [c for c in dae_df.columns if c not in {"seed", "threshold_percentile"}]:
        vals = pd.to_numeric(dae_df[column], errors="coerce").dropna().to_numpy(dtype=float)
        if len(vals):
            dae_summary[column] = {
                "mean": float(vals.mean()),
                "sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            }
    write_json(out / "repeated_seed_dae_mean_sd.json", dae_summary)
    log(f"Saved repeated-seed summaries for {len(seed_records)} seeds.", log_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the five-seed DAE/RF/hybrid CICIDS2017 experiment")
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--data-dir", default="dataset/preprocessed_scaled_seed42_integrity_corrected")
    parser.add_argument("--train-metadata-file", default="dataset/materialized_group_splits_seed42/train.csv")
    parser.add_argument("--dae-script", default="scripts/10_cicids2017_deep_autoencoder_train_calibrate.py")
    parser.add_argument("--rf-script", default="scripts/11_cicids2017_random_forest_baseline.py")
    parser.add_argument("--hybrid-script", default="scripts/12_cicids2017_hybrid_ablation.py")
    parser.add_argument("--output-dir", default="models/repeated_seed_evaluation_5seeds")
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--rf-sample-size", type=int, default=400000)
    parser.add_argument("--trees", type=int, default=100)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--no-reuse-seed42-existing", action="store_false", dest="reuse_seed42_existing", default=True,
                        help="Do not reuse the completed seed-42 pilot; train seed 42 again in the output folder")
    parser.add_argument("--plan-only", action="store_true", help="Print planned runs without executing them")
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    data_dir = (root / args.data_dir).resolve()
    train_metadata = (root / args.train_metadata_file).resolve()
    dae_script = (root / args.dae_script).resolve()
    rf_script = (root / args.rf_script).resolve()
    hybrid_script = (root / args.hybrid_script).resolve()
    out = (root / args.output_dir).resolve()
    if len(set(args.seeds)) != len(args.seeds) or not args.seeds:
        parser.error("--seeds must contain unique integer values")
    if args.rf_sample_size <= 0 or args.trees <= 0 or args.n_jobs <= 0:
        parser.error("RF sample size, trees and n_jobs must be positive")
    for item, label in [(data_dir, "preprocessed data directory"), (train_metadata, "training metadata CSV"),
                        (dae_script, "Stage 10 script"), (rf_script, "Stage 11 script"), (hybrid_script, "Stage 12 script")]:
        if not item.exists():
            raise FileNotFoundError(f"Required {label} not found: {item}")
    if not all((data_dir / name).is_file() for name in ["X_train_scaled.npy", "y_train.npy", "X_validation_scaled.npy", "y_validation.npy", "X_test_scaled.npy", "y_test.npy"]):
        raise FileNotFoundError("One or more corrected 67-feature NumPy arrays are missing from --data-dir")

    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "repeated_seed_orchestration_log.txt"
    if log_path.exists():
        log_path.unlink()
    log("CICIDS2017 FIVE-SEED DAE/RF/HYBRID EXPERIMENT", log_path)
    log(f"Project root: {root}", log_path)
    log(f"Seeds: {args.seeds}; fixed outer split: seed-42 group-aware 70:15:15", log_path)
    log("Per seed: train DAE -> train RF baselines -> run four-way hybrid ablation.", log_path)
    log("All variants use class_weight=balanced; DAE training rows are excluded from RF training.", log_path)
    log("Seed 42 is reused from the already completed pilot when its three manifests are present.", log_path)
    if args.plan_only:
        for seed in args.seeds:
            if seed == 42 and args.reuse_seed42_existing:
                log("PLAN seed 42: reuse existing pilot models/dae_seed42_group_safe, models/rf_seed42_baseline, models/hybrid_seed42_ablation", log_path)
            else:
                log(f"PLAN seed {seed}: create {out / f'seed_{seed}' / 'dae'}, 'rf', and 'hybrid' outputs", log_path)
        log("PLAN ONLY: no model training was started.", log_path)
        return 0

    records = []
    run_started = time.time()
    for index, seed in enumerate(args.seeds, start=1):
        log(f"\n========== SEED {seed} ({index}/{len(args.seeds)}) ==========", log_path)
        if seed == 42 and args.reuse_seed42_existing:
            dae_dir = root / "models/dae_seed42_group_safe"
            rf_dir = root / "models/rf_seed42_baseline"
            hybrid_dir = root / "models/hybrid_seed42_ablation"
            if all((p / m).is_file() for p, m in [
                (dae_dir, "dae_run_manifest.json"),
                (rf_dir, "rf_run_manifest.json"),
                (hybrid_dir, "hybrid_ablation_manifest.json"),
            ]):
                log("Reusing completed seed-42 pilot outputs.", log_path)
            else:
                raise FileNotFoundError("Seed-42 reuse requested, but one or more pilot manifests are missing. Use --seeds 7 21 77 123 or restore the seed-42 outputs.")
        else:
            seed_root = out / f"seed_{seed}"
            dae_dir, rf_dir, hybrid_dir, stages = make_seed_commands(
                seed, root, seed_root, data_dir, train_metadata, dae_script,
                rf_script, hybrid_script, args.rf_sample_size, args.trees, args.n_jobs,
            )
            for stage_label, command, manifest_path in stages:
                if manifest_path.is_file():
                    log(f"Skipping completed {stage_label}; found {manifest_path}", log_path)
                    continue
                # Never overwrite an incomplete stage directory. This guards
                # against mixing artifacts from different seeds or failed runs.
                stage_out_dir = manifest_path.parent
                if stage_out_dir.exists() and any(stage_out_dir.iterdir()):
                    raise FileExistsError(
                        f"Incomplete non-empty output folder for {stage_label}: {stage_out_dir}. "
                        "Move it aside or choose a new --output-dir before retrying."
                    )
                run_command(command, root, log_path, f"Seed {seed} / {stage_label}")
                if not manifest_path.is_file():
                    raise RuntimeError(f"{stage_label} ended without producing expected manifest: {manifest_path}")
        manifests = verify_completed_seed(seed, dae_dir, rf_dir, hybrid_dir)
        records.append({"seed": seed, "dae_dir": str(dae_dir), "rf_dir": str(rf_dir), "hybrid_dir": str(hybrid_dir), "manifests": manifests})
        log(f"Seed {seed} verified. Validation-selected variant: {manifests['hybrid']['selected_variant_by_validation_multiclass_macro_f1']}", log_path)

    collect_results(records, out, log_path)
    run_manifest = {
        "seeds": args.seeds,
        "completed_seeds": [r["seed"] for r in records],
        "fixed_outer_split": "seed-42 group-aware 70:15:15; same validation and test rows for all repeats",
        "features": 67,
        "dae_training_rows_target": 200000,
        "rf_sample_rows": args.rf_sample_size,
        "rf_trees": args.trees,
        "rf_n_jobs": args.n_jobs,
        "class_weight_for_ablation": "balanced",
        "ablation_variants": VARIANTS,
        "seed_outputs": [{"seed": r["seed"], "dae_dir": r["dae_dir"], "rf_dir": r["rf_dir"], "hybrid_dir": r["hybrid_dir"]} for r in records],
        "interpretation_note": "Mean±SD across seeds describes model/sampling variability conditional on the fixed outer split; it is not a confidence interval over independently sampled datasets.",
        "elapsed_seconds": round(time.time() - run_started, 2),
        "python": platform.python_version(),
    }
    write_json(out / "repeated_seed_experiment_manifest.json", run_manifest)
    log(f"ALL REQUESTED SEEDS FINISHED in {run_manifest['elapsed_seconds']:.1f}s", log_path)
    log(f"Summary: {out / 'repeated_seed_ablation_mean_sd.csv'}", log_path)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"FATAL: {type(exc).__name__}: {exc}", flush=True)
        traceback.print_exc()
        raise SystemExit(1)
