"""End-to-end inference and artifact validation for YieldFusionAI."""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from .config import CFG
from .dataset_builder import (
    _align_scl,
    _read_satellite_file,
    _read_scl_file,
    _resolve_manifest_path,
    make_train_validation_calibration_test_split,
)
from .feature_engineering import construct_feature_tensor, summarize_phenology
from .model_yieldnet_st import (  # noqa: F401 - registers custom Keras objects
    TemporalAttention,
    heteroscedastic_gaussian_nll,
    mean_yield_absolute_error,
)
from .preprocessing import SCL_CLEAR_CLASSES, preprocess_satellite_stack
from .serialization import export_portable_baseline_artifacts, load_joblib_artifact
from .train import _baseline_feature_frame, _predict_yield_distribution


EXISTING_MODEL_ARTIFACTS = (
    "randomforest_baseline.joblib",
    "svr_baseline.joblib",
    "xgboost_baseline.joblib",
    "yieldnet_st.keras",
    "environmental_preprocessor.joblib",
    "satellite_feature_scaler.joblib",
    "target_scaler.joblib",
    "regional_calibrator.joblib",
    "conformal_interval_calibrator.joblib",
)


def load_all_existing_artifacts(models_dir=None):
    """Load all nine saved model, scaler, and calibrator artifacts."""
    models_dir = Path(models_dir or CFG.models_dir)
    artifacts = {}
    for filename in EXISTING_MODEL_ARTIFACTS:
        path = models_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing expected artifact: {path}")
        if path.suffix == ".keras":
            artifacts[filename] = tf.keras.models.load_model(path)
        else:
            artifacts[filename] = load_joblib_artifact(path)
    return artifacts


def preprocess_raw_manifest_rows(manifest_rows, manifest_dir, cfg=CFG):
    """Run raw-imagery preprocessing, spectral/texture engineering, and phenology."""
    manifest_dir = Path(manifest_dir)
    arrays = []
    phenology_rows = []
    quality_rows = []

    for row_number, row in manifest_rows.reset_index(drop=True).iterrows():
        if str(row["processing_level"]).upper() not in {"L2A", "S2MSI2A"}:
            raise ValueError(f"Row {row_number} is not Sentinel-2 L2A reflectance.")
        stack, embedded_scl, embedded_scale, acquisition_dates = _read_satellite_file(
            _resolve_manifest_path(row["satellite_path"], manifest_dir)
        )
        scl_path = row.get("scl_path")
        scl = embedded_scl
        if pd.notna(scl_path) and str(scl_path).strip():
            scl = _read_scl_file(_resolve_manifest_path(scl_path, manifest_dir))
        if scl is not None:
            scl = _align_scl(scl, stack.shape[0])
            clear_fraction = float(np.isin(scl, SCL_CLEAR_CLASSES).mean())
        else:
            clear_fraction = np.nan

        scale_value = row.get("reflectance_scale", np.nan)
        if pd.notna(scale_value):
            scale = float(scale_value)
        elif embedded_scale is not None:
            scale = embedded_scale
        else:
            scale = 10000.0 if np.issubdtype(stack.dtype, np.integer) else 1.0
        stack = stack.astype(np.float32) / scale
        stack = preprocess_satellite_stack(stack, cfg.time_steps, scl=scl)
        feature_tensor = construct_feature_tensor(stack)
        arrays.append(feature_tensor)
        phenology_rows.append(summarize_phenology(feature_tensor))
        quality_rows.append((int(stack.shape[0]), clear_fraction, acquisition_dates))

    metadata = manifest_rows.drop(columns=["satellite_path", "scl_path"], errors="ignore").copy()
    metadata = metadata.reset_index(drop=True)
    metadata["satellite_acquisition_count"] = [c for c, _, _ in quality_rows]
    metadata["satellite_clear_fraction"] = [f for _, f, _ in quality_rows]
    metadata = pd.concat([metadata, pd.DataFrame(phenology_rows)], axis=1)
    return np.stack(arrays).astype(np.float32), metadata


def run_end_to_end_inference(manifest_rows, manifest_dir, models_dir=None, cfg=CFG):
    """Execute raw imagery -> features -> scaling -> YieldNet-ST & baselines -> intervals."""
    artifacts = load_all_existing_artifacts(models_dir)
    X_raw, metadata = preprocess_raw_manifest_rows(manifest_rows, manifest_dir, cfg=cfg)

    sat_scaler = artifacts["satellite_feature_scaler.joblib"]
    env_proc = artifacts["environmental_preprocessor.joblib"]
    tgt_scaler = artifacts["target_scaler.joblib"]
    reg_cal = artifacts["regional_calibrator.joblib"]
    conf_cal = artifacts["conformal_interval_calibrator.joblib"]
    keras_model = artifacts["yieldnet_st.keras"]

    X_scaled = sat_scaler.transform(X_raw)
    env_features = env_proc.transform(metadata)
    raw_mean, pred_std = _predict_yield_distribution(
        keras_model, [X_scaled, env_features], tgt_scaler
    )
    regions = metadata["region"].astype(str).to_numpy()
    cal_mean = reg_cal.predict(raw_mean, regions)
    lower, upper = conf_cal.predict(cal_mean, pred_std)

    output = metadata[["sample_id", "region", "year"]].copy()
    if "yield_t_ha" in metadata:
        output["yield_actual_t_ha"] = metadata["yield_t_ha"].astype(float)
    output["yield_predicted_raw_t_ha"] = raw_mean.reshape(-1)
    output["yield_predicted_calibrated_t_ha"] = cal_mean.reshape(-1)
    output["yield_predictive_std_t_ha"] = pred_std.reshape(-1)
    output["yield_interval_lower_t_ha"] = lower.reshape(-1)
    output["yield_interval_upper_t_ha"] = upper.reshape(-1)

    baseline_frame, _, _, _ = _baseline_feature_frame(X_raw, metadata)
    for key, col in (
        ("randomforest_baseline.joblib", "yield_rf_t_ha"),
        ("svr_baseline.joblib", "yield_svr_t_ha"),
        ("xgboost_baseline.joblib", "yield_xgb_t_ha"),
    ):
        output[col] = np.asarray(artifacts[key].predict(baseline_frame)).reshape(-1)

    numeric_cols = [c for c in output.columns if c.startswith("yield_")]
    if not np.isfinite(output[numeric_cols].to_numpy()).all():
        raise ValueError("Inference produced non-finite predictions.")
    return output


def validate_phase1_migration(cfg=CFG, export_portable=False):
    """Verify all 9 artifacts, raw-to-prediction pipeline, and saved reports."""
    manifest = pd.read_csv(cfg.manifest_path)
    _, _, _, idx_test = make_train_validation_calibration_test_split(
        manifest, strategy="temporal", seed=cfg.random_seed
    )
    test_rows = manifest.iloc[idx_test].copy()
    preds = run_end_to_end_inference(test_rows, cfg.manifest_path.parent, cfg.models_dir, cfg=cfg)

    saved_nn = pd.read_csv(cfg.predictions_dir / "test_predictions.csv")
    saved_base = pd.read_csv(cfg.predictions_dir / "baseline_test_predictions.csv")

    report = {
        "artifacts_loaded": list(EXISTING_MODEL_ARTIFACTS),
        "test_samples": int(len(preds)),
        "all_finite": True,
        "yieldnet_raw_max_diff": float(
            np.max(np.abs(preds["yield_predicted_raw_t_ha"].to_numpy() - saved_nn["yield_predicted_raw_t_ha"].to_numpy()))
        ),
        "yieldnet_cal_max_diff": float(
            np.max(np.abs(preds["yield_predicted_calibrated_t_ha"].to_numpy() - saved_nn["yield_predicted_calibrated_t_ha"].to_numpy()))
        ),
        "yieldnet_std_max_diff": float(
            np.max(np.abs(preds["yield_predictive_std_t_ha"].to_numpy() - saved_nn["yield_predictive_std_t_ha"].to_numpy()))
        ),
        "yieldnet_interval_lower_max_diff": float(
            np.max(np.abs(preds["yield_interval_lower_t_ha"].to_numpy() - saved_nn["yield_interval_lower_t_ha"].to_numpy()))
        ),
        "yieldnet_interval_upper_max_diff": float(
            np.max(np.abs(preds["yield_interval_upper_t_ha"].to_numpy() - saved_nn["yield_interval_upper_t_ha"].to_numpy()))
        ),
        "rf_max_diff": float(
            np.max(np.abs(preds["yield_rf_t_ha"].to_numpy() - saved_base[saved_base["Model"] == "RandomForest"]["yield_predicted_t_ha"].to_numpy()))
        ),
        "svr_max_diff": float(
            np.max(np.abs(preds["yield_svr_t_ha"].to_numpy() - saved_base[saved_base["Model"] == "SVR"]["yield_predicted_t_ha"].to_numpy()))
        ),
        "xgb_max_diff": float(
            np.max(np.abs(preds["yield_xgb_t_ha"].to_numpy() - saved_base[saved_base["Model"] == "XGBoost"]["yield_predicted_t_ha"].to_numpy()))
        ),
    }

    if export_portable:
        portable_dir = cfg.models_dir.parent / "models_portable"
        exported = export_portable_baseline_artifacts(
            cfg.models_dir, portable_dir, random_state=cfg.random_seed
        )
        report["portable_exports"] = {k: str(v) for k, v in exported.items()}

    return report, preds


def main():
    parser = argparse.ArgumentParser(description="Validate YieldFusionAI inference pipeline")
    parser.add_argument(
        "--export-portable",
        action="store_true",
        help="Write separately named portable copies of baseline .joblib pipelines",
    )
    parser.add_argument(
        "--save-sample-predictions",
        type=Path,
        default=None,
        help="Optional CSV path to write end-to-end sample predictions",
    )
    args = parser.parse_args()
    report, preds = validate_phase1_migration(CFG, export_portable=args.export_portable)
    print(json.dumps(report, indent=2))
    if args.save_sample_predictions is not None:
        args.save_sample_predictions.parent.mkdir(parents=True, exist_ok=True)
        preds.to_csv(args.save_sample_predictions, index=False)


if __name__ == "__main__":
    main()
