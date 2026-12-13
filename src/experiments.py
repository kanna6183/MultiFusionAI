"""Systematic research experiments for Phases 2, 3, 4, and 5 of YieldFusionAI."""

from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import argparse
import gc
import json
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectKBest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from .calibration import ConformalIntervalCalibrator, RegionalCalibrator
from .config import CFG, Config
from .dataset_builder import (
    ENVIRONMENT_PREFIXES,
    EnvironmentalFeatureProcessor,
    load_or_create_dataset,
    make_kfold_indices,
    make_train_validation_calibration_split,
    make_train_validation_calibration_test_split,
)
from .evaluate import (
    clustered_bootstrap_metrics,
    evaluation_split_id,
    interval_metrics,
    plot_actual_vs_pred,
    plot_metric_bars,
    plot_prediction_intervals,
    regression_metrics,
    save_metrics,
)
from .feature_engineering import FeatureStandardizer, MutualInfoScoreFunc
from .fusion_models import (
    build_gated_prithvi_fusion_net,
    build_yieldnet_st_with_prithvi,
    extract_s2_temporal_summary,
    extract_spatial_invariant_satellite_features,
    fit_transform_prithvi_pca,
    fit_transform_prithvi_sequence,
)
from .model_yieldnet_st import build_yieldnet_st
from .preharvest import (
    PUNJAB_RICE_HORIZONS,
    build_preharvest_dataset,
    fetch_or_load_daily_weather,
)
from .prithvi_eo import PRITHVI_DEFAULT_REPO_ID, load_or_extract_prithvi_embeddings
from .spatial_eval import (
    assign_geographic_blocks,
    make_geographic_block_folds,
    make_lodo_splits,
    subgroup_bias_and_error,
    summarize_oof_predictions,
)
from .train import (
    _baseline_cv_splits,
    _baseline_feature_frame,
    _baseline_pipeline,
    _baseline_preprocessor,
    _predict_yield_distribution,
    _scale_targets,
    set_seed,
)
from .visualization import create_region_prediction_visualization


def _env_feature_frame(metadata, include_prefixes=("weather_", "soil_", "crop_")):
    cols = [
        c
        for c in metadata.columns
        if c.startswith(include_prefixes) and pd.api.types.is_numeric_dtype(metadata[c])
    ]
    return metadata[cols].reset_index(drop=True), cols


def _fit_predict_xgb_tabular(X_df, y, train_idx, test_idx, seed=42, max_depth=3, n_estimators=120):
    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            (
                "xgb",
                XGBRegressor(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    learning_rate=0.03,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_alpha=0.5,
                    reg_lambda=2.0,
                    random_state=int(seed),
                    objective="reg:squarederror",
                    n_jobs=2,
                    tree_method="hist",
                    verbosity=0,
                ),
            ),
        ]
    )
    pipe.fit(X_df.iloc[train_idx], y[train_idx].reshape(-1))
    return pipe.predict(X_df.iloc[test_idx]).reshape(-1), pipe


def _fit_predict_ridge_tabular(X_df, y, train_idx, test_idx):
    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            ("ridge", RidgeCV(alphas=np.logspace(-2, 4, 30))),
        ]
    )
    pipe.fit(X_df.iloc[train_idx], y[train_idx].reshape(-1))
    return pipe.predict(X_df.iloc[test_idx]).reshape(-1), pipe


def _fit_predict_baseline_4x4(
    X_raw, meta, y, train_idx, test_idx, strategy="temporal", seed=42, search_iter=4, tune=True
):
    frame, sat_names, num_env, cat_env = _baseline_feature_frame(X_raw, meta)
    preproc = _baseline_preprocessor(sat_names, num_env, cat_env)
    estimator = XGBRegressor(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.02,
        subsample=0.7,
        colsample_bytree=0.7,
        random_state=int(seed),
        objective="reg:squarederror",
        n_jobs=2,
        tree_method="hist",
        verbosity=0,
    )
    pipe = _baseline_pipeline(
        preproc,
        estimator,
        selected_features=min(48, frame.shape[1]),
        random_state=int(seed),
    )
    if not tune:
        pipe.fit(frame.iloc[train_idx], y[train_idx].reshape(-1))
        return pipe.predict(frame.iloc[test_idx]).reshape(-1)
    cv_splits = _baseline_cv_splits(meta, train_idx, strategy, 3)
    search = RandomizedSearchCV(
        pipe,
        param_distributions={
            "estimator__n_estimators": [100, 200],
            "estimator__max_depth": [2, 3, 5],
            "estimator__learning_rate": [0.02, 0.05, 0.1],
            "estimator__subsample": [0.7, 0.85, 1.0],
            "estimator__colsample_bytree": [0.7, 0.85, 1.0],
        },
        n_iter=search_iter,
        scoring="neg_mean_absolute_error",
        cv=cv_splits,
        random_state=int(seed),
        n_jobs=1,
        refit=True,
    )
    search.fit(frame.iloc[train_idx], y[train_idx].reshape(-1))
    return search.best_estimator_.predict(frame.iloc[test_idx]).reshape(-1)


def _fit_predict_rf_4x4(
    X_raw, meta, y, train_idx, test_idx, strategy="temporal", seed=42, search_iter=4, tune=True
):
    frame, sat_names, num_env, cat_env = _baseline_feature_frame(X_raw, meta)
    preproc = _baseline_preprocessor(sat_names, num_env, cat_env)
    estimator = RandomForestRegressor(
        n_estimators=200,
        max_depth=8,
        max_features=0.75,
        random_state=int(seed),
        n_jobs=2,
    )
    pipe = _baseline_pipeline(
        preproc,
        estimator,
        selected_features=min(48, frame.shape[1]),
        random_state=int(seed),
    )
    if not tune:
        pipe.fit(frame.iloc[train_idx], y[train_idx].reshape(-1))
        return pipe.predict(frame.iloc[test_idx]).reshape(-1)
    cv_splits = _baseline_cv_splits(meta, train_idx, strategy, 3)
    search = RandomizedSearchCV(
        pipe,
        param_distributions={
            "estimator__n_estimators": [100, 200, 300],
            "estimator__max_depth": [None, 8, 12],
            "estimator__min_samples_leaf": [1, 2, 4],
            "estimator__max_features": ["sqrt", 0.5, 0.75],
        },
        n_iter=search_iter,
        scoring="neg_mean_absolute_error",
        cv=cv_splits,
        random_state=int(seed),
        n_jobs=1,
        refit=True,
    )
    search.fit(frame.iloc[train_idx], y[train_idx].reshape(-1))
    return search.best_estimator_.predict(frame.iloc[test_idx]).reshape(-1)


def _fit_predict_neural(
    kind,
    X_raw,
    meta,
    y,
    train_idx,
    val_idx,
    cal_idx,
    test_idx,
    prithvi_emb=None,
    epochs=80,
    seed=42,
    coverage=0.90,
    return_model=False,
):
    """Train YieldNet-ST, YieldNet-ST+Prithvi, or PrithviYieldFusionNet with zero leakage."""
    set_seed(seed)
    tf.keras.backend.clear_session()

    sat_scaler = FeatureStandardizer().fit(X_raw, train_idx)
    X_s = sat_scaler.transform(X_raw)
    env_proc = EnvironmentalFeatureProcessor(max_features=12, random_seed=seed).fit(
        meta.iloc[train_idx], labels=y[train_idx]
    )
    env = env_proc.transform(meta)
    y_tr, y_va, _, tgt_scaler = _scale_targets(y, train_idx, val_idx, test_idx)

    if kind == "yieldnet_st":
        model = build_yieldnet_st(
            X_s.shape[1:],
            dropout=0.30,
            l2_weight=1e-4,
            learning_rate=1e-3,
            environmental_dim=env.shape[1],
            temporal_encoder="bilstm",
            uncertainty=True,
        )
        tr_in = [X_s[train_idx], env[train_idx]]
        va_in = [X_s[val_idx], env[val_idx]]
        ca_in = [X_s[cal_idx], env[cal_idx]]
        te_in = [X_s[test_idx], env[test_idx]]
    elif kind == "yieldnet_st_prithvi":
        p_pca, _ = fit_transform_prithvi_pca(
            prithvi_emb["pooled_embeddings"], train_idx, n_components=12, seed=seed
        )
        model = build_yieldnet_st_with_prithvi(
            X_s.shape[1:],
            environmental_dim=env.shape[1],
            prithvi_dim=p_pca.shape[1],
            dropout=0.35,
            l2_weight=5e-4,
            learning_rate=1.5e-3,
            uncertainty=True,
        )
        tr_in = [X_s[train_idx], env[train_idx], p_pca[train_idx]]
        va_in = [X_s[val_idx], env[val_idx], p_pca[val_idx]]
        ca_in = [X_s[cal_idx], env[cal_idx], p_pca[cal_idx]]
        te_in = [X_s[test_idx], env[test_idx], p_pca[test_idx]]
    elif kind == "prithvi_fusion_net":
        X_sum = extract_s2_temporal_summary(X_s)
        p_seq, _ = fit_transform_prithvi_sequence(
            prithvi_emb["temporal_embeddings"], train_idx, n_components=12, seed=seed
        )
        model = build_gated_prithvi_fusion_net(
            X_sum.shape[1:],
            environmental_dim=env.shape[1],
            prithvi_seq_shape=p_seq.shape[1:],
            dropout=0.35,
            l2_weight=1e-3,
            learning_rate=1.5e-3,
            uncertainty=True,
        )
        tr_in = [X_sum[train_idx], env[train_idx], p_seq[train_idx]]
        va_in = [X_sum[val_idx], env[val_idx], p_seq[val_idx]]
        ca_in = [X_sum[cal_idx], env[cal_idx], p_seq[cal_idx]]
        te_in = [X_sum[test_idx], env[test_idx], p_seq[test_idx]]
    else:
        raise ValueError(f"Unknown neural kind: {kind}")

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=7, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", patience=4, factor=0.5
        ),
    ]
    model.fit(
        tr_in,
        y_tr,
        validation_data=(va_in, y_va),
        epochs=epochs,
        batch_size=16,
        callbacks=callbacks,
        verbose=0,
    )

    val_pred, _ = _predict_yield_distribution(model, va_in, tgt_scaler)
    cal_pred, cal_std = _predict_yield_distribution(model, ca_in, tgt_scaler)
    test_pred, test_std = _predict_yield_distribution(model, te_in, tgt_scaler)

    reg_cal = RegionalCalibrator().fit(val_pred, y[val_idx], meta.iloc[val_idx]["region"].to_numpy())
    test_reg_cal = reg_cal.predict(test_pred, meta.iloc[test_idx]["region"].to_numpy()).reshape(-1)

    conf = ConformalIntervalCalibrator(coverage=coverage).fit(
        y[cal_idx], cal_pred.reshape(-1), cal_std.reshape(-1)
    )
    lo, hi = conf.predict(test_pred.reshape(-1), test_std.reshape(-1))
    result = {
        "raw": test_pred.reshape(-1),
        "reg_cal": test_reg_cal,
        "std": test_std.reshape(-1),
        "lower": lo,
        "upper": hi,
        "model": model if return_model else None,
    }
    if not return_model:
        del model
        tf.keras.backend.clear_session()
    del X_s, tr_in, va_in, ca_in, te_in
    gc.collect()
    return result


def _evaluate_model_table_with_ci(meta_test, y_test, predictions_by_model, seed=42):
    rows = []
    boot_frames = []
    groups = meta_test["region"].astype(str).to_numpy()
    for name, payload in predictions_by_model.items():
        pred = np.asarray(payload["pred"], dtype=float).reshape(-1)
        lower = payload.get("lower")
        upper = payload.get("upper")
        m = regression_metrics(y_test, pred)
        m["MeanBias"] = float(np.mean(pred - y_test.reshape(-1)))
        if lower is not None and upper is not None:
            m.update(interval_metrics(y_test, lower, upper))
        boot = clustered_bootstrap_metrics(
            y_test, pred, groups=groups, lower=lower, upper=upper, n_resamples=500, seed=seed
        )
        boot["Model"] = name
        boot_frames.append(boot)
        ci = {
            f"{r['Metric']}_CI_Lower": float(r["CI_Lower"])
            for _, r in boot.iterrows()
        }
        ci.update(
            {
                f"{r['Metric']}_CI_Upper": float(r["CI_Upper"])
                for _, r in boot.iterrows()
            }
        )
        rows.append({"Model": name, "Samples": int(len(y_test)), **m, **ci})
    return pd.DataFrame(rows), pd.concat(boot_frames, ignore_index=True)


def run_phase2_prithvi_comparison(cfg=CFG, out_dir=None, epochs=100):
    """Phase 2: Fair comparison of Configs A, B, C, D, E on identical temporal & spatial splits."""
    out_dir = Path(out_dir or (cfg.project_root / "outputs" / "runs" / "phase2_prithvi"))
    (out_dir / "metrics").mkdir(parents=True, exist_ok=True)
    (out_dir / "plots").mkdir(parents=True, exist_ok=True)
    (out_dir / "predictions").mkdir(parents=True, exist_ok=True)
    (out_dir / "models").mkdir(parents=True, exist_ok=True)

    X_raw, y, meta = load_or_create_dataset(cfg)
    manifest_df = pd.read_csv(cfg.manifest_path)
    prithvi = load_or_extract_prithvi_embeddings(
        manifest_df, cfg.manifest_path.parent, cache_tag="season_end", cfg=cfg
    )
    save_metrics(prithvi["metadata"], out_dir / "metrics" / "prithvi_checkpoint_info.json")

    # 1) Exact same temporal holdout as outputs/runs/final/ (2017-2019 train, 2020 val, 2021 cal, 2022 test)
    idx_train, idx_val, idx_cal, idx_test = make_train_validation_calibration_test_split(
        meta, strategy="temporal", seed=cfg.random_seed
    )
    split_id = evaluation_split_id(meta.iloc[idx_test].reset_index(drop=True), y[idx_test], "temporal")

    # Config A: Existing XGBoost (4x4 S2 + Env + MI)
    pred_a_xgb = _fit_predict_baseline_4x4(
        X_raw, meta, y, idx_train, idx_test, strategy="temporal", seed=cfg.random_seed
    )
    # Config B: Existing YieldNet-ST
    res_b = _fit_predict_neural(
        "yieldnet_st", X_raw, meta, y, idx_train, idx_val, idx_cal, idx_test, epochs=epochs, seed=cfg.random_seed
    )
    # Config C: Prithvi-EO + Env + XGBoost (PCA fit on train only) and RidgeCV
    env_df, _ = _env_feature_frame(meta, ("weather_", "soil_", "crop_"))
    p_pca_tr, _ = fit_transform_prithvi_pca(
        prithvi["pooled_embeddings"], idx_train, n_components=16, seed=cfg.random_seed
    )
    p_cols = [f"prithvi_pca_{i+1}" for i in range(p_pca_tr.shape[1])]
    prithvi_env_df = pd.concat([pd.DataFrame(p_pca_tr, columns=p_cols), env_df], axis=1)
    pred_c_xgb, _ = _fit_predict_xgb_tabular(
        prithvi_env_df, y, idx_train, idx_test, seed=cfg.random_seed
    )
    pred_c_ridge, _ = _fit_predict_ridge_tabular(prithvi_env_df, y, idx_train, idx_test)

    # Config D: YieldNet-ST + Prithvi-EO + Env
    res_d = _fit_predict_neural(
        "yieldnet_st_prithvi",
        X_raw,
        meta,
        y,
        idx_train,
        idx_val,
        idx_cal,
        idx_test,
        prithvi_emb=prithvi,
        epochs=epochs,
        seed=cfg.random_seed,
    )
    # Config E: PrithviYieldFusionNet (Gated spatiotemporal fusion)
    res_e = _fit_predict_neural(
        "prithvi_fusion_net",
        X_raw,
        meta,
        y,
        idx_train,
        idx_val,
        idx_cal,
        idx_test,
        prithvi_emb=prithvi,
        epochs=epochs,
        seed=cfg.random_seed,
        return_model=True,
    )
    res_e["model"].save(out_dir / "models" / "prithvi_yield_fusion_net.keras")
    del res_e["model"]
    tf.keras.backend.clear_session()
    gc.collect()

    temporal_preds = {
        "A_XGBoost_Baseline": {"pred": pred_a_xgb},
        "B_YieldNet_ST_Raw": {"pred": res_b["raw"], "lower": res_b["lower"], "upper": res_b["upper"]},
        "C_Prithvi_Env_XGBoost": {"pred": pred_c_xgb},
        "C2_Prithvi_Env_Ridge": {"pred": pred_c_ridge},
        "D_YieldNet_ST_Prithvi": {"pred": res_d["raw"], "lower": res_d["lower"], "upper": res_d["upper"]},
        "E_PrithviYieldFusionNet": {"pred": res_e["raw"], "lower": res_e["lower"], "upper": res_e["upper"]},
    }
    comp_df, boot_df = _evaluate_model_table_with_ci(
        meta.iloc[idx_test].reset_index(drop=True), y[idx_test], temporal_preds, seed=cfg.random_seed
    )
    comp_df["split_id"] = split_id
    comp_df.to_csv(out_dir / "metrics" / "temporal_holdout_comparison.csv", index=False)
    boot_df.to_csv(out_dir / "metrics" / "temporal_bootstrap_ci.csv", index=False)

    pred_save = meta.iloc[idx_test][["sample_id", "region", "year"]].reset_index(drop=True)
    pred_save["yield_actual_t_ha"] = y[idx_test].reshape(-1)
    for k, v in temporal_preds.items():
        pred_save[k] = v["pred"]
    pred_save.to_csv(out_dir / "predictions" / "temporal_test_predictions.csv", index=False)

    plot_metric_bars(comp_df, out_dir / "plots" / "phase2_temporal_rmse.png", "RMSE")
    plot_actual_vs_pred(
        y[idx_test].reshape(-1),
        res_e["raw"],
        out_dir / "plots" / "phase2_fusion_actual_vs_pred.png",
    )
    plot_prediction_intervals(
        y[idx_test],
        res_e["raw"],
        res_e["lower"],
        res_e["upper"],
        out_dir / "plots" / "phase2_fusion_intervals.png",
    )

    # 2) Identical 5-fold Spatial CV comparison across A, B, C, D, E
    folds = make_kfold_indices(meta, n_splits=5, seed=cfg.random_seed, strategy="spatial")
    oof = {
        "A_XGBoost_Baseline": np.zeros(len(y)),
        "B_YieldNet_ST_Raw": np.zeros(len(y)),
        "C_Prithvi_Env_XGBoost": np.zeros(len(y)),
        "C2_Prithvi_Env_Ridge": np.zeros(len(y)),
        "D_YieldNet_ST_Prithvi": np.zeros(len(y)),
        "E_PrithviYieldFusionNet": np.zeros(len(y)),
    }
    fold_rows = []
    for fold_id, (outer_train, test_idx) in enumerate(folds, start=1):
        print(f"[Phase 2] Spatial CV fold {fold_id}/{len(folds)}...", flush=True)
        inner_meta = meta.iloc[outer_train].reset_index(drop=True)
        tr_l, va_l, ca_l = make_train_validation_calibration_split(
            inner_meta, strategy="spatial", seed=cfg.random_seed + fold_id
        )
        tr_idx, va_idx, ca_idx = outer_train[tr_l], outer_train[va_l], outer_train[ca_l]

        pa = _fit_predict_baseline_4x4(
            X_raw, meta, y, outer_train, test_idx, strategy="spatial", seed=cfg.random_seed, tune=False
        )
        rb = _fit_predict_neural(
            "yieldnet_st", X_raw, meta, y, tr_idx, va_idx, ca_idx, test_idx, epochs=epochs, seed=cfg.random_seed + fold_id
        )
        ppca, _ = fit_transform_prithvi_pca(
            prithvi["pooled_embeddings"], outer_train, n_components=16, seed=cfg.random_seed
        )
        p_df = pd.concat(
            [pd.DataFrame(ppca, columns=[f"prithvi_pca_{i+1}" for i in range(ppca.shape[1])]), env_df],
            axis=1,
        )
        pc_xgb, _ = _fit_predict_xgb_tabular(p_df, y, outer_train, test_idx, seed=cfg.random_seed)
        pc_ridge, _ = _fit_predict_ridge_tabular(p_df, y, outer_train, test_idx)
        rd = _fit_predict_neural(
            "yieldnet_st_prithvi", X_raw, meta, y, tr_idx, va_idx, ca_idx, test_idx, prithvi_emb=prithvi, epochs=epochs, seed=cfg.random_seed + fold_id
        )
        re_ = _fit_predict_neural(
            "prithvi_fusion_net", X_raw, meta, y, tr_idx, va_idx, ca_idx, test_idx, prithvi_emb=prithvi, epochs=epochs, seed=cfg.random_seed + fold_id
        )

        fold_preds = {
            "A_XGBoost_Baseline": pa,
            "B_YieldNet_ST_Raw": rb["raw"],
            "C_Prithvi_Env_XGBoost": pc_xgb,
            "C2_Prithvi_Env_Ridge": pc_ridge,
            "D_YieldNet_ST_Prithvi": rd["raw"],
            "E_PrithviYieldFusionNet": re_["raw"],
        }
        for mname, pvec in fold_preds.items():
            oof[mname][test_idx] = pvec
            fold_rows.append({"Fold": fold_id, "Model": mname, **regression_metrics(y[test_idx], pvec)})

    pd.DataFrame(fold_rows).to_csv(out_dir / "metrics" / "spatial_cv_fold_metrics.csv", index=False)
    oof_rows = []
    for mname, pvec in oof.items():
        row, _ = summarize_oof_predictions(meta, y, pvec, mname, seed=cfg.random_seed)
        oof_rows.append(row)
    oof_df = pd.DataFrame(oof_rows)
    oof_df.to_csv(out_dir / "metrics" / "spatial_cv_oof_comparison.csv", index=False)
    plot_metric_bars(oof_df, out_dir / "plots" / "phase2_spatial_cv_rmse.png", "RMSE")
    return comp_df, oof_df


def run_phase3_spatial_generalisation(cfg=CFG, out_dir=None, epochs=80, haryana_raw_dir=None):
    """Phase 3: Geographically blocked 5-fold CV, 22-fold LODO, bias diagnostics & optional cross-state."""
    out_dir = Path(out_dir or (cfg.project_root / "outputs" / "runs" / "phase3_spatial"))
    for sub in ("metrics", "plots", "maps", "predictions"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    X_raw, y, meta = load_or_create_dataset(cfg)
    manifest_df = pd.read_csv(cfg.manifest_path)
    prithvi = load_or_extract_prithvi_embeddings(
        manifest_df, cfg.manifest_path.parent, cache_tag="season_end", cfg=cfg
    )
    prithvi_noloc = load_or_extract_prithvi_embeddings(
        manifest_df,
        cfg.manifest_path.parent,
        cache_tag="season_end_noloc",
        use_location_coords=False,
        cfg=cfg,
    )
    geo_folds, block_map = make_geographic_block_folds(meta, n_blocks=5, seed=cfg.random_seed)
    meta_blocked = meta.copy()
    meta_blocked["spatial_block"] = meta_blocked["region"].astype(str).map(block_map)

    inv_df = extract_spatial_invariant_satellite_features(X_raw)
    env_df, _ = _env_feature_frame(meta, ("weather_", "soil_", "crop_"))
    inv_env_df = pd.concat([inv_df, env_df], axis=1)

    model_names = [
        "Baseline_XGBoost_4x4",
        "Baseline_RF_4x4",
        "YieldNet_ST_Raw",
        "YieldNet_ST_RegCal",
        "SpatialInv_XGBoost",
        "SpatialInv_Ridge",
        "Prithvi_XGBoost",
        "Prithvi_Ridge",
        "Prithvi_NoLoc_XGBoost",
        "Prithvi_NoLoc_Ridge",
        "YieldNet_ST_Prithvi",
        "PrithviYieldFusionNet",
    ]
    oof = {m: np.zeros(len(y), dtype=float) for m in model_names}
    oof_lo = np.zeros(len(y), dtype=float)
    oof_hi = np.zeros(len(y), dtype=float)
    fold_rows = []

    for fold_id, (outer_train, test_idx, block_name) in enumerate(geo_folds, start=1):
        print(f"[Phase 3] GeoBlock CV fold {fold_id}/{len(geo_folds)} ({block_name})...", flush=True)
        inner_meta = meta.iloc[outer_train].reset_index(drop=True)
        tr_l, va_l, ca_l = make_train_validation_calibration_split(
            inner_meta, strategy="spatial", seed=cfg.random_seed + fold_id
        )
        tr_idx, va_idx, ca_idx = outer_train[tr_l], outer_train[va_l], outer_train[ca_l]

        p_xgb4 = _fit_predict_baseline_4x4(
            X_raw, meta, y, outer_train, test_idx, strategy="spatial", seed=cfg.random_seed, tune=False
        )
        p_rf4 = _fit_predict_rf_4x4(
            X_raw, meta, y, outer_train, test_idx, strategy="spatial", seed=cfg.random_seed, tune=False
        )
        r_yn = _fit_predict_neural(
            "yieldnet_st", X_raw, meta, y, tr_idx, va_idx, ca_idx, test_idx, epochs=epochs, seed=cfg.random_seed + fold_id
        )
        p_inv_xgb, _ = _fit_predict_xgb_tabular(inv_env_df, y, outer_train, test_idx, seed=cfg.random_seed)
        p_inv_ridge, _ = _fit_predict_ridge_tabular(inv_env_df, y, outer_train, test_idx)

        ppca, _ = fit_transform_prithvi_pca(
            prithvi["pooled_embeddings"], outer_train, n_components=16, seed=cfg.random_seed
        )
        p_env_df = pd.concat(
            [pd.DataFrame(ppca, columns=[f"prithvi_pca_{i+1}" for i in range(ppca.shape[1])]), env_df],
            axis=1,
        )
        p_pr_xgb, _ = _fit_predict_xgb_tabular(p_env_df, y, outer_train, test_idx, seed=cfg.random_seed)
        p_pr_ridge, _ = _fit_predict_ridge_tabular(p_env_df, y, outer_train, test_idx)

        ppca_nl, _ = fit_transform_prithvi_pca(
            prithvi_noloc["pooled_embeddings"], outer_train, n_components=12, seed=cfg.random_seed
        )
        p_nl_df = pd.concat(
            [pd.DataFrame(ppca_nl, columns=[f"prithvi_nl_{i+1}" for i in range(ppca_nl.shape[1])]), env_df],
            axis=1,
        )
        p_nl_xgb, _ = _fit_predict_xgb_tabular(p_nl_df, y, outer_train, test_idx, seed=cfg.random_seed)
        p_nl_ridge, _ = _fit_predict_ridge_tabular(p_nl_df, y, outer_train, test_idx)

        r_ynp = _fit_predict_neural(
            "yieldnet_st_prithvi", X_raw, meta, y, tr_idx, va_idx, ca_idx, test_idx, prithvi_emb=prithvi, epochs=epochs, seed=cfg.random_seed + fold_id
        )
        r_fus = _fit_predict_neural(
            "prithvi_fusion_net", X_raw, meta, y, tr_idx, va_idx, ca_idx, test_idx, prithvi_emb=prithvi, epochs=epochs, seed=cfg.random_seed + fold_id
        )

        fmap = {
            "Baseline_XGBoost_4x4": p_xgb4,
            "Baseline_RF_4x4": p_rf4,
            "YieldNet_ST_Raw": r_yn["raw"],
            "YieldNet_ST_RegCal": r_yn["reg_cal"],
            "SpatialInv_XGBoost": p_inv_xgb,
            "SpatialInv_Ridge": p_inv_ridge,
            "Prithvi_XGBoost": p_pr_xgb,
            "Prithvi_Ridge": p_pr_ridge,
            "Prithvi_NoLoc_XGBoost": p_nl_xgb,
            "Prithvi_NoLoc_Ridge": p_nl_ridge,
            "YieldNet_ST_Prithvi": r_ynp["raw"],
            "PrithviYieldFusionNet": r_fus["raw"],
        }
        oof_lo[test_idx] = r_fus["lower"]
        oof_hi[test_idx] = r_fus["upper"]
        for mname, vec in fmap.items():
            oof[mname][test_idx] = vec
            fold_rows.append(
                {
                    "Fold": fold_id,
                    "GeoBlock": block_name,
                    "Model": mname,
                    "Samples": int(len(test_idx)),
                    **regression_metrics(y[test_idx], vec),
                    "MeanBias": float(np.mean(vec - y[test_idx].reshape(-1))),
                }
            )

    pd.DataFrame(fold_rows).to_csv(out_dir / "metrics" / "geoblock_cv_fold_metrics.csv", index=False)
    oof_rows = []
    for mname, vec in oof.items():
        row, _ = summarize_oof_predictions(meta_blocked, y, vec, mname, seed=cfg.random_seed)
        if mname == "PrithviYieldFusionNet":
            row.update(interval_metrics(y, oof_lo, oof_hi))
        oof_rows.append(row)
    oof_df = pd.DataFrame(oof_rows).sort_values("RMSE")
    oof_df.to_csv(out_dir / "metrics" / "geoblock_cv_oof_comparison.csv", index=False)

    best_model = oof_df.iloc[0]["Model"]
    subgroup_df = subgroup_bias_and_error(meta_blocked, y, oof[best_model], group_col="spatial_block")
    subgroup_df.to_csv(out_dir / "metrics" / "geoblock_subgroup_bias.csv", index=False)

    # Save OOF predictions and regional spatial map
    pred_df = meta_blocked[["sample_id", "region", "district_name_lgd", "year", "latitude", "longitude", "spatial_block"]].copy()
    pred_df["yield_actual_t_ha"] = y.reshape(-1)
    for mname, vec in oof.items():
        pred_df[mname] = vec
    pred_df.to_csv(out_dir / "predictions" / "geoblock_oof_predictions.csv", index=False)

    create_region_prediction_visualization(
        meta_blocked,
        oof[best_model],
        out_dir / "maps" / "geoblock_spatial_prediction_map.png",
        summary_path=out_dir / "maps" / "geoblock_regional_summary.csv",
        actual=y,
    )
    plot_metric_bars(oof_df, out_dir / "plots" / "phase3_geoblock_rmse.png", "RMSE")

    # 22-fold Leave-One-District-Out (LODO) across fast tabular/Prithvi/SpatialInv models + XGBoost 4x4
    lodo_splits = make_lodo_splits(meta)
    lodo_oof = {
        "Baseline_XGBoost_4x4": np.zeros(len(y)),
        "SpatialInv_XGBoost": np.zeros(len(y)),
        "SpatialInv_Ridge": np.zeros(len(y)),
        "Prithvi_XGBoost": np.zeros(len(y)),
        "Prithvi_Ridge": np.zeros(len(y)),
    }
    for tr_idx, te_idx, _ in lodo_splits:
        lodo_oof["Baseline_XGBoost_4x4"][te_idx] = _fit_predict_baseline_4x4(
            X_raw, meta, y, tr_idx, te_idx, strategy="spatial", seed=cfg.random_seed, tune=False
        )
        lodo_oof["SpatialInv_XGBoost"][te_idx], _ = _fit_predict_xgb_tabular(inv_env_df, y, tr_idx, te_idx, seed=cfg.random_seed)
        lodo_oof["SpatialInv_Ridge"][te_idx], _ = _fit_predict_ridge_tabular(inv_env_df, y, tr_idx, te_idx)
        ppca, _ = fit_transform_prithvi_pca(prithvi["pooled_embeddings"], tr_idx, n_components=16, seed=cfg.random_seed)
        p_env_df = pd.concat(
            [pd.DataFrame(ppca, columns=[f"prithvi_pca_{i+1}" for i in range(ppca.shape[1])]), env_df],
            axis=1,
        )
        lodo_oof["Prithvi_XGBoost"][te_idx], _ = _fit_predict_xgb_tabular(p_env_df, y, tr_idx, te_idx, seed=cfg.random_seed)
        lodo_oof["Prithvi_Ridge"][te_idx], _ = _fit_predict_ridge_tabular(p_env_df, y, tr_idx, te_idx)

    lodo_rows = [summarize_oof_predictions(meta_blocked, y, vec, m, seed=cfg.random_seed)[0] for m, vec in lodo_oof.items()]
    lodo_df = pd.DataFrame(lodo_rows).sort_values("RMSE")
    lodo_df.to_csv(out_dir / "metrics" / "lodo_22district_comparison.csv", index=False)

    # Optional cross-state Punjab <-> Haryana evaluation if Haryana raw manifest exists
    cross_state_df = None
    if haryana_raw_dir is not None and (Path(haryana_raw_dir) / "manifest.csv").is_file():
        cross_state_df = _run_cross_state_punjab_haryana(
            cfg, Path(haryana_raw_dir), out_dir, epochs=epochs
        )

    return oof_df, lodo_df, cross_state_df


def _run_cross_state_punjab_haryana(cfg, haryana_raw_dir, out_dir, epochs=80):
    """Train on Punjab -> Test on Haryana, and Train on Haryana -> Test on Punjab."""
    h_cfg = Config(
        project_root=cfg.project_root,
        raw_dir=haryana_raw_dir,
        manifest_path=haryana_raw_dir / "manifest.csv",
        processed_dir=cfg.data_dir / "processed" / "haryana_v4",
        outputs_dir=out_dir,
    )
    X_p, y_p, m_p = load_or_create_dataset(cfg)
    X_h, y_h, m_h = load_or_create_dataset(h_cfg)
    p_emb_p = load_or_extract_prithvi_embeddings(
        pd.read_csv(cfg.manifest_path), cfg.manifest_path.parent, cache_tag="season_end", cfg=cfg
    )
    p_emb_h = load_or_extract_prithvi_embeddings(
        pd.read_csv(h_cfg.manifest_path), h_cfg.manifest_path.parent, cache_tag="haryana_season_end", cfg=cfg
    )

    X_all = np.concatenate([X_p, X_h], axis=0)
    y_all = np.concatenate([y_p, y_h], axis=0)
    m_all = pd.concat([m_p.assign(state_split="Punjab"), m_h.assign(state_split="Haryana")], ignore_index=True)
    pooled_all = np.concatenate([p_emb_p["pooled_embeddings"], p_emb_h["pooled_embeddings"]], axis=0)
    temp_all = np.concatenate([p_emb_p["temporal_embeddings"], p_emb_h["temporal_embeddings"]], axis=0)
    prithvi_all = {"pooled_embeddings": pooled_all, "temporal_embeddings": temp_all}

    inv_all = extract_spatial_invariant_satellite_features(X_all)
    env_all, _ = _env_feature_frame(m_all, ("weather_", "soil_", "crop_"))
    inv_env_all = pd.concat([inv_all, env_all], axis=1)

    p_idx = np.arange(len(y_p))
    h_idx = np.arange(len(y_p), len(y_all))

    rows = []
    for direction, tr_idx, te_idx in (
        ("Punjab->Haryana", p_idx, h_idx),
        ("Haryana->Punjab", h_idx, p_idx),
    ):
        tr_meta = m_all.iloc[tr_idx].reset_index(drop=True)
        tr_l, va_l, ca_l = make_train_validation_calibration_split(tr_meta, strategy="spatial", seed=cfg.random_seed)
        sub_tr, sub_va, sub_ca = tr_idx[tr_l], tr_idx[va_l], tr_idx[ca_l]

        p_xgb4 = _fit_predict_baseline_4x4(X_all, m_all, y_all, tr_idx, te_idx, strategy="spatial", seed=cfg.random_seed)
        p_inv_r, _ = _fit_predict_ridge_tabular(inv_env_all, y_all, tr_idx, te_idx)
        p_inv_x, _ = _fit_predict_xgb_tabular(inv_env_all, y_all, tr_idx, te_idx, seed=cfg.random_seed)

        ppca, _ = fit_transform_prithvi_pca(pooled_all, tr_idx, n_components=16, seed=cfg.random_seed)
        p_env_df = pd.concat([pd.DataFrame(ppca, columns=[f"prithvi_pca_{i+1}" for i in range(ppca.shape[1])]), env_all], axis=1)
        p_pr_r, _ = _fit_predict_ridge_tabular(p_env_df, y_all, tr_idx, te_idx)
        p_pr_x, _ = _fit_predict_xgb_tabular(p_env_df, y_all, tr_idx, te_idx, seed=cfg.random_seed)

        r_yn = _fit_predict_neural("yieldnet_st", X_all, m_all, y_all, sub_tr, sub_va, sub_ca, te_idx, epochs=epochs, seed=cfg.random_seed)
        r_fus = _fit_predict_neural("prithvi_fusion_net", X_all, m_all, y_all, sub_tr, sub_va, sub_ca, te_idx, prithvi_emb=prithvi_all, epochs=epochs, seed=cfg.random_seed)

        for name, vec in (
            ("Baseline_XGBoost_4x4", p_xgb4),
            ("SpatialInv_XGBoost", p_inv_x),
            ("SpatialInv_Ridge", p_inv_r),
            ("Prithvi_XGBoost", p_pr_x),
            ("Prithvi_Ridge", p_pr_r),
            ("YieldNet_ST_Raw", r_yn["raw"]),
            ("PrithviYieldFusionNet", r_fus["raw"]),
        ):
            rows.append(
                {
                    "Direction": direction,
                    "Model": name,
                    "TrainSamples": int(len(tr_idx)),
                    "TestSamples": int(len(te_idx)),
                    **regression_metrics(y_all[te_idx], vec),
                    "MeanBias": float(np.mean(vec - y_all[te_idx].reshape(-1))),
                }
            )
    cs_df = pd.DataFrame(rows)
    cs_df.to_csv(out_dir / "metrics" / "cross_state_punjab_haryana.csv", index=False)

    # Also evaluate 5-fold Geographically Blocked Spatial CV across all 42 districts (252 samples)
    geo_2state, _ = make_geographic_block_folds(m_all, n_blocks=5, seed=cfg.random_seed)
    oof2 = {m: np.zeros(len(y_all)) for m in ("Baseline_XGBoost_4x4", "SpatialInv_XGBoost", "SpatialInv_Ridge", "Prithvi_XGBoost", "Prithvi_Ridge", "PrithviYieldFusionNet")}
    for fid, (tr_i, te_i, bname) in enumerate(geo_2state, start=1):
        print(f"[Phase 3] Combined 2-state GeoBlock fold {fid}/5 ({bname})...", flush=True)
        tr_meta = m_all.iloc[tr_i].reset_index(drop=True)
        tr_l, va_l, ca_l = make_train_validation_calibration_split(tr_meta, strategy="spatial", seed=cfg.random_seed + fid)
        s_tr, s_va, s_ca = tr_i[tr_l], tr_i[va_l], tr_i[ca_l]
        oof2["Baseline_XGBoost_4x4"][te_i] = _fit_predict_baseline_4x4(X_all, m_all, y_all, tr_i, te_i, strategy="spatial", seed=cfg.random_seed, tune=False)
        oof2["SpatialInv_XGBoost"][te_i], _ = _fit_predict_xgb_tabular(inv_env_all, y_all, tr_i, te_i, seed=cfg.random_seed)
        oof2["SpatialInv_Ridge"][te_i], _ = _fit_predict_ridge_tabular(inv_env_all, y_all, tr_i, te_i)
        ppca_2, _ = fit_transform_prithvi_pca(pooled_all, tr_i, n_components=12, seed=cfg.random_seed)
        p_env_2 = pd.concat([pd.DataFrame(ppca_2, columns=[f"prithvi_pca_{i+1}" for i in range(ppca_2.shape[1])]), env_all], axis=1)
        oof2["Prithvi_XGBoost"][te_i], _ = _fit_predict_xgb_tabular(p_env_2, y_all, tr_i, te_i, seed=cfg.random_seed)
        oof2["Prithvi_Ridge"][te_i], _ = _fit_predict_ridge_tabular(p_env_2, y_all, tr_i, te_i)
        oof2["PrithviYieldFusionNet"][te_i] = _fit_predict_neural(
            "prithvi_fusion_net", X_all, m_all, y_all, s_tr, s_va, s_ca, te_i, prithvi_emb=prithvi_all, epochs=epochs, seed=cfg.random_seed + fid
        )["raw"]

    rows2 = [summarize_oof_predictions(m_all, y_all, vec, m, seed=cfg.random_seed)[0] for m, vec in oof2.items()]
    df2 = pd.DataFrame(rows2).sort_values("RMSE")
    df2.to_csv(out_dir / "metrics" / "combined_2state_geoblock_5fold.csv", index=False)
    print("Combined 2-state (Punjab+Haryana, 252 samples) GeoBlock CV:\n", df2[["Model", "RMSE", "MAE", "R2"]].to_string(index=False))
    return cs_df


def run_phase4_preharvest_forecasting(cfg=CFG, out_dir=None, epochs=80):
    """Phase 4: Strictly causal pre-harvest forecasting across early/mid/late horizons & season-end."""
    out_dir = Path(out_dir or (cfg.project_root / "outputs" / "runs" / "phase4_preharvest"))
    for sub in ("metrics", "plots", "predictions"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    manifest_df = pd.read_csv(cfg.manifest_path)
    daily_weather = fetch_or_load_daily_weather(manifest_df)

    horizon_order = ("early_aug15", "mid_aug31", "late_sep30", "season_end")
    temporal_rows = []
    spatial_rows = []
    provenance_log = {}

    for hname in horizon_order:
        print(f"[Phase 4] Evaluating pre-harvest horizon {hname}...", flush=True)
        X_h, y_h, meta_h, prov = build_preharvest_dataset(hname, cfg=cfg, daily_weather_df=daily_weather)
        provenance_log[hname] = prov
        cutoffs = prov["cutoff_dates_by_sample"]
        prithvi_h = load_or_extract_prithvi_embeddings(
            manifest_df,
            cfg.manifest_path.parent,
            cache_tag=f"preharvest_{hname}",
            cutoff_dates=cutoffs if hname != "season_end" else None,
            cfg=cfg,
        )

        inv_df = extract_spatial_invariant_satellite_features(X_h)
        env_df, _ = _env_feature_frame(meta_h, ("weather_", "soil_", "crop_"))
        inv_env_df = pd.concat([inv_df, env_df], axis=1)

        # 1) Unseen test year 2022 (temporal holdout)
        tr_idx, va_idx, ca_idx, te_idx = make_train_validation_calibration_test_split(
            meta_h, strategy="temporal", seed=cfg.random_seed
        )
        p_xgb4 = _fit_predict_baseline_4x4(X_h, meta_h, y_h, tr_idx, te_idx, strategy="temporal", seed=cfg.random_seed)
        p_inv_r, _ = _fit_predict_ridge_tabular(inv_env_df, y_h, tr_idx, te_idx)
        p_inv_x, _ = _fit_predict_xgb_tabular(inv_env_df, y_h, tr_idx, te_idx, seed=cfg.random_seed)
        ppca, _ = fit_transform_prithvi_pca(prithvi_h["pooled_embeddings"], tr_idx, n_components=16, seed=cfg.random_seed)
        p_env_df = pd.concat([pd.DataFrame(ppca, columns=[f"prithvi_pca_{i+1}" for i in range(ppca.shape[1])]), env_df], axis=1)
        p_pr_x, _ = _fit_predict_xgb_tabular(p_env_df, y_h, tr_idx, te_idx, seed=cfg.random_seed)
        p_pr_r, _ = _fit_predict_ridge_tabular(p_env_df, y_h, tr_idx, te_idx)
        r_yn = _fit_predict_neural("yieldnet_st", X_h, meta_h, y_h, tr_idx, va_idx, ca_idx, te_idx, epochs=epochs, seed=cfg.random_seed)
        r_fus = _fit_predict_neural("prithvi_fusion_net", X_h, meta_h, y_h, tr_idx, va_idx, ca_idx, te_idx, prithvi_emb=prithvi_h, epochs=epochs, seed=cfg.random_seed)

        pred_map = {
            "XGBoost_4x4": {"pred": p_xgb4},
            "SpatialInv_XGBoost": {"pred": p_inv_x},
            "SpatialInv_Ridge": {"pred": p_inv_r},
            "Prithvi_XGBoost": {"pred": p_pr_x},
            "Prithvi_Ridge": {"pred": p_pr_r},
            "YieldNet_ST": {"pred": r_yn["raw"], "lower": r_yn["lower"], "upper": r_yn["upper"]},
            "PrithviYieldFusionNet": {"pred": r_fus["raw"], "lower": r_fus["lower"], "upper": r_fus["upper"]},
        }
        for mname, payload in pred_map.items():
            row = {
                "Horizon": hname,
                "Cutoff": PUNJAB_RICE_HORIZONS[hname].cutoff_mm_dd,
                "LeadDays": PUNJAB_RICE_HORIZONS[hname].lead_time_days_approx,
                "Model": mname,
                "Samples": int(len(te_idx)),
                **regression_metrics(y_h[te_idx], payload["pred"]),
            }
            if "lower" in payload:
                row.update(interval_metrics(y_h[te_idx], payload["lower"], payload["upper"]))
            temporal_rows.append(row)

        # Save horizon test predictions
        h_pred_df = meta_h.iloc[te_idx][["sample_id", "region", "year", "forecast_horizon", "forecast_cutoff_date", "satellite_acquisition_count"]].copy()
        h_pred_df["yield_actual_t_ha"] = y_h[te_idx].reshape(-1)
        for mname, payload in pred_map.items():
            h_pred_df[mname] = payload["pred"]
        h_pred_df["PrithviFusion_Lower"] = r_fus["lower"]
        h_pred_df["PrithviFusion_Upper"] = r_fus["upper"]
        h_pred_df.to_csv(out_dir / "predictions" / f"preharvest_{hname}_2022_predictions.csv", index=False)

        # 2) Geographically blocked 5-fold Spatial CV at this horizon
        geo_folds, _ = make_geographic_block_folds(meta_h, n_blocks=5, seed=cfg.random_seed)
        sp_oof = {m: np.zeros(len(y_h)) for m in ("XGBoost_4x4", "SpatialInv_Ridge", "Prithvi_XGBoost", "Prithvi_Ridge", "YieldNet_ST", "PrithviYieldFusionNet")}
        for fold_id, (outer_train, f_te, _) in enumerate(geo_folds, start=1):
            print(f"  [Phase 4 {hname}] GeoBlock fold {fold_id}/5...", flush=True)
            inner_meta = meta_h.iloc[outer_train].reset_index(drop=True)
            tr_l, va_l, ca_l = make_train_validation_calibration_split(inner_meta, strategy="spatial", seed=cfg.random_seed + fold_id)
            f_tr, f_va, f_ca = outer_train[tr_l], outer_train[va_l], outer_train[ca_l]
            sp_oof["XGBoost_4x4"][f_te] = _fit_predict_baseline_4x4(
                X_h, meta_h, y_h, outer_train, f_te, strategy="spatial", seed=cfg.random_seed, tune=False
            )
            sp_oof["SpatialInv_Ridge"][f_te], _ = _fit_predict_ridge_tabular(inv_env_df, y_h, outer_train, f_te)
            ppca_f, _ = fit_transform_prithvi_pca(prithvi_h["pooled_embeddings"], outer_train, n_components=16, seed=cfg.random_seed)
            p_env_f = pd.concat([pd.DataFrame(ppca_f, columns=[f"prithvi_pca_{i+1}" for i in range(ppca_f.shape[1])]), env_df], axis=1)
            sp_oof["Prithvi_XGBoost"][f_te], _ = _fit_predict_xgb_tabular(p_env_f, y_h, outer_train, f_te, seed=cfg.random_seed)
            sp_oof["Prithvi_Ridge"][f_te], _ = _fit_predict_ridge_tabular(p_env_f, y_h, outer_train, f_te)
            sp_oof["YieldNet_ST"][f_te] = _fit_predict_neural("yieldnet_st", X_h, meta_h, y_h, f_tr, f_va, f_ca, f_te, epochs=epochs, seed=cfg.random_seed + fold_id)["raw"]
            sp_oof["PrithviYieldFusionNet"][f_te] = _fit_predict_neural("prithvi_fusion_net", X_h, meta_h, y_h, f_tr, f_va, f_ca, f_te, prithvi_emb=prithvi_h, epochs=epochs, seed=cfg.random_seed + fold_id)["raw"]

        for mname, vec in sp_oof.items():
            row, _ = summarize_oof_predictions(meta_h, y_h, vec, mname, seed=cfg.random_seed)
            spatial_rows.append({"Horizon": hname, "Cutoff": PUNJAB_RICE_HORIZONS[hname].cutoff_mm_dd, "LeadDays": PUNJAB_RICE_HORIZONS[hname].lead_time_days_approx, **row})

    temp_df = pd.DataFrame(temporal_rows)
    sp_df = pd.DataFrame(spatial_rows)
    temp_df.to_csv(out_dir / "metrics" / "preharvest_temporal_2022_metrics.csv", index=False)
    sp_df.to_csv(out_dir / "metrics" / "preharvest_spatial_cv_metrics.csv", index=False)
    save_metrics(provenance_log, out_dir / "metrics" / "preharvest_provenance_audit.json")

    # Horizon RMSE trajectory plot
    plt.figure(figsize=(8, 5))
    for mname in ("XGBoost_4x4", "SpatialInv_Ridge", "Prithvi_XGBoost", "Prithvi_Ridge", "YieldNet_ST", "PrithviYieldFusionNet"):
        sub = temp_df[temp_df["Model"] == mname].set_index("Horizon").loc[list(horizon_order)]
        plt.plot(list(horizon_order), sub["RMSE"], marker="o", label=mname)
    plt.xlabel("Forecast Horizon (strict cutoff)")
    plt.ylabel("2022 Held-out RMSE (t/ha)")
    plt.title("Pre-Harvest Forecast Accuracy vs Lead Time (2022 Holdout)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "plots" / "preharvest_horizon_rmse_curve.png", dpi=250)
    plt.close()
    return temp_df, sp_df


def run_phase5_ablation_and_uncertainty(cfg=CFG, out_dir=None, epochs=80):
    """Phase 5: Systematic feature-group ablations, calibration/uncertainty, and multi-seed checks."""
    out_dir = Path(out_dir or (cfg.project_root / "outputs" / "runs" / "phase5_ablation"))
    (out_dir / "metrics").mkdir(parents=True, exist_ok=True)
    (out_dir / "plots").mkdir(parents=True, exist_ok=True)

    X_raw, y, meta = load_or_create_dataset(cfg)
    manifest_df = pd.read_csv(cfg.manifest_path)
    prithvi = load_or_extract_prithvi_embeddings(
        manifest_df, cfg.manifest_path.parent, cache_tag="season_end", cfg=cfg
    )

    inv_df = extract_spatial_invariant_satellite_features(X_raw)
    weather_df, _ = _env_feature_frame(meta, ("weather_",))
    soil_df, _ = _env_feature_frame(meta, ("soil_",))
    pheno_df, _ = _env_feature_frame(meta, ("crop_phenology_",))
    env_df = pd.concat([weather_df, soil_df], axis=1)

    tr_idx, va_idx, ca_idx, te_idx = make_train_validation_calibration_test_split(
        meta, strategy="temporal", seed=cfg.random_seed
    )
    geo_folds, _ = make_geographic_block_folds(meta, n_blocks=5, seed=cfg.random_seed)

    def build_ablation_frame(variant, train_indices):
        if variant == "1_Spectral_Only":
            return inv_df
        if variant == "2_Phenology_Only":
            return pheno_df
        if variant == "3_Weather_Only":
            return weather_df
        if variant == "4_Soil_Only":
            return soil_df
        if variant == "5_Weather_Soil":
            return env_df
        if variant == "6_Spectral_Phenology":
            return pd.concat([inv_df, pheno_df], axis=1)
        if variant == "7_Spectral_Phenology_Env":
            return pd.concat([inv_df, pheno_df, env_df], axis=1)
        ppca, _ = fit_transform_prithvi_pca(prithvi["pooled_embeddings"], train_indices, n_components=16, seed=cfg.random_seed)
        p_df = pd.DataFrame(ppca, columns=[f"prithvi_pca_{i+1}" for i in range(ppca.shape[1])])
        if variant == "8_Prithvi_Only":
            return p_df
        if variant == "9_Prithvi_Plus_Env":
            return pd.concat([p_df, env_df], axis=1)
        if variant == "10_Full_Fused_All_Features":
            return pd.concat([p_df, inv_df, pheno_df, env_df], axis=1)
        raise ValueError(variant)

    variants = [
        "1_Spectral_Only",
        "2_Phenology_Only",
        "3_Weather_Only",
        "4_Soil_Only",
        "5_Weather_Soil",
        "6_Spectral_Phenology",
        "7_Spectral_Phenology_Env",
        "8_Prithvi_Only",
        "9_Prithvi_Plus_Env",
        "10_Full_Fused_All_Features",
    ]
    ablation_rows = []
    for variant in variants:
        df_t = build_ablation_frame(variant, tr_idx)
        pred_xgb, _ = _fit_predict_xgb_tabular(df_t, y, tr_idx, te_idx, seed=cfg.random_seed)
        pred_rdg, _ = _fit_predict_ridge_tabular(df_t, y, tr_idx, te_idx)

        oof_xgb = np.zeros(len(y))
        oof_rdg = np.zeros(len(y))
        for _, (f_tr, f_te, _) in enumerate(geo_folds):
            df_s = build_ablation_frame(variant, f_tr)
            oof_xgb[f_te], _ = _fit_predict_xgb_tabular(df_s, y, f_tr, f_te, seed=cfg.random_seed)
            oof_rdg[f_te], _ = _fit_predict_ridge_tabular(df_s, y, f_tr, f_te)

        ablation_rows.append(
            {
                "FeatureGroup": variant,
                "Model": "XGBoost",
                "Temporal2022_RMSE": regression_metrics(y[te_idx], pred_xgb)["RMSE"],
                "Temporal2022_R2": regression_metrics(y[te_idx], pred_xgb)["R2"],
                "SpatialCV_RMSE": regression_metrics(y, oof_xgb)["RMSE"],
                "SpatialCV_R2": regression_metrics(y, oof_xgb)["R2"],
            }
        )
        ablation_rows.append(
            {
                "FeatureGroup": variant,
                "Model": "RidgeCV",
                "Temporal2022_RMSE": regression_metrics(y[te_idx], pred_rdg)["RMSE"],
                "Temporal2022_R2": regression_metrics(y[te_idx], pred_rdg)["R2"],
                "SpatialCV_RMSE": regression_metrics(y, oof_rdg)["RMSE"],
                "SpatialCV_R2": regression_metrics(y, oof_rdg)["R2"],
            }
        )
    abl_df = pd.DataFrame(ablation_rows)
    abl_df.to_csv(out_dir / "metrics" / "feature_ablation_results.csv", index=False)

    # Calibration & Uncertainty ablation + multi-seed reproducibility
    seed_rows = []
    for seed in (42, 43, 44):
        for kind in ("yieldnet_st", "prithvi_fusion_net"):
            res = _fit_predict_neural(
                kind, X_raw, meta, y, tr_idx, va_idx, ca_idx, te_idx, prithvi_emb=prithvi, epochs=epochs, seed=seed
            )
            raw_m = regression_metrics(y[te_idx], res["raw"])
            cal_m = regression_metrics(y[te_idx], res["reg_cal"])
            cov_m = interval_metrics(y[te_idx], res["lower"], res["upper"])
            seed_rows.append(
                {
                    "Seed": seed,
                    "Model": kind,
                    "Raw_RMSE": raw_m["RMSE"],
                    "Raw_R2": raw_m["R2"],
                    "RegCal_RMSE": cal_m["RMSE"],
                    "RegCal_R2": cal_m["R2"],
                    "Coverage": cov_m["Coverage"],
                    "MeanIntervalWidth": cov_m["MeanIntervalWidth"],
                }
            )
    seed_df = pd.DataFrame(seed_rows)
    seed_df.to_csv(out_dir / "metrics" / "uncertainty_calibration_reproducibility.csv", index=False)

    # Plot ablation bar chart for best model per feature group
    best_per_group = (
        abl_df.sort_values("SpatialCV_RMSE")
        .groupby("FeatureGroup", as_index=False)
        .first()
        .drop(columns=["Model"], errors="ignore")
        .rename(columns={"FeatureGroup": "Model", "SpatialCV_RMSE": "RMSE"})
    )
    plot_metric_bars(best_per_group, out_dir / "plots" / "phase5_ablation_spatial_rmse.png", "RMSE")

    experiment_log = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "random_seeds": [42, 43, 44],
        "dataset_samples": int(len(y)),
        "prithvi_checkpoint": prithvi["metadata"]["repo_id"],
        "prithvi_license": prithvi["metadata"]["license"],
        "tf_version": tf.__version__,
        "epochs": int(epochs),
        "ablation_count": len(abl_df),
    }
    save_metrics(experiment_log, out_dir / "metrics" / "experiment_log.json")
    return abl_df, seed_df


def main():
    parser = argparse.ArgumentParser(description="Run YieldFusionAI research experiments (Phases 2-5)")
    parser.add_argument(
        "--phase",
        choices=["phase2", "phase3", "phase4", "phase5", "all"],
        default="all",
    )
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--haryana-dir", type=Path, default=Path("data/raw_haryana"))
    args = parser.parse_args()

    if args.phase in ("phase2", "all"):
        print("=== Running Phase 2: Prithvi-EO Comparison ===", flush=True)
        c2_t, c2_s = run_phase2_prithvi_comparison(CFG, epochs=args.epochs)
        print("Phase 2 Temporal:\n", c2_t[["Model", "RMSE", "MAE", "R2"]].to_string(index=False))
        print("Phase 2 Spatial CV:\n", c2_s[["Model", "RMSE", "MAE", "R2"]].to_string(index=False))

    if args.phase in ("phase3", "all"):
        print("\n=== Running Phase 3: Spatial Generalisation ===", flush=True)
        o3, l3, cs3 = run_phase3_spatial_generalisation(
            CFG, epochs=args.epochs, haryana_raw_dir=args.haryana_dir
        )
        print("Phase 3 GeoBlock 5-fold CV:\n", o3[["Model", "RMSE", "MAE", "R2", "MeanBias"]].to_string(index=False))
        print("Phase 3 22-fold LODO:\n", l3[["Model", "RMSE", "MAE", "R2"]].to_string(index=False))
        if cs3 is not None:
            print("Phase 3 Cross-State:\n", cs3.to_string(index=False))

    if args.phase in ("phase4", "all"):
        print("\n=== Running Phase 4: Pre-Harvest Forecasting ===", flush=True)
        t4, s4 = run_phase4_preharvest_forecasting(CFG, epochs=args.epochs)
        print("Phase 4 Temporal 2022:\n", t4[["Horizon", "LeadDays", "Model", "RMSE", "R2"]].to_string(index=False))
        print("Phase 4 Spatial CV:\n", s4[["Horizon", "LeadDays", "Model", "RMSE", "R2"]].to_string(index=False))

    if args.phase in ("phase5", "all"):
        print("\n=== Running Phase 5: Ablations & Uncertainty ===", flush=True)
        a5, u5 = run_phase5_ablation_and_uncertainty(CFG, epochs=args.epochs)
        print("Phase 5 Ablations:\n", a5.to_string(index=False))
        print("Phase 5 Uncertainty/Calibration:\n", u5.to_string(index=False))


if __name__ == "__main__":
    main()
