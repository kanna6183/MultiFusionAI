import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import argparse
import json

import numpy as np
import pandas as pd
import tensorflow as tf
from joblib import dump
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectKBest, mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, TimeSeriesSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR

try:
    from xgboost import XGBRegressor
except Exception:  # XGBoost is an optional baseline.
    XGBRegressor = None

from .calibration import ConformalIntervalCalibrator, RegionalCalibrator
from .config import CFG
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
    grouped_regression_metrics,
    interval_metrics,
    plot_actual_vs_pred,
    plot_loss,
    plot_metric_bars,
    plot_prediction_intervals,
    regression_metrics,
    robustness_stress_test,
    save_metrics,
)
from .explainability import (
    attention_scores,
    baseline_feature_names,
    environmental_permutation_importance,
    permutation_feature_importance,
    plot_attention,
    plot_feature_importance,
    plot_spatial_attribution,
    plot_tree_shap_summary,
    spatial_permutation_importance,
)
from .feature_engineering import (
    FEATURE_NAMES,
    FeatureStandardizer,
    MutualInfoScoreFunc,
    baseline_mutual_information,
)
from .model_yieldnet_st import build_yieldnet_st
from .visualization import create_region_prediction_visualization


def set_seed(seed):
    np.random.seed(seed)
    tf.random.set_seed(seed)


def _prepare_inputs(X_raw, metadata, train_indices, labels=None, cfg=CFG):
    satellite_scaler = FeatureStandardizer().fit(X_raw, train_indices)
    X = satellite_scaler.transform(X_raw)
    train_labels = None if labels is None else np.asarray(labels)[train_indices]
    environmental_processor = EnvironmentalFeatureProcessor(
        max_features=cfg.environmental_feature_selection_k,
        random_seed=cfg.random_seed,
    ).fit(metadata.iloc[train_indices], labels=train_labels)
    environmental = environmental_processor.transform(metadata)
    return X, environmental, satellite_scaler, environmental_processor


def _model_inputs(X, environmental, indices):
    return [X[indices], environmental[indices]]


def _predict_yield_distribution(model, inputs, target_scaler):
    prediction = model.predict(inputs, verbose=0)
    if isinstance(prediction, (tuple, list)):
        prediction = prediction[0]
    prediction = np.asarray(prediction)
    mean_scaled = prediction[..., :1]
    mean = target_scaler.inverse_transform(mean_scaled)
    if prediction.ndim < 2 or prediction.shape[-1] < 2:
        return mean, None
    log_variance = np.clip(prediction[..., 1:2], -10.0, 5.0)
    std_scaled = np.exp(0.5 * log_variance)
    std = std_scaled / np.maximum(np.abs(target_scaler.scale_[0]), 1e-12)
    return mean, std


def _partition_summary(metadata, partitions):
    summary = {}
    for name, indices in partitions.items():
        frame = metadata.iloc[indices]
        summary[name] = {
            "samples": int(len(frame)),
            "years": sorted(pd.to_numeric(frame["year"]).unique().astype(int).tolist()),
            "regions": sorted(frame["region"].astype(str).unique().tolist()),
        }
    return summary


def _write_phase3_prediction_reports(cfg, split_id):
    """Create diagnostics only from prediction files for this exact holdout."""
    candidates = []
    source_names = []
    proposed_path = cfg.predictions_dir / "test_predictions.csv"
    if proposed_path.is_file():
        proposed = pd.read_csv(proposed_path)
        if "split_id" in proposed and proposed["split_id"].astype(str).eq(split_id).all():
            required = {
                "sample_id",
                "yield_actual_t_ha",
                "yield_predicted_raw_t_ha",
                "yield_predicted_calibrated_t_ha",
            }
            if required.issubset(proposed.columns):
                source_names.append("YieldNet-ST")
                metadata = proposed.drop(
                    columns=[
                        column
                        for column in proposed.columns
                        if column.startswith("yield_")
                        or column in {"Model", "split_id", "split_strategy"}
                    ],
                    errors="ignore",
                )
                candidates.extend(
                    [
                        (
                            "YieldNet-ST (raw)",
                            metadata,
                            proposed["yield_actual_t_ha"].to_numpy(),
                            proposed["yield_predicted_raw_t_ha"].to_numpy(),
                            None,
                            None,
                            proposed,
                        ),
                        (
                            "YieldNet-ST (calibrated)",
                            metadata,
                            proposed["yield_actual_t_ha"].to_numpy(),
                            proposed["yield_predicted_calibrated_t_ha"].to_numpy(),
                            proposed.get("yield_interval_lower_t_ha"),
                            proposed.get("yield_interval_upper_t_ha"),
                            proposed,
                        ),
                    ]
                )

    baseline_path = cfg.predictions_dir / "baseline_test_predictions.csv"
    if baseline_path.is_file():
        baseline = pd.read_csv(baseline_path)
        if "split_id" in baseline and baseline["split_id"].astype(str).eq(split_id).all():
            required = {
                "sample_id",
                "Model",
                "yield_actual_t_ha",
                "yield_predicted_t_ha",
            }
            if required.issubset(baseline.columns):
                for model_name, model_rows in baseline.groupby("Model", sort=True):
                    source_names.append(str(model_name))
                    metadata = model_rows.drop(
                        columns=[
                            column
                            for column in model_rows.columns
                            if column.startswith("yield_")
                            or column in {"Model", "split_id", "split_strategy"}
                        ],
                        errors="ignore",
                    )
                    candidates.append(
                        (
                            str(model_name),
                            metadata,
                            model_rows["yield_actual_t_ha"].to_numpy(),
                            model_rows["yield_predicted_t_ha"].to_numpy(),
                            None,
                            None,
                            model_rows,
                        )
                    )

    grouped_frames = []
    bootstrap_frames = []
    comparison_rows = []
    signatures = {}
    for model_name, metadata, actual, prediction, lower, upper, source_frame in candidates:
        actual = np.asarray(actual).reshape(-1)
        prediction = np.asarray(prediction).reshape(-1)
        sample_ids = source_frame["sample_id"].astype(str).to_numpy()
        signature = tuple(sorted(zip(sample_ids, actual.astype(float))))
        signatures[model_name] = signature
        groups = metadata["region"].astype(str).to_numpy() if "region" in metadata else None

        grouped = grouped_regression_metrics(
            metadata,
            actual,
            prediction,
            model_name,
            lower=lower,
            upper=upper,
        )
        if not grouped.empty:
            grouped["split_id"] = split_id
            grouped_frames.append(grouped)

        bootstrap = clustered_bootstrap_metrics(
            actual,
            prediction,
            groups=groups,
            lower=lower,
            upper=upper,
            seed=cfg.random_seed,
        )
        bootstrap["Model"] = model_name
        bootstrap["split_id"] = split_id
        bootstrap_frames.append(bootstrap)

        comparison_rows.append(
            {
                "Model": model_name,
                "split_id": split_id,
                "Samples": int(len(actual)),
                **regression_metrics(actual, prediction),
                **(
                    interval_metrics(actual, lower, upper)
                    if lower is not None and upper is not None
                    else {}
                ),
            }
        )

    if grouped_frames:
        pd.concat(grouped_frames, ignore_index=True).to_csv(
            cfg.metrics_dir / "grouped_test_metrics.csv", index=False
        )
    if bootstrap_frames:
        pd.concat(bootstrap_frames, ignore_index=True).to_csv(
            cfg.metrics_dir / "bootstrap_confidence_intervals.csv", index=False
        )

    comparison = pd.DataFrame(comparison_rows)
    comparison_plot = cfg.plots_dir / "phase3_model_comparison_rmse.png"
    if not comparison.empty:
        reference_signature = next(iter(signatures.values()))
        matching_models = [
            name for name, signature in signatures.items() if signature == reference_signature
        ]
        comparison = comparison[comparison["Model"].isin(matching_models)]
        comparison.to_csv(cfg.metrics_dir / "test_model_comparison.csv", index=False)
        if len(comparison) > 1:
            plot_metric_bars(
                comparison,
                comparison_plot,
                "RMSE",
            )
        else:
            comparison_plot.unlink(missing_ok=True)

    save_metrics(
        {
            "split_id": split_id,
            "validation_strategy": cfg.validation_strategy,
            "prediction_sources_for_split": sorted(set(source_names)),
            "comparison_models": comparison["Model"].tolist()
            if not comparison.empty
            else [],
        },
        cfg.metrics_dir / "phase3_evaluation_summary.json",
    )


def train_proposed_single_split(cfg=CFG):
    set_seed(cfg.random_seed)
    cfg.make_dirs()
    X_raw, y, meta = load_or_create_dataset(cfg)
    idx_train, idx_val, idx_cal, idx_test = make_train_validation_calibration_test_split(
        meta,
        strategy=cfg.validation_strategy,
        seed=cfg.random_seed,
    )
    test_metadata = meta.iloc[idx_test].reset_index(drop=True)
    split_id = evaluation_split_id(test_metadata, y[idx_test], cfg.validation_strategy)
    X, environmental, feature_scaler, environmental_processor = _prepare_inputs(
        X_raw, meta, idx_train, y, cfg
    )
    y_train_s, y_val_s, y_test_s, target_scaler = _scale_targets(
        y, idx_train, idx_val, idx_test
    )

    model = build_yieldnet_st(
        X.shape[1:],
        cfg.dropout,
        cfg.l2_weight,
        cfg.learning_rate,
        environmental_dim=environmental.shape[1],
        temporal_encoder=cfg.temporal_encoder,
        uncertainty=cfg.uncertainty,
    )
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=cfg.patience, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", patience=5, factor=0.5
        ),
    ]
    history = model.fit(
        _model_inputs(X, environmental, idx_train),
        y_train_s,
        validation_data=(_model_inputs(X, environmental, idx_val), y_val_s),
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        callbacks=callbacks,
        verbose=2,
    )

    val_raw, _ = _predict_yield_distribution(
        model, _model_inputs(X, environmental, idx_val), target_scaler
    )
    calibration_raw, calibration_std = _predict_yield_distribution(
        model, _model_inputs(X, environmental, idx_cal), target_scaler
    )
    test_raw, test_std = _predict_yield_distribution(
        model, _model_inputs(X, environmental, idx_test), target_scaler
    )
    calibrator = RegionalCalibrator().fit(
        val_raw,
        y[idx_val],
        meta.iloc[idx_val]["region"].to_numpy(),
    )
    test_calibrated = calibrator.predict(
        test_raw,
        meta.iloc[idx_test]["region"].to_numpy(),
    )
    metrics_raw = regression_metrics(y[idx_test], test_raw)
    metrics_calibrated = regression_metrics(y[idx_test], test_calibrated)
    interval_calibrator = None
    calibrated_lower = calibrated_upper = None
    interval_report = None
    if calibration_std is not None and test_std is not None:
        interval_calibrator = ConformalIntervalCalibrator(coverage=cfg.interval_coverage).fit(
            y[idx_cal],
            calibrator.predict(
                calibration_raw,
                meta.iloc[idx_cal]["region"].to_numpy(),
            ),
            calibration_std,
        )
        calibrated_lower, calibrated_upper = interval_calibrator.predict(test_calibrated, test_std)
        interval_report = {
            "target_coverage": cfg.interval_coverage,
            "calibration_quantile": interval_calibrator.quantile_,
            "calibration_samples": interval_calibrator.n_calibration_samples_,
            **interval_metrics(y[idx_test], calibrated_lower, calibrated_upper),
        }

    test_inputs = _model_inputs(X, environmental, idx_test)
    robustness = robustness_stress_test(
        lambda perturbed: _predict_yield_distribution(
            model, perturbed, target_scaler
        )[0],
        test_inputs,
        y[idx_test],
        seed=cfg.random_seed,
    )
    robustness["Model"] = "YieldNet-ST"
    robustness["split_id"] = split_id
    robustness.to_csv(cfg.metrics_dir / "robustness_scenarios.csv", index=False)

    region_summary, map_kind = create_region_prediction_visualization(
        test_metadata,
        test_calibrated,
        cfg.maps_dir / "yield_prediction_map.png",
        boundary_path=cfg.raw_dir / "regions.geojson",
        summary_path=cfg.maps_dir / "regional_yield_summary.csv",
        actual=y[idx_test],
    )
    region_summary["split_id"] = split_id
    region_summary["split_strategy"] = cfg.validation_strategy
    region_summary.to_csv(cfg.maps_dir / "regional_yield_summary.csv", index=False)
    save_metrics(
        {
            "split_id": split_id,
            "map_output": str(cfg.maps_dir / "yield_prediction_map.png"),
            "map_type": map_kind,
            "boundary_file": str(cfg.raw_dir / "regions.geojson")
            if (cfg.raw_dir / "regions.geojson").is_file()
            else None,
        },
        cfg.maps_dir / "prediction_map_metadata.json",
    )

    model.save(cfg.models_dir / "yieldnet_st.keras")
    dump(target_scaler, cfg.models_dir / "target_scaler.joblib")
    dump(feature_scaler, cfg.models_dir / "satellite_feature_scaler.joblib")
    dump(environmental_processor, cfg.models_dir / "environmental_preprocessor.joblib")
    save_metrics(
        {
            "selection_method": "mutual information fitted on training partition only",
            "selected_count": len(environmental_processor.feature_names),
            "selected_features_and_scores": environmental_processor.selection_scores_,
        },
        cfg.metrics_dir / "environmental_feature_selection.json",
    )
    dump(calibrator, cfg.models_dir / "regional_calibrator.joblib")
    if interval_calibrator is not None:
        dump(interval_calibrator, cfg.models_dir / "conformal_interval_calibrator.joblib")
    save_metrics(
        {
            "evaluation_split_id": split_id,
            "validation_strategy": cfg.validation_strategy,
            "data_source": sorted(meta["data_source"].astype(str).unique().tolist()),
            "selected_environmental_features": environmental_processor.feature_names,
            "sample_counts": {
                "train": int(len(idx_train)),
                "validation": int(len(idx_val)),
                "calibration": int(len(idx_cal)),
                "test": int(len(idx_test)),
            },
            "partitions": _partition_summary(
                meta,
                {
                    "train": idx_train,
                    "validation": idx_val,
                    "calibration": idx_cal,
                    "test": idx_test,
                },
            ),
            "raw": metrics_raw,
            "calibrated": metrics_calibrated,
            "uncertainty": interval_report,
        },
        cfg.metrics_dir / "proposed_single_split_metrics.json",
    )
    plot_loss(history, cfg.plots_dir / "training_loss.png")
    plot_actual_vs_pred(
        y[idx_test].reshape(-1),
        test_calibrated.reshape(-1),
        cfg.plots_dir / "actual_vs_predicted_calibrated.png",
    )
    if interval_report is not None:
        plot_prediction_intervals(
            y[idx_test],
            test_calibrated,
            calibrated_lower,
            calibrated_upper,
            cfg.plots_dir / "prediction_intervals.png",
            coverage=cfg.interval_coverage,
        )
    prediction_frame = test_metadata.copy()
    prediction_frame["yield_actual_t_ha"] = np.asarray(y[idx_test]).reshape(-1)
    prediction_frame["yield_predicted_raw_t_ha"] = test_raw.reshape(-1)
    prediction_frame["yield_predicted_calibrated_t_ha"] = test_calibrated.reshape(-1)
    prediction_frame["Model"] = "YieldNet-ST"
    prediction_frame["split_id"] = split_id
    prediction_frame["split_strategy"] = cfg.validation_strategy
    if test_std is not None:
        prediction_frame["yield_predictive_std_t_ha"] = test_std.reshape(-1)
    if calibrated_lower is not None and calibrated_upper is not None:
        prediction_frame["yield_interval_lower_t_ha"] = calibrated_lower
        prediction_frame["yield_interval_upper_t_ha"] = calibrated_upper
    prediction_frame.to_csv(cfg.predictions_dir / "test_predictions.csv", index=False)
    _write_phase3_prediction_reports(cfg, split_id)
    explain_n = min(64, len(idx_test))
    explain_inputs = [value[:explain_n] for value in test_inputs]
    weights = attention_scores(model, explain_inputs)
    plot_attention(weights, cfg.plots_dir / "attention_temporal_importance.png")
    importance_n = min(40, len(idx_test))
    names, scores = permutation_feature_importance(
        model,
        [value[:importance_n] for value in test_inputs],
        y_test_s[:importance_n],
        scaler=target_scaler,
        channel_names=FEATURE_NAMES,
    )
    plot_feature_importance(
        names,
        scores,
        cfg.plots_dir / "feature_importance_permutation.png",
        title="Satellite Channel Permutation Importance",
    )
    env_names, env_scores = environmental_permutation_importance(
        model,
        explain_inputs,
        y_test_s[:explain_n],
        environmental_processor.feature_names,
        scaler=target_scaler,
    )
    plot_feature_importance(
        env_names,
        env_scores,
        cfg.plots_dir / "environmental_feature_importance.png",
        title="Environmental Feature Permutation Importance",
    )
    spatial_scores = spatial_permutation_importance(
        model,
        explain_inputs,
        y_test_s[:explain_n],
        scaler=target_scaler,
        n_repeats=1,
    )
    plot_spatial_attribution(
        spatial_scores,
        cfg.plots_dir / "spatial_feature_attribution.png",
    )
    return model, metrics_raw, metrics_calibrated


def _scale_targets(y, train_indices, validation_indices, test_indices):
    from sklearn.preprocessing import MinMaxScaler

    scaler = MinMaxScaler()
    y_train = scaler.fit_transform(np.asarray(y)[train_indices])
    y_validation = scaler.transform(np.asarray(y)[validation_indices])
    y_test = scaler.transform(np.asarray(y)[test_indices])
    return y_train, y_validation, y_test, scaler


def flatten_for_ml(X, environmental=None):
    """Pool each satellite patch into a compact 4x4 spatial descriptor."""
    X = np.asarray(X)
    if X.ndim != 5:
        raise ValueError("Expected satellite tensors shaped N x T x H x W x C.")
    n, time_steps, height, width, channels = X.shape
    pooled = np.empty((n, time_steps, 4, 4, channels), dtype=np.float32)
    for row in range(4):
        top, bottom = row * height // 4, (row + 1) * height // 4
        for column in range(4):
            left, right = column * width // 4, (column + 1) * width // 4
            pooled[:, :, row, column] = X[:, :, top:bottom, left:right].mean(axis=(2, 3))
    tabular = pooled.reshape(n, -1)
    if environmental is not None:
        tabular = np.concatenate((tabular, np.asarray(environmental, dtype=np.float32)), axis=1)
    return tabular


def _baseline_feature_frame(X_raw, metadata):
    satellite = flatten_for_ml(X_raw)
    satellite_names = baseline_feature_names(
        X_raw.shape[1], FEATURE_NAMES, environmental_names=[]
    )
    frame = pd.DataFrame(satellite, columns=satellite_names)
    environmental_columns = [
        column for column in metadata.columns if column.startswith(ENVIRONMENT_PREFIXES)
    ]
    categorical = ["crop", "season"] + [
        column
        for column in environmental_columns
        if not pd.api.types.is_numeric_dtype(metadata[column])
    ]
    categorical = [column for column in dict.fromkeys(categorical) if column in metadata]
    numeric_environmental = [
        column
        for column in environmental_columns
        if column not in categorical and pd.api.types.is_numeric_dtype(metadata[column])
    ]
    for column in categorical + numeric_environmental:
        frame[column] = metadata[column].reset_index(drop=True)
    return frame, satellite_names, numeric_environmental, categorical


def _baseline_mutual_information(X, y):
    return baseline_mutual_information(X, y, random_state=CFG.random_seed)


def _baseline_pipeline(preprocessor, estimator, selected_features=48, random_state=42):
    return Pipeline(
        [
            ("preprocess", preprocessor),
            (
                "select_features",
                SelectKBest(
                    score_func=MutualInfoScoreFunc(random_state=random_state),
                    k=selected_features,
                ),
            ),
            ("estimator", estimator),
        ]
    )


def _baseline_preprocessor(satellite_names, numeric_environmental, categorical_environmental):
    satellite_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ]
    )
    environmental_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    transformers = [("satellite", satellite_pipeline, satellite_names)]
    if numeric_environmental:
        transformers.append(("environmental", environmental_pipeline, numeric_environmental))
    if categorical_environmental:
        transformers.append(("categorical", categorical_pipeline, categorical_environmental))
    return ColumnTransformer(
        transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def _baseline_cv_splits(metadata, train_indices, strategy, max_folds):
    frame = metadata.iloc[train_indices].reset_index(drop=True)
    years = pd.to_numeric(frame["year"]).to_numpy()
    unique_years = np.sort(np.unique(years))
    if strategy == "temporal" and len(unique_years) >= 3:
        n_splits = min(max_folds, max(2, len(unique_years) - 2))
        splitter = TimeSeriesSplit(n_splits=n_splits)
        splits = []
        for train_year_indices, validation_year_indices in splitter.split(unique_years):
            train_years = unique_years[train_year_indices]
            validation_years = unique_years[validation_year_indices]
            train_local = np.flatnonzero(np.isin(years, train_years))
            validation_local = np.flatnonzero(np.isin(years, validation_years))
            splits.append((train_local, validation_local))
        return splits

    groups = frame["region"].astype(str).to_numpy()
    n_splits = min(max_folds, len(np.unique(groups)))
    if n_splits < 2:
        raise ValueError("Baseline tuning requires at least two training regions or years.")
    return list(GroupKFold(n_splits=n_splits).split(np.zeros(len(frame)), groups=groups))


def train_baselines(cfg=CFG):
    cfg.make_dirs()
    X_raw, y, meta = load_or_create_dataset(cfg)
    idx_train, _, _, idx_test = make_train_validation_calibration_test_split(
        meta,
        strategy=cfg.validation_strategy,
        seed=cfg.random_seed,
    )
    test_metadata = meta.iloc[idx_test].reset_index(drop=True)
    split_id = evaluation_split_id(test_metadata, y[idx_test], cfg.validation_strategy)
    feature_frame, satellite_names, numeric_environmental, categorical_environmental = (
        _baseline_feature_frame(X_raw, meta)
    )
    X_train = feature_frame.iloc[idx_train]
    X_test = feature_frame.iloc[idx_test]
    y_train, y_test = y[idx_train].reshape(-1), y[idx_test].reshape(-1)

    print(f"Training samples: {len(X_train)}", flush=True)
    print(f"Features per sample: {X_train.shape[1]}", flush=True)

    preprocessor = _baseline_preprocessor(
        satellite_names,
        numeric_environmental,
        categorical_environmental,
    )
    models = {
        "RandomForest": (
            _baseline_pipeline(
                preprocessor,
                RandomForestRegressor(random_state=cfg.random_seed, n_jobs=2),
                cfg.baseline_feature_selection_k,
                random_state=cfg.random_seed,
            ),
            {
                "estimator__n_estimators": [100, 200, 300],
                "estimator__max_depth": [None, 8, 12, 20],
                "estimator__min_samples_leaf": [1, 2, 4],
                "estimator__max_features": ["sqrt", 0.25, 0.5, 0.75],
            },
        ),
        "SVR": (
            _baseline_pipeline(
                preprocessor,
                SVR(kernel="rbf"),
                cfg.baseline_feature_selection_k,
                random_state=cfg.random_seed,
            ),
            {
                "estimator__C": [1, 10, 50, 100],
                "estimator__epsilon": [0.01, 0.05, 0.1],
                "estimator__gamma": ["scale", 0.01, 0.1],
            },
        ),
    }
    if XGBRegressor is not None:
        models["XGBoost"] = (
            _baseline_pipeline(
                preprocessor,
                XGBRegressor(
                    random_state=cfg.random_seed,
                    objective="reg:squarederror",
                    n_jobs=2,
                    tree_method="hist",
                    verbosity=0,
                ),
                cfg.baseline_feature_selection_k,
                random_state=cfg.random_seed,
            ),
            {
                "estimator__n_estimators": [100, 200, 300],
                "estimator__max_depth": [2, 3, 5, 7],
                "estimator__learning_rate": [0.02, 0.05, 0.1],
                "estimator__subsample": [0.7, 0.85, 1.0],
                "estimator__colsample_bytree": [0.7, 0.85, 1.0],
            },
        )

    rows = []
    prediction_frames = []
    selection_report = {}
    cv_splits = _baseline_cv_splits(
        meta,
        idx_train,
        cfg.validation_strategy,
        cfg.folds,
    )
    for name, (estimator, parameter_space) in models.items():
        print(f"\nTuning {name} with {len(cv_splits)} leakage-aware folds...", flush=True)
        search = RandomizedSearchCV(
            estimator,
            param_distributions=parameter_space,
            n_iter=cfg.baseline_search_iter,
            scoring="neg_mean_absolute_error",
            cv=cv_splits,
            random_state=cfg.random_seed,
            n_jobs=1,
            refit=True,
        )
        search.fit(X_train, y_train)
        model = search.best_estimator_
        prediction = model.predict(X_test)
        metrics = regression_metrics(y_test, prediction)
        rows.append(
            {
                "Model": name,
                "split_id": split_id,
                "ValidationStrategy": cfg.validation_strategy,
                "DataSource": ",".join(sorted(meta["data_source"].astype(str).unique())),
                "TuningCV_MAE": float(-search.best_score_),
                **metrics,
            }
        )
        prediction_frame = test_metadata.copy()
        prediction_frame["yield_actual_t_ha"] = y_test
        prediction_frame["yield_predicted_t_ha"] = np.asarray(prediction).reshape(-1)
        prediction_frame["Model"] = name
        prediction_frame["split_id"] = split_id
        prediction_frame["split_strategy"] = cfg.validation_strategy
        prediction_frames.append(prediction_frame)
        selection_report[name] = {
            "best_params": search.best_params_,
            "training_cv_mae": float(-search.best_score_),
        }
        fitted_preprocessor = model.named_steps["preprocess"]
        all_feature_names = fitted_preprocessor.get_feature_names_out().tolist()
        feature_selector = model.named_steps["select_features"]
        selected_feature_names = [
            feature_name
            for feature_name, keep in zip(all_feature_names, feature_selector.get_support())
            if keep
        ]
        selection_report[name]["selected_features"] = selected_feature_names
        dump(model, cfg.models_dir / f"{name.lower()}_baseline.joblib")
        print(f"{name} best parameters: {search.best_params_}", flush=True)
        print(f"{name} held-out metrics: {metrics}", flush=True)
        if name in ("RandomForest", "XGBoost"):
            transformed_test = fitted_preprocessor.transform(X_test)
            transformed_test = feature_selector.transform(transformed_test)
            plot_tree_shap_summary(
                model.named_steps["estimator"],
                transformed_test,
                selected_feature_names,
                cfg.plots_dir / f"{name.lower()}_shap_summary.png",
            )

    metrics_frame = pd.DataFrame(rows)
    metrics_frame.to_csv(cfg.metrics_dir / "baseline_metrics.csv", index=False)
    if prediction_frames:
        pd.concat(prediction_frames, ignore_index=True).to_csv(
            cfg.predictions_dir / "baseline_test_predictions.csv", index=False
        )
        _write_phase3_prediction_reports(cfg, split_id)
    with (cfg.metrics_dir / "baseline_model_selection.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "validation_strategy": cfg.validation_strategy,
                "tuning_folds": len(cv_splits),
                "data_source": sorted(meta["data_source"].astype(str).unique().tolist()),
                "models": selection_report,
            },
            handle,
            indent=2,
        )
    if not metrics_frame.empty:
        plot_metric_bars(
            metrics_frame,
            cfg.plots_dir / "baseline_rmse_comparison.png",
            "RMSE",
        )
    print("\nBaseline training completed!", flush=True)
    return metrics_frame


def run_cross_validation(cfg=CFG):
    set_seed(cfg.random_seed)
    cfg.make_dirs()
    X_raw, y, meta = load_or_create_dataset(cfg)
    rows = []
    n_splits = cfg.folds
    if cfg.cv_strategy == "temporal":
        n_years = pd.to_numeric(meta["year"]).nunique()
        if n_years < 6:
            raise ValueError(
                "Temporal uncertainty-aware cross-validation needs at least six distinct years."
            )
        n_splits = min(cfg.folds, n_years - 4)
    folds = make_kfold_indices(
        meta,
        n_splits,
        cfg.random_seed,
        strategy=cfg.cv_strategy,
    )
    for fold, (outer_train, test_indices) in enumerate(folds, start=1):
        inner_meta = meta.iloc[outer_train].reset_index(drop=True)
        train_local, validation_local, calibration_local = (
            make_train_validation_calibration_split(
                inner_meta,
                strategy=cfg.cv_strategy,
                seed=cfg.random_seed + fold,
            )
        )
        train_indices = outer_train[train_local]
        validation_indices = outer_train[validation_local]
        calibration_indices = outer_train[calibration_local]
        X, environmental, _, _ = _prepare_inputs(X_raw, meta, train_indices, y, cfg)
        y_train, y_validation, y_test, target_scaler = _scale_targets(
            y, train_indices, validation_indices, test_indices
        )
        model = build_yieldnet_st(
            X.shape[1:],
            cfg.dropout,
            cfg.l2_weight,
            cfg.learning_rate,
            environmental_dim=environmental.shape[1],
            temporal_encoder=cfg.temporal_encoder,
            uncertainty=cfg.uncertainty,
        )
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=cfg.patience, restore_best_weights=True
            )
        ]
        model.fit(
            _model_inputs(X, environmental, train_indices),
            y_train,
            validation_data=(
                _model_inputs(X, environmental, validation_indices),
                y_validation,
            ),
            epochs=cfg.epochs,
            batch_size=cfg.batch_size,
            callbacks=callbacks,
            verbose=0,
        )
        calibration_prediction, calibration_std = _predict_yield_distribution(
            model,
            _model_inputs(X, environmental, calibration_indices),
            target_scaler,
        )
        predictions, prediction_std = _predict_yield_distribution(
            model,
            _model_inputs(X, environmental, test_indices),
            target_scaler,
        )
        metrics = regression_metrics(y[test_indices], predictions)
        fold_result = {"Fold": fold, "Strategy": cfg.cv_strategy, **metrics}
        if calibration_std is not None and prediction_std is not None:
            interval_calibrator = ConformalIntervalCalibrator(
                coverage=cfg.interval_coverage
            ).fit(y[calibration_indices], calibration_prediction, calibration_std)
            lower, upper = interval_calibrator.predict(predictions, prediction_std)
            fold_result.update(interval_metrics(y[test_indices], lower, upper))
        rows.append(fold_result)

    metrics_frame = pd.DataFrame(rows)
    metrics_frame.to_csv(cfg.metrics_dir / "cross_validation_metrics.csv", index=False)
    metric_columns = [
        column
        for column in (
            "RMSE",
            "MAE",
            "R2",
            "MAPE",
            "WAPE",
            "Coverage",
            "MeanIntervalWidth",
        )
        if column in metrics_frame
    ]
    save_metrics(
        {
            "strategy": cfg.cv_strategy,
            "folds": int(len(metrics_frame)),
            "interval_target_coverage": cfg.interval_coverage if "Coverage" in metrics_frame else None,
            "data_source": sorted(meta["data_source"].astype(str).unique().tolist()),
            "mean": metrics_frame[metric_columns].mean().to_dict(),
            "std": metrics_frame[metric_columns].std().to_dict(),
        },
        cfg.metrics_dir / "cross_validation_summary.json",
    )
    return metrics_frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train YieldFusionAI models")
    parser.add_argument(
        "--mode", choices=["proposed", "baselines", "cv", "all"], default="all"
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs")
    parser.add_argument(
        "--validation",
        choices=["random", "temporal", "spatial"],
        default=None,
        help="Holdout strategy for proposed model and baselines",
    )
    parser.add_argument(
        "--cv-strategy",
        choices=["stratified", "spatial", "temporal"],
        default=None,
        help="Cross-validation split strategy",
    )
    parser.add_argument(
        "--temporal-encoder",
        choices=["bilstm", "tcn"],
        default=None,
        help="Temporal sequence encoder for YieldNet-ST",
    )
    parser.add_argument(
        "--interval-coverage",
        type=float,
        default=None,
        help="Target split-conformal interval coverage, such as 0.90",
    )
    parser.add_argument(
        "--baseline-search-iter",
        type=int,
        default=None,
        help="Number of baseline hyperparameter configurations to sample",
    )
    parser.add_argument(
        "--no-uncertainty",
        action="store_true",
        help="Train a point-regression head instead of a distribution head",
    )
    args = parser.parse_args()
    if args.epochs is not None:
        CFG.epochs = args.epochs
    if args.validation is not None:
        CFG.validation_strategy = args.validation
    if args.cv_strategy is not None:
        CFG.cv_strategy = args.cv_strategy
    if args.temporal_encoder is not None:
        CFG.temporal_encoder = args.temporal_encoder
    if args.interval_coverage is not None:
        CFG.interval_coverage = args.interval_coverage
    if args.baseline_search_iter is not None:
        CFG.baseline_search_iter = args.baseline_search_iter
    if args.no_uncertainty:
        CFG.uncertainty = False
    if args.mode in ("proposed", "all"):
        print(train_proposed_single_split(CFG)[1:])
    if args.mode in ("baselines", "all"):
        print(train_baselines(CFG))
    if args.mode in ("cv", "all"):
        print(run_cross_validation(CFG))
