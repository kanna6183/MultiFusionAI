import hashlib
import json

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .config import CFG


def regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + 1e-6))) * 100)
    wape = float(np.sum(np.abs(y_true - y_pred)) / (np.sum(np.abs(y_true)) + 1e-6) * 100)
    return {"RMSE": rmse, "MAE": mae, "R2": r2, "MAPE": mape, "WAPE": wape}


def interval_metrics(y_true, lower, upper):
    y_true = np.asarray(y_true).reshape(-1)
    lower = np.asarray(lower).reshape(-1)
    upper = np.asarray(upper).reshape(-1)
    if not (len(y_true) == len(lower) == len(upper)):
        raise ValueError("Labels and prediction interval bounds must align.")
    return {
        "Coverage": float(np.mean((y_true >= lower) & (y_true <= upper))),
        "MeanIntervalWidth": float(np.mean(upper - lower)),
    }


def evaluation_split_id(metadata, y_true, strategy):
    """Stable identifier for preventing reports from comparing different holdouts."""
    frame = metadata.reset_index(drop=True)
    target = np.asarray(y_true).reshape(-1)
    if len(frame) != len(target):
        raise ValueError("Metadata rows and evaluation labels must align.")
    sample_ids = (
        frame["sample_id"].astype(str).tolist()
        if "sample_id" in frame
        else [str(i) for i in range(len(frame))]
    )
    records = sorted(
        (sample_id, float(value)) for sample_id, value in zip(sample_ids, target)
    )
    payload = json.dumps(
        {"strategy": strategy, "observations": records}, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def grouped_regression_metrics(
    metadata,
    y_true,
    y_pred,
    model_name,
    group_columns=("crop", "season", "region", "year"),
    lower=None,
    upper=None,
):
    metadata = metadata.reset_index(drop=True)
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    if len(metadata) != len(y_true) or len(y_true) != len(y_pred):
        raise ValueError("Metadata, labels, and predictions must align.")
    rows = []
    for column in group_columns:
        if column not in metadata:
            continue
        for value, group in metadata.groupby(
            column, dropna=False, sort=True
        ).indices.items():
            indices = np.asarray(group, dtype=int)
            row = {
                "Model": model_name,
                "GroupBy": column,
                "Group": str(value),
                "Samples": int(len(indices)),
                **regression_metrics(y_true[indices], y_pred[indices]),
            }
            if lower is not None and upper is not None:
                row.update(
                    interval_metrics(
                        y_true[indices],
                        np.asarray(lower)[indices],
                        np.asarray(upper)[indices],
                    )
                )
            rows.append(row)
    return pd.DataFrame(rows)


def clustered_bootstrap_metrics(
    y_true,
    y_pred,
    groups=None,
    lower=None,
    upper=None,
    n_resamples=500,
    confidence=0.95,
    seed=42,
):
    """Cluster-bootstrap metric intervals, resampling regions when possible."""
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    if len(y_true) != len(y_pred) or len(y_true) == 0:
        raise ValueError("Bootstrap labels and predictions must align and be non-empty.")
    if (lower is None) != (upper is None):
        raise ValueError("Provide both lower and upper bounds for interval bootstrapping.")
    if lower is not None:
        lower = np.asarray(lower).reshape(-1)
        upper = np.asarray(upper).reshape(-1)
        if len(lower) != len(y_true) or len(upper) != len(y_true):
            raise ValueError("Bootstrap interval bounds must align with labels.")

    def metrics_for(indices):
        metrics = regression_metrics(y_true[indices], y_pred[indices])
        if lower is not None:
            metrics.update(
                interval_metrics(y_true[indices], lower[indices], upper[indices])
            )
        return metrics

    if groups is None:
        groups = np.arange(len(y_true))
    groups = np.asarray(groups).astype(str).reshape(-1)
    if len(groups) != len(y_true):
        raise ValueError("Bootstrap groups must align with labels and predictions.")

    unique_groups = np.unique(groups)
    grouped = len(unique_groups) > 1
    rng = np.random.default_rng(seed)
    point = metrics_for(np.arange(len(y_true)))
    samples = {name: [] for name in point}
    for _ in range(n_resamples):
        if grouped:
            chosen = rng.choice(unique_groups, size=len(unique_groups), replace=True)
            indices = np.concatenate([np.flatnonzero(groups == group) for group in chosen])
        else:
            indices = rng.integers(0, len(y_true), size=len(y_true))
        for name, value in metrics_for(indices).items():
            samples[name].append(value)

    tail = (1.0 - confidence) * 50.0
    rows = []
    for name, values in samples.items():
        lower_bound, upper_bound = np.nanpercentile(values, [tail, 100.0 - tail])
        rows.append(
            {
                "Metric": name,
                "Estimate": point[name],
                "CI_Lower": float(lower_bound),
                "CI_Upper": float(upper_bound),
                "Confidence": confidence,
                "ResamplingUnit": "region" if grouped else "sample",
                "Resamples": int(n_resamples),
            }
        )
    return pd.DataFrame(rows)


def save_metrics(metrics, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

def plot_actual_vs_pred(y_true, y_pred, out_path):
    plt.figure(figsize=(6, 5))
    plt.scatter(y_true, y_pred, alpha=0.75)
    mn = min(float(np.min(y_true)), float(np.min(y_pred)))
    mx = max(float(np.max(y_true)), float(np.max(y_pred)))
    plt.plot([mn, mx], [mn, mx], linestyle="--")
    plt.xlabel("Actual Yield")
    plt.ylabel("Predicted Yield")
    plt.title("Actual vs Predicted Crop Yield")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

def plot_loss(history, out_path):
    plt.figure(figsize=(7, 4))
    plt.plot(history.history.get("loss", []), label="Training loss")
    if "val_loss" in history.history:
        plt.plot(history.history["val_loss"], label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

def plot_metric_bars(df, out_path, metric="RMSE"):
    plt.figure(figsize=(8, 4))
    plt.bar(df["Model"], df[metric])
    plt.xticks(rotation=30, ha="right")
    plt.ylabel(metric)
    plt.title(f"Model Comparison by {metric}")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_prediction_intervals(y_true, y_pred, lower, upper, out_path, coverage=0.90):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    lower = np.asarray(lower).reshape(-1)
    upper = np.asarray(upper).reshape(-1)
    order = np.argsort(y_pred)
    positions = np.arange(len(order))
    plt.figure(figsize=(9, 5))
    plt.fill_between(
        positions,
        lower[order],
        upper[order],
        alpha=0.25,
        label=f"Calibrated {coverage:.0%} interval",
    )
    plt.plot(positions, y_pred[order], label="Predicted yield", linewidth=1.5)
    plt.scatter(positions, y_true[order], label="Observed yield", s=18, alpha=0.8)
    plt.xlabel("Test samples (ordered by predicted yield)")
    plt.ylabel("Yield (tonnes / hectare)")
    plt.title("Yield predictions with calibrated uncertainty intervals")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def robustness_stress_test(
    predict_mean,
    inputs,
    y_true,
    noise_levels=(0.05, 0.10, 0.20),
    seed=42,
):
    """Measure sensitivity to standardized image noise, missing dates, and masked env inputs."""
    if not isinstance(inputs, (tuple, list)) or len(inputs) < 2:
        raise ValueError("Robustness stress tests require satellite and environmental inputs.")
    satellite = np.asarray(inputs[0])
    environmental = np.asarray(inputs[1])
    y_true = np.asarray(y_true).reshape(-1)
    baseline_prediction = np.asarray(predict_mean(inputs)).reshape(-1)
    baseline = regression_metrics(y_true, baseline_prediction)
    rows = [{"Scenario": "baseline", "Parameter": "none", **baseline}]
    rng = np.random.default_rng(seed)

    for noise_level in noise_levels:
        perturbed = [np.array(value, copy=True) for value in inputs]
        perturbed[0] += rng.normal(0.0, noise_level, size=satellite.shape).astype(np.float32)
        metrics = regression_metrics(y_true, predict_mean(perturbed))
        rows.append(
            {
                "Scenario": "satellite_gaussian_noise",
                "Parameter": f"{noise_level:g}_training_std",
                "DeltaRMSE": metrics["RMSE"] - baseline["RMSE"],
                "DeltaMAE": metrics["MAE"] - baseline["MAE"],
                **metrics,
            }
        )

    for time_index in range(satellite.shape[1]):
        perturbed = [np.array(value, copy=True) for value in inputs]
        perturbed[0][:, time_index] = 0.0
        metrics = regression_metrics(y_true, predict_mean(perturbed))
        rows.append(
            {
                "Scenario": "one_temporal_step_zeroed",
                "Parameter": int(time_index + 1),
                "DeltaRMSE": metrics["RMSE"] - baseline["RMSE"],
                "DeltaMAE": metrics["MAE"] - baseline["MAE"],
                **metrics,
            }
        )

    perturbed = [np.array(value, copy=True) for value in inputs]
    perturbed[1] = np.zeros_like(environmental)
    metrics = regression_metrics(y_true, predict_mean(perturbed))
    rows.append(
        {
            "Scenario": "environmental_inputs_zeroed",
            "Parameter": "standardized_zero",
            "DeltaRMSE": metrics["RMSE"] - baseline["RMSE"],
            "DeltaMAE": metrics["MAE"] - baseline["MAE"],
            **metrics,
        }
    )
    return pd.DataFrame(rows)
