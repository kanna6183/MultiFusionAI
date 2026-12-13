"""Spatially blocked cross-validation, LODO evaluation, and regional bias diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from .evaluate import clustered_bootstrap_metrics, regression_metrics


def assign_geographic_blocks(meta, n_blocks=5, seed=42):
    """Cluster unique regions by centroid coordinates into contiguous spatial blocks."""
    if not {"region", "latitude", "longitude"}.issubset(meta.columns):
        raise ValueError("Metadata requires region, latitude, and longitude for spatial blocking.")
    region_coords = (
        meta[["region", "latitude", "longitude"]]
        .drop_duplicates("region")
        .sort_values("region")
        .reset_index(drop=True)
    )
    if len(region_coords) < n_blocks:
        raise ValueError(f"Need at least {n_blocks} unique regions for {n_blocks} spatial blocks.")
    coords = StandardScaler().fit_transform(region_coords[["latitude", "longitude"]].to_numpy())
    km = KMeans(n_clusters=int(n_blocks), n_init=20, random_state=int(seed))
    region_coords["spatial_block"] = [f"GeoBlock_{c + 1}" for c in km.fit_predict(coords)]
    mapping = dict(zip(region_coords["region"].astype(str), region_coords["spatial_block"]))
    return mapping, region_coords


def make_geographic_block_folds(meta, n_blocks=5, seed=42):
    """Return [(train_idx, test_idx, block_name), ...] holding out entire geographic blocks."""
    mapping, _ = assign_geographic_blocks(meta, n_blocks=n_blocks, seed=seed)
    blocks = meta["region"].astype(str).map(mapping).to_numpy()
    folds = []
    for block_name in sorted(set(blocks)):
        test_idx = np.flatnonzero(blocks == block_name)
        train_idx = np.flatnonzero(blocks != block_name)
        folds.append((np.sort(train_idx), np.sort(test_idx), block_name))
    return folds, mapping


def make_lodo_splits(meta):
    """Return Leave-One-District-Out splits [(train_idx, test_idx, region), ...]."""
    regions = meta["region"].astype(str).to_numpy()
    splits = []
    for region in sorted(np.unique(regions)):
        test_idx = np.flatnonzero(regions == region)
        train_idx = np.flatnonzero(regions != region)
        splits.append((np.sort(train_idx), np.sort(test_idx), region))
    return splits


def subgroup_bias_and_error(meta, y_true, y_pred, group_col="spatial_block"):
    """Compute per-subgroup RMSE, MAE, R2, and signed bias (pred - actual)."""
    frame = meta.reset_index(drop=True).copy()
    frame["_actual"] = np.asarray(y_true, dtype=float).reshape(-1)
    frame["_pred"] = np.asarray(y_pred, dtype=float).reshape(-1)
    rows = []
    for grp, idx in frame.groupby(group_col, sort=True).indices.items():
        sub = frame.iloc[list(idx)]
        act = sub["_actual"].to_numpy()
        prd = sub["_pred"].to_numpy()
        metrics = regression_metrics(act, prd)
        rows.append(
            {
                group_col: str(grp),
                "Samples": int(len(sub)),
                "MeanActual": float(np.mean(act)),
                "MeanPredicted": float(np.mean(prd)),
                "MeanBias": float(np.mean(prd - act)),
                **metrics,
            }
        )
    return pd.DataFrame(rows)


def summarize_oof_predictions(meta, y_true, oof_preds, model_name, seed=42):
    """Compute pooled OOF metrics + region-cluster bootstrap 95% confidence intervals."""
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    oof_preds = np.asarray(oof_preds, dtype=float).reshape(-1)
    overall = regression_metrics(y_true, oof_preds)
    overall["MeanBias"] = float(np.mean(oof_preds - y_true))
    groups = meta["region"].astype(str).to_numpy()
    boot = clustered_bootstrap_metrics(
        y_true,
        oof_preds,
        groups=groups,
        n_resamples=500,
        confidence=0.95,
        seed=seed,
    )
    ci_map = {}
    for _, row in boot.iterrows():
        ci_map[f"{row['Metric']}_CI_Lower"] = float(row["CI_Lower"])
        ci_map[f"{row['Metric']}_CI_Upper"] = float(row["CI_Upper"])
    return {"Model": model_name, "Samples": int(len(y_true)), **overall, **ci_map}, boot
