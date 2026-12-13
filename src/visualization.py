"""Regional yield analytics and geometry-aware prediction visualizations."""

from pathlib import Path
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def summarize_region_predictions(metadata, predictions, actual=None):
    frame = metadata.reset_index(drop=True).copy()
    predictions = np.asarray(predictions).reshape(-1)
    if len(frame) != len(predictions):
        raise ValueError("Metadata rows and predictions must align.")
    frame["prediction"] = predictions
    if actual is not None:
        actual = np.asarray(actual).reshape(-1)
        if len(actual) != len(frame):
            raise ValueError("Metadata rows and actual yields must align.")
        frame["actual"] = actual
        frame["absolute_error"] = np.abs(frame["actual"] - frame["prediction"])
    aggregations = {
        "Samples": ("prediction", "size"),
        "MeanPredictedYield": ("prediction", "mean"),
        "StdPredictedYield": ("prediction", "std"),
    }
    if actual is not None:
        aggregations.update(
            {
                "MeanActualYield": ("actual", "mean"),
                "MeanAbsoluteError": ("absolute_error", "mean"),
            }
        )
    summary = frame.groupby("region", as_index=False, dropna=False).agg(**aggregations)
    summary["region"] = summary["region"].astype(str)
    for latitude_name, longitude_name in (
        ("latitude", "longitude"),
        ("centroid_latitude", "centroid_longitude"),
    ):
        if latitude_name in frame and longitude_name in frame:
            coordinates = frame.groupby("region", as_index=False).agg(
                latitude=(latitude_name, "mean"),
                longitude=(longitude_name, "mean"),
            )
            coordinates["region"] = coordinates["region"].astype(str)
            summary = summary.merge(coordinates, on="region", how="left")
            break
    return summary


def create_region_prediction_visualization(
    metadata,
    predictions,
    out_path,
    boundary_path=None,
    summary_path=None,
    actual=None,
    region_key="region",
):
    """Write a choropleth, coordinate plot, or honest region summary if geometry is absent."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = summarize_region_predictions(metadata, predictions, actual=actual)
    if summary_path is not None:
        Path(summary_path).parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(summary_path, index=False)

    if boundary_path is not None and Path(boundary_path).is_file():
        try:
            import geopandas as gpd
        except ImportError:  # pragma: no cover - optional geospatial dependency
            warnings.warn(
                "GeoPandas is unavailable; writing a coordinate or region summary instead of a polygon map.",
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            boundaries = gpd.read_file(boundary_path)
            if region_key not in boundaries:
                raise ValueError(f"Boundary file needs a '{region_key}' join column.")
            boundaries[region_key] = boundaries[region_key].astype(str)
            joined = boundaries.merge(
                summary,
                left_on=region_key,
                right_on="region",
                how="inner",
            )
            if joined.empty:
                warnings.warn(
                    "No test regions matched the boundary file; writing a regional summary instead.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            else:
                axis = joined.plot(
                    column="MeanPredictedYield",
                    cmap="YlGn",
                    legend=True,
                    edgecolor="white",
                    linewidth=0.4,
                    figsize=(9, 7),
                    missing_kwds={"color": "lightgrey", "label": "No prediction"},
                )
                axis.set_title("Mean predicted crop yield by region")
                axis.set_axis_off()
                plt.tight_layout()
                plt.savefig(out_path, dpi=250, bbox_inches="tight")
                plt.close()
                return summary, "polygon_map"

    if {"latitude", "longitude"}.issubset(summary.columns):
        coordinates = summary.dropna(subset=["latitude", "longitude"])
        if not coordinates.empty:
            plt.figure(figsize=(8, 6))
            points = plt.scatter(
                coordinates["longitude"],
                coordinates["latitude"],
                c=coordinates["MeanPredictedYield"],
                s=50 + 20 * np.sqrt(coordinates["Samples"]),
                cmap="YlGn",
                edgecolors="black",
                linewidths=0.4,
            )
            for _, row in coordinates.iterrows():
                plt.annotate(
                    str(row["region"]),
                    (row["longitude"], row["latitude"]),
                    xytext=(4, 4),
                    textcoords="offset points",
                    fontsize=8,
                )
            plt.colorbar(points, label="Mean predicted yield")
            plt.xlabel("Longitude")
            plt.ylabel("Latitude")
            plt.title("Regional crop-yield predictions")
            plt.tight_layout()
            plt.savefig(out_path, dpi=250)
            plt.close()
            return summary, "centroid_map"

    order = summary.sort_values("MeanPredictedYield")
    plt.figure(figsize=(9, 5))
    plt.bar(order["region"], order["MeanPredictedYield"], color="#669966")
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Mean predicted yield")
    plt.xlabel("Region identifier")
    plt.title("Regional yield summary (map geometry unavailable)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=250)
    plt.close()
    return summary, "regional_summary"


def make_geospatial_yield_placeholder(meta, predictions, out_path):
    """Backward-compatible alias for the geometry-aware regional visualization."""
    summary, _ = create_region_prediction_visualization(meta, predictions, out_path)
    return summary
