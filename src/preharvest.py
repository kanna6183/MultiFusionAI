"""Strictly causal pre-harvest dataset construction and daily NASA POWER weather aggregation."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
from pathlib import Path
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

from .config import CFG
from .dataset_builder import _align_scl, _read_satellite_file, _read_scl_file, _resolve_manifest_path
from .feature_engineering import construct_feature_tensor, summarize_phenology
from .preprocessing import SCL_CLEAR_CLASSES, fill_missing_observations, mask_sentinel_clouds, temporal_align
from .real_data import NASA_POWER_URL, _urlopen


@dataclass(frozen=True)
class ForecastHorizon:
    name: str
    cutoff_mm_dd: str
    lead_time_days_approx: int
    growth_stage: str
    description: str


PUNJAB_RICE_HORIZONS = {
    "early_aug15": ForecastHorizon(
        name="early_aug15",
        cutoff_mm_dd="08-15",
        lead_time_days_approx=60,
        growth_stage="Active tillering / early vegetative",
        description="Early-season pre-harvest forecast using June 1 - August 15 imagery and weather.",
    ),
    "mid_aug31": ForecastHorizon(
        name="mid_aug31",
        cutoff_mm_dd="08-31",
        lead_time_days_approx=45,
        growth_stage="Panicle initiation / booting",
        description="Mid-season pre-harvest forecast using June 1 - August 31 imagery and weather.",
    ),
    "late_sep30": ForecastHorizon(
        name="late_sep30",
        cutoff_mm_dd="09-30",
        lead_time_days_approx=15,
        growth_stage="Heading / flowering / early grain-filling",
        description="Late pre-harvest forecast using June 1 - September 30 imagery and weather (strictly pre-harvest).",
    ),
    "season_end": ForecastHorizon(
        name="season_end",
        cutoff_mm_dd="11-30",
        lead_time_days_approx=0,
        growth_stage="Maturity / post-harvest",
        description="Season-end baseline using June 1 - November 30 imagery and weather (overlaps harvest).",
    ),
}


def fetch_nasa_power_daily_point(latitude, longitude, year_min, year_max, timeout=120):
    """Fetch daily NASA POWER meteorological records for one centroid across years."""
    params = {
        "parameters": "PRECTOTCORR,T2M,RH2M,ALLSKY_SFC_SW_DWN",
        "community": "AG",
        "longitude": f"{float(longitude):.6f}",
        "latitude": f"{float(latitude):.6f}",
        "start": f"{int(year_min)}0101",
        "end": f"{int(year_max)}1231",
        "format": "JSON",
    }
    request = urllib.request.Request(
        f"{NASA_POWER_URL}?{urllib.parse.urlencode(params)}",
        headers={"User-Agent": "YieldFusionAI/preharvest-forecast"},
    )
    with _urlopen(request, timeout=timeout) as response:
        payload = json.load(response)
    data = payload.get("properties", {}).get("parameter", {})
    expected = ("PRECTOTCORR", "T2M", "RH2M", "ALLSKY_SFC_SW_DWN")
    if any(name not in data for name in expected):
        raise ValueError("NASA POWER daily response missing required parameters.")

    date_keys = sorted(set.intersection(*(set(data[name]) for name in expected)))
    rows = []
    for key in date_keys:
        year = int(key[:4])
        month = int(key[4:6])
        day = int(key[6:8])
        if not (6 <= month <= 11):
            continue
        vals = {name: float(data[name][key]) for name in expected}
        if any((not np.isfinite(v)) or v <= -900 for v in vals.values()):
            continue
        rows.append(
            {
                "date": f"{year:04d}-{month:02d}-{day:02d}",
                "year": year,
                "month": month,
                "day": day,
                **vals,
            }
        )
    return pd.DataFrame(rows)


def fetch_or_load_daily_weather(manifest_df, cache_path=None, timeout=120, force=False):
    """Load cached daily NASA POWER weather for all manifest regions or fetch if absent."""
    if cache_path is None:
        cache_path = CFG.raw_dir / "sources" / "punjab_rice_weather_daily_2017_2022.csv"
    cache_path = Path(cache_path)
    if cache_path.is_file() and not force:
        return pd.read_csv(cache_path)

    region_points = (
        manifest_df[["region", "latitude", "longitude"]]
        .drop_duplicates("region")
        .sort_values("region")
    )
    year_min = int(manifest_df["year"].min())
    year_max = int(manifest_df["year"].max())
    frames = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {
            executor.submit(
                fetch_nasa_power_daily_point,
                float(row.latitude),
                float(row.longitude),
                year_min,
                year_max,
                timeout,
            ): row.region
            for row in region_points.itertuples()
        }
        for future in as_completed(futures):
            region = futures[future]
            df = future.result()
            df["region"] = region
            frames.append(df)
    all_daily = pd.concat(frames, ignore_index=True).sort_values(["region", "date"]).reset_index(drop=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    all_daily.to_csv(cache_path, index=False)
    return all_daily


def aggregate_preharvest_weather(daily_df, region, year, cutoff_mm_dd):
    """Aggregate strictly observed June 1 .. cutoff weather for one region-year."""
    cutoff_month, cutoff_day = map(int, cutoff_mm_dd.split("-"))
    sub = daily_df[(daily_df["region"] == region) & (daily_df["year"] == int(year))]
    mask = (sub["month"] < cutoff_month) | (
        (sub["month"] == cutoff_month) & (sub["day"] <= cutoff_day)
    )
    sub = sub.loc[mask]
    if sub.empty:
        raise ValueError(f"No daily weather rows for {region} {year} up to {cutoff_mm_dd}.")
    t2m = sub["T2M"].to_numpy(dtype=np.float64)
    prec = sub["PRECTOTCORR"].to_numpy(dtype=np.float64)
    rh = sub["RH2M"].to_numpy(dtype=np.float64)
    rad = sub["ALLSKY_SFC_SW_DWN"].to_numpy(dtype=np.float64)
    return {
        "weather_rainfall_mm": float(np.sum(prec)),
        "weather_temperature_mean_c": float(np.mean(t2m)),
        "weather_humidity_pct": float(np.mean(rh)),
        "weather_solar_radiation_mj": float(np.mean(rad)),
        "weather_heat_days_gt35c": int(np.sum(t2m > 35.0)),
        "weather_rainy_days_gt10mm": int(np.sum(prec >= 10.0)),
        "weather_gdd_base10": float(np.sum(np.maximum(0.0, t2m - 10.0))),
        "weather_observed_days": int(len(sub)),
    }


def _preprocess_preharvest_stack(stack, expected_steps, scl=None):
    """Cloud-mask, temporally align (handling T==1 safely), and fill missing values."""
    stack = np.asarray(stack, dtype=np.float32)
    if stack.shape[0] == 0:
        raise ValueError("Empty pre-harvest satellite stack.")
    if scl is not None:
        masked, _ = mask_sentinel_clouds(stack, scl)
        if np.isfinite(masked).sum() == 0:
            # Rare fallback when the sole pre-cutoff acquisition is completely cloud-flagged.
            masked = stack.copy()
    else:
        masked = stack.copy()

    if masked.shape[0] == 1:
        filled = fill_missing_observations(masked)
        return np.repeat(filled, expected_steps, axis=0)
    aligned = temporal_align(masked, expected_steps)
    return fill_missing_observations(aligned)


def build_preharvest_dataset(
    horizon_name,
    cfg=CFG,
    daily_weather_df=None,
    force=False,
):
    """Construct leakage-free satellite tensor X, target y, and metadata for a horizon."""
    if horizon_name not in PUNJAB_RICE_HORIZONS:
        raise ValueError(f"Unknown forecast horizon: {horizon_name}")
    horizon = PUNJAB_RICE_HORIZONS[horizon_name]
    cache_dir = cfg.data_dir / "processed" / "preharvest" / horizon_name
    x_path = cache_dir / "X.npy"
    y_path = cache_dir / "y.npy"
    meta_path = cache_dir / "metadata.csv"
    prov_path = cache_dir / "provenance.json"

    if not force and x_path.is_file() and y_path.is_file() and meta_path.is_file() and prov_path.is_file():
        return (
            np.load(x_path),
            np.load(y_path),
            pd.read_csv(meta_path),
            json.loads(prov_path.read_text(encoding="utf-8")),
        )

    manifest = pd.read_csv(cfg.manifest_path)
    manifest_dir = Path(cfg.manifest_path).parent
    if daily_weather_df is None:
        daily_weather_df = fetch_or_load_daily_weather(manifest)

    arrays = []
    labels = []
    rows_meta = []
    cutoff_dates_iso = []
    max_obs_date = None

    for _, row in manifest.iterrows():
        year = int(row["year"])
        cutoff_str = f"{year:04d}-{horizon.cutoff_mm_dd}"
        cutoff_ts = pd.to_datetime(cutoff_str, utc=True) + pd.Timedelta(hours=23, minutes=59, seconds=59)

        stack, embedded_scl, embedded_scale, dates = _read_satellite_file(
            _resolve_manifest_path(row["satellite_path"], manifest_dir)
        )
        scl = embedded_scl
        scl_path = row.get("scl_path")
        if pd.notna(scl_path) and str(scl_path).strip():
            scl = _read_scl_file(_resolve_manifest_path(scl_path, manifest_dir))
        if scl is not None:
            scl = _align_scl(scl, stack.shape[0])
        if not dates and pd.notna(row.get("satellite_acquisition_dates")):
            dates = json.loads(row["satellite_acquisition_dates"])
        parsed_dates = [pd.to_datetime(d, utc=True) for d in dates]
        keep = [i for i, dt in enumerate(parsed_dates) if dt <= cutoff_ts]
        if not keep:
            continue

        kept_dates = [parsed_dates[i] for i in keep]
        latest = max(kept_dates)
        if max_obs_date is None or latest > max_obs_date:
            max_obs_date = latest

        stack_cut = stack[keep]
        scl_cut = scl[keep] if scl is not None else None
        scale_val = row.get("reflectance_scale", np.nan)
        scale = (
            float(scale_val)
            if pd.notna(scale_val)
            else (embedded_scale if embedded_scale is not None else 10000.0)
        )
        stack_cut = stack_cut.astype(np.float32) / scale
        aligned_stack = _preprocess_preharvest_stack(stack_cut, cfg.time_steps, scl=scl_cut)
        feature_tensor = construct_feature_tensor(aligned_stack)
        phenology = summarize_phenology(feature_tensor)
        if len(keep) == 1:
            # Explicitly zero out multi-date slope/amplitude when only 1 scene is observed before cutoff.
            for k in list(phenology):
                if k.endswith("_amplitude") or k.endswith("_greenup_slope"):
                    phenology[k] = 0.0

        clear_fraction = (
            float(np.isin(scl_cut, SCL_CLEAR_CLASSES).mean()) if scl_cut is not None else np.nan
        )
        weather_agg = aggregate_preharvest_weather(
            daily_weather_df, row["region"], year, horizon.cutoff_mm_dd
        )

        record = row.drop(labels=["satellite_path", "scl_path"], errors="ignore").to_dict()
        # Replace full-season weather with strictly pre-cutoff weather!
        for k, v in weather_agg.items():
            record[k] = v
        record["weather_period"] = f"June 1 - {horizon.cutoff_mm_dd} (strict pre-harvest cutoff)"
        record["satellite_acquisition_count"] = int(len(keep))
        record["satellite_clear_fraction"] = clear_fraction
        record["satellite_acquisition_dates"] = json.dumps([dates[i] for i in keep])
        record["satellite_last_acquisition_doy"] = int(latest.timetuple().tm_yday)
        record["forecast_horizon"] = horizon.name
        record["forecast_cutoff_date"] = cutoff_str
        record.update(phenology)

        arrays.append(feature_tensor)
        labels.append(float(row["yield_t_ha"]))
        rows_meta.append(record)
        cutoff_dates_iso.append(cutoff_str)

    X = np.stack(arrays).astype(np.float32)
    y = np.asarray(labels, dtype=np.float32).reshape(-1, 1)
    meta = pd.DataFrame(rows_meta).reset_index(drop=True)
    provenance = {
        "horizon": horizon.name,
        "cutoff_mm_dd": horizon.cutoff_mm_dd,
        "lead_time_days_approx": horizon.lead_time_days_approx,
        "growth_stage": horizon.growth_stage,
        "description": horizon.description,
        "samples": int(len(meta)),
        "dropped_samples_zero_acquisitions": int(len(manifest) - len(meta)),
        "min_acquisitions_used": int(meta["satellite_acquisition_count"].min()),
        "mean_acquisitions_used": float(meta["satellite_acquisition_count"].mean()),
        "max_observation_timestamp": max_obs_date.isoformat() if max_obs_date is not None else None,
        "cutoff_dates_by_sample": cutoff_dates_iso,
    }

    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(x_path, X)
    np.save(y_path, y)
    meta.to_csv(meta_path, index=False)
    prov_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return X, y, meta, provenance
