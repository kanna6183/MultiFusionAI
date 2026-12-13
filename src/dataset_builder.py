"""Versioned multimodal dataset ingestion and leakage-aware split utilities."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    StratifiedGroupKFold,
    StratifiedKFold,
    TimeSeriesSplit,
    train_test_split,
)
from sklearn.feature_selection import mutual_info_regression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from .config import CFG
from .feature_engineering import construct_feature_tensor, summarize_phenology
from .preprocessing import SCL_CLEAR_CLASSES, preprocess_satellite_stack


CROPS = ["rice", "maize", "groundnut"]
SEASONS = ["kharif", "rabi"]
REGIONS = [f"R{i:02d}" for i in range(1, 19)]
CACHE_VERSION = 4
MANIFEST_REQUIRED_COLUMNS = {
    "sample_id",
    "crop",
    "season",
    "region",
    "year",
    "yield_t_ha",
    "satellite_path",
    "processing_level",
}
ENVIRONMENT_PREFIXES = ("weather_", "soil_", "crop_")


def _read_satellite_file(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Satellite stack not found: {path}")

    scl = None
    embedded_scale = None
    dates = None
    if path.suffix.lower() == ".npy":
        reflectance = np.load(path, allow_pickle=False)
    elif path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            if "reflectance" not in archive:
                raise ValueError(f"{path} must contain a 'reflectance' array.")
            reflectance = archive["reflectance"]
            if "scl" in archive:
                scl = archive["scl"]
            if "reflectance_scale" in archive:
                embedded_scale = float(np.asarray(archive["reflectance_scale"]).reshape(()))
            if "dates" in archive:
                dates = archive["dates"].astype(str).tolist()
    elif path.suffix.lower() in {".tif", ".tiff"}:
        try:
            import rasterio
        except ImportError as exc:  # pragma: no cover - optional geospatial dependency
            raise ImportError("Install Rasterio to read Sentinel-2 GeoTIFF stacks.") from exc
        with rasterio.open(path) as source:
            bands = source.read()
        if bands.shape[0] % 10:
            raise ValueError(
                f"{path} has {bands.shape[0]} bands. A temporal stack needs 10 bands per acquisition."
            )
        reflectance = bands.reshape(
            bands.shape[0] // 10, 10, bands.shape[1], bands.shape[2]
        ).transpose(0, 2, 3, 1)
    else:
        raise ValueError("Satellite input must be .npy, .npz, .tif, or .tiff.")

    reflectance = np.asarray(reflectance)
    if reflectance.ndim == 3 and reflectance.shape[-1] == 10:
        reflectance = reflectance[None, ...]
    elif reflectance.ndim == 4 and reflectance.shape[1] == 10 and reflectance.shape[-1] != 10:
        reflectance = np.moveaxis(reflectance, 1, -1)
    if reflectance.ndim != 4 or reflectance.shape[-1] != 10:
        raise ValueError(
            f"{path} must contain T x H x W x 10 reflectance, got {reflectance.shape}."
        )
    return reflectance, scl, embedded_scale, dates


def _read_scl_file(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"SCL stack not found: {path}")
    if path.suffix.lower() == ".npy":
        scl = np.load(path, allow_pickle=False)
    elif path.suffix.lower() in {".tif", ".tiff"}:
        try:
            import rasterio
        except ImportError as exc:  # pragma: no cover
            raise ImportError("Install Rasterio to read SCL GeoTIFF stacks.") from exc
        with rasterio.open(path) as source:
            scl = source.read()
        if scl.ndim == 3 and scl.shape[0] == 1:
            scl = scl[0]
    else:
        raise ValueError("SCL input must be a .npy, .tif, or .tiff file.")
    scl = np.asarray(scl)
    if scl.ndim == 2:
        scl = scl[None, ...]
    if scl.ndim != 3:
        raise ValueError(f"SCL must have shape T x H x W, got {scl.shape}.")
    return scl


def _align_scl(scl, reflectance_frames):
    if scl.shape[0] != reflectance_frames:
        raise ValueError(
            "SCL and reflectance must contain one aligned classification image per acquisition."
        )
    return scl


def _resolve_manifest_path(value, manifest_dir):
    path = Path(str(value)).expanduser()
    return path if path.is_absolute() else (manifest_dir / path).resolve()


def _load_manifest_dataset(cfg):
    manifest_path = Path(cfg.manifest_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Dataset manifest not found: {manifest_path}")
    manifest = pd.read_csv(manifest_path)
    missing = MANIFEST_REQUIRED_COLUMNS - set(manifest.columns)
    if missing:
        raise ValueError(f"Manifest is missing required columns: {sorted(missing)}")
    if manifest.empty:
        raise ValueError("Dataset manifest contains no samples.")
    if manifest["sample_id"].astype(str).duplicated().any():
        raise ValueError("Manifest sample_id values must be unique.")
    if not manifest["processing_level"].astype(str).str.upper().isin({"L2A", "S2MSI2A"}).all():
        raise ValueError(
            "Every real manifest row must identify Sentinel-2 L2A surface reflectance in processing_level. "
            "Level-1C input needs atmospheric correction before this pipeline."
        )

    arrays, labels, quality, phenology = [], [], [], []
    manifest_dir = manifest_path.parent
    for row_number, row in manifest.iterrows():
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
        acquisition_count = int(stack.shape[0])

        scale_value = row.get("reflectance_scale", np.nan)
        if pd.notna(scale_value):
            scale = float(scale_value)
        elif embedded_scale is not None:
            scale = embedded_scale
        else:
            scale = 10000.0 if np.issubdtype(stack.dtype, np.integer) else 1.0
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"Invalid reflectance_scale on manifest row {row_number + 2}.")
        stack = stack.astype(np.float32) / scale
        if stack.shape[1:3] != (cfg.patch_size, cfg.patch_size):
            raise ValueError(
                f"Sample {row['sample_id']} has patch shape {stack.shape[1:3]}; "
                f"expected {(cfg.patch_size, cfg.patch_size)}. Reproject and crop the ROI before ingestion."
            )
        if scl is not None and scl.shape[1:] != stack.shape[1:3]:
            raise ValueError(
                f"Sample {row['sample_id']} SCL grid {scl.shape[1:]} does not match reflectance "
                f"grid {stack.shape[1:3]}; resample SCL with nearest-neighbour before ingestion."
            )
        stack = preprocess_satellite_stack(stack, cfg.time_steps, scl=scl)
        if np.nanmin(stack) < -0.1 or np.nanmax(stack) > 1.5:
            raise ValueError(
                f"Sample {row['sample_id']} has reflectance outside [-0.1, 1.5] after scaling; "
                "check reflectance_scale, band order, and source units."
            )
        feature_tensor = construct_feature_tensor(stack)
        arrays.append(feature_tensor)
        phenology.append(summarize_phenology(feature_tensor))
        labels.append(float(row["yield_t_ha"]))
        quality.append((acquisition_count, clear_fraction, acquisition_dates))

    if not np.isfinite(labels).all() or np.any(np.asarray(labels) < 0):
        raise ValueError("yield_t_ha labels must be finite, non-negative values in tonnes per hectare.")
    years = pd.to_numeric(manifest["year"], errors="coerce")
    if not years.notna().all() or not np.equal(years, np.floor(years)).all():
        raise ValueError("Manifest year values must be whole numeric years.")
    for column in ("crop", "season", "region"):
        if manifest[column].isna().any():
            raise ValueError(f"Manifest column '{column}' cannot contain missing values.")

    metadata = manifest.drop(columns=["satellite_path", "scl_path"], errors="ignore").copy()
    metadata["year"] = years.astype(int)
    if "data_source" not in metadata:
        metadata["data_source"] = "manifest"
    else:
        metadata["data_source"] = metadata["data_source"].fillna("manifest")
    metadata["satellite_acquisition_count"] = [count for count, _, _ in quality]
    metadata["satellite_clear_fraction"] = [fraction for _, fraction, _ in quality]
    if any(dates for _, _, dates in quality):
        metadata["satellite_acquisition_dates"] = [
            json.dumps(dates or []) for _, _, dates in quality
        ]
    metadata = pd.concat([metadata.reset_index(drop=True), pd.DataFrame(phenology)], axis=1)
    return (
        np.stack(arrays).astype(np.float32),
        np.asarray(labels, dtype=np.float32).reshape(-1, 1),
        metadata.reset_index(drop=True),
    )


def _synthetic_sample_design(cfg, rng):
    design = [
        (region, crop, season, 2016 + year_offset)
        for region in REGIONS
        for year_offset in range(7)
        for season in SEASONS
        for crop in CROPS
    ]
    if cfg.n_samples > len(design):
        raise ValueError(f"n_samples cannot exceed the {len(design)} unique synthetic design cells.")
    order = rng.permutation(len(design))[: cfg.n_samples]
    return [design[index] for index in order]


def generate_synthetic_raw_dataset(cfg=CFG):
    """Create balanced demonstration data with independent region/year strata."""
    rng = np.random.default_rng(cfg.random_seed)
    design = _synthetic_sample_design(cfg, rng)
    features, labels, metadata = [], [], []
    crop_effects = {"rice": 0.8, "maize": 0.55, "groundnut": 0.45}
    season_effects = {"kharif": 0.22, "rabi": -0.05}

    for sample_id, (region, crop, season, year) in enumerate(design):
        base = rng.uniform(
            0.12,
            0.35,
            size=(cfg.patch_size, cfg.patch_size, cfg.raw_bands),
        )
        sequence = []
        seasonal_peak = rng.uniform(0.45, 0.95)
        for time_index in range(cfg.time_steps):
            phase = np.sin(np.pi * (time_index + 1) / cfg.time_steps)
            image = base + phase * seasonal_peak * rng.uniform(0.05, 0.18, size=base.shape)
            image[..., 6] += phase * rng.uniform(0.25, 0.45)
            image[..., 2] -= phase * rng.uniform(0.02, 0.05)
            image += rng.normal(0, 0.015, image.shape)
            sequence.append(np.clip(image, 0, 1).astype(np.float32))

        raw = np.stack(sequence, axis=0)
        feature_tensor = construct_feature_tensor(raw)
        ndvi_signal = float(feature_tensor[..., 0].mean())

        weather = {
            "weather_rainfall_mm": float(rng.uniform(350, 1200)),
            "weather_temperature_mean_c": float(rng.uniform(19, 32)),
            "weather_humidity_pct": float(rng.uniform(45, 90)),
            "weather_solar_radiation_mj": float(rng.uniform(12, 24)),
        }
        soil = {
            "soil_moisture_pct": float(rng.uniform(12, 48)),
            "soil_ph": float(rng.uniform(5.2, 7.8)),
            "soil_organic_carbon_pct": float(rng.uniform(0.3, 2.2)),
        }
        crop_features = {
            "crop_sowing_day_of_year": int(rng.integers(120, 240) if season == "kharif" else rng.integers(260, 350)),
            "crop_growth_stage": "reproductive",
        }
        label = (
            2.4
            + crop_effects[crop]
            + season_effects[season]
            + 2.2 * ndvi_signal
            + 0.0010 * weather["weather_rainfall_mm"]
            - 0.035 * abs(weather["weather_temperature_mean_c"] - 25)
            + 0.015 * soil["soil_moisture_pct"]
            + rng.normal(0, 0.18)
        )
        features.append(feature_tensor)
        labels.append(label)
        metadata.append(
            {
                "sample_id": sample_id,
                "crop": crop,
                "season": season,
                "region": region,
                "year": year,
                "data_source": "synthetic_demo",
                **summarize_phenology(feature_tensor),
                **weather,
                **soil,
                **crop_features,
            }
        )

    return (
        np.stack(features).astype(np.float32),
        np.asarray(labels, dtype=np.float32).reshape(-1, 1),
        pd.DataFrame(metadata),
    )


def _manifest_fingerprint(cfg):
    manifest_path = Path(cfg.manifest_path)
    digest = hashlib.sha256(manifest_path.read_bytes())
    manifest = pd.read_csv(manifest_path)
    for column in ("satellite_path", "scl_path"):
        if column not in manifest:
            continue
        for value in manifest[column].dropna().astype(str):
            path = _resolve_manifest_path(value, manifest_path.parent)
            if path.exists():
                stat = path.stat()
                digest.update(f"{path}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    return digest.hexdigest()[:16]


def _save_cache(cache_dir, X, y, metadata, source):
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(cache_dir / "X.npy", X)
    np.save(cache_dir / "y.npy", y)
    metadata.to_csv(cache_dir / "metadata.csv", index=False)
    with (cache_dir / "dataset.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {"cache_version": CACHE_VERSION, "source": source, "samples": len(y)},
            handle,
            indent=2,
        )


def _load_cache(cache_dir):
    meta_path = cache_dir / "dataset.json"
    if not meta_path.is_file():
        return None
    with meta_path.open(encoding="utf-8") as handle:
        info = json.load(handle)
    if info.get("cache_version") != CACHE_VERSION:
        return None
    x_path, y_path, metadata_path = cache_dir / "X.npy", cache_dir / "y.npy", cache_dir / "metadata.csv"
    if not (x_path.is_file() and y_path.is_file() and metadata_path.is_file()):
        return None
    X = np.load(x_path, mmap_mode="r")
    y = np.load(y_path, mmap_mode="r")
    metadata = pd.read_csv(metadata_path)
    if len(X) != len(y) or len(y) != len(metadata):
        return None
    return X, y, metadata


def save_processed_dataset(cfg=CFG, force=False):
    """Materialize current manifest data or the explicitly marked demo fallback."""
    cfg.make_dirs()
    if Path(cfg.manifest_path).is_file():
        fingerprint = hashlib.sha256(
            f"{_manifest_fingerprint(cfg)}:{cfg.time_steps}:{cfg.patch_size}".encode()
        ).hexdigest()[:16]
        cache_dir = cfg.processed_dir / f"manifest_{fingerprint}"
        cached = None if force else _load_cache(cache_dir)
        if cached is not None:
            return cached
        X, y, metadata = _load_manifest_dataset(cfg)
        _save_cache(cache_dir, X, y, metadata, "manifest")
        return X, y, metadata

    cache_dir = cfg.processed_dir / (
        f"synthetic_seed{cfg.random_seed}_n{cfg.n_samples}_t{cfg.time_steps}_"
        f"p{cfg.patch_size}_b{cfg.raw_bands}"
    )
    cached = None if force else _load_cache(cache_dir)
    if cached is not None:
        return cached
    X, y, metadata = generate_synthetic_raw_dataset(cfg)
    _save_cache(cache_dir, X, y, metadata, "synthetic_demo")
    return X, y, metadata


def load_or_create_dataset(cfg=CFG):
    return save_processed_dataset(cfg)


def _strata(meta):
    return (meta["crop"].astype(str) + "_" + meta["season"].astype(str)).to_numpy()


def crop_season_strata(meta):
    return _strata(meta)


def make_train_validation_test_split(meta, strategy="temporal", seed=42):
    """Create disjoint random, chronological, or region-held-out sample indices."""
    strategy = strategy.lower()
    all_indices = np.arange(len(meta))
    if strategy == "random":
        train_val, test = train_test_split(
            all_indices,
            test_size=0.2,
            random_state=seed,
            stratify=_strata(meta),
        )
        train, validation = train_test_split(
            train_val,
            test_size=0.2,
            random_state=seed,
            stratify=_strata(meta.iloc[train_val]),
        )
    elif strategy == "temporal":
        years = np.sort(pd.to_numeric(meta["year"]).unique())
        if len(years) < 3:
            raise ValueError("Temporal validation requires at least three distinct years.")
        train = np.flatnonzero(meta["year"].isin(years[:-2]).to_numpy())
        validation = np.flatnonzero(meta["year"].isin([years[-2]]).to_numpy())
        test = np.flatnonzero(meta["year"].isin([years[-1]]).to_numpy())
    elif strategy == "spatial":
        regions = np.asarray(sorted(meta["region"].astype(str).unique()))
        if len(regions) < 3:
            raise ValueError("Spatial validation requires at least three distinct regions.")
        regions = np.random.default_rng(seed).permutation(regions)
        n_test = max(1, int(np.ceil(0.2 * len(regions))))
        n_validation = max(1, int(np.ceil(0.2 * (len(regions) - n_test))))
        test_regions = set(regions[:n_test])
        validation_regions = set(regions[n_test : n_test + n_validation])
        region_values = meta["region"].astype(str).to_numpy()
        test = np.flatnonzero(np.isin(region_values, list(test_regions)))
        validation = np.flatnonzero(np.isin(region_values, list(validation_regions)))
        train = np.flatnonzero(~np.isin(region_values, list(test_regions | validation_regions)))
    else:
        raise ValueError("strategy must be 'random', 'temporal', or 'spatial'.")

    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError(f"{strategy} split produced an empty train, validation, or test partition.")
    return np.sort(train), np.sort(validation), np.sort(test)


def make_train_validation_calibration_test_split(meta, strategy="temporal", seed=42):
    """Make separate model-selection, calibrator-fit, conformal, and test partitions."""
    strategy = strategy.lower()
    all_indices = np.arange(len(meta))
    if strategy == "temporal":
        years = np.sort(pd.to_numeric(meta["year"]).unique())
        if len(years) < 4:
            raise ValueError("Temporal Phase 2 evaluation requires at least four distinct years.")
        train = np.flatnonzero(meta["year"].isin(years[:-3]).to_numpy())
        validation = np.flatnonzero(meta["year"].isin([years[-3]]).to_numpy())
        calibration = np.flatnonzero(meta["year"].isin([years[-2]]).to_numpy())
        test = np.flatnonzero(meta["year"].isin([years[-1]]).to_numpy())
    elif strategy == "spatial":
        regions = np.asarray(sorted(meta["region"].astype(str).unique()))
        if len(regions) < 4:
            raise ValueError("Spatial Phase 2 evaluation requires at least four distinct regions.")
        regions = np.random.default_rng(seed).permutation(regions)
        n_test = max(1, int(np.ceil(0.2 * len(regions))))
        n_validation = max(1, int(np.ceil(0.15 * len(regions))))
        n_calibration = max(1, int(np.ceil(0.15 * len(regions))))
        test_regions = set(regions[:n_test])
        validation_regions = set(regions[n_test : n_test + n_validation])
        calibration_regions = set(
            regions[n_test + n_validation : n_test + n_validation + n_calibration]
        )
        region_values = meta["region"].astype(str).to_numpy()
        test = np.flatnonzero(np.isin(region_values, list(test_regions)))
        validation = np.flatnonzero(np.isin(region_values, list(validation_regions)))
        calibration = np.flatnonzero(np.isin(region_values, list(calibration_regions)))
        held_out_regions = test_regions | validation_regions | calibration_regions
        train = np.flatnonzero(~np.isin(region_values, list(held_out_regions)))
    elif strategy == "random":
        train_validation_calibration, test = train_test_split(
            all_indices,
            test_size=0.2,
            random_state=seed,
            stratify=_strata(meta),
        )
        train_validation, calibration = train_test_split(
            train_validation_calibration,
            test_size=0.125,
            random_state=seed,
            stratify=_strata(meta.iloc[train_validation_calibration]),
        )
        train, validation = train_test_split(
            train_validation,
            test_size=1.0 / 7.0,
            random_state=seed,
            stratify=_strata(meta.iloc[train_validation]),
        )
    else:
        raise ValueError("strategy must be 'random', 'temporal', or 'spatial'.")

    partitions = [np.sort(indices) for indices in (train, validation, calibration, test)]
    if min(map(len, partitions)) == 0:
        raise ValueError(f"{strategy} split produced an empty partition.")
    return tuple(partitions)


def make_train_validation_calibration_split(meta, strategy="spatial", seed=42):
    """Create inner training, early-stopping, and conformal partitions for CV."""
    strategy = strategy.lower()
    all_indices = np.arange(len(meta))
    if strategy == "temporal":
        years = np.sort(pd.to_numeric(meta["year"]).unique())
        if len(years) < 3:
            raise ValueError("Temporal cross-validation needs three training years per fold.")
        train = np.flatnonzero(meta["year"].isin(years[:-2]).to_numpy())
        validation = np.flatnonzero(meta["year"].isin([years[-2]]).to_numpy())
        calibration = np.flatnonzero(meta["year"].isin([years[-1]]).to_numpy())
    elif strategy == "spatial":
        regions = np.asarray(sorted(meta["region"].astype(str).unique()))
        if len(regions) < 3:
            raise ValueError("Spatial cross-validation needs three training regions per fold.")
        regions = np.random.default_rng(seed).permutation(regions)
        n_validation = max(1, int(np.ceil(0.15 * len(regions))))
        n_calibration = max(1, int(np.ceil(0.15 * len(regions))))
        validation_regions = set(regions[:n_validation])
        calibration_regions = set(regions[n_validation : n_validation + n_calibration])
        region_values = meta["region"].astype(str).to_numpy()
        validation = np.flatnonzero(np.isin(region_values, list(validation_regions)))
        calibration = np.flatnonzero(np.isin(region_values, list(calibration_regions)))
        train = np.flatnonzero(
            ~np.isin(region_values, list(validation_regions | calibration_regions))
        )
    elif strategy in ("random", "stratified"):
        train_validation, calibration = train_test_split(
            all_indices,
            test_size=0.2,
            random_state=seed,
            stratify=_strata(meta),
        )
        train, validation = train_test_split(
            train_validation,
            test_size=0.2,
            random_state=seed,
            stratify=_strata(meta.iloc[train_validation]),
        )
    else:
        raise ValueError("strategy must be 'random', 'stratified', 'temporal', or 'spatial'.")

    partitions = [np.sort(indices) for indices in (train, validation, calibration)]
    if min(map(len, partitions)) == 0:
        raise ValueError(f"{strategy} split produced an empty training/validation/calibration partition.")
    return tuple(partitions)


def make_kfold_indices(meta, n_splits=5, seed=42, strategy="spatial"):
    """Return stratified, region-grouped, or forward-chaining year folds."""
    strategy = strategy.lower()
    strata = _strata(meta)
    if strategy == "stratified":
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return list(splitter.split(np.zeros(len(meta)), strata))
    if strategy == "spatial":
        groups = meta["region"].astype(str).to_numpy()
        if len(np.unique(groups)) < n_splits:
            raise ValueError("Spatial cross-validation needs at least one region per fold.")
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return list(splitter.split(np.zeros(len(meta)), strata, groups))
    if strategy == "temporal":
        years = np.sort(pd.to_numeric(meta["year"]).unique())
        splitter = TimeSeriesSplit(n_splits=n_splits, test_size=1)
        folds = []
        sample_years = pd.to_numeric(meta["year"]).to_numpy()
        for train_year_indices, test_year_indices in splitter.split(years):
            train_years = years[train_year_indices]
            test_years = years[test_year_indices]
            train = np.flatnonzero(np.isin(sample_years, train_years))
            test = np.flatnonzero(np.isin(sample_years, test_years))
            folds.append((train, test))
        return folds
    raise ValueError("strategy must be 'stratified', 'spatial', or 'temporal'.")


def make_temporal_holdout(meta, train_year_max=None):
    years = pd.to_numeric(meta["year"]).to_numpy()
    if train_year_max is None:
        unique_years = np.sort(np.unique(years))
        if len(unique_years) < 2:
            raise ValueError("Temporal holdout requires at least two distinct years.")
        train_year_max = unique_years[-2]
    train_idx = np.flatnonzero(years <= train_year_max)
    test_idx = np.flatnonzero(years > train_year_max)
    return train_idx, test_idx


def make_region_holdout(meta, holdout_regions=None):
    regions = meta["region"].astype(str)
    if holdout_regions is None:
        unique_regions = sorted(regions.unique())
        holdout_regions = unique_regions[-max(1, int(np.ceil(0.2 * len(unique_regions)))) :]
    test_mask = regions.isin(holdout_regions).to_numpy()
    return np.flatnonzero(~test_mask), np.flatnonzero(test_mask)


class EnvironmentalFeatureProcessor:
    """Train-fitted environmental encoding and supervised feature selection."""

    def __init__(self, max_features=12, random_seed=42):
        self.pipeline = None
        self.numeric_columns = []
        self.categorical_columns = []
        self.feature_names = []
        self.max_features = int(max_features)
        self.random_seed = int(random_seed)
        self.selected_indices_ = None
        self.selection_scores_ = {}

    def fit(self, metadata, labels=None):
        frame = metadata.reset_index(drop=True)
        allowed = [
            column
            for column in frame.columns
            if column.startswith(ENVIRONMENT_PREFIXES)
        ]
        categorical = ["crop", "season"] + [
            column for column in allowed if not pd.api.types.is_numeric_dtype(frame[column])
        ]
        categorical = [column for column in dict.fromkeys(categorical) if column in frame]
        numeric = [
            column
            for column in allowed
            if column not in categorical and pd.api.types.is_numeric_dtype(frame[column])
        ]
        self.numeric_columns = numeric
        self.categorical_columns = categorical

        numeric_pipeline = Pipeline(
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
        transformers = []
        if numeric:
            transformers.append(("numeric", numeric_pipeline, numeric))
        if categorical:
            transformers.append(("categorical", categorical_pipeline, categorical))
        self.pipeline = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
        self.pipeline.fit(frame)
        all_names = self.pipeline.get_feature_names_out().tolist()
        self.selected_indices_ = np.arange(len(all_names), dtype=int)
        if labels is not None and all_names:
            target = np.asarray(labels, dtype=np.float64).reshape(-1)
            if len(target) != len(frame):
                raise ValueError("Feature-selection labels must align with training metadata.")
            if len(target) < 3 or not np.isfinite(target).all():
                raise ValueError("Feature selection needs at least three finite training labels.")
            transformed = np.asarray(self.pipeline.transform(frame), dtype=np.float32)
            scores = mutual_info_regression(
                transformed,
                target,
                random_state=self.random_seed,
            )
            keep = min(self.max_features, len(all_names))
            # Stable sorting keeps source feature order deterministic on score ties.
            ranked = np.argsort(-scores, kind="stable")[:keep]
            self.selected_indices_ = np.sort(ranked)
            self.selection_scores_ = {
                all_names[int(index)]: float(scores[index])
                for index in self.selected_indices_
            }
        self.feature_names = [all_names[index] for index in self.selected_indices_]
        return self

    def transform(self, metadata):
        if self.pipeline is None:
            raise RuntimeError("EnvironmentalFeatureProcessor must be fitted on training metadata first.")
        transformed = self.pipeline.transform(metadata.reset_index(drop=True))
        transformed = np.asarray(transformed, dtype=np.float32)
        return transformed[:, self.selected_indices_]


def _main():
    parser = argparse.ArgumentParser(description="Build or load a YieldFusionAI dataset")
    parser.add_argument("--force", action="store_true", help="Rebuild the selected dataset cache")
    args = parser.parse_args()
    X, y, metadata = save_processed_dataset(CFG, force=args.force)
    sources = metadata["data_source"].value_counts().to_dict()
    print(f"Dataset ready: X={X.shape}, y={y.shape}, sources={sources}")


if __name__ == "__main__":
    _main()
