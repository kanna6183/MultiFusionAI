"""Input quality checks and Sentinel-2 temporal/cloud preprocessing."""

import warnings

import numpy as np

from .feature_engineering import SENTINEL_BAND_NAMES


# SCL classes retained for crop-yield features: vegetation, bare soil, and water.
SCL_CLEAR_CLASSES = (4, 5, 6)


def harmonize_sentinel2_assets(asset_paths, scl_path=None, processing_level=None):
    """Read one Sentinel-2 L2A acquisition on a shared 20 m B05 grid.

    The four 10 m bands are downsampled with area averaging; 20 m bands are
    reprojected with the same averaging kernel, which is an identity operation
    for aligned 20 m assets. SCL uses nearest-neighbour resampling. Inputs must
    be L2A surface reflectance; this routine does not repeat atmospheric
    correction.

    Args:
        asset_paths: Mapping with B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12
            keys (or the corresponding B02/B03/B04/B08 names) and local paths.
        scl_path: Optional local SCL GeoTIFF path.
        processing_level: Must be ``"L2A"`` so corrected reflectance is explicit.

    Returns:
        A float32 H x W x 10 reflectance array and optional H x W SCL array.
    """
    if str(processing_level).upper() not in {"L2A", "S2MSI2A"}:
        raise ValueError("Sentinel-2 assets must be identified as L2A surface reflectance.")
    try:
        import rasterio
        from rasterio.enums import Resampling
        from rasterio.warp import reproject
    except ImportError as exc:  # pragma: no cover - optional geospatial dependency
        raise ImportError("Rasterio is required to harmonize Sentinel-2 band assets.") from exc

    aliases = {"B02": "B2", "B03": "B3", "B04": "B4", "B08": "B8"}
    normalized = {aliases.get(key, key): value for key, value in asset_paths.items()}
    missing = set(SENTINEL_BAND_NAMES) - set(normalized)
    if missing:
        raise ValueError(f"Missing Sentinel-2 band assets: {sorted(missing)}")

    # B05 is natively 20 m and defines the common target grid for all features.
    with rasterio.open(normalized["B5"]) as reference:
        if reference.crs is None or reference.transform.is_identity:
            raise ValueError("Reference B5 raster must declare a CRS and geotransform.")
        target_shape = (reference.height, reference.width)
        target_transform = reference.transform
        target_crs = reference.crs
        target_profile = reference.profile.copy()

    stack = np.empty((*target_shape, len(SENTINEL_BAND_NAMES)), dtype=np.float32)
    for band_index, name in enumerate(SENTINEL_BAND_NAMES):
        with rasterio.open(normalized[name]) as source:
            if source.crs is None or source.transform.is_identity:
                raise ValueError(f"{name} raster must declare a CRS and geotransform.")
            destination = np.full(target_shape, np.nan, dtype=np.float32)
            reproject(
                source=rasterio.band(source, 1),
                destination=destination,
                src_transform=source.transform,
                src_crs=source.crs,
                src_nodata=source.nodata,
                dst_transform=target_transform,
                dst_crs=target_crs,
                dst_nodata=np.nan,
                resampling=Resampling.average,
                init_dest_nodata=True,
            )
            stack[..., band_index] = destination

    scl = None
    if scl_path is not None:
        with rasterio.open(scl_path) as source:
            if source.crs is None or source.transform.is_identity:
                raise ValueError("SCL raster must declare a CRS and geotransform.")
            scl = np.zeros(target_shape, dtype=np.uint8)
            reproject(
                source=rasterio.band(source, 1),
                destination=scl,
                src_transform=source.transform,
                src_crs=source.crs,
                src_nodata=source.nodata,
                dst_transform=target_transform,
                dst_crs=target_crs,
                dst_nodata=0,
                resampling=Resampling.nearest,
                init_dest_nodata=True,
            )
    return stack, scl


def write_harmonized_time_series(acquisitions, output_path, reflectance_scale=10000.0):
    """Harmonize ordered acquisition asset mappings into a loader-ready NPZ.

    Each acquisition contains ``datetime``, ``processing_level``, ``assets``
    and optional ``scl_path``. All acquisitions must land on the same B05 grid.
    The output stores integer-like L2A values plus explicit scale and dates.
    """
    from pathlib import Path

    if reflectance_scale <= 0 or not np.isfinite(reflectance_scale):
        raise ValueError("reflectance_scale must be a positive finite number.")
    if len(acquisitions) < 2:
        raise ValueError("At least two acquisitions are required for phenology features.")
    ordered = sorted(acquisitions, key=lambda item: str(item["datetime"]))
    arrays, scl_arrays, dates = [], [], []
    all_have_scl = all(item.get("scl_path") for item in ordered)
    expected_shape = None
    for item in ordered:
        frame, scl = harmonize_sentinel2_assets(
            item["assets"],
            scl_path=item.get("scl_path"),
            processing_level=item.get("processing_level"),
        )
        if expected_shape is None:
            expected_shape = frame.shape
        elif frame.shape != expected_shape:
            raise ValueError("All acquisitions must share the same common B05 target grid.")
        arrays.append(frame)
        if all_have_scl:
            scl_arrays.append(scl)
        dates.append(str(item["datetime"]))
    payload = {"reflectance": np.stack(arrays), "dates": np.asarray(dates), "reflectance_scale": np.asarray(reflectance_scale)}
    if all_have_scl:
        payload["scl"] = np.stack(scl_arrays)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **payload)
    return output_path


def mask_sentinel_clouds(reflectance, scl, clear_classes=SCL_CLEAR_CLASSES):
    """Set non-clear Sentinel-2 Scene Classification Layer pixels to NaN."""
    reflectance = np.asarray(reflectance, dtype=np.float32)
    scl = np.asarray(scl)
    if reflectance.ndim != 4 or scl.shape != reflectance.shape[:3]:
        raise ValueError("SCL must have shape T x H x W matching the reflectance stack.")
    clear = np.isin(scl, clear_classes)
    masked = np.where(clear[..., None], reflectance, np.nan)
    return masked, clear


def fill_missing_observations(stack):
    """Fill masked or missing pixels with the local temporal median."""
    stack = np.asarray(stack, dtype=np.float32)
    if stack.ndim != 4:
        raise ValueError("Expected a T x H x W x C observation stack.")
    valid_values = stack[np.isfinite(stack)]
    if valid_values.size == 0:
        raise ValueError("No clear, finite satellite observations remain after cloud masking.")

    # A pixel obscured in every acquisition has no local temporal estimate;
    # the clear-pixel band median is the bounded, deterministic fallback.
    result = stack.copy()
    for channel in range(stack.shape[-1]):
        values = stack[..., channel]
        channel_values = values[np.isfinite(values)]
        if channel_values.size == 0:
            raise ValueError(f"No finite satellite observations remain for band {channel}.")
        global_median = float(np.median(channel_values))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            temporal_median = np.nanmedian(values, axis=0)
        temporal_median = np.where(np.isfinite(temporal_median), temporal_median, global_median)
        missing = ~np.isfinite(values)
        result[..., channel] = np.where(missing, temporal_median[None, ...], values)
    return result


def temporal_align(images, expected_steps):
    """Linearly resample an ordered stack to a fixed number of time steps."""
    images = np.asarray(images, dtype=np.float32)
    if images.ndim < 1 or images.shape[0] < 2:
        raise ValueError("At least two ordered satellite acquisitions are required.")
    if expected_steps < 2:
        raise ValueError("expected_steps must be at least 2 for temporal modelling.")
    if images.shape[0] == expected_steps:
        return images

    source_positions = np.linspace(0.0, 1.0, images.shape[0])
    target_positions = np.linspace(0.0, 1.0, expected_steps)
    output = np.empty((expected_steps, *images.shape[1:]), dtype=np.float32)
    for index, position in enumerate(target_positions):
        right = int(np.searchsorted(source_positions, position, side="left"))
        if right == 0:
            output[index] = images[0]
        elif right == len(source_positions):
            output[index] = images[-1]
        else:
            left = right - 1
            span = source_positions[right] - source_positions[left]
            fraction = (position - source_positions[left]) / span
            output[index] = images[left] * (1.0 - fraction) + images[right] * fraction
    return output


def preprocess_satellite_stack(reflectance, expected_steps, scl=None):
    """Align time steps, apply SCL cloud masking, and impute obscured pixels."""
    reflectance = np.asarray(reflectance, dtype=np.float32)
    if reflectance.ndim != 4:
        raise ValueError("Expected reflectance with shape T x H x W x 10.")
    if scl is not None:
        scl = np.asarray(scl)
        if scl.shape != reflectance.shape[:3]:
            raise ValueError("SCL and reflectance must use the same time and spatial grid.")
        reflectance, _ = mask_sentinel_clouds(reflectance, scl)
    reflectance = temporal_align(reflectance, expected_steps)
    return fill_missing_observations(reflectance)


def roi_clip_raster(image_path, geometry, geometry_crs=None):
    """Clip one GeoTIFF to a GeoJSON-like geometry using Rasterio."""
    try:
        import rasterio
        from rasterio.mask import mask
        from rasterio.warp import transform_geom
    except ImportError as exc:  # pragma: no cover - optional geospatial dependency
        raise ImportError("Rasterio is required for GeoTIFF ROI clipping.") from exc

    with rasterio.open(image_path) as source:
        source_geometry = geometry
        if geometry_crs and source.crs and str(geometry_crs) != str(source.crs):
            source_geometry = transform_geom(geometry_crs, source.crs, geometry)
        clipped, _ = mask(source, [source_geometry], crop=True, filled=False)
        clipped = clipped.astype(np.float32).filled(np.nan)
        return np.moveaxis(clipped, 0, -1)


def cloud_mask_placeholder(image, cloud_probability=None, threshold=0.4):
    """Backward-compatible cloud-probability mask for older notebooks."""
    if cloud_probability is None:
        return image
    image = np.asarray(image).copy()
    return np.where((np.asarray(cloud_probability) < threshold)[..., None], image, 0)


def roi_clip_placeholder(image, geometry=None):
    """Legacy pass-through retained for notebooks; use roi_clip_raster for files."""
    return image


def temporal_align_placeholder(images, expected_steps):
    """Backward-compatible name for temporal_align."""
    return temporal_align(images, expected_steps)
