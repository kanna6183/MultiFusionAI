"""Deterministic spectral and spatial features for Sentinel-2 reflectance."""

import numpy as np
from sklearn.feature_selection import mutual_info_regression
from sklearn.preprocessing import StandardScaler

try:
    import cv2
except Exception:  # pragma: no cover - SciPy-free NumPy fallback
    cv2 = None


EPS = 1e-6
SENTINEL_BAND_NAMES = ("B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12")
SPECTRAL_FEATURE_NAMES = ("NDVI", "EVI", "SAVI", "GNDVI", "NDWI", "NDRE", "NDMI")
FEATURE_NAMES = SPECTRAL_FEATURE_NAMES + tuple(
    f"{name}_{operator}"
    for name in SPECTRAL_FEATURE_NAMES
    for operator in ("sobel", "laplacian")
)
PHENOLOGY_INDEX_NAMES = ("NDVI", "NDRE", "NDMI")
PHENOLOGY_SUMMARY_NAMES = ("peak", "minimum", "amplitude", "integral", "peak_time", "greenup_slope")


def ndvi(nir, red):
    return (nir - red) / (nir + red + EPS)


def evi(nir, red, blue, G=2.5, C1=6.0, C2=7.5, L=1.0):
    return G * (nir - red) / (nir + C1 * red - C2 * blue + L + EPS)


def savi(nir, red, L=0.5):
    return ((nir - red) / (nir + red + L + EPS)) * (1.0 + L)


def gndvi(nir, green):
    return (nir - green) / (nir + green + EPS)


def ndwi(green, nir):
    return (green - nir) / (green + nir + EPS)


def ndre(nir_red_edge, red_edge):
    """Normalized difference red-edge index using Sentinel-2 B8A and B5."""
    return (nir_red_edge - red_edge) / (nir_red_edge + red_edge + EPS)


def ndmi(nir, swir1):
    """Normalized difference moisture index using Sentinel-2 NIR and B11."""
    return (nir - swir1) / (nir + swir1 + EPS)


def compute_indices(bands):
    """Compute seven indices from an H x W x 10 B2..B12 array."""
    if bands.ndim != 3 or bands.shape[-1] != len(SENTINEL_BAND_NAMES):
        raise ValueError(
            "Expected one H x W x 10 Sentinel-2 patch ordered as "
            "B2,B3,B4,B5,B6,B7,B8,B8A,B11,B12."
        )
    blue, green, red = bands[..., 0], bands[..., 1], bands[..., 2]
    red_edge = bands[..., 3]
    nir = bands[..., 6]
    nir_red_edge = bands[..., 7]
    swir1 = bands[..., 8]
    values = (
        ndvi(nir, red),
        evi(nir, red, blue),
        savi(nir, red),
        gndvi(nir, green),
        ndwi(green, nir),
        ndre(nir_red_edge, red_edge),
        ndmi(nir, swir1),
    )
    return np.stack(values, axis=-1).astype(np.float32)


def sobel_laplacian_features(feature_map):
    """Return gradient magnitude and Laplacian for each H x W feature channel."""
    channels = []
    for channel in range(feature_map.shape[-1]):
        image = feature_map[..., channel].astype(np.float32, copy=False)
        if cv2 is not None:
            dx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
            dy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)
            sobel = np.sqrt(dx**2 + dy**2)
            laplacian = cv2.Laplacian(image, cv2.CV_32F, ksize=3)
        else:
            dy, dx = np.gradient(image)
            sobel = np.sqrt(dx**2 + dy**2)
            laplacian = np.gradient(dx, axis=1) + np.gradient(dy, axis=0)
        channels.extend((sobel, laplacian))
    return np.stack(channels, axis=-1).astype(np.float32)


def construct_feature_tensor(raw_tensor):
    """Build T x H x W x 21 features with the same meaning for every sample.

    PCA and per-sample min-max scaling are intentionally excluded: they give
    features different coordinate systems across samples and folds.
    """
    raw_tensor = np.asarray(raw_tensor, dtype=np.float32)
    if raw_tensor.ndim != 4 or raw_tensor.shape[-1] != len(SENTINEL_BAND_NAMES):
        raise ValueError("Expected a T x H x W x 10 Sentinel-2 reflectance stack.")
    if not np.isfinite(raw_tensor).all():
        raise ValueError("Reflectance contains missing or non-finite values after preprocessing.")

    output = np.empty((*raw_tensor.shape[:3], len(FEATURE_NAMES)), dtype=np.float32)
    for time_index, frame in enumerate(raw_tensor):
        indices = compute_indices(frame)
        texture = sobel_laplacian_features(indices)
        output[time_index] = np.concatenate((indices, texture), axis=-1)
    return output


def summarize_phenology(feature_tensor):
    """Summarize seasonal NDVI, NDRE, and NDMI trajectories for one sample.

    Spatial means are computed per acquisition, then summaries are derived on
    the normalized observation sequence. This makes the reported peak time and
    integral relative to the supplied, temporally ordered growing-season stack.
    """
    values = np.asarray(feature_tensor, dtype=np.float32)
    if values.ndim != 4 or values.shape[-1] != len(FEATURE_NAMES):
        raise ValueError("Expected a T x H x W x feature tensor from construct_feature_tensor().")
    if values.shape[0] < 2 or not np.isfinite(values).all():
        raise ValueError("Phenology summaries need at least two finite ordered observations.")

    time = np.linspace(0.0, 1.0, values.shape[0], dtype=np.float32)
    rows = {}
    for index_name in PHENOLOGY_INDEX_NAMES:
        channel = FEATURE_NAMES.index(index_name)
        trajectory = values[..., channel].mean(axis=(1, 2))
        peak_index = int(np.argmax(trajectory))
        peak = float(trajectory[peak_index])
        minimum = float(np.min(trajectory))
        slopes = np.diff(trajectory) / np.diff(time)
        rows[f"crop_phenology_{index_name}_peak"] = peak
        rows[f"crop_phenology_{index_name}_minimum"] = minimum
        rows[f"crop_phenology_{index_name}_amplitude"] = peak - minimum
        integral = np.sum((trajectory[:-1] + trajectory[1:]) * np.diff(time) * 0.5)
        rows[f"crop_phenology_{index_name}_integral"] = float(integral)
        rows[f"crop_phenology_{index_name}_peak_time"] = float(time[peak_index])
        rows[f"crop_phenology_{index_name}_greenup_slope"] = float(max(0.0, np.max(slopes)))
    return rows


class FeatureStandardizer:
    """Fit pixel-channel scaling on training samples, then reuse it everywhere."""

    def __init__(self):
        self.scaler = StandardScaler()
        self.is_fitted = False

    def fit(self, features, train_indices):
        features = np.asarray(features)
        if features.ndim != 5:
            raise ValueError("Expected features shaped N x T x H x W x C.")
        train_indices = np.asarray(train_indices, dtype=int)
        if train_indices.size == 0:
            raise ValueError("Cannot fit feature scaling without training samples.")
        for index in train_indices:
            sample = np.asarray(features[index], dtype=np.float32)
            if not np.isfinite(sample).all():
                raise ValueError(f"Training sample {index} contains non-finite features.")
            self.scaler.partial_fit(sample.reshape(-1, sample.shape[-1]))
        self.is_fitted = True
        return self

    def transform(self, features):
        if not self.is_fitted:
            raise RuntimeError("FeatureStandardizer must be fitted on training data first.")
        features = np.asarray(features)
        if features.ndim != 5 or features.shape[-1] != self.scaler.n_features_in_:
            raise ValueError("Feature tensor shape does not match the fitted channel count.")
        transformed = np.empty(features.shape, dtype=np.float32)
        for index in range(len(features)):
            sample = np.asarray(features[index], dtype=np.float32)
            flat = sample.reshape(-1, sample.shape[-1])
            transformed[index] = self.scaler.transform(flat).reshape(sample.shape)
        return transformed


class MutualInfoScoreFunc:
    """Importable, pickle-safe mutual-information score callable for SelectKBest."""

    def __init__(self, random_state=42):
        self.random_state = int(random_state)

    def __call__(self, X, y):
        return mutual_info_regression(X, y, random_state=self.random_state)


def baseline_mutual_information(X, y, random_state=42):
    """Module-level mutual-information scorer safe for Joblib serialization."""
    return mutual_info_regression(X, y, random_state=random_state)
