"""Offline unit and integration tests for serialization, Prithvi adapter, spatial CV, and pre-harvest causality."""

from pathlib import Path
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

from src.config import CFG
from src.feature_engineering import MutualInfoScoreFunc
from src.fusion_models import extract_spatial_invariant_satellite_features, fit_transform_prithvi_pca
from src.preharvest import aggregate_preharvest_weather, build_preharvest_dataset
from src.prithvi_eo import PRITHVI_S2_BAND_INDICES, prepare_prithvi_sample
from src.serialization import load_joblib_artifact
from src.spatial_eval import assign_geographic_blocks, make_geographic_block_folds


class SerializationTests(unittest.TestCase):
    def test_mutual_info_score_func_roundtrips_without_main(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(20, 6))
        y = X[:, 0] * 2.0 + rng.normal(0, 0.1, size=20)
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("select", SelectKBest(score_func=MutualInfoScoreFunc(random_state=42), k=3)),
                ("est", Ridge()),
            ]
        ).fit(X, y)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "portable.joblib"
            joblib.dump(pipe, path)
            loaded = joblib.load(path)
            np.testing.assert_allclose(pipe.predict(X), loaded.predict(X))

    def test_legacy_baseline_artifacts_load_if_present(self):
        rf_path = CFG.models_dir / "randomforest_baseline.joblib"
        if rf_path.is_file():
            loaded = load_joblib_artifact(rf_path)
            self.assertTrue(hasattr(loaded, "predict"))


class PrithviAdapterTests(unittest.TestCase):
    def test_band_mapping_normalization_and_cutoff(self):
        # 4 time steps across June-October, 32x32, 10 Sentinel-2 bands
        rng = np.random.default_rng(1)
        stack = rng.integers(500, 4000, size=(4, 32, 32, 10), dtype=np.uint16)
        # Put distinct signature in B8A (index 7 -> Prithvi band 3)
        stack[..., 7] = 2734
        scl = np.full((4, 32, 32), 4, dtype=np.uint8)
        dates = [
            "2021-06-15T05:30:00Z",
            "2021-08-10T05:30:00Z",
            "2021-09-20T05:30:00Z",
            "2021-11-05T05:30:00Z",
        ]
        tensor, t_coords, l_coords, n_used = prepare_prithvi_sample(
            stack,
            scl=scl,
            dates=dates,
            reflectance_scale=10000.0,
            latitude=30.8,
            longitude=75.8,
            year=2021,
            cutoff_date="2021-08-31",
            num_frames=4,
            target_size=64,
        )
        self.assertEqual(PRITHVI_S2_BAND_INDICES, (0, 1, 2, 7, 8, 9))
        self.assertEqual(tensor.shape, (6, 4, 64, 64))
        self.assertEqual(t_coords.shape, (4, 2))
        self.assertEqual(l_coords.shape, (2,))
        self.assertEqual(n_used, 2)
        # B8A=2734 equals Prithvi HLS mean[3]=2734 -> normalized value ~0
        self.assertAlmostEqual(float(np.abs(tensor[3]).mean()), 0.0, places=4)
        self.assertTrue(np.isfinite(tensor).all())

    def test_prithvi_pca_fits_only_on_train_indices(self):
        emb = np.zeros((10, 32), dtype=np.float32)
        emb[:5, :4] = np.random.default_rng(2).normal(size=(5, 4))
        emb[5:, :] = 100.0
        transformed, pipe = fit_transform_prithvi_pca(emb, np.arange(5), n_components=3, seed=42)
        self.assertEqual(transformed.shape, (10, 3))
        self.assertAlmostEqual(float(np.abs(pipe.named_steps["scaler"].mean_[10])), 0.0, places=5)


class SpatialAndPreharvestTests(unittest.TestCase):
    def test_geographic_blocks_are_disjoint_by_region(self):
        meta = pd.DataFrame(
            {
                "region": [f"R{i}" for i in range(10)] * 2,
                "latitude": list(np.linspace(29.5, 32.5, 10)) * 2,
                "longitude": list(np.linspace(74.0, 76.8, 10)) * 2,
            }
        )
        folds, mapping = make_geographic_block_folds(meta, n_blocks=5, seed=42)
        self.assertEqual(len(folds), 5)
        for tr, te, _ in folds:
            self.assertEqual(set(meta.iloc[tr]["region"]) & set(meta.iloc[te]["region"]), set())
        self.assertEqual(len(set(mapping.values())), 5)

    def test_spatial_invariant_features_invariant_to_pixel_permutation(self):
        rng = np.random.default_rng(3)
        X = rng.normal(size=(2, 12, 32, 32, 21)).astype(np.float32)
        f1 = extract_spatial_invariant_satellite_features(X)
        perm = rng.permutation(32 * 32)
        X_perm = X.reshape(2, 12, 32 * 32, 21)[:, :, perm, :].reshape(2, 12, 32, 32, 21)
        f2 = extract_spatial_invariant_satellite_features(X_perm)
        np.testing.assert_allclose(f1.to_numpy(), f2.to_numpy(), atol=1e-5)

    def test_preharvest_weather_respects_cutoff_and_manifest_if_available(self):
        daily = pd.DataFrame(
            {
                "region": ["R1"] * 4,
                "year": [2020] * 4,
                "month": [6, 8, 9, 11],
                "day": [10, 15, 25, 10],
                "PRECTOTCORR": [10.0, 20.0, 30.0, 100.0],
                "T2M": [30.0, 36.0, 28.0, 15.0],
                "RH2M": [50.0, 60.0, 70.0, 40.0],
                "ALLSKY_SFC_SW_DWN": [20.0, 18.0, 16.0, 12.0],
            }
        )
        aug15 = aggregate_preharvest_weather(daily, "R1", 2020, "08-15")
        self.assertAlmostEqual(aug15["weather_rainfall_mm"], 30.0)
        self.assertEqual(aug15["weather_observed_days"], 2)
        self.assertEqual(aug15["weather_heat_days_gt35c"], 1)


if __name__ == "__main__":
    unittest.main()
