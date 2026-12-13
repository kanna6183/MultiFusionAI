"""Offline regression tests for scientific features and source ingestion."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.config import Config
from src.dataset_builder import EnvironmentalFeatureProcessor, _load_manifest_dataset
from src.feature_engineering import (
    FEATURE_NAMES,
    PHENOLOGY_SUMMARY_NAMES,
    FeatureStandardizer,
    compute_indices,
    construct_feature_tensor,
    summarize_phenology,
)
from src.preprocessing import harmonize_sentinel2_assets
from src.real_data import (
    _parse_official_apy_html,
    build_soilgrids_wcs_url,
    fetch_nasa_power_yearly_kharif,
    select_temporal_sentinel_items,
)


class ScientificFeatureTests(unittest.TestCase):
    def test_indices_and_texture_channel_contract(self):
        bands = np.full((8, 8, 10), 0.2, dtype=np.float32)
        bands[..., 6] = 0.6
        bands[..., 7] = 0.7
        bands[..., 8] = 0.25
        indices = compute_indices(bands)
        features = construct_feature_tensor(np.stack([bands, bands]))
        self.assertEqual(indices.shape, (8, 8, 7))
        self.assertEqual(features.shape, (2, 8, 8, 21))
        self.assertEqual(len(FEATURE_NAMES), 21)
        self.assertTrue(np.isfinite(features).all())

    def test_phenology_summary_uses_ordered_observations(self):
        features = np.zeros((3, 4, 4, len(FEATURE_NAMES)), dtype=np.float32)
        channel = FEATURE_NAMES.index("NDVI")
        features[..., channel] = np.asarray([0.1, 0.5, 0.9])[:, None, None]
        summary = summarize_phenology(features)
        self.assertEqual(len(PHENOLOGY_SUMMARY_NAMES), 6)
        self.assertAlmostEqual(summary["crop_phenology_NDVI_peak"], 0.9, places=6)
        self.assertAlmostEqual(summary["crop_phenology_NDVI_amplitude"], 0.8, places=6)
        self.assertAlmostEqual(summary["crop_phenology_NDVI_integral"], 0.5, places=6)
        self.assertAlmostEqual(summary["crop_phenology_NDVI_peak_time"], 1.0, places=6)

    def test_standardizer_does_not_fit_heldout_samples(self):
        values = np.zeros((2, 2, 4, 4, 1), dtype=np.float32)
        values[1] = 100.0
        scaler = FeatureStandardizer().fit(values, [0])
        self.assertEqual(float(scaler.scaler.mean_[0]), 0.0)
        transformed = scaler.transform(values)
        self.assertEqual(float(transformed[0].mean()), 0.0)
        self.assertGreater(float(transformed[1].mean()), 1.0)


class RealDataInputTests(unittest.TestCase):
    def test_official_apy_html_parser_preserves_tonnes_per_hectare(self):
        html = """
        <table id="apyreport">
          <tr><th>S.No</th><th>State</th><th>District</th><th>2017-18</th><th>2018-19</th></tr>
          <tr><td colspan="5">Results</td></tr>
          <tr><td>1</td><td>Punjab</td><td>Amritsar</td><td>3.76</td><td>4.05</td></tr>
        </table>
        """
        records = _parse_official_apy_html(
            html, "Punjab", {"27": "Amritsar"}, 2017, 2018
        )
        self.assertEqual([record["year"] for record in records], [2017, 2018])
        self.assertEqual(records[0]["yield_t_ha"], 3.76)
        self.assertEqual(records[0]["region"], "Punjab:27")

    def test_manifest_requires_level_2a_and_reads_embedded_npz_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stack_path = root / "sample.npz"
            stack = np.full((3, 4, 4, 10), 2000, dtype=np.uint16)
            np.savez_compressed(
                stack_path,
                reflectance=stack,
                scl=np.full((3, 4, 4), 4, dtype=np.uint8),
                dates=np.asarray(["2020-06-01", "2020-08-01", "2020-10-01"]),
                reflectance_scale=np.asarray(10000.0),
            )
            base = {
                "sample_id": "rice-2020",
                "crop": "rice",
                "season": "kharif",
                "region": "district-1",
                "year": 2020,
                "yield_t_ha": 4.2,
                "satellite_path": "sample.npz",
                "processing_level": "L2A",
            }
            manifest = root / "manifest.csv"
            pd.DataFrame([base]).to_csv(manifest, index=False)
            cfg = Config(project_root=root, raw_dir=root, manifest_path=manifest, patch_size=4, time_steps=3)
            features, labels, metadata = _load_manifest_dataset(cfg)
            self.assertEqual(features.shape, (1, 3, 4, 4, 21))
            self.assertAlmostEqual(float(labels[0, 0]), 4.2, places=6)
            self.assertEqual(int(metadata.loc[0, "satellite_acquisition_count"]), 3)
            self.assertIn("satellite_acquisition_dates", metadata)

            invalid = dict(base, sample_id="l1c", processing_level="L1C")
            pd.DataFrame([invalid]).to_csv(manifest, index=False)
            with self.assertRaisesRegex(ValueError, "L2A surface reflectance"):
                _load_manifest_dataset(cfg)

    def test_environmental_selection_is_fit_on_training_labels(self):
        values = np.arange(12, dtype=np.float64)
        metadata = pd.DataFrame(
            {
                "crop": ["rice"] * len(values),
                "season": ["kharif"] * len(values),
                "weather_signal": values,
                "soil_noise": np.asarray([2, 10, 1, 7, 3, 11, 5, 0, 8, 4, 9, 6]),
            }
        )
        processor = EnvironmentalFeatureProcessor(max_features=1).fit(metadata, labels=values * 2)
        transformed = processor.transform(metadata)
        self.assertEqual(transformed.shape, (len(values), 1))
        self.assertEqual(processor.feature_names, ["weather_signal"])

    def test_nasa_weather_season_aggregation_and_units(self):
        dates = ["20200601", "20200701", "20201001", "20201201"]
        params = {
            "PRECTOTCORR": dict(zip(dates, [1.0, 2.0, 3.0, 100.0])),
            "T2M": dict(zip(dates, [20.0, 22.0, 24.0, 50.0])),
            "RH2M": dict(zip(dates, [50.0, 60.0, 70.0, 99.0])),
            "ALLSKY_SFC_SW_DWN": dict(zip(dates, [10.0, 20.0, 30.0, 100.0])),
        }
        payload = {"properties": {"parameter": params}}

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps(payload).encode()

        with patch("src.real_data._urlopen", return_value=Response()):
            result = fetch_nasa_power_yearly_kharif(30.0, 75.0, 2020, 2020)
        row = result.iloc[0]
        self.assertAlmostEqual(row["weather_rainfall_mm"], 6.0)
        self.assertAlmostEqual(row["weather_temperature_mean_c"], 22.0)
        self.assertAlmostEqual(row["weather_solar_radiation_mj"], 20.0)

    def test_stac_selection_requires_coverage_and_spreads_dates(self):
        geometry = {
            "type": "Polygon",
            "coordinates": [[[74.0, 29.0], [76.0, 29.0], [76.0, 31.0], [74.0, 31.0], [74.0, 29.0]]],
        }
        items = [
            {"id": "june", "geometry": geometry, "properties": {"datetime": "2020-06-01T00:00:00Z", "eo:cloud_cover": 5}},
            {"id": "november", "geometry": geometry, "properties": {"datetime": "2020-11-01T00:00:00Z", "eo:cloud_cover": 10}},
            {"id": "wrong-area", "geometry": {"type": "Polygon", "coordinates": [[[80, 30], [81, 30], [81, 31], [80, 31], [80, 30]]]}, "properties": {"datetime": "2020-06-02T00:00:00Z", "eo:cloud_cover": 0}},
        ]
        selected = select_temporal_sentinel_items(
            items,
            "2020-06-01T00:00:00Z",
            "2020-11-30T23:59:59Z",
            n_steps=2,
            longitude=75.0,
            latitude=30.0,
        )
        self.assertEqual([item["id"] for item in selected], ["june", "november"])

    def test_soilgrids_wcs_url_encodes_bounded_request(self):
        url = build_soilgrids_wcs_url("clay", 74.0, 29.0, 76.0, 31.0)
        self.assertIn("COVERAGEID=clay_0-5cm_mean", url)
        self.assertIn("SERVICE=WCS", url)
        with self.assertRaises(ValueError):
            build_soilgrids_wcs_url("not-a-layer", 74.0, 29.0, 76.0, 31.0)

    @unittest.skipUnless(__import__("importlib").util.find_spec("rasterio"), "Rasterio is optional")
    def test_band_harmonization_uses_20m_grid_and_scl(self):
        import rasterio
        from affine import Affine

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            transform_10 = Affine(10, 0, 500000, 0, -10, 3400000)
            transform_20 = Affine(20, 0, 500000, 0, -20, 3400000)
            assets = {}
            for band in ("B2", "B3", "B4", "B8"):
                path = root / f"{band}.tif"
                values = np.arange(16, dtype=np.uint16).reshape(4, 4)
                with rasterio.open(
                    path, "w", driver="GTiff", height=4, width=4, count=1,
                    dtype="uint16", crs="EPSG:32643", transform=transform_10,
                ) as dst:
                    dst.write(values, 1)
                assets[band] = path
            for band in ("B5", "B6", "B7", "B8A", "B11", "B12"):
                path = root / f"{band}.tif"
                with rasterio.open(
                    path, "w", driver="GTiff", height=2, width=2, count=1,
                    dtype="uint16", crs="EPSG:32643", transform=transform_20,
                ) as dst:
                    dst.write(np.full((2, 2), 100, dtype=np.uint16), 1)
                assets[band] = path
            scl_path = root / "SCL.tif"
            with rasterio.open(
                scl_path, "w", driver="GTiff", height=2, width=2, count=1,
                dtype="uint8", crs="EPSG:32643", transform=transform_20,
            ) as dst:
                dst.write(np.asarray([[4, 5], [6, 3]], dtype=np.uint8), 1)

            reflectance, scl = harmonize_sentinel2_assets(assets, scl_path, processing_level="L2A")
            self.assertEqual(reflectance.shape, (2, 2, 10))
            np.testing.assert_allclose(reflectance[..., 0], [[2.5, 4.5], [10.5, 12.5]])
            np.testing.assert_array_equal(scl, [[4, 5], [6, 3]])


if __name__ == "__main__":
    unittest.main()
