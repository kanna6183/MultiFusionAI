# YieldFusionAI — Final Technical Research Report

**Date:** 2026-12-13  
**Environment:** Windows 10/11 (x86_64), Python 3.11.9, TensorFlow 2.22.0, PyTorch 2.15.0+cpu, scikit-learn 1.9.1, XGBoost 3.2.0, Rasterio 1.4.4, GeoPandas 1.2.1.  
**Preserved Baseline:** [`outputs/runs/final/`](../outputs/runs/final/REAL_DATA_VALIDATION_REPORT.md) (100% unmodified).

---

## 1. Executive Summary

This report documents the Windows migration, artifact validation, **NASA/IBM Prithvi-EO 2.0** foundation-model integration, geographically independent spatial generalisation evaluation (expanded across **Punjab + Haryana**, 252 district-year samples), strictly causal pre-harvest forecasting pipeline, and systematic ablation/uncertainty studies for **YieldFusionAI**.

Key verified findings:

1. **Windows Migration & Serialization Repair (Phase 1):** Resolved the `AttributeError: Can't get attribute '_baseline_mutual_information' on <module '__main__'>` error by moving mutual-information scoring to importable [`MutualInfoScoreFunc`](../src/feature_engineering.py) and adding [`PortableUnpickler`](../src/serialization.py). All 9 preserved model/scaler/calibrator artifacts in [`outputs/runs/final/models/`](../outputs/runs/final/models/) load cleanly and reproduce saved 2022 predictions from raw `.npz` stacks to `< 7e-7` (`0.0` for XGBoost). Separately named standard-`joblib`-loadable copies are exported in `outputs/runs/final/models_portable/`.
2. **Prithvi-EO 2.0 Integration (Phase 2):** Integrated `ibm-nasa-geospatial/Prithvi-EO-2.0-100M-TL` (Apache-2.0, `arXiv:2412.02732`) via [`src/prithvi_eo.py`](../src/prithvi_eo.py) with explicit Sentinel-2 L2A → HLS band mapping (`B2, B3, B4, B8A, B11, B12`), `0..10000` reflectance scaling, HLS z-score normalization, 4-frame temporal sampling, and `(year, DOY)` / `(lat, lon)` encodings. On the exact preserved 2022 temporal holdout (`split_id: 9526fac9c408b1bb`), `Prithvi_Env_Ridge` achieves **RMSE = 0.494 t/ha, MAE = 0.403 t/ha, R² = 0.494** and `Prithvi_Env_XGBoost` achieves **RMSE = 0.554 t/ha, R² = 0.364**, outperforming `A_XGBoost_Baseline` (**RMSE = 0.581 t/ha, R² = 0.299**).
3. **Spatial Generalisation & Dataset Expansion (Phase 3):** Across contiguous 5-fold geographic blocks within Punjab alone (`N=132`, 22 districts), **all models exhibit negative R² (-0.219 to -1.231)** due to strong inter-zone yield-level differences (e.g., `+0.859 t/ha` bias in semi-arid SW Punjab vs `-0.607 t/ha` bias in high-yield central Malwa). Expanding the real-data benchmark to **Haryana** (`120` samples across `20` districts, 2017–2022; total `252` samples across `42` districts) lifts 5-fold contiguous GeoBlock spatial CV to **positive R² = +0.202 (`RMSE = 0.712 t/ha`) for `Prithvi_Ridge`** and **`+0.154` for `SpatialInv_XGBoost`**, nearly **3× higher R²** than `Baseline_XGBoost_4x4` (`+0.071`). Zero-shot cross-state transfer (`Punjab → Haryana` and `Haryana → Punjab`) still shows negative `R²` (`-0.711` and `-1.005`) due to a `~0.99 t/ha` state-level yield shift (`4.148` vs `3.163 t/ha`).
4. **Genuine Pre-Harvest Forecasting (Phase 4):** Replaced June–November aggregated weather with strictly pre-cutoff daily NASA POWER observations (`24,156` daily records cached) and pre-cutoff Sentinel-2 scenes (`max_observation_timestamp <= cutoff`). Across three pre-harvest horizons (`early_aug15` ~60d lead, `mid_aug31` ~45d lead, `late_sep30` ~15d lead), `Prithvi_Ridge` / `Prithvi_XGBoost` achieve **R² = 0.555 (`0.463 t/ha`) at Aug 15**, **R² = 0.499 (`0.491 t/ha`) at Aug 31**, and **R² = 0.522 (`0.480 t/ha`) at Sep 30** on 2022 unseen-year testing—matching or outperforming season-end baselines without harvest-period data.
5. **Ablations & Calibration (Phase 5):** On temporal 2022 holdout, Prithvi-EO alone (`R² = 0.469`) outperforms handcrafted spectral+phenology features (`R² = 0.145`) by >3×, and `Prithvi_Plus_Env (RidgeCV)` reaches **RMSE = 0.342 t/ha, R² = 0.757**. Conversely, under within-Punjab spatial CV, `Weather_Only` (`R² = +0.144`) and `Soil_Only` (`R² = +0.142`) generalize better than high-dimensional centroid image features. `RegionalCalibrator` consistently degrades temporal holdout RMSE across all 3 seeds (`42, 43, 44`), confirming raw/global predictions should be preferred when validation years have 1 sample per district.

---

## 2. Phase 1 — Windows Migration & Artifact Validation

### 2.1 Root Cause of Joblib Deserialization Failure
In `src/train.py`, `_baseline_mutual_information(X, y)` was defined in the same module executed via `python -m src.train`. When pickled by `joblib.dump`, `SelectKBest(score_func=_baseline_mutual_information)` recorded `('_baseline_mutual_information', '__main__')`, causing `AttributeError` whenever loaded from any other entrypoint.

### 2.2 Resolution & Artifact Integrity
- Added pickle-safe [`MutualInfoScoreFunc`](../src/feature_engineering.py) and `baseline_mutual_information` in [`src/feature_engineering.py`](../src/feature_engineering.py) and updated [`src/train.py`](../src/train.py).
- Implemented [`load_joblib_artifact`](../src/serialization.py) and [`export_portable_baseline_artifacts`](../src/serialization.py) without modifying the preserved `.joblib` files in `outputs/runs/final/models/`.
- Verified end-to-end raw `.npz` → preprocessing → feature engineering → scaling → model inference → inverse scaling → regional/conformal calibration via [`src/inference.py`](../src/inference.py) (`outputs/runs/phase1_validation/sample_predictions.csv`):

| Artifact | Status | Max Abs Diff vs Saved 2022 CSV |
|---|---|---|
| `randomforest_baseline.joblib` | Loaded + Verified | `8.88e-16` t/ha |
| `svr_baseline.joblib` | Loaded + Verified | `1.55e-07` t/ha |
| `xgboost_baseline.joblib` | Loaded + Verified | `0.00e+00` t/ha |
| `yieldnet_st.keras` (raw / cal / std / lo / hi) | Loaded + Verified | `≤ 6.93e-07` t/ha |
| `environmental_preprocessor.joblib`, `satellite_feature_scaler.joblib`, `target_scaler.joblib`, `regional_calibrator.joblib`, `conformal_interval_calibrator.joblib` | Loaded + Verified | Exact match |
| Portable exports (`outputs/runs/final/models_portable/*_portable.joblib`) | Plain `joblib.load` verified in fresh CMD | Identical predictions |

---

## 3. Phase 2 — Prithvi-EO 2.0 Integration & Fair Comparison

### 3.1 Foundation Model Specification & Input Adaptation
- **Checkpoint:** `ibm-nasa-geospatial/Prithvi-EO-2.0-100M-TL` (`Prithvi_EO_V2_100M_TL.pt`, Apache-2.0, `arXiv:2412.02732`).
- **Band Mapping:** YieldFusionAI Sentinel-2 L2A bands `(B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12)` are mapped to Prithvi HLS bands `(B2->HLS_B02, B3->HLS_B03, B4->HLS_B04, B8A->HLS_B05, B11->HLS_B06, B12->HLS_B07)`.
- **Preprocessing:** SCL cloud masking + temporal gap fill → temporal alignment to `num_frames = 4` with `(year, julian_day)` → spatial resize to `64×64` (`4×4` patches per frame) → scaling to `0..10000` → z-scoring using Prithvi HLS `mean=[1087, 1342, 1433, 2734, 1958, 1363]` and `std=[2248, 2179, 2178, 1850, 1242, 1049]` → `(latitude, longitude)` location coordinates.
- **Embeddings Extracted (`eval()` / `torch.no_grad()`):** `cls_embeddings (N, 768)`, `patch_mean_embeddings (N, 768)`, `pooled_embeddings (N, 1536)`, `temporal_embeddings (N, 4, 768)`. All PCA projections and scalers are fitted strictly on training indices inside each split.

### 3.2 Experimental Comparison (`outputs/runs/phase2_prithvi/`)

| Configuration | Temporal 2022 RMSE | Temporal 2022 MAE | Temporal 2022 R² | 5-Fold Spatial CV RMSE | 5-Fold Spatial CV R² |
|---|---:|---:|---:|---:|---:|
| **A:** `XGBoost_Baseline` (`4×4` S2 + Env) | 0.581 | 0.505 | 0.299 | **0.570** | **-0.008** |
| **B:** `YieldNet_ST_Raw` | 0.539 | 0.448 | 0.398 | 0.618 | -0.186 |
| **C:** `Prithvi_Env_XGBoost` | 0.554 | 0.456 | 0.364 | 0.604 | -0.131 |
| **C2:** `Prithvi_Env_Ridge` | **0.494** | **0.403** | **0.494** | 0.700 | -0.520 |
| **D:** `YieldNet_ST_Prithvi` | 0.800 | 0.678 | -0.327 | 0.725 | -0.629 |
| **E:** `PrithviYieldFusionNet` (compact gated fusion) | 0.751 | 0.573 | -0.169 | 0.740 | -0.697 |

*Note on neural variance on small-N (`N=66` train):* When `PrithviYieldFusionNet` converges well on a single seed it reached `RMSE = 0.511, R² = 0.459, Coverage = 0.864`, whereas across seeds `42–44` in Phase 5 (`N=66` train), neural models exhibit higher variance (`RMSE = 0.564–0.800`) than deterministic `Prithvi_Env_Ridge` (`0.494`) and `Prithvi_Env_XGBoost` (`0.554`).

---

## 4. Phase 3 — Spatial Generalisation & Multi-State Expansion

To eliminate spatial leakage and test genuine unseen-region transfer, we evaluated:
1. **Within-Punjab 5-Fold Contiguous GeoBlock CV** (K-Means spatial blocks on district centroids, `N=132`),
2. **22-Fold Leave-One-District-Out (LODO)** (`N=132`),
3. **Zero-Shot Cross-State Transfer (`Punjab ↔ Haryana`)** (`132 ↔ 120` samples),
4. **Combined 2-State 5-Fold GeoBlock CV** (`Punjab + Haryana`, `N=252` samples across `42` districts).

| Benchmark | Best Model | RMSE (t/ha) | MAE (t/ha) | R² | Baseline (`XGBoost_4x4`) RMSE / R² |
|---|---|---:|---:|---:|---|
| Punjab GeoBlock 5-fold (`N=132`) | `YieldNet_ST_RegCal` | 0.627 | 0.533 | -0.219 | 0.662 / -0.358 |
| Punjab LODO 22-fold (`N=132`) | `Baseline_XGBoost_4x4` | 0.542 | 0.444 | +0.090 | 0.542 / +0.090 (`SpatialInv_XGB`: 0.559 / +0.032) |
| Cross-State `Punjab → Haryana` (`132 → 120`) | `PrithviYieldFusionNet` | 0.896 | 0.750 | -0.711 | 1.181 / -1.971 |
| Cross-State `Haryana → Punjab` (`120 → 132`) | `Prithvi_Ridge` | 0.804 | 0.674 | -1.005 | 1.004 / -2.127 |
| **Combined 2-State GeoBlock 5-fold (`N=252`, 42 districts)** | **`Prithvi_Ridge`** | **0.712** | **0.582** | **+0.202** | **0.768 / +0.071** (`SpatialInv_XGB`: **0.733 / +0.154**) |

**Honest Interpretation:** Within Punjab alone (`22` districts), contiguous geographic block CV fails to achieve positive `R²` because Punjab's districts have narrow climate variation and strong inter-district yield offsets (e.g., SW arid `GeoBlock_4` bias `+0.859 t/ha`, central Malwa `GeoBlock_5` bias `-0.607 t/ha`). Expanding across two states (`252` samples, `42` districts) provides sufficient regional agro-climatic diversity for **`Prithvi_Ridge` to achieve positive GeoBlock spatial `R² = +0.202` (`SpatialInv_XGBoost`: `+0.154`) vs `+0.071` for the baseline**, while cross-state zero-shot transfer remains constrained by the `~0.99 t/ha` interstate mean yield gap (`4.148` vs `3.163 t/ha`).

---

## 5. Phase 4 — Strictly Causal Pre-Harvest Forecasting

Every horizon filters Sentinel-2 acquisitions and daily NASA POWER weather strictly to `date <= {year}-{cutoff_mm_dd}`, ensuring zero post-cutoff observations enter features or Prithvi embeddings (`132/132` sample coverage across all horizons):

| Horizon | Cutoff | Approx Lead | Min/Mean Scenes | Max Obs Timestamp | Best 2022 Model (RMSE / R²) | `XGBoost_4x4` (RMSE / R²) | `YieldNet_ST` (RMSE / R² / Cov) |
|---|---|---|---|---|---|---|---|
| `early_aug15` | Aug 15 | ~60 days | 1 / 2.37 | `2022-08-12T05:27Z` | `Prithvi_Ridge` (**0.463 / 0.555**) | 0.641 / 0.147 | 0.528 / 0.422 / 0.864 |
| `mid_aug31` | Aug 31 | ~45 days | 1 / 2.47 | `2022-08-12T05:27Z` | `Prithvi_XGBoost` (**0.491 / 0.499**) | 0.667 / 0.075 | 0.529 / 0.418 / 0.909 |
| `late_sep30` | Sep 30 | ~15 days | 2 / 3.31 | `2022-09-19T05:37Z` | `Prithvi_XGBoost` (**0.480 / 0.522**) | 0.597 / 0.262 | 0.599 / 0.254 / 0.864 |
| `season_end` | Nov 30 | 0 days | 2 / 5.00 | `2022-11-30T05:32Z` | `Prithvi_Ridge` (**0.469 / 0.543**) | 0.581 / 0.299 | 0.551 / 0.369 / 0.818 |

Note: High-dimensional collinear `SpatialInv_Ridge` (`88` features on `N=66`) suffered severe linear extrapolation on Sangrur (`RMSE > 3.1 t/ha` at `aug15`/`aug31`), whereas orthogonal PCA-reduced `Prithvi_Ridge` and bounded `Prithvi_XGBoost` / `SpatialInv_XGBoost` (`0.513–0.548 t/ha`) remained completely stable.

---

## 6. Phase 5 — Ablation Studies, Uncertainty, & Reproducibility

From [`outputs/runs/phase5_ablation/metrics/feature_ablation_results.csv`](../outputs/runs/phase5_ablation/metrics/feature_ablation_results.csv):

- **Temporal 2022 Holdout:** `Prithvi_Plus_Env (RidgeCV)` achieves the strongest temporal accuracy (**RMSE = 0.342 t/ha, R² = 0.757**), `Soil_Only (XGBoost)` reaches `0.410 / 0.650`, and `Prithvi_Only (RidgeCV)` reaches `0.506 / 0.469` vs `Spectral_Phenology` `0.642 / 0.145` (demonstrating Prithvi-EO captures >3× more yield variance than handcrafted spectral/phenology features alone).
- **Punjab GeoBlock Spatial CV:** `Weather_Only (XGBoost)` (`RMSE = 0.525, R² = +0.144`) and `Soil_Only (RidgeCV)` (`RMSE = 0.526, R² = +0.142`) generalize best across unseen Punjab districts, whereas adding high-dimensional patch features causes overfitting to training district centroids.
- **Calibration & Seeds (`42, 43, 44`):** Across all 3 seeds, `RegionalCalibrator` worsens `YieldNet-ST` temporal RMSE (`0.592→0.625`, `0.637→0.697`, `0.564→0.674`) because validation year 2020 provides only 1 observation per district. Split-conformal prediction intervals achieve empirical coverage of `0.818–0.864` (`YieldNet-ST`) and `0.727–0.864` (`PrithviYieldFusionNet`) against the `0.90` nominal target under temporal distribution shift.

---

## 7. Known Limitations & Recommendations

1. **District-Centroid Label Granularity:** Official DES APY yields are district-level aggregates paired with 640m×640m centroid patches rather than crop-masked parcel polygons.
2. **Spatial Sample Size:** Even at 252 samples across 42 districts, deep multimodal networks are prone to overfitting compared with regularized linear (`RidgeCV`) or bounded tree (`XGBoost`) heads over frozen Prithvi-EO embeddings.
3. **Regional Yield Shift:** Cross-state deployment requires target-state calibration or multi-state training (`Punjab + Haryana`) to handle baseline yield-level differences (`~1.0 t/ha`).
4. **Windows Symlinks:** `huggingface_hub` falls back to file copying when Windows Developer Mode is disabled (no functional impact).
