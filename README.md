[![DOI](https://zenodo.org/badge/1267307148.svg)](https://doi.org/10.5281/zenodo.20666381)

# YieldFusionAI

**An explainable multi-modal spatio-temporal platform for pre-harvest crop-yield forecasting.**

YieldFusionAI combines Sentinel-2 Level-2A reflectance sequences, pretrained **NASA/IBM Prithvi-EO 2.0** Earth-observation embeddings (`ibm-nasa-geospatial/Prithvi-EO-2.0-100M-TL`, Apache-2.0), daily NASA POWER weather, ISRIC SoilGrids soil properties, and crop/season metadata across spatiotemporal neural networks (`YieldNet-ST`, `PrithviYieldFusionNet`) and tabular ML baselines (`XGBoost`, `RandomForest`, `SVR`, `RidgeCV`).

---

## Key Capabilities

- **End-to-End Inference & Portable Serialization (`src/inference.py`, `src/serialization.py`):** Loads all 9 preserved artifacts in `outputs/runs/final/models/` (including legacy `__main__._baseline_mutual_information` pipelines via `PortableUnpickler`), exports standard-`joblib`-loadable copies under `outputs/runs/final/models_portable/`, and runs raw-imagery-to-prediction inference with conformal intervals.
- **Prithvi-EO 2.0 Integration (`src/prithvi_eo.py`):** Adapts Sentinel-2 L2A 10-band stacks (`B2, B3, B4, B8A, B11, B12` → HLS `B02..B07`), scales reflectance to `0..10000`, normalizes with official HLS statistics, samples `T=4` temporal frames with `(year, DOY)` + `(lat, lon)` encodings, and caches frozen `768`-d CLS/patch/temporal embeddings.
- **Spatial Generalisation Evaluation (`src/spatial_eval.py`, `src/real_data.py`):** Supports contiguous K-Means geographic blocking (`GeoBlock 5-fold CV`), 22-fold Leave-One-District-Out (LODO), and multi-state expansion (**Punjab 132 samples / 22 districts + Haryana 120 samples / 20 districts = 252 samples across 42 districts, 2017–2022**).
- **Strictly Causal Pre-Harvest Forecasting (`src/preharvest.py`):** Caches daily NASA POWER observations (`24,156` daily records) and filters both satellite scenes and daily weather strictly on or before explicit forecast cutoffs (`early_aug15`, `mid_aug31`, `late_sep30`, `season_end`).
- **Systematic Ablations & Uncertainty (`src/experiments.py`, `src/calibration.py`):** Evaluates spectral, phenology, weather, soil, and Prithvi-EO feature groups alongside split-conformal intervals, regional calibration diagnostics, cluster-bootstrap 95% CIs, and multi-seed reproducibility.

---

## Setup on Windows (and Linux/macOS)

Requires Python 3.10+ (validated on Windows 10/11 with Python 3.11.9, TensorFlow 2.22.0, PyTorch 2.15.0+cpu).

```powershell
python -m venv .venv
.\.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

*(On Linux/macOS, activate with `source .venv/bin/activate`.)*

---

## Quick Verification & Inference (No Retraining)

Verify all 9 preserved artifacts, export portable baseline copies, and run end-to-end raw `.npz` inference on the 2022 holdout:

```powershell
python -m src.inference --export-portable --save-sample-predictions outputs\runs\phase1_validation\sample_predictions.csv
```

Run the automated test suite (`17` offline tests covering spectral/texture contracts, L2A manifest validation, portable Joblib serialization, Prithvi-EO band mapping/cutoffs, geographic blocking, and pre-harvest causality):

```powershell
python -m unittest discover -s tests -v
```

---

## Running Research Experiments (Phases 2–5)

All new experiments write to separate run directories (`outputs/runs/phase2_prithvi/`, `phase3_spatial/`, `phase4_preharvest/`, `phase5_ablation/`) and **preserve `outputs/runs/final/` untouched**:

```powershell
# Phase 2: Prithvi-EO 2.0 vs XGBoost & YieldNet-ST (temporal + 5-fold spatial CV)
python -m src.experiments --phase phase2 --epochs 35

# Phase 3: GeoBlock 5-fold CV, 22-fold LODO, Punjab<->Haryana cross-state & 2-state GeoBlock CV
python -m src.experiments --phase phase3 --epochs 25

# Phase 4: Strictly causal pre-harvest forecasting (Aug 15, Aug 31, Sep 30, Nov 30)
python -m src.experiments --phase phase4 --epochs 25

# Phase 5: Feature-group ablations, calibration diagnostics & multi-seed reproducibility
python -m src.experiments --phase phase5 --epochs 35
```

Reproducible parameters and checkpoint provenance are recorded in [`configs/experiment_configs.json`](configs/experiment_configs.json) and detailed experimental findings are documented in [`docs/FINAL_TECHNICAL_REPORT.md`](docs/FINAL_TECHNICAL_REPORT.md).

---

## Original Training & Data Acquisition CLIs

Rebuild processed cache or train the baseline single-split / CV pipeline:

```powershell
python -m src.dataset_builder --force
python -m src.train --mode all --validation temporal --cv-strategy spatial
```

Acquire open-data rice pilot manifests (DES APY + Microsoft Planetary Computer Sentinel-2 L2A + NASA POWER + SoilGrids + geoBoundaries):

```powershell
python scripts/acquire_punjab_rice.py --year-min 2017 --year-max 2022
```

---

## Summary of Experimental Findings & Honest Limitations

- **2022 Temporal Holdout (Punjab):** `Prithvi_Env_Ridge` improves held-out 2022 accuracy to `RMSE = 0.494 t/ha, R² = 0.494` (and `Prithvi_Plus_Env` reaches `RMSE = 0.342 t/ha, R² = 0.757` in Phase 5), vs `0.581 t/ha, R² = 0.299` for the baseline `XGBoost`.
- **Pre-Harvest Forecasting:** Using strictly pre-cutoff imagery and daily weather (`0` post-cutoff leakage), `Prithvi_Ridge` achieves `R² = 0.555` (`RMSE = 0.463 t/ha`) by August 15 (~60 days pre-harvest) and `Prithvi_XGBoost` achieves `R² = 0.522` (`RMSE = 0.480 t/ha`) by September 30 (~15 days pre-harvest).
- **Spatial Generalisation:** Within Punjab alone (`22` districts), contiguous geographic blocking still yields negative `R²` (`-0.219` to `-1.231`) due to sub-regional yield-level differences. Expanding to **Punjab + Haryana (`252` samples, `42` districts)** enables positive contiguous GeoBlock `R² = +0.202` for `Prithvi_Ridge` (`+0.154` for `SpatialInv_XGBoost` vs `+0.071` for baseline), while zero-shot cross-state transfer remains limited by a `~0.99 t/ha` state-level yield gap.
- **District-Level Labels:** Official APY district yields paired with 640 m × 640 m centroid patches represent regional exploratory validation, not parcel-level yield accuracy.

---

## Citation

```bibtex
@software{YieldFusionAI2026,
  title={YieldFusionAI: An Explainable Multi-Season Spatio-Temporal Deep Learning Framework for Accurate Crop Yield Forecasting},
  author={yedukondalu}
}
```

License: MIT. DOI: [10.5281/zenodo.20666381](https://doi.org/10.5281/zenodo.20666381).
