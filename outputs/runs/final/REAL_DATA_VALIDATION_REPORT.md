# Real-data validation: Punjab rice

**Run date:** 2026-12-12  
**Scope:** Phase 3 research validation; no production deployment.

## Data

The run used 132 district-year samples across 22 Punjab districts from 2017–2022 (22 samples per year). Official crop area, production, and yield labels came from the Government of India's Directorate of Economics and Statistics APY service. Satellite inputs were Sentinel-2 Level-2A scenes from Microsoft Planetary Computer; daily weather came from NASA POWER; soil properties came from ISRIC SoilGrids; district boundaries came from geoBoundaries. One APY district could not be matched to the selected boundary release and was excluded. The provenance record reports no incomplete satellite samples or scene failures.

Sources: [DES APY query](https://data.desagri.gov.in/website/apy-query-report-web), [Sentinel-2 Level-2A collection](https://planetarycomputer.microsoft.com/catalog?filter=sentinel-2), [NASA POWER daily API](https://power.larc.nasa.gov/docs/services/api/temporal/daily/), [SoilGrids WCS](https://docs.isric.org/globaldata/soilgrids/wcs.html), [geoBoundaries](https://www.geoboundaries.org/api/).

## Processing and evaluation

Sentinel-2 Level-2A bottom-of-atmosphere reflectance was used, so atmospheric correction is supplied by the source product rather than recomputed in this project. Reflectance bands were aligned to a 20 m grid, with scene classification used for cloud filtering. Features include seven spectral indices, texture channels, seasonal phenology summaries, and train-only environmental feature selection.

The temporal holdout used 2017–2019 for training, 2020 for validation, 2021 for calibration, and 2022 for testing (66/22/22/22 samples). Random Forest, SVR, and XGBoost were tuned on two time-ordered folds. YieldNet-ST also completed five spatial cross-validation folds.

### Held-out 2022 results

| Model | RMSE (t/ha) | MAE (t/ha) | R² |
|---|---:|---:|---:|
| YieldNet-ST, raw | 0.683 | 0.554 | 0.031 |
| YieldNet-ST, regional calibration | 0.727 | 0.608 | -0.096 |
| Random Forest | 0.596 | 0.508 | 0.263 |
| SVR | 0.660 | 0.528 | 0.096 |
| XGBoost | 0.589 | 0.506 | 0.280 |

Five-fold spatial CV for YieldNet-ST averaged RMSE **0.685 ± 0.119 t/ha**, MAE **0.582 ± 0.098 t/ha**, and R² **-1.744 ± 2.377**. Mean prediction interval coverage was **0.855** against a target of **0.90**. Regional calibration also reduced held-out performance, so its predictions should not be preferred based on this run.

## Verification and limitations

All 10 automated tests passed; `compileall` completed successfully. The full training command completed with exit code 0. It emitted nonfatal scikit-learn R² warnings on tiny bootstrap samples, a TensorFlow retracing warning across CV folds, and a SHAP/NumPy future-compatibility warning.

These results show a research pilot with weak spatial generalization, not a dependable yield forecast. The June–November satellite window overlaps Punjab paddy harvest; therefore this is season-end estimation, not pre-harvest forecasting ([CAQM harvest-season guidance](https://caqm.nic.in/WriteReadData/LINKS/e2b2514a-e0b6-48c9-96c4-c1e62173af66.pdf#page=4)). District APY yields are paired with centroid patches; they are not parcel-level labels or crop-mask-verified district means. The study covers one state and six years, and gridded weather/soil inputs do not replace field measurements.

## Artifacts

- Metrics: `metrics/proposed_single_split_metrics.json`, `metrics/baseline_metrics.csv`, `metrics/cross_validation_metrics.csv`, and `metrics/cross_validation_summary.json`
- Predictions: `predictions/test_predictions.csv` and `predictions/baseline_test_predictions.csv`
- Models and plots are stored in the sibling `models/` and `plots/` directories.
- Full source counts and caveats: `data/raw/sources/real_data_provenance.json`
