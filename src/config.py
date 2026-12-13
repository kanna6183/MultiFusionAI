from dataclasses import dataclass
from pathlib import Path


@dataclass
class Config:
    project_root: Path = Path(__file__).resolve().parents[1]
    data_dir: Path = project_root / "data"
    raw_dir: Path = data_dir / "raw"
    manifest_path: Path = raw_dir / "manifest.csv"
    processed_dir: Path = data_dir / "processed" / "v4"
    outputs_dir: Path = project_root / "outputs" / "runs" / "final"
    models_dir: Path = outputs_dir / "models"
    plots_dir: Path = outputs_dir / "plots"
    metrics_dir: Path = outputs_dir / "metrics"
    maps_dir: Path = outputs_dir / "maps"
    predictions_dir: Path = outputs_dir / "predictions"

    # Synthetic data is a development fallback, never a real-world benchmark.
    n_samples: int = 432
    time_steps: int = 12
    patch_size: int = 32
    raw_bands: int = 10
    final_channels: int = 21
    random_seed: int = 42
    validation_strategy: str = "temporal"
    cv_strategy: str = "spatial"
    temporal_encoder: str = "bilstm"
    uncertainty: bool = True
    interval_coverage: float = 0.90
    baseline_search_iter: int = 8
    environmental_feature_selection_k: int = 12
    baseline_feature_selection_k: int = 48

    batch_size: int = 32
    epochs: int = 200
    patience: int = 10
    learning_rate: float = 1e-3
    dropout: float = 0.30
    l2_weight: float = 1e-4
    folds: int = 5

    calibration_lambda: float = 0.15
    calibration_epsilon: float = 0.25

    def validate(self):
        if self.validation_strategy not in {"random", "temporal", "spatial"}:
            raise ValueError("validation_strategy must be random, temporal, or spatial.")
        if self.cv_strategy not in {"stratified", "spatial", "temporal"}:
            raise ValueError("cv_strategy must be stratified, spatial, or temporal.")
        if self.temporal_encoder not in {"bilstm", "tcn"}:
            raise ValueError("temporal_encoder must be bilstm or tcn.")
        if not 0 < self.interval_coverage < 1:
            raise ValueError("interval_coverage must be between 0 and 1.")
        if self.baseline_search_iter < 1:
            raise ValueError("baseline_search_iter must be a positive integer.")
        if self.environmental_feature_selection_k < 1 or self.baseline_feature_selection_k < 1:
            raise ValueError("Feature-selection limits must be positive integers.")
        if self.folds < 2:
            raise ValueError("folds must be at least 2.")
        if self.time_steps < 2 or self.patch_size < 4 or self.raw_bands != 10:
            raise ValueError("Use at least two time steps, patch_size >= 4, and exactly 10 raw bands.")

    def make_dirs(self):
        self.validate()
        for path in (
            self.raw_dir,
            self.processed_dir,
            self.outputs_dir,
            self.models_dir,
            self.plots_dir,
            self.metrics_dir,
            self.maps_dir,
            self.predictions_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


CFG = Config()
