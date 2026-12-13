import numpy as np
from sklearn.linear_model import LinearRegression
from .config import CFG

class RegionalCalibrator:
    def __init__(self, lambda_corr=CFG.calibration_lambda, epsilon=CFG.calibration_epsilon):
        self.lambda_corr = lambda_corr
        self.epsilon = epsilon
        self.global_model = LinearRegression()
        self.region_models = {}
        self.region_residual_mean = {}

    def fit(self, y_pred, y_true, regions=None):
        y_pred = np.asarray(y_pred).reshape(-1, 1)
        y_true = np.asarray(y_true).reshape(-1)
        self.global_model.fit(y_pred, y_true)
        if regions is not None:
            regions = np.asarray(regions)
            for r in np.unique(regions):
                idx = np.where(regions == r)[0]
                if len(idx) >= 4:
                    lr = LinearRegression().fit(y_pred[idx], y_true[idx])
                    self.region_models[r] = lr
                    self.region_residual_mean[r] = float(np.mean(y_true[idx] - lr.predict(y_pred[idx])))
        return self

    def predict(self, y_pred, regions=None):
        raw = np.asarray(y_pred).reshape(-1, 1)
        calibrated = self.global_model.predict(raw)
        if regions is not None:
            regions = np.asarray(regions)
            out = calibrated.copy()
            for i, r in enumerate(regions):
                if r in self.region_models:
                    out[i] = self.region_models[r].predict(raw[i].reshape(1, -1))[0]
                    delta = self.region_residual_mean.get(r, 0.0)
                    if abs(delta) > self.epsilon:
                        out[i] = out[i] + self.lambda_corr * delta
            return out.reshape(-1, 1)
        return calibrated.reshape(-1, 1)


class ConformalIntervalCalibrator:
    """Split-conformal intervals scaled by the model's predicted standard deviation."""

    def __init__(self, coverage=0.90, epsilon=1e-6):
        if not 0.0 < coverage < 1.0:
            raise ValueError("coverage must be between 0 and 1.")
        self.coverage = float(coverage)
        self.epsilon = float(epsilon)
        self.quantile_ = None
        self.n_calibration_samples_ = 0

    def fit(self, y_true, y_pred, y_std):
        y_true = np.asarray(y_true, dtype=float).reshape(-1)
        y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
        y_std = np.asarray(y_std, dtype=float).reshape(-1)
        if not (len(y_true) == len(y_pred) == len(y_std)) or len(y_true) == 0:
            raise ValueError("Calibration labels, means, and standard deviations must align and be non-empty.")
        if not (np.isfinite(y_true).all() and np.isfinite(y_pred).all() and np.isfinite(y_std).all()):
            raise ValueError("Conformal calibration inputs must be finite.")

        scores = np.abs(y_true - y_pred) / np.maximum(y_std, self.epsilon)
        rank = min(len(scores), int(np.ceil((len(scores) + 1) * self.coverage)))
        self.quantile_ = float(np.partition(scores, rank - 1)[rank - 1])
        self.n_calibration_samples_ = int(len(scores))
        return self

    def predict(self, y_pred, y_std):
        if self.quantile_ is None:
            raise RuntimeError("ConformalIntervalCalibrator must be fitted before prediction.")
        y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
        y_std = np.asarray(y_std, dtype=float).reshape(-1)
        if len(y_pred) != len(y_std):
            raise ValueError("Prediction means and standard deviations must align.")
        radius = self.quantile_ * np.maximum(y_std, self.epsilon)
        return y_pred - radius, y_pred + radius
