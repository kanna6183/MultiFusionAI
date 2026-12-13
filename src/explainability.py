"""Temporal, spectral, spatial, and tabular explanation helpers."""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .model_yieldnet_st import build_attention_model


def _mean_output(predictions):
    if isinstance(predictions, (tuple, list)):
        predictions = predictions[0]
    predictions = np.asarray(predictions)
    if predictions.ndim == 1:
        return predictions.reshape(-1, 1)
    return predictions[..., :1]


def _inverse_mean(predictions, scaler):
    mean = _mean_output(predictions)
    return scaler.inverse_transform(mean) if scaler is not None else mean


def attention_scores(model, inputs):
    extractor = build_attention_model(model)
    return extractor.predict(inputs, verbose=0)


def plot_attention(weights, out_path):
    average = np.mean(weights, axis=0)
    plt.figure(figsize=(7, 4))
    plt.plot(np.arange(1, len(average) + 1), average, marker="o")
    plt.xlabel("Time step")
    plt.ylabel("Normalized attention")
    plt.title("Phenology-Aware Temporal Importance")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def permutation_feature_importance(
    model,
    inputs,
    y,
    scaler=None,
    channel_names=None,
    n_repeats=2,
):
    baseline = _inverse_mean(model.predict(inputs, verbose=0), scaler)
    target = scaler.inverse_transform(y) if scaler is not None else np.asarray(y)
    baseline_mae = np.mean(np.abs(target.reshape(-1) - baseline.reshape(-1)))
    satellite = inputs[0] if isinstance(inputs, (tuple, list)) else inputs
    rng = np.random.default_rng(42)
    scores = []
    for channel in range(satellite.shape[-1]):
        deltas = []
        for _ in range(n_repeats):
            if isinstance(inputs, (tuple, list)):
                permuted = [np.array(value, copy=True) for value in inputs]
                image = permuted[0]
            else:
                permuted = np.array(inputs, copy=True)
                image = permuted
            flattened = image[..., channel].reshape(image.shape[0], -1)
            rng.shuffle(flattened, axis=0)
            image[..., channel] = flattened.reshape(image[..., channel].shape)
            prediction = _inverse_mean(model.predict(permuted, verbose=0), scaler)
            mae = np.mean(np.abs(target.reshape(-1) - prediction.reshape(-1)))
            deltas.append(mae - baseline_mae)
        scores.append(np.mean(deltas))
    names = channel_names or [f"C{i}" for i in range(satellite.shape[-1])]
    return names, np.asarray(scores)


def environmental_permutation_importance(
    model,
    inputs,
    y,
    feature_names,
    scaler=None,
    n_repeats=2,
):
    if not isinstance(inputs, (tuple, list)) or len(inputs) < 2:
        raise ValueError("Environmental permutation requires the model's tabular input.")
    baseline = _inverse_mean(model.predict(inputs, verbose=0), scaler)
    target = scaler.inverse_transform(y) if scaler is not None else np.asarray(y)
    baseline_mae = np.mean(np.abs(target.reshape(-1) - baseline.reshape(-1)))
    rng = np.random.default_rng(43)
    scores = []
    for column in range(inputs[1].shape[1]):
        deltas = []
        for _ in range(n_repeats):
            permuted = [np.array(value, copy=True) for value in inputs]
            permuted[1][:, column] = rng.permutation(permuted[1][:, column])
            prediction = _inverse_mean(model.predict(permuted, verbose=0), scaler)
            mae = np.mean(np.abs(target.reshape(-1) - prediction.reshape(-1)))
            deltas.append(mae - baseline_mae)
        scores.append(np.mean(deltas))
    return list(feature_names), np.asarray(scores)


def spatial_permutation_importance(
    model,
    inputs,
    y,
    scaler=None,
    grid_size=4,
    n_repeats=2,
):
    """Estimate coarse patch-cell importance by permuting cells across samples."""
    baseline = _inverse_mean(model.predict(inputs, verbose=0), scaler)
    target = scaler.inverse_transform(y) if scaler is not None else np.asarray(y)
    baseline_mae = np.mean(np.abs(target.reshape(-1) - baseline.reshape(-1)))
    satellite = inputs[0] if isinstance(inputs, (tuple, list)) else inputs
    _, _, height, width, _ = satellite.shape
    rng = np.random.default_rng(44)
    attribution = np.zeros((grid_size, grid_size), dtype=np.float32)
    for row in range(grid_size):
        top, bottom = row * height // grid_size, (row + 1) * height // grid_size
        for column in range(grid_size):
            left, right = column * width // grid_size, (column + 1) * width // grid_size
            deltas = []
            for _ in range(n_repeats):
                if isinstance(inputs, (tuple, list)):
                    permuted = [np.array(value, copy=True) for value in inputs]
                    image = permuted[0]
                else:
                    permuted = np.array(inputs, copy=True)
                    image = permuted
                order = rng.permutation(len(image))
                image[:, :, top:bottom, left:right, :] = image[
                    order, :, top:bottom, left:right, :
                ]
                prediction = _inverse_mean(model.predict(permuted, verbose=0), scaler)
                mae = np.mean(np.abs(target.reshape(-1) - prediction.reshape(-1)))
                deltas.append(mae - baseline_mae)
            attribution[row, column] = float(np.mean(deltas))
    return attribution


def plot_feature_importance(names, scores, out_path, top_k=15, title="Feature importance"):
    order = np.argsort(scores)[::-1][:top_k]
    plt.figure(figsize=(9, 5))
    plt.bar([names[index] for index in order], scores[order])
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("MAE increase after permutation")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_spatial_attribution(attribution, out_path):
    plt.figure(figsize=(6, 5))
    image = plt.imshow(attribution, cmap="magma", interpolation="nearest")
    plt.colorbar(image, label="MAE increase after cell permutation")
    plt.xlabel("Patch grid column")
    plt.ylabel("Patch grid row")
    plt.title("Coarse Spatial Feature Attribution")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def baseline_feature_names(time_steps, channel_names, environmental_names, grid_size=4):
    names = [
        f"t{time + 1}_r{row + 1}c{column + 1}_{channel}"
        for time in range(time_steps)
        for row in range(grid_size)
        for column in range(grid_size)
        for channel in channel_names
    ]
    return names + list(environmental_names)


def plot_tree_shap_summary(model, X, feature_names, out_path, max_samples=128):
    """Save a global SHAP bar summary for a fitted tree regressor, if available."""
    try:
        import shap

        values = shap.TreeExplainer(model).shap_values(X[:max_samples])
        if isinstance(values, list):
            values = values[0]
        shap.summary_plot(
            values,
            X[:max_samples],
            feature_names=feature_names,
            plot_type="bar",
            max_display=20,
            show=False,
        )
        plt.tight_layout()
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close()
        return True
    except Exception as exc:
        plt.close()
        print(f"SHAP summary unavailable for this model: {exc}")
        return False
