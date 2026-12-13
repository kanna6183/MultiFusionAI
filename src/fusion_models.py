"""Multimodal fusion architectures and train-only sklearn/Keras builders for YieldFusionAI."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras import Model, layers, regularizers

from .model_yieldnet_st import (
    TemporalAttention,
    heteroscedastic_gaussian_nll,
    mean_yield_absolute_error,
)


def build_yieldnet_st_with_prithvi(
    satellite_shape,
    environmental_dim,
    prithvi_dim,
    dropout=0.30,
    l2_weight=1e-4,
    learning_rate=1e-3,
    temporal_encoder="bilstm",
    uncertainty=True,
):
    """Config D: YieldNet-ST extended with frozen Prithvi-EO pooled embeddings."""
    reg = regularizers.l2(l2_weight)
    sat_in = layers.Input(shape=satellite_shape, name="input_tensor")
    x = layers.TimeDistributed(
        layers.Conv2D(32, 3, padding="same", activation="relu", kernel_regularizer=reg),
        name="spatial_conv_1",
    )(sat_in)
    x = layers.TimeDistributed(layers.MaxPooling2D(2), name="spatial_pool_1")(x)
    x = layers.TimeDistributed(layers.Dropout(dropout), name="spatial_dropout_1")(x)
    x = layers.TimeDistributed(
        layers.Conv2D(64, 3, padding="same", activation="relu", kernel_regularizer=reg),
        name="spatial_conv_2",
    )(x)
    x = layers.TimeDistributed(layers.MaxPooling2D(2), name="spatial_pool_2")(x)
    x = layers.TimeDistributed(layers.Dropout(dropout), name="spatial_dropout_2")(x)
    seq = layers.TimeDistributed(layers.Flatten(), name="spatial_embedding")(x)

    if temporal_encoder.lower() == "bilstm":
        seq = layers.Bidirectional(
            layers.LSTM(64, return_sequences=True, dropout=dropout),
            name="bi_lstm",
        )(seq)
    else:
        for dilation in (1, 2, 4):
            seq = layers.Conv1D(
                128,
                kernel_size=3,
                padding="causal",
                dilation_rate=dilation,
                activation="relu",
                kernel_regularizer=reg,
                name=f"tcn_dilation_{dilation}",
            )(seq)
            seq = layers.LayerNormalization(name=f"tcn_norm_{dilation}")(seq)
            seq = layers.Dropout(dropout, name=f"tcn_dropout_{dilation}")(seq)

    sat_ctx = TemporalAttention(name="phenology_attention")(seq)
    sat_ctx = layers.Dense(32, activation="relu", kernel_regularizer=reg)(sat_ctx)
    sat_ctx = layers.LayerNormalization()(sat_ctx)

    env_in = layers.Input(shape=(environmental_dim,), name="environmental_features")
    env_emb = layers.Dense(
        24, activation="relu", kernel_regularizer=reg, name="environmental_encoder"
    )(env_in)
    env_emb = layers.LayerNormalization()(env_emb)

    prithvi_in = layers.Input(shape=(prithvi_dim,), name="prithvi_embeddings")
    prithvi_emb = layers.Dense(
        24, activation="relu", kernel_regularizer=reg, name="prithvi_encoder"
    )(prithvi_in)
    prithvi_emb = layers.LayerNormalization()(prithvi_emb)
    prithvi_emb = layers.Dropout(dropout, name="prithvi_dropout")(prithvi_emb)

    fused = layers.Concatenate(name="multimodal_fusion")([sat_ctx, env_emb, prithvi_emb])
    hidden = layers.Dense(32, activation="relu", kernel_regularizer=reg, name="yield_hidden")(
        fused
    )
    hidden = layers.Dropout(dropout, name="yield_dropout")(hidden)
    if uncertainty:
        out = layers.Dense(2, activation="linear", name="yield_distribution")(hidden)
        loss, metric = heteroscedastic_gaussian_nll, mean_yield_absolute_error
    else:
        out = layers.Dense(1, activation="linear", name="yield_output")(hidden)
        loss, metric = "mse", tf.keras.metrics.MeanAbsoluteError(name="mae")

    model = Model([sat_in, env_in, prithvi_in], out, name="YieldNet_ST_Prithvi")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate, clipnorm=1.0),
        loss=loss,
        metrics=[metric],
    )
    return model


def extract_s2_temporal_summary(X_scaled):
    """Pool standardized N x T x H x W x C tensor into N x T x (2*C) mean+std sequence."""
    X_scaled = np.asarray(X_scaled, dtype=np.float32)
    mean_seq = X_scaled.mean(axis=(2, 3))
    std_seq = X_scaled.std(axis=(2, 3))
    return np.concatenate([mean_seq, std_seq], axis=-1).astype(np.float32)


def build_gated_prithvi_fusion_net(
    s2_seq_shape,
    environmental_dim,
    prithvi_seq_shape,
    dropout=0.35,
    l2_weight=1e-3,
    learning_rate=1.5e-3,
    uncertainty=True,
):
    """Config E: Compact gated spatiotemporal fusion of S2 temporal, Prithvi-EO sequence, and Env."""
    reg = regularizers.l2(l2_weight)

    # Branch 1: Sentinel-2 spectral/texture temporal sequence (12 x 42)
    sat_in = layers.Input(shape=s2_seq_shape, name="s2_temporal_summary")
    sx = layers.Conv1D(24, kernel_size=3, padding="same", activation="relu", kernel_regularizer=reg)(sat_in)
    sx = layers.LayerNormalization()(sx)
    sx = layers.Dropout(dropout)(sx)
    sat_ctx = TemporalAttention(name="sat_attention")(sx)
    sat_proj = layers.Dense(16, activation="relu", kernel_regularizer=reg)(sat_ctx)
    sat_proj = layers.LayerNormalization()(sat_proj)

    # Branch 2: Prithvi-EO 2.0 spatiotemporal token sequence (4 x D)
    prithvi_in = layers.Input(shape=prithvi_seq_shape, name="prithvi_sequence")
    p = layers.TimeDistributed(
        layers.Dense(24, activation="relu", kernel_regularizer=reg),
        name="prithvi_token_proj",
    )(prithvi_in)
    p = layers.LayerNormalization()(p)
    p = layers.TimeDistributed(layers.Dropout(dropout))(p)
    p_ctx = TemporalAttention(name="prithvi_attention")(p)
    p_proj = layers.Dense(16, activation="relu", kernel_regularizer=reg)(p_ctx)
    p_proj = layers.LayerNormalization()(p_proj)

    # Branch 3: Environmental (weather, soil, phenology)
    env_in = layers.Input(shape=(environmental_dim,), name="environmental_features")
    env_proj = layers.Dense(16, activation="relu", kernel_regularizer=reg)(env_in)
    env_proj = layers.LayerNormalization()(env_proj)

    # Learned soft modality gating across the three 16-d modality embeddings
    concat_modalities = layers.Concatenate()([sat_proj, p_proj, env_proj])
    gate_weights = layers.Dense(3, activation="softmax", name="modality_gate")(concat_modalities)
    g0 = layers.Lambda(lambda g: g[:, 0:1])(gate_weights)
    g1 = layers.Lambda(lambda g: g[:, 1:2])(gate_weights)
    g2 = layers.Lambda(lambda g: g[:, 2:3])(gate_weights)
    gated = layers.Add(name="gated_sum")(
        [
            layers.Multiply()([sat_proj, g0]),
            layers.Multiply()([p_proj, g1]),
            layers.Multiply()([env_proj, g2]),
        ]
    )
    fused = layers.Concatenate()([gated, concat_modalities])
    hidden = layers.Dense(24, activation="relu", kernel_regularizer=reg)(fused)
    hidden = layers.Dropout(dropout)(hidden)

    if uncertainty:
        out = layers.Dense(2, activation="linear", name="yield_distribution")(hidden)
        loss, metric = heteroscedastic_gaussian_nll, mean_yield_absolute_error
    else:
        out = layers.Dense(1, activation="linear", name="yield_output")(hidden)
        loss, metric = "mse", tf.keras.metrics.MeanAbsoluteError(name="mae")

    model = Model([sat_in, env_in, prithvi_in], out, name="PrithviYieldFusionNet")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate, clipnorm=1.0),
        loss=loss,
        metrics=[metric],
    )
    return model


def fit_transform_prithvi_pca(
    embeddings,
    train_indices,
    n_components=12,
    seed=42,
):
    """Fit StandardScaler + PCA + post-StandardScaler on training-fold Prithvi embeddings only."""
    train_emb = np.asarray(embeddings[train_indices], dtype=np.float32)
    max_comp = max(1, min(int(n_components), train_emb.shape[0] - 1, train_emb.shape[1]))
    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=max_comp, random_state=int(seed))),
            ("post_scaler", StandardScaler()),
        ]
    )
    pipe.fit(train_emb)
    transformed = pipe.transform(np.asarray(embeddings, dtype=np.float32)).astype(np.float32)
    return np.clip(transformed, -6.0, 6.0), pipe


def fit_transform_prithvi_sequence(seq_embeddings, train_indices, n_components=16, seed=42):
    """Fit StandardScaler + PCA + post-StandardScaler on training-fold temporal Prithvi tokens."""
    n_samples, t_steps, dim = seq_embeddings.shape
    train_flat = seq_embeddings[train_indices].reshape(-1, dim)
    max_comp = max(1, min(int(n_components), train_flat.shape[0] - 1, dim))
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=max_comp, random_state=int(seed))),
            ("post_scaler", StandardScaler()),
        ]
    )
    pipe.fit(train_flat)
    all_flat = pipe.transform(seq_embeddings.reshape(-1, dim))
    return np.clip(all_flat.reshape(n_samples, t_steps, max_comp), -6.0, 6.0).astype(np.float32), pipe


def extract_spatial_invariant_satellite_features(X_raw):
    """Compute patch-pooled distributional statistics (mean, std, q25, q75) per step/index.

    Unlike 4x4 grid-cell features, these summaries are invariant to local spatial
    orientation/layout around a district centroid and transfer cleanly to unseen regions.
    """
    X_raw = np.asarray(X_raw, dtype=np.float32)
    # First 7 channels are NDVI, EVI, SAVI, GNDVI, NDWI, NDRE, NDMI
    spectral = X_raw[..., :7]
    n_samples, t_steps, _, _, n_idx = spectral.shape
    means = spectral.mean(axis=(2, 3))
    stds = spectral.std(axis=(2, 3))
    q25 = np.percentile(spectral, 25, axis=(2, 3))
    q75 = np.percentile(spectral, 75, axis=(2, 3))
    # Aggregate across early (0..3), mid (4..7), late (8..11) windows + overall
    windows = np.array_split(np.arange(t_steps), min(3, t_steps))
    blocks = []
    names = []
    idx_names = ("NDVI", "EVI", "SAVI", "GNDVI", "NDWI", "NDRE", "NDMI")
    for w_idx, w in enumerate(windows, start=1):
        blocks.append(means[:, w, :].mean(axis=1))
        names.extend([f"s2_w{w_idx}_{nm}_mean" for nm in idx_names])
        blocks.append(stds[:, w, :].mean(axis=1))
        names.extend([f"s2_w{w_idx}_{nm}_std" for nm in idx_names])
        blocks.append(q75[:, w, :].mean(axis=1) - q25[:, w, :].mean(axis=1))
        names.extend([f"s2_w{w_idx}_{nm}_iqr" for nm in idx_names])
    # Overall max and mean across all time steps
    blocks.append(means.max(axis=1))
    names.extend([f"s2_season_{nm}_max" for nm in idx_names])
    blocks.append(means.mean(axis=1))
    names.extend([f"s2_season_{nm}_mean" for nm in idx_names])
    return pd.DataFrame(np.concatenate(blocks, axis=1).astype(np.float32), columns=names)


def make_regularized_ridge_pipeline(seed=42):
    """Regularized linear baseline (RidgeCV) suitable for small-N spatial generalization."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("ridge", RidgeCV(alphas=np.logspace(-2, 4, 25))),
        ]
    )
