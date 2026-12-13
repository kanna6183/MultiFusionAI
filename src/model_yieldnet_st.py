"""YieldNet-ST multimodal architecture and uncertainty-aware regression loss."""

import tensorflow as tf
from tensorflow.keras import Model, layers, regularizers


@tf.keras.utils.register_keras_serializable(package="YieldFusionAI")
class TemporalAttention(layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.score_dense = layers.Dense(1)

    def build(self, input_shape):
        if not self.score_dense.built:
            self.score_dense.build(input_shape)
        super().build(input_shape)

    def call(self, inputs, return_attention=False):
        scores = self.score_dense(inputs)
        weights = tf.nn.softmax(scores, axis=1)
        context = tf.reduce_sum(inputs * weights, axis=1)
        if return_attention:
            return context, tf.squeeze(weights, axis=-1)
        return context

    def get_config(self):
        return super().get_config()


@tf.keras.utils.register_keras_serializable(package="YieldFusionAI")
def heteroscedastic_gaussian_nll(y_true, y_pred):
    """Gaussian negative log-likelihood for mean and log-variance outputs."""
    mean = y_pred[..., :1]
    log_variance = tf.clip_by_value(y_pred[..., 1:2], -10.0, 5.0)
    inverse_variance = tf.exp(-log_variance)
    return 0.5 * (log_variance + tf.square(y_true - mean) * inverse_variance)


@tf.keras.utils.register_keras_serializable(package="YieldFusionAI")
def mean_yield_absolute_error(y_true, y_pred):
    """MAE computed from the predictive mean when uncertainty is enabled."""
    return tf.reduce_mean(tf.abs(y_true - y_pred[..., :1]), axis=-1)


def build_yieldnet_st(
    input_shape,
    dropout=0.3,
    l2_weight=1e-4,
    learning_rate=1e-3,
    auxiliary=False,
    n_crops=3,
    environmental_dim=0,
    temporal_encoder="bilstm",
    uncertainty=True,
):
    """Build a satellite CNN, selectable temporal encoder, and tabular fusion head."""
    reg = regularizers.l2(l2_weight)
    satellite_input = layers.Input(shape=input_shape, name="input_tensor")
    spatial = layers.TimeDistributed(
        layers.Conv2D(32, 3, padding="same", activation="relu", kernel_regularizer=reg),
        name="spatial_conv_1",
    )(satellite_input)
    spatial = layers.TimeDistributed(layers.MaxPooling2D(2), name="spatial_pool_1")(spatial)
    spatial = layers.TimeDistributed(layers.Dropout(dropout), name="spatial_dropout_1")(spatial)
    spatial = layers.TimeDistributed(
        layers.Conv2D(64, 3, padding="same", activation="relu", kernel_regularizer=reg),
        name="spatial_conv_2",
    )(spatial)
    spatial = layers.TimeDistributed(layers.MaxPooling2D(2), name="spatial_pool_2")(spatial)
    spatial = layers.TimeDistributed(layers.Dropout(dropout), name="spatial_dropout_2")(spatial)
    sequence = layers.TimeDistributed(layers.Flatten(), name="spatial_embedding")(spatial)

    temporal_encoder = temporal_encoder.lower()
    if temporal_encoder == "bilstm":
        sequence = layers.Bidirectional(
            layers.LSTM(64, return_sequences=True, dropout=dropout),
            name="bi_lstm",
        )(sequence)
    elif temporal_encoder == "tcn":
        for dilation in (1, 2, 4):
            sequence = layers.Conv1D(
                128,
                kernel_size=3,
                padding="causal",
                dilation_rate=dilation,
                activation="relu",
                kernel_regularizer=reg,
                name=f"tcn_dilation_{dilation}",
            )(sequence)
            sequence = layers.LayerNormalization(name=f"tcn_norm_{dilation}")(sequence)
            sequence = layers.Dropout(dropout, name=f"tcn_dropout_{dilation}")(sequence)
        sequence = layers.Activation("linear", name="tcn_sequence")(sequence)
    else:
        raise ValueError("temporal_encoder must be 'bilstm' or 'tcn'.")

    context = TemporalAttention(name="phenology_attention")(sequence)
    inputs = [satellite_input]
    fused = context
    if environmental_dim > 0:
        environmental_input = layers.Input(
            shape=(environmental_dim,), name="environmental_features"
        )
        environmental_embedding = layers.Dense(
            32,
            activation="relu",
            kernel_regularizer=reg,
            name="environmental_encoder",
        )(environmental_input)
        fused = layers.Concatenate(name="multimodal_fusion")(
            [context, environmental_embedding]
        )
        inputs.append(environmental_input)

    hidden = layers.Dense(64, activation="relu", kernel_regularizer=reg, name="yield_hidden")(
        fused
    )
    hidden = layers.Dropout(dropout, name="yield_dropout")(hidden)
    if uncertainty:
        yield_output = layers.Dense(2, activation="linear", name="yield_distribution")(hidden)
        yield_loss = heteroscedastic_gaussian_nll
        yield_metric = mean_yield_absolute_error
        yield_name = "yield_distribution"
    else:
        yield_output = layers.Dense(1, activation="linear", name="yield_output")(hidden)
        yield_loss = "mse"
        yield_metric = tf.keras.metrics.MeanAbsoluteError(name="mae")
        yield_name = "yield_output"

    if auxiliary:
        crop_output = layers.Dense(
            n_crops, activation="softmax", name="crop_type_output"
        )(fused)
        model = Model(inputs, [yield_output, crop_output], name="YieldNet_ST")
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate),
            loss={yield_name: yield_loss, "crop_type_output": "sparse_categorical_crossentropy"},
            loss_weights={yield_name: 1.0, "crop_type_output": 0.15},
            metrics={yield_name: [yield_metric]},
        )
    else:
        model = Model(inputs, yield_output, name="YieldNet_ST")
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate),
            loss=yield_loss,
            metrics=[yield_metric],
        )
    return model


def build_attention_model(model):
    sequence_layer = "bi_lstm" if "bi_lstm" in {layer.name for layer in model.layers} else "tcn_sequence"
    sequence = model.get_layer(sequence_layer).output
    attention_layer = model.get_layer("phenology_attention")
    scores = attention_layer.score_dense(sequence)
    weights = layers.Softmax(axis=1)(scores)
    weights = layers.Reshape((-1,))(weights)
    return Model(model.inputs, weights, name="attention_extractor")
