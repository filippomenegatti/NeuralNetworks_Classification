"""Model builders: MLP, VGG16-style CNN and ResNet34."""
from __future__ import annotations

from typing import Sequence

from tensorflow import keras
from tensorflow.keras import layers, regularizers

INPUT_SHAPE = (32, 32, 3)
N_CLASSES = 10


def build_mlp(hidden: Sequence[int] = (1000, 400), dropout: Sequence[float] | float = 0.0,
              l1: float = 0.0, l2: float = 0.0, activation: str = "relu") -> keras.Model:
    """Feedforward network: Flatten -> [Dense (+Dropout)]* -> softmax.

    `dropout` is either a single rate for all layers or one rate per layer.
    """
    rates = [dropout] * len(hidden) if isinstance(dropout, (int, float)) else list(dropout)
    reg = regularizers.l1_l2(l1=l1, l2=l2) if (l1 or l2) else None
    model = keras.Sequential([keras.Input(INPUT_SHAPE), layers.Flatten()])
    for units, rate in zip(hidden, rates):
        model.add(layers.Dense(units, activation=activation, kernel_regularizer=reg))
        if rate:
            model.add(layers.Dropout(rate))
    model.add(layers.Dense(N_CLASSES, activation="softmax"))
    return model


def build_vgg16(dense_units: int = 512, batch_norm: bool = True) -> keras.Model:
    """VGG16 conv stack with a compact classifier head (the 4096x2 head is oversized for 32x32 input)."""
    model = keras.Sequential([keras.Input(INPUT_SHAPE)])
    for n_convs, filters in [(2, 64), (2, 128), (3, 256), (3, 512), (3, 512)]:
        for _ in range(n_convs):
            model.add(layers.Conv2D(filters, 3, padding="same", use_bias=not batch_norm))
            if batch_norm:
                model.add(layers.BatchNormalization())
            model.add(layers.Activation("relu"))
        model.add(layers.MaxPooling2D(2))
    model.add(layers.Flatten())
    model.add(layers.Dense(dense_units, activation="relu"))
    model.add(layers.Dropout(0.3))
    model.add(layers.Dense(N_CLASSES, activation="softmax"))
    return model


@keras.utils.register_keras_serializable(package="fruits")
class ResidualUnit(layers.Layer):
    """Basic two-convolution residual block with optional 1x1 projection skip."""

    def __init__(self, filters: int, strides: int = 1, activation: str = "relu", **kwargs):
        super().__init__(**kwargs)
        self.filters, self.strides, self.activation_name = filters, strides, activation
        self.activation = keras.activations.get(activation)
        self.main_layers = [
            layers.Conv2D(filters, 3, strides=strides, padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.Activation(activation),
            layers.Conv2D(filters, 3, padding="same", use_bias=False),
            layers.BatchNormalization(),
        ]
        self.skip_layers = []
        if strides > 1:
            self.skip_layers = [
                layers.Conv2D(filters, 1, strides=strides, padding="same", use_bias=False),
                layers.BatchNormalization(),
            ]

    def call(self, inputs, training=None):
        z, skip = inputs, inputs
        for layer in self.main_layers:
            z = layer(z, training=training)
        for layer in self.skip_layers:
            skip = layer(skip, training=training)
        return self.activation(z + skip)

    def get_config(self):
        return {**super().get_config(), "filters": self.filters,
                "strides": self.strides, "activation": self.activation_name}


def build_resnet34() -> keras.Model:
    """ResNet-34 adapted to 32x32 inputs."""
    model = keras.Sequential([
        keras.Input(INPUT_SHAPE),
        layers.Conv2D(64, 7, strides=2, padding="same", use_bias=False),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPool2D(3, strides=2, padding="same"),
    ])
    prev = 64
    for filters in [64] * 3 + [128] * 4 + [256] * 6 + [512] * 3:
        model.add(ResidualUnit(filters, strides=1 if filters == prev else 2))
        prev = filters
    model.add(layers.GlobalAveragePooling2D())
    model.add(layers.Dense(N_CLASSES, activation="softmax"))
    return model
