"""Training, evaluation and plotting helpers."""
from __future__ import annotations

import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tensorflow import keras


def make_optimizer(name: str, learning_rate: float = 0.01, **kwargs) -> keras.optimizers.Optimizer:
    """Create a fresh optimizer (never share optimizer instances between models)."""
    return keras.optimizers.get({"class_name": name, "config": {"learning_rate": learning_rate, **kwargs}})


def make_callbacks(patience: int = 5, decay_rate: float | None = None, base_lr: float = 0.01):
    """New callbacks per run; optional exponential LR decay lr = base_lr * exp(-decay_rate * epoch)."""
    cbs = [keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=patience,
                                         restore_best_weights=True)]
    if decay_rate is not None:
        cbs.append(keras.callbacks.LearningRateScheduler(
            lambda epoch: base_lr * float(np.exp(-decay_rate * epoch))))
    return cbs


def compile_and_fit(model, train_ds, val_ds, optimizer="adam", epochs: int = 30, callbacks=None):
    """Compile with categorical cross-entropy and fit; returns history and wall time (s)."""
    model.compile(loss="categorical_crossentropy", optimizer=optimizer, metrics=["accuracy"])
    start = time.perf_counter()
    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs,
                        callbacks=callbacks or make_callbacks(), verbose=2)
    return history, time.perf_counter() - start


def zero_one_loss(y_true, y_pred) -> float:
    """Multiclass zero-one loss; inputs are one-hot / probability matrices."""
    return float(np.mean(np.argmax(y_true, axis=1) != np.argmax(y_pred, axis=1)))


def test_error(model, x_test, y_test, batch_size: int = 256) -> float:
    return zero_one_loss(y_test, model.predict(x_test, batch_size=batch_size, verbose=0))


def plot_history(history, title: str = "", path: str | None = None) -> None:
    ax = pd.DataFrame(history.history).plot(figsize=(8, 5), grid=True, title=title)
    ax.set_ylim(0, 1)
    if path:
        ax.figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
