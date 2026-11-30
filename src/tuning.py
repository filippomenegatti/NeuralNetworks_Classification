"""Hyperparameter search using a single hold-out validation set (no CV leakage, fresh model per trial)."""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import ParameterSampler

from .models import build_mlp
from .train import compile_and_fit, make_callbacks, make_optimizer

PARAM_GRID = {
    "n_layers": [1, 2, 3, 4],
    "units": [250, 500, 1000, 1500, 2000],
    "dropout": [0, 0.1, 0.2, 0.3],
    "l1": [0, 1e-4, 1e-3, 3e-3, 1e-2],
    "l2": [0, 1e-4, 1e-3, 3e-3, 1e-2],
}


def random_search(train_ds, val_ds, optimizer: str, n_iter: int = 10, epochs: int = 30,
                  seed: int = 33, learning_rate: float | None = None):
    """Random search over MLP hyperparameters; returns (best_params, best_val_acc, all_results)."""
    results = []
    for params in ParameterSampler(PARAM_GRID, n_iter=n_iter, random_state=seed):
        model = build_mlp(hidden=[params["units"]] * params["n_layers"], dropout=params["dropout"],
                          l1=params["l1"], l2=params["l2"])
        kwargs = {} if learning_rate is None else {"learning_rate": learning_rate}
        hist, _ = compile_and_fit(model, train_ds, val_ds, make_optimizer(optimizer, **kwargs),
                                  epochs=epochs, callbacks=make_callbacks())
        results.append((params, float(np.max(hist.history["val_accuracy"]))))
    best = max(results, key=lambda r: r[1])
    return best[0], best[1], results
