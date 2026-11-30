"""Data loading and preprocessing for the Fruits-360 subset."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

TYPES = ["Apple", "Banana", "Plum", "Pepper", "Cherry",
         "Grape", "Tomato", "Potato", "Pear", "Peach"]
IMG_SIZE = (32, 32)
SEED = 33


def set_seed(seed: int = SEED) -> None:
    """Seed Python, NumPy and TensorFlow RNGs."""
    tf.keras.utils.set_random_seed(seed)


def _load_image(path: Path) -> np.ndarray:
    img = tf.keras.utils.load_img(path, target_size=IMG_SIZE)
    return tf.keras.utils.img_to_array(img).astype("uint8")


def load_split(directory: str | Path, cache: str | Path | None = None):
    """Load images of the 10 selected types as uint8 arrays with integer labels.

    Folders are matched on the first word of their name (variety -> type).
    If `cache` is given, the result is stored/loaded as a compressed .npz.
    """
    if cache is not None and Path(cache).exists():
        data = np.load(cache)
        return data["x"], data["y"]

    type_to_idx = {t: i for i, t in enumerate(TYPES)}
    images, labels = [], []
    for folder in sorted(Path(directory).iterdir()):
        label = type_to_idx.get(folder.name.split()[0])
        if label is None or not folder.is_dir():
            continue
        for file in sorted(folder.iterdir()):
            images.append(_load_image(file))
            labels.append(label)
    x, y = np.stack(images), np.array(labels, dtype="int64")
    if cache is not None:
        np.savez_compressed(cache, x=x, y=y)
    return x, y


def make_splits(x_train, y_train, x_test, y_test, val_size: float = 0.2, seed: int = SEED):
    """Create a stratified validation split; scale to [0, 1]; one-hot encode labels."""
    x_tr, x_val, y_tr, y_val = train_test_split(
        x_train, y_train, test_size=val_size, stratify=y_train, random_state=seed)
    n_classes = len(TYPES)

    def prep(x, y):
        return x.astype("float32") / 255.0, tf.keras.utils.to_categorical(y, n_classes)

    return prep(x_tr, y_tr), prep(x_val, y_val), prep(x_test, y_test)


def to_dataset(x, y, batch_size: int = 128, shuffle: bool = False, seed: int = SEED):
    """Build a cached, prefetched tf.data pipeline."""
    ds = tf.data.Dataset.from_tensor_slices((x, y)).cache()
    if shuffle:
        ds = ds.shuffle(len(x), seed=seed)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
