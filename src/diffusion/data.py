"""MNIST loading. The dataset is read from the Keras cache, so nothing is downloaded."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

MNIST = Path(os.environ.get("MNIST_NPZ", Path.home() / ".keras" / "datasets" / "mnist.npz"))


def load_mnist() -> dict[str, np.ndarray]:
    """Return uint8 images (N, 28, 28) and int64 labels for train and test."""
    with np.load(MNIST) as d:
        return {k: d[k] for k in ("x_train", "y_train", "x_test", "y_test")}


def to_model(x: np.ndarray) -> np.ndarray:
    """uint8 [0, 255] to float32 [-1, 1] with a channel axis."""
    return (x.astype(np.float32) / 127.5 - 1.0)[:, None]


def to_uint8(x: np.ndarray) -> np.ndarray:
    """float [-1, 1] with a channel axis back to uint8 (N, 28, 28)."""
    return np.clip((x[:, 0] + 1.0) * 127.5 + 0.5, 0, 255).astype(np.uint8)
