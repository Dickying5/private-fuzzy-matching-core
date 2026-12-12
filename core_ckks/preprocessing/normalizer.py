"""Normalization helpers."""

import numpy as np
from sklearn.preprocessing import normalize


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """Apply row-wise L2 normalization; zero rows remain zero."""
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.ndim == 1:
        return normalize(matrix.reshape(1, -1), norm="l2")[0]
    return normalize(matrix, norm="l2")


def fold_standardization(
    centroids: np.ndarray, mean: np.ndarray, scale: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Fold Party B's StandardScaler into its centroids so A never needs it.

    Round 1 scores a query against centroids fitted in B's standardized space:

        <(q - mean) / scale, c_j> = <q, c_j / scale> - <mean, c_j / scale>

    so B can keep ``mean``/``scale`` private and instead evaluate
    ``<Enc(q), folded_j> + offset_j`` on A's *raw* query.  The scores (and the
    cluster ranking) are identical to the standardized ones; only B's
    plaintext operands change.

    Returns:
        ``(folded_centroids, offsets)`` with ``folded = centroids / scale`` and
        ``offsets_j = -<mean, folded_j>``.
    """
    matrix = np.asarray(centroids, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    scale = np.asarray(scale, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(f"centroids must be 2-D, got shape {matrix.shape}")
    if mean.shape != (matrix.shape[1],) or scale.shape != (matrix.shape[1],):
        raise ValueError(
            f"scaler shape mismatch: centroids {matrix.shape}, "
            f"mean {mean.shape}, scale {scale.shape}"
        )
    if not (np.isfinite(matrix).all() and np.isfinite(mean).all() and np.isfinite(scale).all()):
        raise ValueError("centroids/scaler contain NaN or Inf")
    if np.any(scale <= 0):
        raise ValueError("scale must be strictly positive")
    folded = matrix / scale[None, :]
    offsets = -(folded @ mean)
    return folded, offsets
