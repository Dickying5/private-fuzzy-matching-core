"""CKKS vertical SIMD (SoA) batching primitives.

Implements slot-based vertical vectorized computation:
- One feature maps to one CKKSVector (length m)
- Query indices occupy slots 0 .. m-1
"""

from collections.abc import Sequence

import numpy as np
import tenseal as ts

from config.params import POLY_MODULUS_DEGREE
from protocol.types import CipherLike

MAX_BATCH_SIZE = POLY_MODULUS_DEGREE // 2  # 4096


def _validate_batch_size(batch_size: int) -> None:
    if not isinstance(batch_size, int) or isinstance(batch_size, bool):
        raise ValueError(f"batch_size must be an integer, got type: {type(batch_size)}")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be a positive integer, got: {batch_size}")
    if batch_size > MAX_BATCH_SIZE:
        raise ValueError(f"batch_size {batch_size} exceeds maximum allowed {MAX_BATCH_SIZE}")


def _validate_finite(arr: np.ndarray, name: str) -> None:
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or Inf values")


def encrypt_feature_batch(
    matrix: np.ndarray, context: ts.Context
) -> list[ts.CKKSVector]:
    """(m, d) -> d ciphertexts of length m."""
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"matrix must be 2-D, got ndim: {arr.ndim}")
    _validate_finite(arr, "matrix")

    m, d = arr.shape
    _validate_batch_size(m)
    if d <= 0:
        raise ValueError(f"feature count d must be a positive integer, got: {d}")

    # Transpose to (d, m) for SoA layout: each row corresponds to feature f across m queries
    transposed = arr.T
    ciphertexts = []
    try:
        for f in range(d):
            vec = ts.ckks_vector(context, transposed[f].tolist())
            ciphertexts.append(vec)
    except Exception as e:
        raise RuntimeError(f"TenSEAL batch encryption failed: {e}") from e

    return ciphertexts


def serialize_feature_batch(
    ciphertexts: Sequence[CipherLike],
) -> list[bytes]:
    """Serialize ciphertexts in feature order; pass bytes inputs through unchanged."""
    if len(ciphertexts) == 0:
        raise ValueError("ciphertexts list cannot be empty")

    serialized: list[bytes] = []
    for idx, ciphertext in enumerate(ciphertexts):
        if isinstance(ciphertext, bytes):
            serialized.append(ciphertext)
            continue
        if not isinstance(ciphertext, ts.CKKSVector):
            raise ValueError(f"ciphertext at index {idx} has unsupported type for serialization: {type(ciphertext)}")
        try:
            serialized.append(ciphertext.serialize())
        except Exception as e:
            raise RuntimeError(f"TenSEAL serialization failed for ciphertext at index {idx}: {e}") from e
    return serialized


def load_feature_batch(
    ciphertexts: Sequence[CipherLike],
    context: ts.Context,
    *,
    feature_count: int,
    batch_size: int,
) -> list[ts.CKKSVector]:
    """Deserialize ciphertexts and validate count and slot size."""
    _validate_batch_size(batch_size)
    if feature_count <= 0:
        raise ValueError(f"feature_count must be a positive integer, got: {feature_count}")

    if len(ciphertexts) != feature_count:
        raise ValueError(
            f"ciphertext count mismatch: expected {feature_count}, got {len(ciphertexts)}"
        )

    loaded = []
    for idx, item in enumerate(ciphertexts):
        if isinstance(item, bytes):
            try:
                vec = ts.ckks_vector_from(context, item)
            except Exception as e:
                raise RuntimeError(
                    f"failed to deserialize CKKSVector at index {idx} from bytes: {e}"
                ) from e
        elif isinstance(item, ts.CKKSVector):
            vec = item
        else:
            raise ValueError(f"unsupported ciphertext type: {type(item)}")

        if vec.size() != batch_size:
            raise ValueError(
                f"ciphertext at index {idx} has slot count ({vec.size()}) != expected batch_size ({batch_size})"
            )
        loaded.append(vec)

    return loaded


def decrypt_score_batch(
    ciphertexts: Sequence[CipherLike],
    secret_context: ts.Context,
    *,
    output_count: int,
    batch_size: int,
) -> np.ndarray:
    """n ciphertexts of length m -> (m, n)."""
    _validate_batch_size(batch_size)
    if output_count <= 0:
        raise ValueError(f"output_count must be a positive integer, got: {output_count}")

    if len(ciphertexts) != output_count:
        raise ValueError(
            f"ciphertext count mismatch: expected output_count={output_count}, got {len(ciphertexts)}"
        )

    loaded_vectors = load_feature_batch(
        ciphertexts,
        secret_context,
        feature_count=output_count,
        batch_size=batch_size,
    )

    decrypted_list = []
    for idx, vec in enumerate(loaded_vectors):
        try:
            decrypted_list.append(vec.decrypt(secret_context.secret_key()))
        except Exception as e:
            raise RuntimeError(f"failed to decrypt ciphertext at index {idx}: {e}") from e

    # raw has shape (n, m), transpose to (m, n) so row q corresponds to query q
    raw = np.array(decrypted_list, dtype=np.float64)
    return raw.T


def batch_dot_ct_pt(
    encrypted_features: Sequence[ts.CKKSVector],
    plain_rows: np.ndarray,
) -> list[ts.CKKSVector]:
    """d feature ciphertexts x (n, d) -> n score ciphertexts of length m."""
    if len(encrypted_features) == 0:
        raise ValueError("encrypted_features list cannot be empty")

    d = len(encrypted_features)
    m = encrypted_features[0].size()
    _validate_batch_size(m)

    for idx, c in enumerate(encrypted_features):
        if c.size() != m:
            raise ValueError(
                f"feature ciphertext at index {idx} has slot count ({c.size()}) != first ciphertext ({m})"
            )

    arr = np.asarray(plain_rows, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"plain_rows must be 2-D, got ndim: {arr.ndim}")
    _validate_finite(arr, "plain_rows")

    n_rows, n_cols = arr.shape
    if n_cols != d:
        raise ValueError(f"shape mismatch: plain_rows columns ({n_cols}) != feature ciphertext count ({d})")
    if n_rows <= 0:
        raise ValueError(f"plain_rows row count must be positive, got: {n_rows}")

    scores = []
    for i in range(n_rows):
        row = arr[i]
        # Start sum from the first product temporary object
        acc = encrypted_features[0] * float(row[0])
        for f in range(1, d):
            acc = acc + (encrypted_features[f] * float(row[f]))
        scores.append(acc)

    return scores


def batch_select_ct_pt(
    encrypted_selectors: Sequence[ts.CKKSVector],
    plain_column: np.ndarray,
    mask: np.ndarray,
) -> list[ts.CKKSVector]:
    """k selectors x (k, d) x (m,) -> d ciphertexts of length m."""
    if len(encrypted_selectors) == 0:
        raise ValueError("encrypted_selectors list cannot be empty")

    k = len(encrypted_selectors)
    m = encrypted_selectors[0].size()
    _validate_batch_size(m)

    for idx, s in enumerate(encrypted_selectors):
        if s.size() != m:
            raise ValueError(
                f"selector ciphertext at index {idx} has slot count ({s.size()}) != first ciphertext ({m})"
            )

    plain = np.asarray(plain_column, dtype=np.float64)
    if plain.ndim != 2:
        raise ValueError(f"plain_column must be 2-D, got ndim: {plain.ndim}")
    _validate_finite(plain, "plain_column")

    pk, d = plain.shape
    if pk != k:
        raise ValueError(f"shape mismatch: plain_column rows ({pk}) != selector count ({k})")
    if d <= 0:
        raise ValueError(f"feature count d must be a positive integer, got: {d}")

    msk = np.asarray(mask, dtype=np.float64)
    if msk.ndim != 1:
        raise ValueError(f"mask must be 1-D, got ndim: {msk.ndim}")
    if msk.shape[0] != m:
        raise ValueError(f"mask length ({msk.shape[0]}) != batch_size ({m})")
    _validate_finite(msk, "mask")
    if np.any(msk <= 0):
        raise ValueError("mask elements must be strictly positive")

    selected_features = []
    for f in range(d):
        # plain_column[i, f] * msk gives a (m,) ndarray for each cluster i
        # Multiply with encrypted_selectors[i] (size m) slot-wise
        acc_f = encrypted_selectors[0] * (plain[0, f] * msk).tolist()
        for i in range(1, k):
            acc_f = acc_f + (encrypted_selectors[i] * (plain[i, f] * msk).tolist())
        selected_features.append(acc_f)

    return selected_features


def batch_dot_ct_ct(
    left_features: Sequence[ts.CKKSVector],
    right_features: Sequence[ts.CKKSVector],
) -> ts.CKKSVector:
    """Two d-feature ciphertext lists -> one score ciphertext of length m."""
    if len(left_features) == 0 or len(right_features) == 0:
        raise ValueError("feature ciphertext lists cannot be empty")

    d = len(left_features)
    if len(right_features) != d:
        raise ValueError(
            f"feature ciphertext list length mismatch: left ({d}) vs right ({len(right_features)})"
        )

    m = left_features[0].size()
    _validate_batch_size(m)

    for idx in range(d):
        if left_features[idx].size() != m:
            raise ValueError(
                f"left_features[{idx}] slot count ({left_features[idx].size()}) != first ciphertext ({m})"
            )
        if right_features[idx].size() != m:
            raise ValueError(
                f"right_features[{idx}] slot count ({right_features[idx].size()}) != first ciphertext ({m})"
            )

    acc = left_features[0] * right_features[0]
    for f in range(1, d):
        acc = acc + (left_features[f] * right_features[f])

    return acc
