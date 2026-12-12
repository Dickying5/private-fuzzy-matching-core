"""CKKS homomorphic operations module.

Provides ciphertext-plaintext and ciphertext-ciphertext dot products, addition,
and multiplication via the TenSEAL API using protocol type definitions.
"""

from typing import Union

import numpy as np
import tenseal as ts


def dot_ct_pt(enc_vec: ts.CKKSVector, plain_vec: np.ndarray) -> ts.CKKSVector:
    """Compute the dot product (inner product) of an encrypted vector and a plaintext vector.

    Performs element-wise ciphertext-plaintext multiplication followed by a sum over all slots:
    (enc_vec[i] * plain_vec[i]) -> sum over i

    Args:
        enc_vec: Encrypted vector.
        plain_vec: Plaintext vector whose length matches the ciphertext slot count.

    Returns:
        ts.CKKSVector: Encrypted scalar dot-product result.
    """
    if enc_vec.size() != int(np.asarray(plain_vec).shape[0]):
        raise ValueError(
            f"Shape mismatch for dot_ct_pt: ciphertext size {enc_vec.size()} "
            f"vs plain vector length {np.asarray(plain_vec).shape[0]}"
        )
    return (enc_vec * plain_vec.tolist()).sum()


def matmul_ct_pt(enc_vec: ts.CKKSVector, plain_matrix: np.ndarray) -> ts.CKKSVector:
    """Compute the product of an encrypted vector and a plaintext matrix.

    The input ciphertext holds a packed selector vector, and the plaintext matrix
    has shape (k, d). Returns a packed d-dimensional encrypted vector.
    """

    matrix = np.asarray(plain_matrix, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(
            f"plain_matrix must be 2-D, got shape {matrix.shape}"
        )
    if enc_vec.size() != int(matrix.shape[0]):
        raise ValueError(
            f"Shape mismatch for matmul_ct_pt: ciphertext size {enc_vec.size()} "
            f"vs matrix rows {matrix.shape[0]}"
        )
    return enc_vec.matmul(matrix.tolist())


def dot_ct_ct(enc_left: ts.CKKSVector, enc_right: ts.CKKSVector) -> ts.CKKSVector:
    """Compute the dot product (inner product) of two encrypted vectors.

    Uses TenSEAL's built-in dot method for slot-wise multiply-accumulate.

    Args:
        enc_left: Left encrypted vector.
        enc_right: Right encrypted vector.

    Returns:
        ts.CKKSVector: Encrypted scalar dot-product result.
    """
    return enc_left.dot(enc_right)


def add_plain(enc_val: ts.CKKSVector, plain_val: Union[float, np.ndarray]) -> ts.CKKSVector:
    """Add a plaintext value to a ciphertext (homomorphic addition).

    Args:
        enc_val: Encrypted value.
        plain_val: Plaintext scalar or array compatible with the ciphertext slots.

    Returns:
        ts.CKKSVector: Encrypted sum.
    """
    return enc_val + plain_val


def mul_plain(enc_val: ts.CKKSVector, plain_val: Union[float, np.ndarray]) -> ts.CKKSVector:
    """Multiply a ciphertext by a plaintext value (homomorphic scalar/element-wise multiplication).

    Args:
        enc_val: Encrypted value.
        plain_val: Plaintext scalar or array compatible with the ciphertext slots.

    Returns:
        ts.CKKSVector: Encrypted product.
    """
    return enc_val * plain_val
