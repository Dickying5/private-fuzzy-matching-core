"""CKKS encryption, decryption, and serialization primitives.

Provides vector encryption, decryption, and ciphertext/context serialization.
"""

import numpy as np
import tenseal as ts


def serialize_public_context(ctx: ts.Context) -> bytes:
    """Serialize public context bytes directly, explicitly excluding the secret key.

    Includes the public key, relinearization keys, and Galois keys for Party B's
    homomorphic computation while omitting the secret key.

    Args:
        ctx: Full TenSEAL context containing the secret key.

    Returns:
        bytes: Serialized public context bytes without the secret key.

    Raises:
        RuntimeError: If context serialization fails.
    """
    try:
        return ctx.serialize(
            save_public_key=True,
            save_secret_key=False,
            save_galois_keys=True,
            save_relin_keys=True,
        )
    except Exception as e:
        raise RuntimeError(f"Failed to serialize public context: {e}") from e


def encrypt(vec: np.ndarray, ctx: ts.Context) -> ts.CKKSVector:
    """Encrypt a NumPy vector using the CKKS scheme.

    Automatically casts non-float64 inputs to float64 to match CKKS encoding precision.

    Args:
        vec: Plaintext numeric vector of shape (n,).
        ctx: Configured CKKS context containing the public key and parameters.

    Returns:
        ts.CKKSVector: Encrypted CKKS vector ready for homomorphic operations or serialization.
    """
    if vec.dtype != np.float64:
        vec = vec.astype(np.float64)
    return ts.ckks_vector(ctx, vec.tolist())


def serialize_ct(ct: ts.CKKSVector) -> bytes:
    """Serialize a ciphertext vector to bytes.

    Args:
        ct: CKKS ciphertext vector to serialize.

    Returns:
        bytes: Compact serialized byte representation of the ciphertext.
    """
    return ct.serialize()


def decrypt(ct: ts.CKKSVector, sk) -> np.ndarray:
    """Decrypt a ciphertext vector and return a NumPy array.

    CKKS is an approximate encryption scheme; decrypted values incur small rounding
    error (typically <= 1e-6).

    Args:
        ct: CKKS ciphertext vector to decrypt.
        sk: Secret key object.

    Returns:
        np.ndarray: Decrypted plaintext numeric array.
    """
    decrypted = ct.decrypt(sk)
    return np.array(decrypted)


def deserialize_ct(data: bytes, ctx: ts.Context) -> ts.CKKSVector:
    """Deserialize bytes into an operable CKKS ciphertext vector.

    Args:
        data: Serialized ciphertext bytes.
        ctx: Configured CKKS context matching the serialization parameters.

    Returns:
        ts.CKKSVector: Ciphertext vector ready for homomorphic operations.
    """
    return ts.ckks_vector_from(ctx, data)
