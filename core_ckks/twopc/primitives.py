"""Vectorized symmetric primitives for the garbled-circuit and OT layer.

Reference implementation, not for production: see ``twopc/__init__.py``.

Blocks are 128-bit values stored as ``uint64`` arrays of shape ``(..., 2)``
(little-endian words). All randomness comes from the OS CSPRNG.

* ``FixedKeyAES``: the permutation pi(x) = AES_k(x) under a public, per-session
  key, applied to whole arrays in one OpenSSL call.
* ``tccr``: tweakable circular correlation-robust hash
  H(x, i) = pi(pi(x) xor i) xor pi(x)  (Guo, Katz, Wang, Yu, S&P 2020).
  Half-gates and the OT-extension output hash both use it.
* ``prg``: AES-128-CTR keystream as a PRG (seed -> bytes).
"""

from __future__ import annotations

import os

import numpy as np
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

BLOCK_BYTES = 16


def random_blocks(shape: tuple[int, ...] | int) -> np.ndarray:
    shape = (shape,) if isinstance(shape, int) else tuple(shape)
    count = int(np.prod(shape, dtype=np.int64)) if shape else 1
    out = np.frombuffer(os.urandom(count * BLOCK_BYTES), dtype=np.uint64).copy()
    return out.reshape(*shape, 2)


def random_delta() -> np.ndarray:
    """Free-XOR offset; its colour bit (bit 0 of word 0) is 1."""
    delta = random_blocks(())
    delta[0] |= np.uint64(1)
    return delta


def lsb(blocks: np.ndarray) -> np.ndarray:
    return (blocks[..., 0] & np.uint64(1)).astype(bool)


def select(bits: np.ndarray, blocks: np.ndarray) -> np.ndarray:
    """``bits * blocks`` over GF(2): rows where bit is 0 become zero blocks."""
    mask = np.where(np.asarray(bits, dtype=bool), np.uint64(0xFFFFFFFFFFFFFFFF), np.uint64(0))
    return blocks & mask[..., None]


class FixedKeyAES:
    def __init__(self, key: bytes | None = None):
        self.key = os.urandom(16) if key is None else bytes(key)
        if len(self.key) != 16:
            raise ValueError("AES key must be 16 bytes")
        self._enc = Cipher(algorithms.AES(self.key), modes.ECB()).encryptor()

    def pi(self, blocks: np.ndarray) -> np.ndarray:
        data = np.ascontiguousarray(blocks, dtype=np.uint64)
        out = self._enc.update(data.tobytes())
        return np.frombuffer(out, dtype=np.uint64).reshape(data.shape)

    def tccr(self, blocks: np.ndarray, tweaks: np.ndarray) -> np.ndarray:
        first = self.pi(blocks)
        return self.pi(first ^ tweaks) ^ first


def tweak_blocks(counter: int, count: int, offset: int = 0) -> np.ndarray:
    """Unique tweaks ``(offset + 2*i, counter)`` for ``count`` gate instances."""
    out = np.empty((count, 2), dtype=np.uint64)
    out[:, 0] = np.arange(offset, offset + 2 * count, 2, dtype=np.uint64)
    out[:, 1] = np.uint64(counter)
    return out


def prg(seed: bytes, nbytes: int, nonce: bytes = b"\x00" * 16) -> bytes:
    if len(seed) != 16:
        raise ValueError("PRG seed must be 16 bytes")
    enc = Cipher(algorithms.AES(seed), modes.CTR(nonce)).encryptor()
    return enc.update(b"\x00" * nbytes)


def blocks_to_bytes(blocks: np.ndarray) -> bytes:
    return np.ascontiguousarray(blocks, dtype=np.uint64).tobytes()


def bytes_to_blocks(data: bytes, shape: tuple[int, ...]) -> np.ndarray:
    return np.frombuffer(data, dtype=np.uint64).reshape(*shape, 2).copy()
