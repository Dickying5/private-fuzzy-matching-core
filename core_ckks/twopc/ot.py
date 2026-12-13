"""1-out-of-2 oblivious transfer for 128-bit messages.

Reference implementation, not for production: see ``twopc/__init__.py``.

* Base OT: Chou-Orlandi "simplest OT" (LATINCRYPT 2015) in the RFC 3526
  3072-bit MODP group (prime-order subgroup of order q = (p-1)/2, generator
  2), 256-bit exponents. 128 base OTs per session.
* Extension: IKNP (CRYPTO 2003) with the KOS consistency check (Keller,
  Orsini, Scholl, CRYPTO 2015), so a cheating *receiver* cannot use malformed
  extension rows to learn the sender's secret and with it both messages.

Roles in this project: B (garbler) is the extension *sender* and the base-OT
*receiver*; A (evaluator) is the extension *receiver* and the base-OT
*sender*. Message order (each arrow is one message):

    A -> B  base_start()            S
    B -> A  base_respond(S)         R_1..R_128
    A -> B  extend(choices)         U (128 x m' bits)
    B -> A  challenge(U)            chi seed
    A -> B  prove(seed)             (x~, t~)
    B -> A  send(msgs0, msgs1, ...) y0, y1
    A       receive(y0, y1)         chosen messages

Security level: semi-honest sender (B); receiver (A) may be malicious. This is
a reference implementation of standard constructions for this repository,
not an audited library; see docs/THREE_WAY_OUTPUT.md.
"""

from __future__ import annotations

import hashlib
import os
import secrets

import numpy as np

from .primitives import FixedKeyAES, prg

KAPPA = 128
STAT = 64
EXTRA = KAPPA + STAT          # KOS: rows sacrificed for the consistency check

_P_HEX = (
    "FFFFFFFFFFFFFFFFC90FDAA22168C234C4C6628B80DC1CD129024E088A67CC74020BBEA63B139B22514A0879"
    "8E3404DDEF9519B3CD3A431B302B0A6DF25F14374FE1356D6D51C245E485B576625E7EC6F44C42E9A637ED6B"
    "0BFF5CB6F406B7EDEE386BFB5A899FA5AE9F24117C4B1FE649286651ECE45B3DC2007CB8A163BF0598DA4836"
    "1C55D39A69163FA8FD24CF5F83655D23DCA3AD961C62F356208552BB9ED529077096966D670C354E4ABC9804"
    "F1746C08CA18217C32905E462E36CE3BE39E772C180E86039B2783A2EC07A28FB5C55DF06F4C52C9DE2BCBF6"
    "955817183995497CEA956AE515D2261898FA051015728E5A8AAAC42DAD33170D04507A33A85521ABDF1CBA64"
    "ECFB850458DBEF0A8AEA71575D060C7DB3970F85A6E1E4C7ABF5AE8CDB0933D71E8C94E04A25619DCEE3D226"
    "1AD2EE6BF12FFA06D98A0864D87602733EC86A64521F2B18177B200CBBE117577A615D6C770988C0BAD946E2"
    "08E24FA074E5AB3143DB5BFCE0FD108E4B82D120A93AD2CAFFFFFFFFFFFFFFFF")
P = int(_P_HEX, 16)
Q = (P - 1) // 2
G = 2
EXP_BITS = 256
_ELEMENT_BYTES = (P.bit_length() + 7) // 8
_GF_POLY = (1 << 7) | (1 << 2) | (1 << 1) | 1     # x^128 + x^7 + x^2 + x + 1


class OTError(ValueError):
    """A peer's OT message failed a check."""


def _exp() -> int:
    return secrets.randbits(EXP_BITS) | (1 << (EXP_BITS - 1))


def _elem(x: int) -> bytes:
    return x.to_bytes(_ELEMENT_BYTES, "big")


def _check_elem(x: int) -> None:
    if not 1 < x < P - 1:
        raise OTError("group element out of range")


class _FixedBase:
    """Fixed-base exponentiation with 8-bit windows (about 7x fewer multiplications)."""

    WINDOW = 8

    def __init__(self, base: int, bits: int = EXP_BITS):
        self.tables = []
        cur = base
        for _ in range((bits + self.WINDOW - 1) // self.WINDOW):
            row = [1] * (1 << self.WINDOW)
            for k in range(1, 1 << self.WINDOW):
                row[k] = row[k - 1] * cur % P
            self.tables.append(row)
            cur = row[-1] * cur % P

    def pow(self, e: int) -> int:
        acc, i = 1, 0
        mask = (1 << self.WINDOW) - 1
        while e:
            if e & mask:
                acc = acc * self.tables[i][e & mask] % P
            e >>= self.WINDOW
            i += 1
        return acc


_G_TABLE: _FixedBase | None = None


def _g_pow(e: int) -> int:
    global _G_TABLE
    if _G_TABLE is None:
        _G_TABLE = _FixedBase(G)
    return _G_TABLE.pow(e)


def _kdf(*parts: int) -> bytes:
    h = hashlib.sha256(b"pfm.baseot.v1")
    for part in parts:
        h.update(_elem(part))
    return h.digest()[:16]


def _gf_mul(a: int, b: int) -> int:
    acc = 0
    while b:
        if b & 1:
            acc ^= a
        a <<= 1
        b >>= 1
    return _gf_reduce(acc)


def _gf_reduce(v: int) -> int:
    for i in range(v.bit_length() - 1, 127, -1):
        if (v >> i) & 1:
            v ^= (1 << i) ^ (_GF_POLY << (i - 128))
    return v


def _blocks_to_int(block: np.ndarray) -> int:
    return int(block[0]) | (int(block[1]) << 64)


def _gf_inner(chi: np.ndarray, rows: np.ndarray) -> int:
    """sum_j chi_j * rows_j over GF(2^128), chi/rows as (m, 2) uint64."""
    acc = 0
    for bit in range(KAPPA):
        word, shift = divmod(bit, 64)
        mask = ((chi[:, word] >> np.uint64(shift)) & np.uint64(1)).astype(bool)
        if not mask.any():
            continue
        folded = np.bitwise_xor.reduce(rows[mask], axis=0)
        acc ^= _blocks_to_int(folded) << bit
    return _gf_reduce(acc)


def _bits_to_rows(matrix_bits: np.ndarray) -> np.ndarray:
    """(KAPPA, m) bool -> (m, 2) uint64, row j bit i = matrix[i, j]."""
    packed = np.packbits(matrix_bits.T, axis=1, bitorder="little")      # (m, 16)
    return np.ascontiguousarray(packed).view(np.uint64).reshape(-1, 2)


def _expand(seed: bytes, m: int, nonce: bytes) -> np.ndarray:
    data = np.frombuffer(prg(seed, (m + 7) // 8, nonce), dtype=np.uint8)
    return np.unpackbits(data, bitorder="little")[:m].astype(bool)


def _row_hash(aes: FixedKeyAES, rows: np.ndarray) -> np.ndarray:
    m = rows.shape[0]
    tweaks = np.empty((m, 2), dtype=np.uint64)
    tweaks[:, 0] = np.arange(m, dtype=np.uint64)
    tweaks[:, 1] = np.uint64(0x4F54455854000000)     # "OTEXT" domain, disjoint from GC tweaks
    return aes.tccr(rows, tweaks)


class OTReceiver:
    """Party A: base-OT sender, extension receiver."""

    def __init__(self, session_nonce: bytes):
        if len(session_nonce) != 16:
            raise ValueError("session nonce must be 16 bytes")
        self.nonce = session_nonce
        self._y = _exp()
        self._S = _g_pow(self._y)
        self._seeds: list[tuple[bytes, bytes]] | None = None
        self._choices: np.ndarray | None = None
        self._t: np.ndarray | None = None

    def base_start(self) -> int:
        return self._S

    def base_finish(self, responses: list[int]) -> None:
        if len(responses) != KAPPA:
            raise OTError("wrong number of base-OT responses")
        T_inv = pow(pow(self._S, self._y, P), -1, P)
        seeds = []
        for R in responses:
            _check_elem(R)
            R_y = pow(R, self._y, P)
            seeds.append((_kdf(self._S, R, R_y), _kdf(self._S, R, R_y * T_inv % P)))
        self._seeds = seeds

    def extend(self, choices: np.ndarray) -> np.ndarray:
        if self._seeds is None:
            raise OTError("base OT not finished")
        x = np.asarray(choices, dtype=bool).reshape(-1)
        padding = np.unpackbits(np.frombuffer(os.urandom((EXTRA + 7) // 8), dtype=np.uint8),
                                bitorder="little")[:EXTRA].astype(bool)
        xp = np.concatenate([x, padding])
        m = xp.size
        t0 = np.empty((KAPPA, m), dtype=bool)
        u = np.empty((KAPPA, m), dtype=bool)
        for i, (k0, k1) in enumerate(self._seeds):
            t0[i] = _expand(k0, m, self.nonce)
            u[i] = t0[i] ^ _expand(k1, m, self.nonce) ^ xp
        self._choices = xp
        self._t = _bits_to_rows(t0)
        self._m = x.size
        return np.packbits(u, axis=1, bitorder="little")

    def prove(self, chi_seed: bytes) -> tuple[int, int]:
        chi = _chi(chi_seed, self._t.shape[0])
        x_tilde = np.bitwise_xor.reduce(chi[self._choices], axis=0) if self._choices.any() \
            else np.zeros(2, dtype=np.uint64)
        return _blocks_to_int(x_tilde), _gf_inner(chi, self._t)

    def receive(self, hash_key: bytes, y0: np.ndarray, y1: np.ndarray) -> np.ndarray:
        m = self._m
        if y0.shape != (m, 2) or y1.shape != (m, 2):
            raise OTError("OT payload has the wrong size")
        pad = _row_hash(FixedKeyAES(hash_key), self._t[:m])
        chosen = np.where(self._choices[:m, None], y1, y0)
        self._t = None                                    # single use
        return chosen ^ pad


def _chi(seed: bytes, m: int) -> np.ndarray:
    if len(seed) != 16:
        raise OTError("challenge seed must be 16 bytes")
    return np.frombuffer(prg(seed, 16 * m, b"pfm.kos.chi.v1\x00\x00"), dtype=np.uint64).reshape(m, 2).copy()


class OTSender:
    """Party B: base-OT receiver, extension sender."""

    def __init__(self, session_nonce: bytes):
        if len(session_nonce) != 16:
            raise ValueError("session nonce must be 16 bytes")
        self.nonce = session_nonce
        self._s = np.unpackbits(np.frombuffer(os.urandom(KAPPA // 8), dtype=np.uint8),
                                bitorder="little").astype(bool)
        self._keys: list[bytes] | None = None
        self._q: np.ndarray | None = None
        self._chi_seed: bytes | None = None
        self.checked = False

    @property
    def _s_int(self) -> int:
        return sum(1 << i for i, b in enumerate(self._s) if b)

    def base_respond(self, S: int) -> list[int]:
        _check_elem(S)
        if pow(S, Q, P) != 1:
            raise OTError("base-OT element is not in the prime-order subgroup")
        responses, keys = [], []
        s_table = _FixedBase(S)
        for choice in self._s:
            x = _exp()
            gx = _g_pow(x)
            R = S * gx % P if choice else gx
            responses.append(R)
            keys.append(_kdf(S, R, s_table.pow(x)))
        self._keys = keys
        return responses

    def challenge(self, u_packed: np.ndarray, m: int) -> bytes:
        if self._keys is None:
            raise OTError("base OT not finished")
        mp = m + EXTRA
        u_packed = np.asarray(u_packed, dtype=np.uint8)
        if u_packed.shape != (KAPPA, (mp + 7) // 8):
            raise OTError("extension matrix has the wrong shape")
        u = np.unpackbits(u_packed, axis=1, bitorder="little")[:, :mp].astype(bool)
        q = np.empty((KAPPA, mp), dtype=bool)
        for i, (key, si) in enumerate(zip(self._keys, self._s)):
            q[i] = _expand(key, mp, self.nonce) ^ (u[i] if si else False)
        self._q = _bits_to_rows(q)
        self._m = m
        self._chi_seed = os.urandom(16)
        return self._chi_seed

    def verify(self, proof: tuple[int, int]) -> None:
        x_tilde, t_tilde = proof
        chi = _chi(self._chi_seed, self._q.shape[0])
        q_tilde = _gf_inner(chi, self._q)
        if q_tilde != t_tilde ^ _gf_mul(x_tilde, self._s_int):
            self._q = None
            raise OTError("OT extension consistency check failed")
        self.checked = True

    def send(self, msgs0: np.ndarray, msgs1: np.ndarray) -> tuple[bytes, np.ndarray, np.ndarray]:
        if not self.checked:
            raise OTError("consistency check has not passed")
        m = self._m
        if msgs0.shape != (m, 2) or msgs1.shape != (m, 2):
            raise OTError("message arrays have the wrong size")
        key = os.urandom(16)
        aes = FixedKeyAES(key)
        q = self._q[:m]
        s_block = np.packbits(self._s, bitorder="little").view(np.uint64)
        y0 = msgs0 ^ _row_hash(aes, q)
        y1 = msgs1 ^ _row_hash(aes, q ^ s_block)
        self._q = None                                    # single use
        return key, y0, y1
