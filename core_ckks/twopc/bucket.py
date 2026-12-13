"""Three-way bucket comparison: A learns hit / gray / miss per lane, nothing else.

Reference implementation, not for production: see ``twopc/__init__.py``.

Inputs (per Round 2 output slot i, fixed point with ``frac_bits`` fraction bits):

* A (evaluator) holds the decryptions  a_i = y_i + r_i  and  c_i = alpha*y_i + beta_i,
  where y_i = score_i - tau_hi (+ validity check terms, zero when A is honest).
* B (garbler) holds r_i, beta_i, alpha and the public gray-zone width
  G = tau_hi - tau_lo.

The circuit computes, per slot,

    d = a - r                     (= y)              hit_i = [d >= 0]
    e = a - (r - G)               (= y + G)          ge_i  = [e >= 0]
    range_ok_i = |d| < 2^(wd-2)                       (bounds the MAC product)
    mac_ok_i   = |c - beta - alpha*d| < 2^tol_bits    (A fed the values B sent)

and outputs, per lane, ``hit = OR_i hit_i`` and ``ge = OR_i ge_i`` over the
lane's slots, both ANDed with ``ok = AND over every slot of the batch``.
So A learns one of three buckets per lane, or that the batch aborted, and
never which slot, probe or column produced it.

Why the MAC: A chooses its own circuit inputs after decrypting. Without a
check, A could feed ``a + t`` and learn whether ``y > -t`` for any ``t`` it
likes, i.e. a distance oracle. With the check, a shift ``t`` passes only if A
also shifts ``c`` by ``alpha*t`` within the tolerance, without knowing alpha.
A failed check aborts the whole batch (all outputs 0) and A cannot produce
the ``ok`` completion label, which B logs.

Output labels double as proofs: A holds exactly one of the two labels of each
output wire, and cannot produce the other one. A disclosure request carries
the label of ``hit`` or ``ge`` for its lane; B's compliance unit checks it
against digests sealed at garbling time.
"""

from __future__ import annotations

import math
import os
import secrets
from dataclasses import dataclass, field

import numpy as np

from .labels import label_digest
from .circuit import (EvaluatorBackend, GarblerBackend, PlainBackend, ZERO, all_equal, mul_low,
                      reduce_last_axis, sign_extend, sub)
from .primitives import FixedKeyAES, blocks_to_bytes, lsb, random_blocks, random_delta, select


@dataclass(frozen=True)
class BucketParams:
    frac_bits: int = 20      # fixed point: 1 unit = 2^-20 (~1e-6) of score
    wd: int = 24             # width of a - r; range check keeps |y| < 2^(wd-2-frac) = 4
    alpha_bits: int = 10     # alpha uniform in [2^9, 2^10)
    tol_bits: int = 16       # MAC tolerance 2^-4 = 0.0625 (honest error ~3e-3 at alpha=1023)
    mask_log2: int = 32      # |r|, |beta| < 2^32: statistical hiding ~2^-31 per slot

    def __post_init__(self):
        if self.mask_log2 + self.frac_bits > 52:
            raise ValueError("masks must stay exactly representable as float64")
        if not self.tol_bits < self.mac_width - 1:
            raise ValueError("tolerance must be below the MAC width")

    @property
    def mac_width(self) -> int:
        return self.wd + self.alpha_bits

    @property
    def scale(self) -> float:
        return float(1 << self.frac_bits)

    def to_fixed(self, value: float) -> int:
        return int(round(float(value) * self.scale))

    def statistical_hiding_bits(self, y_bound: float = 1.5) -> float:
        """-log2 of the per-slot statistical distance for |y| <= y_bound."""
        return self.mask_log2 + 1 - math.log2(2 * y_bound)

    def mac_hiding_bits(self, y_bound: float = 1.5) -> float:
        return self.mask_log2 + 1 - math.log2(2 * y_bound * (1 << self.alpha_bits))


def _uniform_fixed(count: int, params: BucketParams) -> np.ndarray:
    """Uniform fixed-point masks in [-2^(mask_log2+frac_bits), 2^(mask_log2+frac_bits)), CSPRNG.

    The range is a power of two, so masking random 64-bit words is unbiased.
    """
    bits = params.mask_log2 + params.frac_bits + 1
    words = np.frombuffer(os.urandom(8 * int(count)), dtype=np.uint64)
    return (words & np.uint64((1 << bits) - 1)).astype(np.int64) - np.int64(1 << (bits - 1))


def _bits(values: np.ndarray, width: int) -> np.ndarray:
    v = np.asarray(values, dtype=np.int64) & np.int64((1 << width) - 1)
    return ((v[None, :] >> np.arange(width, dtype=np.int64)[:, None]) & 1).astype(bool)


def bucket_circuit(bk, a, c, r_hi, r_lo, beta, alpha, *, lanes: int, params: BucketParams):
    """Shared circuit. Wires are arrays over the n = lanes * per_lane slot instances."""
    d = sub(bk, a, r_hi)
    e = sub(bk, a, r_lo)
    hit = bk.inv(d[-1])
    ge = bk.inv(e[-1])
    range_ok = bk.xnor(d[-1], d[-2])
    product = mul_low(bk, alpha, sign_extend(d, params.mac_width))
    diff = sub(bk, sub(bk, c, beta), product)
    mac_ok = all_equal(bk, diff[params.tol_bits:])
    ok_slot = bk.and_(range_ok, mac_ok)

    def grid(wire):
        if isinstance(bk, PlainBackend):
            return wire.reshape(lanes, -1)
        return wire.reshape(lanes, -1, 2)

    hit_l = reduce_last_axis(bk, grid(hit), "or")
    ge_l = reduce_last_axis(bk, grid(ge), "or")
    flat = ok_slot.reshape(1, -1) if isinstance(bk, PlainBackend) else ok_slot.reshape(1, -1, 2)
    ok = reduce_last_axis(bk, flat, "and")                         # shape (1,)
    ok_l = np.broadcast_to(ok, hit_l.shape)
    both = bk.and_(np.concatenate([hit_l, ge_l]), np.ascontiguousarray(np.concatenate([ok_l, ok_l])))
    return both[:lanes], both[lanes:], ok


def plain_buckets(a_fixed, c_fixed, r_fixed, beta_fixed, alpha, gap_fixed, *, lanes, params):
    """Cleartext reference of the circuit on integers (tests)."""
    bk = PlainBackend()
    k = params.alpha_bits
    hit, ge, ok = bucket_circuit(
        bk, list(_bits(a_fixed, params.wd)), list(_bits(c_fixed, params.mac_width)),
        list(_bits(r_fixed, params.wd)), list(_bits(np.asarray(r_fixed) - gap_fixed, params.wd)),
        list(_bits(beta_fixed, params.mac_width)),
        [np.full(len(a_fixed), bool((alpha >> i) & 1)) for i in range(k)],
        lanes=lanes, params=params)
    return hit, ge, bool(ok[0])


# --------------------------------------------------------------- B: garbler

@dataclass
class GarbledBatch:
    """Everything B sends A in one message (besides the OT answers)."""

    aes_key: bytes
    lanes: int
    slots: int
    tables: bytes = field(repr=False)
    table_shapes: tuple[int, ...] = field(repr=False)
    garbler_labels: bytes = field(repr=False)     # r_hi | r_lo | beta | alpha, label order
    decode: bytes = field(repr=False)              # colour bits: hit (lanes) | ge (lanes) | ok

    def payload(self) -> list[bytes]:
        meta = (f"{self.lanes},{self.slots}," + ",".join(map(str, self.table_shapes))).encode("ascii")
        return [self.aes_key, meta, self.tables, self.garbler_labels, self.decode]

    @property
    def nbytes(self) -> int:
        return sum(map(len, self.payload()))


@dataclass
class EscrowLabels:
    """Digests of the '1' labels of every output wire; sealed to compliance."""

    hit: list[str]
    gray: list[str]
    ok: str


class BucketGarbler:
    """B's state for one batch. Create, hand ``mask_values()`` to the CKKS layer, garble."""

    def __init__(self, lanes: int, per_lane: int, *, gap: float, params: BucketParams = BucketParams()):
        if lanes <= 0 or per_lane <= 0:
            raise ValueError("lanes and per_lane must be positive")
        if not 0 <= gap < 1:
            raise ValueError("gray-zone width must be in [0, 1)")
        self.params = params
        self.lanes, self.per_lane = lanes, per_lane
        self.n = lanes * per_lane
        self._r = _uniform_fixed(self.n, params)
        self._beta = _uniform_fixed(self.n, params)
        self._alpha = (1 << (params.alpha_bits - 1)) + secrets.randbelow(1 << (params.alpha_bits - 1))
        self._gap = params.to_fixed(gap)
        self._a_zero = None
        self._delta = None

    def mask_values(self) -> tuple[np.ndarray, np.ndarray, int]:
        """(r, beta, alpha) as exact floats for the CKKS layer, slot order."""
        s = self.params.scale
        return self._r / s, self._beta / s, self._alpha

    def filler_masks(self, count: int) -> tuple[np.ndarray, np.ndarray]:
        """Fresh (r, beta) for ciphertext slots that are not compared (padding).

        Same distribution as the real masks, never used in the circuit. Every
        slot A can decrypt must be masked: an unmasked padding slot of the
        ``c`` ciphertext holds ``alpha * (check - tau_hi)`` and gives A the MAC
        key alpha, which turns the comparison back into a distance oracle.
        """
        s = self.params.scale
        return _uniform_fixed(count, self.params) / s, _uniform_fixed(count, self.params) / s

    def garble(self) -> tuple[GarbledBatch, EscrowLabels]:
        p = self.params
        n, k = self.n, p.alpha_bits
        aes = FixedKeyAES()
        delta = random_delta()
        full = np.broadcast_to(delta, (n, 2))
        a0 = random_blocks((p.wd, n))
        c0 = random_blocks((p.mac_width, n))
        g_vals = [_bits(self._r, p.wd), _bits(self._r - self._gap, p.wd), _bits(self._beta, p.mac_width)]
        g_zero = [random_blocks((len(v), n)) for v in g_vals]
        alpha0 = random_blocks((k, 1))
        alpha_bits = np.asarray([bool((self._alpha >> i) & 1) for i in range(k)])
        bk = GarblerBackend(aes, delta)
        hit0, ge0, ok0 = bucket_circuit(
            bk, list(a0), list(c0), list(g_zero[0]), list(g_zero[1]), list(g_zero[2]),
            [np.ascontiguousarray(np.broadcast_to(alpha0[i], (n, 2))) for i in range(k)],
            lanes=self.lanes, params=p)
        g_labels = [z ^ select(v, np.broadcast_to(delta, z.shape)) for z, v in zip(g_zero, g_vals)]
        alpha_labels = alpha0 ^ select(alpha_bits[:, None], np.broadcast_to(delta, alpha0.shape))
        tables = b"".join(blocks_to_bytes(t) for t in bk.tables)
        shapes = tuple(t.shape[1] for t in bk.tables)
        decode = np.packbits(np.concatenate([lsb(hit0), lsb(ge0), lsb(ok0)]), bitorder="little").tobytes()
        one = lambda w: w ^ delta                                    # noqa: E731
        escrow = EscrowLabels(
            hit=[label_digest("hit", i, blocks_to_bytes(one(hit0[i]))) for i in range(self.lanes)],
            gray=[label_digest("gray", i, blocks_to_bytes(one(ge0[i]))) for i in range(self.lanes)],
            ok=label_digest("ok", 0, blocks_to_bytes(one(ok0[0]))))
        self._a_zero = np.concatenate([a0.reshape(-1, 2), c0.reshape(-1, 2)])
        self._delta = delta
        self.and_gates = bk.and_gates
        batch = GarbledBatch(aes.key, self.lanes, n, tables, shapes,
                             b"".join(blocks_to_bytes(x) for x in g_labels) + blocks_to_bytes(alpha_labels),
                             decode)
        # r, beta and alpha are no longer needed by B once garbled.
        self._r = self._beta = None
        self._alpha = None
        return batch, escrow

    def ot_messages(self) -> tuple[np.ndarray, np.ndarray]:
        """(label for 0, label for 1) of every evaluator input bit, OT order. Single use."""
        if self._a_zero is None:
            raise ValueError("garble first")
        m0 = self._a_zero
        m1 = m0 ^ self._delta
        self._a_zero = self._delta = None
        return m0, m1

    @property
    def input_bits(self) -> int:
        return (self.params.wd + self.params.mac_width) * self.n


# -------------------------------------------------------------- A: evaluator

@dataclass
class BucketOutcome:
    hit: np.ndarray            # bool per lane
    gray: np.ndarray           # bool per lane (ge and not hit)
    ok: bool
    hit_labels: list[bytes] = field(repr=False)
    gray_labels: list[bytes] = field(repr=False)
    ok_label: bytes = field(repr=False)

    def bucket(self, lane: int) -> str:
        if not self.ok:
            return "aborted"
        return "hit" if self.hit[lane] else "gray" if self.gray[lane] else "miss"

    def proof(self, lane: int) -> tuple[str, bytes] | None:
        """(kind, label) that proves this lane's bucket to compliance; None for miss."""
        b = self.bucket(lane)
        if b == "hit":
            return "hit", self.hit_labels[lane]
        if b == "gray":
            return "gray", self.gray_labels[lane]
        return None


def evaluator_choice_bits(a_values: np.ndarray, c_values: np.ndarray, params: BucketParams) -> np.ndarray:
    """A: fixed-point encode its decryptions into OT choice bits (OT order)."""
    s = params.scale
    a_fixed = np.rint(np.asarray(a_values, dtype=np.float64) * s).astype(np.int64)
    c_fixed = np.rint(np.asarray(c_values, dtype=np.float64) * s).astype(np.int64)
    return np.concatenate([_bits(a_fixed, params.wd).reshape(-1),
                           _bits(c_fixed, params.mac_width).reshape(-1)])


def evaluate(batch: GarbledBatch, input_labels: np.ndarray, params: BucketParams) -> BucketOutcome:
    n, lanes = batch.slots, batch.lanes
    p = params
    aes = FixedKeyAES(batch.aes_key)
    expected = (p.wd + p.mac_width) * n
    if input_labels.shape != (expected, 2):
        raise ValueError("wrong number of input labels")
    a = list(input_labels[:p.wd * n].reshape(p.wd, n, 2))
    c = list(input_labels[p.wd * n:].reshape(p.mac_width, n, 2))
    raw = np.frombuffer(batch.garbler_labels, dtype=np.uint64)
    sizes = [p.wd * n * 2, p.wd * n * 2, p.mac_width * n * 2, p.alpha_bits * 2]
    if raw.size != sum(sizes):
        raise ValueError("wrong number of garbler labels")
    parts = np.split(raw, np.cumsum(sizes)[:-1])
    r_hi = list(parts[0].reshape(p.wd, n, 2))
    r_lo = list(parts[1].reshape(p.wd, n, 2))
    beta = list(parts[2].reshape(p.mac_width, n, 2))
    alpha = [np.ascontiguousarray(np.broadcast_to(x, (n, 2))) for x in parts[3].reshape(p.alpha_bits, 2)]
    tables_raw = np.frombuffer(batch.tables, dtype=np.uint64)
    offsets = np.cumsum([0] + [4 * m for m in batch.table_shapes])
    if offsets[-1] != tables_raw.size:
        raise ValueError("garbled tables are truncated")
    tables = (tables_raw[offsets[i]:offsets[i + 1]].reshape(2, m, 2)
              for i, m in enumerate(batch.table_shapes))
    bk = EvaluatorBackend(aes, tables)
    hit_w, ge_w, ok_w = bucket_circuit(bk, a, c, r_hi, r_lo, beta, alpha, lanes=lanes, params=p)
    bk.finish()
    dec = np.unpackbits(np.frombuffer(batch.decode, dtype=np.uint8), bitorder="little")[:2 * lanes + 1].astype(bool)
    hit = lsb(hit_w) ^ dec[:lanes]
    ge = lsb(ge_w) ^ dec[lanes:2 * lanes]
    ok = bool(lsb(ok_w)[0] ^ dec[-1])
    return BucketOutcome(hit, ge & ~hit, ok, [blocks_to_bytes(w) for w in hit_w],
                         [blocks_to_bytes(w) for w in ge_w], blocks_to_bytes(ok_w[0]))


def new_session_nonce() -> bytes:
    return os.urandom(16)


__all__ = ["BucketGarbler", "BucketOutcome", "BucketParams", "EscrowLabels", "GarbledBatch",
           "bucket_circuit", "evaluate", "evaluator_choice_bits", "label_digest", "new_session_nonce",
           "plain_buckets"]
