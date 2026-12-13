"""Vectorized Boolean circuits with three interchangeable backends.

Reference implementation, not for production: see ``twopc/__init__.py``.

A circuit is ordinary Python code over *wires*; the same code runs on

* ``PlainBackend``     - cleartext bits (reference and tests),
* ``GarblerBackend``   - free-XOR + half-gates garbling (Zahur, Rosulek, Evans,
                          EUROCRYPT 2015): XOR/NOT are free, AND costs two
                          128-bit ciphertexts,
* ``EvaluatorBackend`` - evaluation of those tables.

Running one function on all three guarantees that the garbler and the
evaluator see the same gate sequence. A wire is an array over *instances*
(shape ``S`` for plain, ``S + (2,)`` for labels): one gate call garbles the
same gate for every instance at once, which is what makes a pure-Python
garbler fast enough here (hundreds of numpy calls, not millions).

Uniform public constants are ``Const`` objects and are folded away (no
ciphertexts). Gate tweaks are ``(2*instance + {0,1}, gate_counter)``, unique
per AND instance, as half-gates requires.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Sequence

import numpy as np

from .primitives import FixedKeyAES, lsb, select, tweak_blocks


@dataclass(frozen=True)
class Const:
    value: bool


ZERO, ONE = Const(False), Const(True)


class _Backend:
    def xor(self, a, b):
        if isinstance(a, Const) and isinstance(b, Const):
            return Const(a.value != b.value)
        if isinstance(a, Const):
            a, b = b, a
        if isinstance(b, Const):
            return self.inv(a) if b.value else a
        return self._xor(a, b)

    def inv(self, a):
        if isinstance(a, Const):
            return Const(not a.value)
        return self._inv(a)

    def and_(self, a, b):
        if isinstance(a, Const) and isinstance(b, Const):
            return Const(a.value and b.value)
        if isinstance(a, Const):
            a, b = b, a
        if isinstance(b, Const):
            return a if b.value else ZERO
        return self._and(a, b)

    def or_(self, a, b):
        return self.inv(self.and_(self.inv(a), self.inv(b)))

    def xnor(self, a, b):
        return self.inv(self.xor(a, b))


class PlainBackend(_Backend):
    and_gates = 0

    def _xor(self, a, b):
        return np.logical_xor(a, b)

    def _inv(self, a):
        return np.logical_not(a)

    def _and(self, a, b):
        self.and_gates += int(np.size(a))
        return np.logical_and(a, b)


class GarblerBackend(_Backend):
    """Holds zero-labels. ``tables`` collects (TG, TE) per AND call, in order."""

    def __init__(self, aes: FixedKeyAES, delta: np.ndarray):
        self.aes = aes
        self.delta = delta
        self.counter = 0
        self.tables: list[np.ndarray] = []
        self.and_gates = 0

    def _xor(self, a, b):
        return a ^ b

    def _inv(self, a):
        return a ^ self.delta

    def _and(self, a0, b0):
        shape = a0.shape[:-1]
        n = int(np.prod(shape, dtype=np.int64))
        a0 = a0.reshape(n, 2)
        b0 = b0.reshape(n, 2)
        delta = self.delta
        a1, b1 = a0 ^ delta, b0 ^ delta
        tw = tweak_blocks(self.counter, n)
        tw1 = tw.copy()
        tw1[:, 0] |= np.uint64(1)
        hashed = self.aes.tccr(np.concatenate([a0, a1, b0, b1]),
                               np.concatenate([tw, tw, tw1, tw1]))
        ha0, ha1, hb0, hb1 = hashed[:n], hashed[n:2 * n], hashed[2 * n:3 * n], hashed[3 * n:]
        pa, pb = lsb(a0), lsb(b0)
        tg = ha0 ^ ha1 ^ select(pb, np.broadcast_to(delta, (n, 2)))
        wg0 = ha0 ^ select(pa, tg)
        te = hb0 ^ hb1 ^ a0
        we0 = hb0 ^ select(pb, te ^ a0)
        self.tables.append(np.stack([tg, te]))
        self.counter += 1
        self.and_gates += n
        return (wg0 ^ we0).reshape(*shape, 2)

    def table_bytes(self) -> int:
        return sum(t.nbytes for t in self.tables)


class EvaluatorBackend(_Backend):
    def __init__(self, aes: FixedKeyAES, tables: Iterator[np.ndarray]):
        self.aes = aes
        self.tables = iter(tables)
        self.counter = 0
        self.and_gates = 0

    def _xor(self, a, b):
        return a ^ b

    def _inv(self, a):
        return a

    def _and(self, wa, wb):
        shape = wa.shape[:-1]
        n = int(np.prod(shape, dtype=np.int64))
        wa = wa.reshape(n, 2)
        wb = wb.reshape(n, 2)
        try:
            table = next(self.tables)
        except StopIteration as exc:
            raise ValueError("garbled circuit is shorter than the evaluated circuit") from exc
        if table.shape != (2, n, 2):
            raise ValueError("garbled table does not match the circuit")
        tg, te = table[0], table[1]
        tw = tweak_blocks(self.counter, n)
        tw1 = tw.copy()
        tw1[:, 0] |= np.uint64(1)
        hashed = self.aes.tccr(np.concatenate([wa, wb]), np.concatenate([tw, tw1]))
        wg = hashed[:n] ^ select(lsb(wa), tg)
        we = hashed[n:] ^ select(lsb(wb), te ^ wa)
        self.counter += 1
        self.and_gates += n
        return (wg ^ we).reshape(*shape, 2)

    def finish(self) -> None:
        if next(self.tables, None) is not None:
            raise ValueError("garbled circuit has extra tables")


# ------------------------------------------------------------------- gadgets
# Numbers are lists of wires, least significant bit first, two's complement.

Bits = list


def add(bk: _Backend, x: Sequence, y: Sequence, carry=ZERO) -> Bits:
    """x + y + carry mod 2^len(x). One AND per bit except the top one."""
    if len(x) != len(y):
        raise ValueError("width mismatch")
    out = []
    c = carry
    for i, (xi, yi) in enumerate(zip(x, y)):
        t = bk.xor(xi, c)
        out.append(bk.xor(t, yi))
        if i < len(x) - 1:
            c = bk.xor(c, bk.and_(t, bk.xor(yi, c)))
    return out


def sub(bk: _Backend, x: Sequence, y: Sequence) -> Bits:
    return add(bk, x, [bk.inv(b) for b in y], ONE)


def sign_extend(x: Sequence, width: int) -> Bits:
    return list(x) + [x[-1]] * (width - len(x))


def mul_low(bk: _Backend, alpha: Sequence, x: Sequence) -> Bits:
    """alpha * x mod 2^len(x) (shift-and-add); ``alpha`` wires broadcast over instances."""
    width = len(x)
    acc = None
    for i, ai in enumerate(alpha):
        if i >= width:
            break
        partial = [bk.and_(_broadcast(ai, x[j - i]), x[j - i]) for j in range(i, width)]
        if acc is None:
            acc = [ZERO] * i + partial
        else:
            acc = acc[:i] + add(bk, acc[i:], partial)
    return acc if acc is not None else [ZERO] * width


def _broadcast(a, like):
    if isinstance(a, Const) or isinstance(like, Const):
        return a
    if a.shape == like.shape:
        return a
    return np.broadcast_to(a, like.shape)


def all_equal(bk: _Backend, bits: Sequence):
    """1 iff every wire in ``bits`` has the same value (len-1 ANDs)."""
    terms = [bk.xnor(bits[i], bits[i + 1]) for i in range(len(bits) - 1)]
    if not terms:
        return ONE
    return and_tree(bk, terms)


def and_tree(bk: _Backend, terms: Sequence):
    terms = list(terms)
    while len(terms) > 1:
        nxt = [bk.and_(terms[i], terms[i + 1]) for i in range(0, len(terms) - 1, 2)]
        if len(terms) % 2:
            nxt.append(terms[-1])
        terms = nxt
    return terms[0]


def reduce_last_axis(bk: _Backend, wire, op: str):
    """AND/OR over the last *instance* axis, one gate call per tree level."""
    combine = bk.and_ if op == "and" else bk.or_
    plain = isinstance(bk, PlainBackend)
    axis = -1 if plain else -2
    while wire.shape[axis] > 1:
        width = wire.shape[axis]
        half = width // 2
        if plain:
            left, right, rest = wire[..., 0:2 * half:2], wire[..., 1:2 * half:2], wire[..., 2 * half:]
        else:
            left, right, rest = (wire[..., 0:2 * half:2, :], wire[..., 1:2 * half:2, :],
                                 wire[..., 2 * half:, :])
        merged = combine(np.ascontiguousarray(left), np.ascontiguousarray(right))
        wire = np.concatenate([merged, rest], axis=axis) if rest.shape[axis] else merged
    return wire[..., 0] if plain else wire[..., 0, :]
