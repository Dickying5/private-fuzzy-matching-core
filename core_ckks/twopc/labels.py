"""Digests of garbled-circuit output labels (no numpy: shared with ``accountability``).

Reference implementation, not for production: see ``twopc/__init__.py``.

A party that evaluated the circuit holds one label per output wire; the label
for value 1 is unguessable without having evaluated to 1. B commits to the
digest of every '1' label at garbling time (sealed to its compliance unit), so
a label later shown to compliance proves the bucket without revealing any
score.
"""

from __future__ import annotations

import hashlib

LABEL_BYTES = 16
KINDS = ("hit", "gray", "ok")


def label_digest(kind: str, lane: int, label: bytes) -> str:
    if kind not in KINDS or isinstance(lane, bool) or not isinstance(lane, int) or lane < 0:
        raise ValueError("bad label kind or lane")
    if not isinstance(label, (bytes, bytearray)) or len(label) != LABEL_BYTES:
        raise ValueError("labels are 16 bytes")
    return hashlib.sha256(b"pfm.gc.label.v1\x00" + kind.encode("ascii") + b"\x00"
                          + lane.to_bytes(4, "big") + bytes(label)).hexdigest()
