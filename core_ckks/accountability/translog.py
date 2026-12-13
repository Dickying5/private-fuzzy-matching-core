"""Append-only Merkle transparency log (RFC 6962 / RFC 9162 hashing).

Database holder B runs the log. Leaves are canonical JSON entries holding
digests, codes and counts only. B signs checkpoints (size, root); queriers and
witnesses check consistency proofs before they cosign one. Two B-signed
checkpoints that are not consistent prove that B rewrote history.

Proofs carry only hashes, so a querier verifying its own entries learns
nothing about other queriers' entries.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any, Callable

from .canonical import canonical_bytes, digest
from .identity import ROLE_RESPONDER, InstitutionKey, SignatureError, TrustStore

EMPTY_ROOT = hashlib.sha256(b"").hexdigest()


class LogError(ValueError):
    """A proof or checkpoint did not verify."""


class EquivocationError(LogError):
    """Two signed checkpoints of the same log are inconsistent."""

    def __init__(self, message: str, evidence: dict[str, Any]):
        super().__init__(message)
        self.evidence = evidence


# ------------------------------------------------------------------- hashing

def leaf_hash(entry: dict[str, Any]) -> str:
    return hashlib.sha256(b"\x00" + canonical_bytes(entry)).hexdigest()


def _node(left: str, right: str) -> str:
    return hashlib.sha256(b"\x01" + bytes.fromhex(left) + bytes.fromhex(right)).hexdigest()


def _split(n: int) -> int:
    k = 1
    while k << 1 < n:
        k <<= 1
    return k


def merkle_root(leaves: list[str]) -> str:
    n = len(leaves)
    if n == 0:
        return EMPTY_ROOT
    if n == 1:
        return leaves[0]
    k = _split(n)
    return _node(merkle_root(leaves[:k]), merkle_root(leaves[k:]))


def _path(m: int, leaves: list[str]) -> list[str]:
    n = len(leaves)
    if n <= 1:
        return []
    k = _split(n)
    if m < k:
        return _path(m, leaves[:k]) + [merkle_root(leaves[k:])]
    return _path(m - k, leaves[k:]) + [merkle_root(leaves[:k])]


def _subproof(m: int, leaves: list[str], complete: bool) -> list[str]:
    n = len(leaves)
    if m == n:
        return [] if complete else [merkle_root(leaves)]
    k = _split(n)
    if m <= k:
        return _subproof(m, leaves[:k], complete) + [merkle_root(leaves[k:])]
    return _subproof(m - k, leaves[k:], False) + [merkle_root(leaves[:k])]


def verify_inclusion(index: int, size: int, leaf: str, path: list[str], root: str) -> bool:
    """RFC 9162 section 2.1.3.2."""

    if not (isinstance(index, int) and isinstance(size, int)) or not 0 <= index < size:
        return False
    fn, sn, r = index, size - 1, leaf
    for p in path:
        if sn == 0:
            return False
        if fn & 1 or fn == sn:
            r = _node(p, r)
            if not fn & 1:
                while not fn & 1 and fn != 0:
                    fn >>= 1
                    sn >>= 1
        else:
            r = _node(r, p)
        fn >>= 1
        sn >>= 1
    return sn == 0 and r == root


def verify_consistency(first: int, second: int, first_root: str, second_root: str,
                       proof: list[str]) -> bool:
    """RFC 9162 section 2.1.4.2 (plus the trivial cases)."""

    if not (isinstance(first, int) and isinstance(second, int)) or not 0 <= first <= second:
        return False
    if first == second:
        return not proof and first_root == second_root
    if first == 0:
        return not proof and first_root == EMPTY_ROOT
    if not proof:
        return False
    path = list(proof)
    if first & (first - 1) == 0:
        path.insert(0, first_root)
    fn, sn = first - 1, second - 1
    while fn & 1:
        fn >>= 1
        sn >>= 1
    fr = sr = path[0]
    for c in path[1:]:
        if sn == 0:
            return False
        if fn & 1 or fn == sn:
            fr = _node(c, fr)
            sr = _node(c, sr)
            if not fn & 1:
                while not fn & 1 and fn != 0:
                    fn >>= 1
                    sn >>= 1
        else:
            sr = _node(sr, c)
        fn >>= 1
        sn >>= 1
    return fr == first_root and sr == second_root and sn == 0


# ------------------------------------------------------------------------ log

class TransparencyLog:
    """B's log. Also usable as the ``audit`` of a ``QueryGuard``."""

    def __init__(self, signer: InstitutionKey, *, log_id: str | None = None,
                 path: str | Path | None = None, clock: Callable[[], float] = time.time):
        if signer.role != ROLE_RESPONDER:
            raise ValueError("the log is signed with the responder key")
        self.signer = signer
        self.log_id = log_id or f"{signer.institution}/log/{signer.key_id[:12]}"
        self.path = Path(path) if path is not None else None
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: list[dict[str, Any]] = []
        self._leaves: list[str] = []
        if self.path is not None and self.path.exists():
            for number, line in enumerate(self.path.read_text(encoding="utf-8").splitlines()):
                entry = json.loads(line)
                if entry.get("index") != number or entry.get("log_id") != self.log_id:
                    raise LogError(f"stored log line {number + 1} is out of order")
                self._entries.append(entry)
                self._leaves.append(leaf_hash(entry))

    # writing ---------------------------------------------------------------
    def append(self, event: str, **fields: Any) -> dict[str, Any]:
        reserved = {"log_id", "index", "ts", "event"} & set(fields)
        if reserved:
            raise ValueError(f"reserved log fields: {sorted(reserved)}")
        with self._lock:
            entry = {"log_id": self.log_id, "index": len(self._entries),
                     "ts": int(self._clock()), "event": event, **fields}
            leaf = leaf_hash(entry)              # also rejects floats
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(canonical_bytes(entry).decode("ascii") + "\n")
            self._entries.append(entry)
            self._leaves.append(leaf)
            return {**entry, "hash": leaf}

    # reading ---------------------------------------------------------------
    @property
    def size(self) -> int:
        return len(self._leaves)

    def entries(self) -> list[dict[str, Any]]:
        return [dict(entry) for entry in self._entries]

    def leaf(self, index: int) -> str:
        return self._leaves[index]

    def root(self, size: int | None = None) -> str:
        size = self.size if size is None else size
        return merkle_root(self._leaves[:size])

    def checkpoint(self) -> dict[str, Any]:
        with self._lock:
            size = self.size
            body = {"type": "log_checkpoint", "log_id": self.log_id, "size": size,
                    "root": merkle_root(self._leaves[:size]), "ts": int(self._clock())}
        return self.signer.sign(body)

    def inclusion_proof(self, index: int, size: int | None = None) -> list[str]:
        size = self.size if size is None else size
        if not 0 <= index < size <= self.size:
            raise LogError("index or size out of range")
        return _path(index, self._leaves[:size])

    def consistency_proof(self, first: int, second: int | None = None) -> list[str]:
        second = self.size if second is None else second
        if not 0 <= first <= second <= self.size:
            raise LogError("sizes out of range")
        if first in (0, second):
            return []
        return _subproof(first, self._leaves[:second], True)


def verify_checkpoint(trust: TrustStore, envelope: dict[str, Any], *, responder: str,
                      log_id: str | None = None) -> dict[str, Any]:
    try:
        body = trust.verify(envelope, institution=responder, role=ROLE_RESPONDER,
                            body_type="log_checkpoint")
    except SignatureError as exc:
        raise LogError(f"checkpoint signature: {exc}") from exc
    if set(body) != {"type", "log_id", "size", "root", "ts"}:
        raise LogError("malformed checkpoint")
    if log_id is not None and body["log_id"] != log_id:
        raise LogError("checkpoint is for another log")
    return body


def checkpoint_digest(envelope: dict[str, Any]) -> str:
    return digest(envelope["body"], "pfm.checkpoint.v1")


class Cosigner:
    """A party (querier or witness) that tracks one log and cosigns checkpoints.

    It cosigns a checkpoint only after a valid consistency proof from the last
    one it accepted. An inconsistent pair raises ``EquivocationError`` carrying
    both B-signed checkpoints: that is the evidence for a supervisor.
    """

    def __init__(self, key: InstitutionKey, trust: TrustStore, *, responder: str, log_id: str):
        self.key = key
        self.trust = trust
        self.responder = responder
        self.log_id = log_id
        self.last: dict[str, Any] | None = None   # last accepted checkpoint envelope

    @property
    def last_size(self) -> int:
        return 0 if self.last is None else self.last["body"]["size"]

    def accept(self, checkpoint: dict[str, Any], proof: list[str]) -> dict[str, Any]:
        body = verify_checkpoint(self.trust, checkpoint, responder=self.responder,
                                 log_id=self.log_id)
        if self.last is not None:
            prev = self.last["body"]
            if body["size"] < prev["size"]:
                raise EquivocationError("log shrank", {"earlier": self.last, "later": checkpoint})
            if not verify_consistency(prev["size"], body["size"], prev["root"], body["root"], proof):
                raise EquivocationError("checkpoints are not consistent",
                                        {"earlier": self.last, "later": checkpoint, "proof": proof})
        elif body["size"] and proof:
            raise LogError("unexpected proof for a first checkpoint")
        self.last = checkpoint
        return self.key.sign({"type": "checkpoint_cosignature", "log_id": self.log_id,
                              "size": body["size"], "root": body["root"],
                              "checkpoint": checkpoint_digest(checkpoint)})
