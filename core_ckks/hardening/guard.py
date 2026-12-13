"""Database-holder (Party B) side query budget, round binding and audit log.

Why this exists: every encrypted protocol in this repository answers a
membership-style question per query. A querier that can ask without limit can
turn any fuzzy-match oracle into a record-extraction tool (hill climbing on
the hit bit, binary search on masked magnitudes, centroid probing). Crypto
alone does not stop that; a cap on how many questions one principal can ask,
plus a tamper-evident record of what was asked, is the standard control.

What the guard enforces (all checks happen BEFORE any homomorphic work):

* per-principal query budget in a sliding time window and over the lifetime
  of the guard (one batched lane = one query);
* per-request shape limits: lanes per batch and probes per query;
* round binding: Round 2 is accepted only with a single-use ticket issued by
  Round 1 for the same principal and CKKS session, with the same lane count,
  before the ticket expires. Without this, a querier could skip Round 1 (and
  the budget) or replay Round 2 against stored masks;
* an append-only JSON-lines audit log in which every entry carries the hash of
  the previous one, so deleting or editing an entry is detectable with
  :func:`verify_audit_chain`.

State: budget counters and live tickets are held in memory only. A restart
resets every principal's budget; a deployment must persist the counters or
rebuild them from the audit log, and must not run several independent guards
for one database.

What it does NOT do: authenticate the principal. ``principal`` must come from
the deployment's own authentication (mTLS identity, API key owner, ...). If a
querier can mint new principals freely, the budget is per-identity only.
The audit log never records query content (it only ever sees ciphertexts).

Only the standard library is used so Track B launchers can import this module
without TenSEAL.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

GENESIS_HASH = "0" * 64


class GuardError(PermissionError):
    """A request was refused by the database holder's query guard."""


@dataclass(frozen=True)
class BudgetPolicy:
    """Public limits announced to queriers. All counts are in queries (lanes)."""

    max_queries_per_window: int = 1000
    window_seconds: float = 24 * 3600.0
    max_queries_lifetime: int | None = None
    max_lanes_per_request: int = 200
    max_probes: int = 3
    ticket_ttl_seconds: float = 600.0

    def __post_init__(self) -> None:
        for name in ("max_queries_per_window", "max_lanes_per_request", "max_probes"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive int")
        if self.max_queries_lifetime is not None and (
            isinstance(self.max_queries_lifetime, bool)
            or not isinstance(self.max_queries_lifetime, int)
            or self.max_queries_lifetime <= 0
        ):
            raise ValueError("max_queries_lifetime must be a positive int or None")
        if not self.window_seconds > 0 or not self.ticket_ttl_seconds > 0:
            raise ValueError("window_seconds and ticket_ttl_seconds must be positive")


@dataclass
class Ticket:
    """Server-side state that links one Round 1 to exactly one Round 2.

    ``secret`` holds whatever Round 2 needs and must never be sent to the
    querier (for the hardened CKKS path: the per-query centroid permutation).
    """

    ticket_id: str
    principal: str
    context_id: str
    lanes: int
    max_probes: int
    expires_at: float
    secret: Any = field(repr=False, default=None)


class AuditLog:
    """Append-only, hash-chained JSON-lines log (file-backed or in-memory)."""

    def __init__(self, path: str | Path | None = None, *, clock: Callable[[], float] = time.time):
        self.path = Path(path) if path is not None else None
        self._clock = clock
        self._lock = threading.Lock()
        self._memory: list[str] = []
        self._last_hash = GENESIS_HASH
        if self.path is not None and self.path.exists():
            lines = self.path.read_text(encoding="utf-8").splitlines()
            ok, reason = verify_audit_chain(lines)
            if not ok:
                raise ValueError(f"existing audit log failed verification: {reason}")
            if lines:
                self._last_hash = json.loads(lines[-1])["hash"]

    def append(self, event: str, **fields: Any) -> dict[str, Any]:
        with self._lock:
            entry = {"ts": round(float(self._clock()), 6), "event": event, **fields,
                     "prev": self._last_hash}
            entry["hash"] = _entry_hash(entry)
            line = json.dumps(entry, sort_keys=True, separators=(",", ":"))
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
            else:
                self._memory.append(line)
            self._last_hash = entry["hash"]
            return entry

    def lines(self) -> list[str]:
        if self.path is not None:
            return self.path.read_text(encoding="utf-8").splitlines() if self.path.exists() else []
        return list(self._memory)

    def entries(self) -> list[dict[str, Any]]:
        return [json.loads(line) for line in self.lines()]


def _entry_hash(entry: dict[str, Any]) -> str:
    body = {key: value for key, value in entry.items() if key != "hash"}
    payload = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def verify_audit_chain(lines: list[str]) -> tuple[bool, str]:
    """Check every entry's hash and its link to the previous entry."""

    previous = GENESIS_HASH
    for number, line in enumerate(lines, start=1):
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            return False, f"line {number}: not JSON"
        if entry.get("prev") != previous:
            return False, f"line {number}: broken link"
        if entry.get("hash") != _entry_hash(entry):
            return False, f"line {number}: hash mismatch"
        previous = entry["hash"]
    return True, "ok"


class QueryGuard:
    """Budget + round-binding + audit for one database holder."""

    def __init__(self, policy: BudgetPolicy | None = None, *, audit: AuditLog | None = None,
                 clock: Callable[[], float] = time.time):
        self.policy = policy or BudgetPolicy()
        self._clock = clock
        self.audit = audit or AuditLog(clock=clock)
        self._lock = threading.Lock()
        self._window: dict[str, deque[tuple[float, int]]] = {}
        self._lifetime: dict[str, int] = {}
        self._tickets: dict[str, Ticket] = {}

    # ------------------------------------------------------------------ budget
    def _window_used(self, principal: str, now: float) -> int:
        events = self._window.setdefault(principal, deque())
        horizon = now - self.policy.window_seconds
        while events and events[0][0] <= horizon:
            events.popleft()
        return sum(count for _, count in events)

    def remaining(self, principal: str) -> int:
        with self._lock:
            now = self._clock()
            left = self.policy.max_queries_per_window - self._window_used(principal, now)
            if self.policy.max_queries_lifetime is not None:
                left = min(left, self.policy.max_queries_lifetime - self._lifetime.get(principal, 0))
            return max(0, left)

    def _refuse(self, principal: str, event: str, reason: str, **fields: Any) -> None:
        self.audit.append(event, principal=principal, decision="refused", reason=reason, **fields)
        raise GuardError(reason)

    def _check_principal(self, principal: str) -> None:
        if not isinstance(principal, str) or not principal:
            raise GuardError("an authenticated principal is required")

    def admit_round1(self, principal: str, context_id: str, lanes: int, *,
                     secret: Any = None, max_probes: int | None = None) -> Ticket:
        """Charge ``lanes`` queries to ``principal`` and issue a Round 2 ticket."""

        self._check_principal(principal)
        probes = self.policy.max_probes if max_probes is None else int(max_probes)
        with self._lock:
            now = self._clock()
            fields = dict(context_id=context_id, lanes=lanes)
            if isinstance(lanes, bool) or not isinstance(lanes, int) or lanes <= 0:
                self._refuse(principal, "round1", "lane count must be a positive int", **fields)
            if lanes > self.policy.max_lanes_per_request:
                self._refuse(principal, "round1", "too many queries in one request", **fields)
            if not 1 <= probes <= self.policy.max_probes:
                self._refuse(principal, "round1", "probe count exceeds policy", **fields)
            used = self._window_used(principal, now)
            if used + lanes > self.policy.max_queries_per_window:
                self._refuse(principal, "round1", "window query budget exhausted",
                             window_used=used, **fields)
            lifetime = self._lifetime.get(principal, 0)
            if (self.policy.max_queries_lifetime is not None
                    and lifetime + lanes > self.policy.max_queries_lifetime):
                self._refuse(principal, "round1", "lifetime query budget exhausted",
                             lifetime_used=lifetime, **fields)
            self._window[principal].append((now, lanes))
            self._lifetime[principal] = lifetime + lanes
            self._expire_tickets(now)
            ticket = Ticket(secrets.token_hex(16), principal, context_id, lanes, probes,
                            now + self.policy.ticket_ttl_seconds, secret)
            self._tickets[ticket.ticket_id] = ticket
            self.audit.append("round1", principal=principal, decision="admitted",
                              ticket=_ticket_digest(ticket.ticket_id),
                              window_used=used + lanes, lifetime_used=lifetime + lanes, **fields)
            return ticket

    def redeem_round2(self, principal: str, ticket_id: str, context_id: str, *,
                      lanes: int, probes: int) -> Ticket:
        """Consume a ticket. Any mismatch refuses AND burns the ticket."""

        self._check_principal(principal)
        with self._lock:
            now = self._clock()
            ticket = self._tickets.pop(ticket_id, None) if isinstance(ticket_id, str) else None
            fields = dict(context_id=context_id, lanes=lanes, probes=probes,
                          ticket=_ticket_digest(ticket_id) if isinstance(ticket_id, str) else None)
            if ticket is None:
                self._refuse(principal, "round2", "unknown, used or expired ticket", **fields)
            if ticket.expires_at < now:
                self._refuse(principal, "round2", "ticket expired", **fields)
            if ticket.principal != principal or ticket.context_id != context_id:
                self._refuse(principal, "round2", "ticket bound to another principal or session", **fields)
            if lanes != ticket.lanes:
                self._refuse(principal, "round2", "lane count differs from Round 1", **fields)
            if isinstance(probes, bool) or not isinstance(probes, int) or not 1 <= probes <= ticket.max_probes:
                self._refuse(principal, "round2", "probe count exceeds policy", **fields)
            self.audit.append("round2", principal=principal, decision="admitted", **fields)
            return ticket

    def ticket_secret(self, ticket_id: str) -> Any:
        """Read a live ticket's secret without consuming it.

        Used by the accountable responder to seal the Round 1 permutations to
        its compliance unit right after Round 1. Raises ``GuardError`` for an
        unknown or expired ticket.
        """

        with self._lock:
            ticket = self._tickets.get(ticket_id) if isinstance(ticket_id, str) else None
            if ticket is None or ticket.expires_at < self._clock():
                raise GuardError("unknown, used or expired ticket")
            return ticket.secret

    def _expire_tickets(self, now: float) -> None:
        for key in [key for key, ticket in self._tickets.items() if ticket.expires_at < now]:
            del self._tickets[key]

    def charge(self, principal: str, queries: int, *, event: str, **fields: Any) -> None:
        """Budget-only admission for single-shot protocols (Track B jobs)."""

        self._check_principal(principal)
        with self._lock:
            now = self._clock()
            if isinstance(queries, bool) or not isinstance(queries, int) or queries <= 0:
                self._refuse(principal, event, "query count must be a positive int", queries=queries, **fields)
            if queries > self.policy.max_lanes_per_request:
                self._refuse(principal, event, "too many queries in one request", queries=queries, **fields)
            used = self._window_used(principal, now)
            if used + queries > self.policy.max_queries_per_window:
                self._refuse(principal, event, "window query budget exhausted",
                             queries=queries, window_used=used, **fields)
            lifetime = self._lifetime.get(principal, 0)
            if (self.policy.max_queries_lifetime is not None
                    and lifetime + queries > self.policy.max_queries_lifetime):
                self._refuse(principal, event, "lifetime query budget exhausted",
                             queries=queries, lifetime_used=lifetime, **fields)
            self._window[principal].append((now, queries))
            self._lifetime[principal] = lifetime + queries
            self.audit.append(event, principal=principal, decision="admitted", queries=queries,
                              window_used=used + queries, lifetime_used=lifetime + queries, **fields)


def _ticket_digest(ticket_id: str) -> str:
    # The log must not contain live tickets (it may be read by operators).
    return hashlib.sha256(ticket_id.encode("utf-8")).hexdigest()[:16]
