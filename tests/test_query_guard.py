"""Budget, round binding and audit-chain tests. Standard library only."""
import json

import pytest

from hardening.guard import AuditLog, BudgetPolicy, GuardError, QueryGuard, verify_audit_chain


class Clock:
    def __init__(self):
        self.now = 1_000.0

    def __call__(self):
        return self.now


def make(**policy):
    clock = Clock()
    return QueryGuard(BudgetPolicy(**policy), clock=clock), clock


def test_window_budget_refuses_then_recovers():
    guard, clock = make(max_queries_per_window=10, window_seconds=60, max_lanes_per_request=10)
    guard.admit_round1("bank-a", "ctx", 6)
    with pytest.raises(GuardError, match="window"):
        guard.admit_round1("bank-a", "ctx", 5)
    guard.admit_round1("bank-b", "ctx", 10)          # budgets are per principal
    clock.now += 61
    guard.admit_round1("bank-a", "ctx", 10)
    assert guard.remaining("bank-a") == 0


def test_lifetime_and_shape_limits():
    guard, clock = make(max_queries_per_window=100, window_seconds=1, max_queries_lifetime=5,
                        max_lanes_per_request=4, max_probes=2)
    with pytest.raises(GuardError, match="too many"):
        guard.admit_round1("a", "ctx", 5)
    with pytest.raises(GuardError, match="probe"):
        guard.admit_round1("a", "ctx", 1, max_probes=3)
    guard.admit_round1("a", "ctx", 4)
    clock.now += 10
    with pytest.raises(GuardError, match="lifetime"):
        guard.admit_round1("a", "ctx", 2)


def test_ticket_is_single_use_and_bound():
    guard, clock = make(max_probes=3)
    ticket = guard.admit_round1("a", "ctx", 2, secret="perm", max_probes=2)
    assert guard.redeem_round2("a", ticket.ticket_id, "ctx", lanes=2, probes=2).secret == "perm"
    with pytest.raises(GuardError, match="unknown"):
        guard.redeem_round2("a", ticket.ticket_id, "ctx", lanes=2, probes=2)   # replay

    for kwargs, reason in [(dict(principal="b"), "another"), (dict(context_id="other"), "another"),
                           (dict(lanes=3), "lane"), (dict(probes=3), "probe")]:
        ticket = guard.admit_round1("a", "ctx", 2, max_probes=2)
        args = dict(principal="a", context_id="ctx", lanes=2, probes=2) | kwargs
        with pytest.raises(GuardError, match=reason):
            guard.redeem_round2(args["principal"], ticket.ticket_id, args["context_id"],
                                lanes=args["lanes"], probes=args["probes"])
        with pytest.raises(GuardError, match="unknown"):   # a refused attempt burns the ticket
            guard.redeem_round2("a", ticket.ticket_id, "ctx", lanes=2, probes=2)

    ticket = guard.admit_round1("a", "ctx", 1)
    clock.now += guard.policy.ticket_ttl_seconds + 1
    with pytest.raises(GuardError, match="expired"):
        guard.redeem_round2("a", ticket.ticket_id, "ctx", lanes=1, probes=1)


def test_principal_required():
    guard, _ = make()
    with pytest.raises(GuardError, match="principal"):
        guard.admit_round1("", "ctx", 1)


def test_audit_chain_records_refusals_and_detects_tampering(tmp_path):
    path = tmp_path / "audit.jsonl"
    clock = Clock()
    guard = QueryGuard(BudgetPolicy(max_queries_per_window=3, max_lanes_per_request=3),
                       audit=AuditLog(path, clock=clock), clock=clock)
    ticket = guard.admit_round1("a", "ctx", 2)
    guard.redeem_round2("a", ticket.ticket_id, "ctx", lanes=2, probes=1)
    with pytest.raises(GuardError):
        guard.admit_round1("a", "ctx", 2)
    lines = path.read_text().splitlines()
    entries = [json.loads(line) for line in lines]
    assert [e["decision"] for e in entries] == ["admitted", "admitted", "refused"]
    assert all(ticket.ticket_id not in line for line in lines)   # live tickets never logged
    assert verify_audit_chain(lines) == (True, "ok")

    edited = entries[0] | {"lanes": 1}
    assert not verify_audit_chain([json.dumps(edited)] + lines[1:])[0]
    assert not verify_audit_chain(lines[1:])[0]                   # deletion breaks the chain

    # Reopening the file continues the same chain.
    reopened = QueryGuard(BudgetPolicy(), audit=AuditLog(path, clock=clock), clock=clock)
    reopened.charge("a", 1, event="weighted_psi_job")
    assert verify_audit_chain(path.read_text().splitlines()) == (True, "ok")
    path.write_text("\n".join([json.dumps(edited)] + lines[1:]) + "\n")
    with pytest.raises(ValueError, match="verification"):
        AuditLog(path)
