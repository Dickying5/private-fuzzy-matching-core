import pytest

from budget_gate import GuardError, admit_job, parse_header
from hardening.guard import BudgetPolicy, QueryGuard

SEMANTIC = "ab" * 32


def header(nq, threshold=1_000_000):
    return f"PFM_WEIGHTED_PSI_V1 10000 {nq} 16 2 4 {threshold} {SEMANTIC}"


def test_parse_header_rejects_garbage():
    assert parse_header(header(200))["query_count"] == 200
    for bad in ("", "PFM_WEIGHTED_PSI_V2 1 1 1 1 1 1 " + SEMANTIC, header(5).replace(SEMANTIC, "zz")):
        with pytest.raises(ValueError):
            parse_header(bad)


def test_jobs_are_charged_and_logged():
    guard = QueryGuard(BudgetPolicy(max_queries_per_window=300, max_lanes_per_request=200))
    admit_job(header(200), guard, "bank-b")
    with pytest.raises(GuardError, match="window"):
        admit_job(header(200), guard, "bank-b")
    with pytest.raises(GuardError, match="threshold"):
        admit_job(header(10, threshold=5), guard, "bank-b", expected_threshold=1_000_000)
    decisions = [e["decision"] for e in guard.audit.entries()]
    assert decisions == ["admitted", "refused", "refused"]
