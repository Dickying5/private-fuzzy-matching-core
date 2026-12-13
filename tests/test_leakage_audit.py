import importlib.util
import sys
from pathlib import Path

# Load the file directly: the evaluation package __init__ imports a module that
# depends on a "fusion" package not included in this repository.
_PATH = Path(__file__).resolve().parents[1] / "branches/ckks_fusion/evaluation/leakage_audit.py"
_SPEC = importlib.util.spec_from_file_location("leakage_audit", _PATH)
audit = importlib.util.module_from_spec(_SPEC)
sys.modules["leakage_audit"] = audit
_SPEC.loader.exec_module(audit)

LEVELS = ("code_audit", "measured", "design")


def test_querier_table_present_and_well_formed(tmp_path):
    rows = audit.querier_audit()
    assert len(rows) >= 6
    for row in rows:
        assert row.evidence.split(":")[0] in LEVELS or any(
            part.strip().split(":")[0] in LEVELS for part in row.evidence.split(";"))
    path = tmp_path / "querier.csv"
    audit.write_querier_csv(path)
    assert path.read_text(encoding="utf-8").count("\n") == len(rows) + 1
    assert "hardened:" in audit.render_querier()
