"""Test setup: put core_ckks on sys.path (the package uses top-level imports)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "core_ckks", ROOT / "core_psi" / "weighted_psi_py"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
