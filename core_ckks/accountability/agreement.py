"""Machine-readable part of a bilateral data-sharing agreement.

The codes below are placeholders. A real deployment replaces them with the
legal bases, purposes and instrument kinds that its agreement and
jurisdiction define. Both parties load the same agreement; its digest is in
every signed message, so a message cannot be replayed under another agreement.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .canonical import digest
from .messages import OUTPUT_MODES

EXAMPLE_LEGAL_BASES = ("AML_CDD", "SANCTIONS_SCREENING", "FRAUD_PREVENTION")
EXAMPLE_PURPOSES = ("CUSTOMER_ONBOARDING", "TRANSACTION_MONITORING", "PERIODIC_REVIEW",
                    "INVESTIGATION")
EXAMPLE_INSTRUMENTS = ("BILATERAL_GATEWAY_REQUEST", "FIU_REQUEST", "PRODUCTION_ORDER")


@dataclass(frozen=True)
class DataSharingAgreement:
    agreement_id: str
    querier: str
    responder: str
    legal_bases: tuple[str, ...] = EXAMPLE_LEGAL_BASES
    purposes: tuple[str, ...] = EXAMPLE_PURPOSES
    # Allowed lane counts per batch. A pads to the next allowed size so the
    # count says less about how many subjects it is screening.
    batch_sizes: tuple[int, ...] = (8, 32, 128)
    disclosure_instruments: tuple[str, ...] = EXAMPLE_INSTRUMENTS
    disclosable_fields: tuple[str, ...] = ("record_id", "name", "dob")
    authorization_ttl_seconds: int = 300
    retention_seconds: int = 5 * 365 * 24 * 3600
    # Plaintext re-check slack at disclosure: covers CKKS noise around tau.
    recheck_margin_milli: int = 5
    # What A may see of Round 2. "masked_scores": one masked value per slot
    # (PR #2 behaviour, slot tokens). "three_way": hit / gray / miss per lane
    # only, via the garbled comparison (multi_attribute/threeway.py).
    output_mode: str = "masked_scores"
    # Three-way mode: compliance rescores in plaintext and returns at most this
    # many records per disclosed lane, best first.
    max_records_per_disclosure: int = 3

    def __post_init__(self) -> None:
        if not self.agreement_id or not self.querier or not self.responder:
            raise ValueError("agreement id and both parties are required")
        if self.querier == self.responder:
            raise ValueError("querier and responder must differ")
        sizes = tuple(self.batch_sizes)
        if not sizes or any(isinstance(s, bool) or not isinstance(s, int) or s <= 0 for s in sizes):
            raise ValueError("batch_sizes must be positive ints")
        object.__setattr__(self, "batch_sizes", tuple(sorted(set(sizes))))
        for name in ("authorization_ttl_seconds", "retention_seconds"):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive")
        if not 0 <= self.recheck_margin_milli < 1000:
            raise ValueError("recheck_margin_milli must be in [0, 1000)")
        if self.output_mode not in OUTPUT_MODES:
            raise ValueError(f"output_mode must be one of {OUTPUT_MODES}")
        if int(self.max_records_per_disclosure) <= 0:
            raise ValueError("max_records_per_disclosure must be positive")

    @property
    def recheck_margin(self) -> float:
        return self.recheck_margin_milli / 1000.0

    def to_dict(self) -> dict:
        data = asdict(self)
        return {key: list(value) if isinstance(value, tuple) else value for key, value in data.items()}

    @property
    def digest(self) -> str:
        return digest(self.to_dict(), "pfm.agreement.v1")

    def padded_size(self, lanes: int) -> int:
        """Smallest allowed batch size that holds ``lanes`` real queries."""

        for size in self.batch_sizes:
            if size >= lanes:
                return size
        raise ValueError(f"{lanes} queries exceed the largest agreed batch size "
                         f"{self.batch_sizes[-1]}; split the batch")
