"""Type aliases and core protocol dataclasses.

All modules import ciphertext type aliases and protocol data structures from here.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

from config.params import POLY_MODULUS_DEGREE

# ---------------------------------------------------------------------------
# Ciphertext type aliases (shared protocol terminology)
# ---------------------------------------------------------------------------

# CipherBytes: serialized ciphertext byte stream for transport and bandwidth measurement.
CipherBytes = bytes

# CipherObject: native ciphertext object (e.g. TenSEAL CKKSVector) for in-process testing.
CipherObject = Any

# CipherLike: union of serialized bytes and native ciphertext object.
CipherLike = CipherBytes | CipherObject

# Encrypted vectors of various lengths
EncryptedVector200 = CipherLike  # EL=200, used for clustering/centroid matching
EncryptedVector50 = CipherLike  # EL=50, used for column-wise name matching
EncryptedVectorK = CipherLike  # EL=K, where K is the number of clusters
EncryptedScalar = CipherLike  # encrypted scalar, e.g., encrypted cosine similarity


# ---------------------------------------------------------------------------
# Protocol data structures
# ---------------------------------------------------------------------------


@dataclass
class OfflineArtifacts:
    """Artifacts generated during Party B's offline phase."""

    centroids: np.ndarray
    cluster_matrix: np.ndarray
    # A-facing query transform. Identity once B has folded its private scaler
    # into ``centroids``/``centroid_offsets``; never put B's real statistics here.
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    cluster_assignments: np.ndarray
    max_size: int
    projection_dim: int | None = None
    projection_seed: int = 42
    # Per-centroid plaintext offsets B adds in Round 1 (None = all zero).
    centroid_offsets: np.ndarray | None = None


@dataclass
class FirstRoundRequest:
    """Round-1 request payload sent from Party A to Party B.

    Contains only the public context bytes and the EL=200 encrypted query vector.
    Must not include encrypted_query_50 in round 1.
    """

    public_context_bytes: bytes
    encrypted_query_200: EncryptedVector200


@dataclass
class PartyALocalState:
    """Local state retained on Party A, holding the secret context and pre-encrypted EL=50 vector.

    Remains on Party A and is never sent to Party B.
    """

    secret_context: object
    encrypted_query_50: EncryptedVector50


@dataclass
class SecondRoundRequest:
    """Round-2 request payload sent from Party A to Party B."""

    encrypted_query_50: EncryptedVector50
    encrypted_selector: EncryptedVectorK


@dataclass
class ClusterSelectionDebug:
    """Debug info for cluster selection retained locally on Party A."""

    selected_cluster: int


@dataclass
class MatchResult:
    """Production result exposing only whether a match occurred."""

    catch: bool


@dataclass
class MatchDebug:
    """Local debug info on Party A; must not be exposed externally."""

    checked_columns: int
    first_positive_column: int | None


# ---------------------------------------------------------------------------
# Batch Protocol Data Structures
# ---------------------------------------------------------------------------


@dataclass
class BatchFirstRoundRequest:
    public_context_bytes: bytes
    encrypted_query_200: list[CipherLike]  # 200-D by default, or projected cluster dim
    batch_size: int


@dataclass
class BatchPartyALocalState:
    secret_context: object
    encrypted_query_50: list[CipherLike]  # length 50, m slots per ciphertext
    batch_size: int


@dataclass
class BatchSecondRoundRequest:
    encrypted_query_50: list[CipherLike]  # length 50
    encrypted_selectors: list[CipherLike]  # length k
    batch_size: int


@dataclass
class BatchClusterSelectionDebug:
    selected_clusters: np.ndarray  # (m,)


@dataclass
class BatchMatchResult:
    catches: np.ndarray  # bool, (m,)


@dataclass
class BatchMatchDebug:
    checked_columns: int
    first_positive_columns: np.ndarray  # int, (m,), -1 if no match


# ---------------------------------------------------------------------------
# V2 Tiled Batch Protocol Data Structures (2-D Slot Tiling)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SlotTileLayout:
    """query-major 2-D slot tiling layout metadata."""

    batch_size: int
    tile_width: int
    active_slots: int
    slot_capacity: int = POLY_MODULUS_DEGREE // 2

    def __post_init__(self) -> None:
        fields = {
            "batch_size": self.batch_size,
            "tile_width": self.tile_width,
            "active_slots": self.active_slots,
            "slot_capacity": self.slot_capacity,
        }
        for name, value in fields.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an int, got {type(value)}")

        expected_capacity = POLY_MODULUS_DEGREE // 2
        if self.slot_capacity != expected_capacity:
            raise ValueError(
                f"slot_capacity must be {expected_capacity}, got {self.slot_capacity}"
            )
        if self.batch_size <= 0 or self.batch_size > self.slot_capacity:
            raise ValueError(
                f"batch_size must be in [1, {self.slot_capacity}], "
                f"got {self.batch_size}"
            )
        expected_width = self.slot_capacity // self.batch_size
        if self.tile_width != expected_width:
            raise ValueError(
                f"tile_width {self.tile_width} inconsistent with batch_size "
                f"{self.batch_size}; expected {expected_width}"
            )
        expected_active = self.batch_size * self.tile_width
        if self.active_slots != expected_active:
            raise ValueError(
                f"active_slots {self.active_slots} inconsistent with layout; "
                f"expected {expected_active}"
            )


@dataclass
class TiledFirstRoundRequest:
    """V2 round-1 request: query-major tiled clustering query ciphertexts + public context."""

    public_context_bytes: bytes
    encrypted_query_200: list[CipherLike]  # 200-D by default, or projected cluster dim
    layout: SlotTileLayout


@dataclass
class TiledPartyALocalState:
    """V2 Party A local state: plaintext and EncQ50 stay on Party A and are never sent to B."""

    secret_context: object
    encrypted_query_50: list[CipherLike]  # length 50, active_slots per ciphertext
    layout: SlotTileLayout
    query_50_norm: np.ndarray | None = None


@dataclass
class TiledSecondRoundRequest:
    """V2 round-2 request: EncQ50 + k encrypted selectors (active_slots each)."""

    encrypted_query_50: list[CipherLike]  # length 50
    encrypted_selectors: list[CipherLike]  # length k
    layout: SlotTileLayout


@dataclass
class TiledClusterSelectionDebug:
    """V2 local cluster selection debug info on Party A."""

    selected_clusters: np.ndarray  # (m,)
    probe_count: int = 1
    probed_clusters: np.ndarray | None = None  # (m * probe_count,)


@dataclass
class TiledMatchDebug:
    """V2 local match debug info on Party A."""

    checked_tiles: int
    logical_columns_checked: int
    first_positive_columns: np.ndarray  # int, (m,), -1 if no match


@dataclass
class TiledMatchResult:
    """V2 production batch match result."""

    catches: np.ndarray  # bool, (m,)


@dataclass
class TiledProtocolRun:
    """External result of a full V2 two-round protocol run."""

    match_result: TiledMatchResult
    match_debug: TiledMatchDebug
    cluster_debug: TiledClusterSelectionDebug
    round1_ciphertext_count: int
    round2_ciphertext_count: int
