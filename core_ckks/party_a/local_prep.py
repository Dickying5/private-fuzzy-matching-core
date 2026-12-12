"""Party A query preprocessing and encryption module.

Responsibilities:
1. Perform MinHash encoding, L2 normalization, and standardization on query names
2. Create CKKS contexts and encrypt query vectors
3. Construct first-round requests and Party A local state
"""

# Imports below the path bootstrap are intentional for direct script execution.
# ruff: noqa: E402

import sys
from collections.abc import Sequence
from pathlib import Path

# ---------------------------------------------------------------------------
# Path setup: ensure internal package modules are importable
# ---------------------------------------------------------------------------
_INTEGRATION_DIR = Path(__file__).resolve().parent.parent
if str(_INTEGRATION_DIR) not in sys.path:
    sys.path.insert(0, str(_INTEGRATION_DIR))

# ---------------------------------------------------------------------------
# Third-party and project imports
# ---------------------------------------------------------------------------
import numpy as np
import tenseal as ts

from ckks.batching import encrypt_feature_batch
from ckks.context import create_ckks_context as _create_ckks_context
from ckks.keys import encrypt, serialize_public_context
from ckks.tiling import encrypt_tiled_feature_batch, make_slot_tile_layout
from config.params import (
    NUM_PERMUTATIONS_CLUSTER,
    NUM_PERMUTATIONS_MATCH,
    POLY_MODULUS_DEGREE,
)
from clustering.projection import project_normalized_signatures
from minhash.encoder import batch_encode
from preprocessing.normalizer import l2_normalize
from protocol.types import (
    BatchFirstRoundRequest,
    BatchPartyALocalState,
    FirstRoundRequest,
    PartyALocalState,
    TiledFirstRoundRequest,
    TiledPartyALocalState,
)


def _transform_cluster_query(
    query_200_norm: np.ndarray,
    scaler_mean: np.ndarray,
    scaler_scale: np.ndarray,
    projection_dim: int | None,
    projection_seed: int,
) -> np.ndarray:
    if projection_dim is not None:
        return project_normalized_signatures(
            query_200_norm, projection_dim, projection_seed
        )

    mean = np.asarray(scaler_mean, dtype=np.float64)
    scale = np.asarray(scaler_scale, dtype=np.float64)
    if mean.shape != (NUM_PERMUTATIONS_CLUSTER,) or scale.shape != (
        NUM_PERMUTATIONS_CLUSTER,
    ):
        raise ValueError(
            f"scaler parameter shape mismatch: expected ({NUM_PERMUTATIONS_CLUSTER},), "
            f"got mean {mean.shape}, scale {scale.shape}"
        )
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(scale)):
        raise ValueError("scaler parameters contain NaN or Inf values")
    if np.any(scale <= 0):
        raise ValueError("scaler_scale must contain only positive values")
    return (query_200_norm - mean) / scale


def encode_query_vectors(
    query_name: str,
    scaler_mean: np.ndarray,
    scaler_scale: np.ndarray,
    *,
    projection_dim: int | None = None,
    projection_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate the clustering query vector and 50-D fine-matching vector."""
    try:
        query_200_raw = batch_encode([query_name], NUM_PERMUTATIONS_CLUSTER)
        query_50_raw = query_200_raw[:, :NUM_PERMUTATIONS_MATCH].copy()
        query_200_norm_2d = l2_normalize(query_200_raw)
        query_50_norm_2d = l2_normalize(query_50_raw)
        query_cluster = _transform_cluster_query(
            query_200_norm_2d,
            scaler_mean,
            scaler_scale,
            projection_dim,
            projection_seed,
        )
        return query_cluster[0], query_50_norm_2d[0]
    except Exception as e:
        raise RuntimeError(
            f"Failed to encode query vectors for name '{query_name}': {e}"
        ) from e


def create_ckks_context() -> ts.Context:
    """Create a CKKS context (re-exported from ckks.context).

    Returns:
        ts.Context: CKKS context configured with Galois keys.
    """
    return _create_ckks_context()


def encrypt_query_vectors(
    query_200_std: np.ndarray,
    query_50_norm: np.ndarray,
    context: ts.Context,
) -> tuple[FirstRoundRequest, PartyALocalState]:
    """Encrypt both query vectors and build protocol data structures.

    Steps:
        1. Generate relinearization keys (required for homomorphic multiplication)
        2. Encrypt query_200_std and query_50_norm
        3. Serialize the public context (excluding the secret key)
        4. Build FirstRoundRequest (round-1 payload) and PartyALocalState (kept on Party A)

    Args:
        query_200_std: Clustering query vector; default shape (200,), or projected dim.
        query_50_norm: L2-normalized EL=50 query vector of shape (50,).
        context: CKKS context containing the secret key.

    Returns:
        tuple[FirstRoundRequest, PartyALocalState]:
            - FirstRoundRequest: Round-1 request sent to Party B (public_context_bytes and encrypted_query_200).
            - PartyALocalState: Party A local state (secret_context and encrypted_query_50).
    """
    try:
        # Generate relinearization keys to reduce ciphertext degree after homomorphic multiplication
        context.generate_relin_keys()

        # Encrypt both query vectors (returns TenSEAL CKKSVector objects)
        encrypted_query_200 = encrypt(query_200_std, context)
        encrypted_query_50 = encrypt(query_50_norm, context)

        # Serialize public context without the secret key
        public_context_bytes = serialize_public_context(context)

        first_round_req = FirstRoundRequest(
            public_context_bytes=public_context_bytes,
            encrypted_query_200=encrypted_query_200,
        )

        local_state = PartyALocalState(
            secret_context=context,
            encrypted_query_50=encrypted_query_50,
        )

        return first_round_req, local_state
    except Exception as e:
        raise RuntimeError(f"Failed to encrypt query vectors: {e}") from e


def prepare_encrypted_query(
    query_name: str,
    scaler_mean: np.ndarray,
    scaler_scale: np.ndarray,
    *,
    projection_dim: int | None = None,
    projection_seed: int = 42,
) -> tuple[FirstRoundRequest, PartyALocalState]:
    """Main Party A entry point for query preparation: encode, create context, encrypt."""
    query_cluster, query_50_norm = encode_query_vectors(
        query_name,
        scaler_mean,
        scaler_scale,
        projection_dim=projection_dim,
        projection_seed=projection_seed,
    )
    context = create_ckks_context()
    return encrypt_query_vectors(query_cluster, query_50_norm, context)


def prepare_encrypted_query_with_context(
    query_name: str,
    scaler_mean: np.ndarray,
    scaler_scale: np.ndarray,
    context: ts.Context,
    public_context_bytes: bytes | None = None,
    *,
    projection_dim: int | None = None,
    projection_seed: int = 42,
) -> tuple[FirstRoundRequest, PartyALocalState, bytes]:
    """Prepare a query using an existing A-side CKKS context."""
    query_cluster, query_50_norm = encode_query_vectors(
        query_name,
        scaler_mean,
        scaler_scale,
        projection_dim=projection_dim,
        projection_seed=projection_seed,
    )
    encrypted_query_200 = encrypt(query_cluster, context)
    encrypted_query_50 = encrypt(query_50_norm, context)
    if public_context_bytes is None:
        public_context_bytes = serialize_public_context(context)

    first_round_req = FirstRoundRequest(
        public_context_bytes=public_context_bytes,
        encrypted_query_200=encrypted_query_200,
    )
    local_state = PartyALocalState(
        secret_context=context,
        encrypted_query_50=encrypted_query_50,
    )
    return first_round_req, local_state, public_context_bytes


def prepare_tiled_query_batch(
    query_names: Sequence[str],
    scaler_mean: np.ndarray,
    scaler_scale: np.ndarray,
    *,
    context: ts.Context | None = None,
    public_context_bytes: bytes | None = None,
    projection_dim: int | None = None,
    projection_seed: int = 42,
) -> tuple[TiledFirstRoundRequest, TiledPartyALocalState]:
    """Main entry point for V2 2-D tiled batch query preparation."""
    if context is None and public_context_bytes is not None:
        raise ValueError(
            "public_context_bytes cannot be supplied without its private context"
        )

    query_cluster, query_50_norm = encode_query_batch(
        query_names,
        scaler_mean,
        scaler_scale,
        projection_dim=projection_dim,
        projection_seed=projection_seed,
    )
    m = len(query_names)
    layout = make_slot_tile_layout(m)

    if context is None:
        context = create_ckks_context()
    if not isinstance(context, ts.Context) or not context.is_private():
        raise ValueError("context must be a private TenSEAL context owned by Party A")

    if not context.has_relin_keys():
        context.generate_relin_keys()
    expected_public_context = serialize_public_context(context)
    if public_context_bytes is None:
        public_context_bytes = expected_public_context
    else:
        if not isinstance(public_context_bytes, bytes):
            raise ValueError("public_context_bytes must be bytes")
        if public_context_bytes != expected_public_context:
            raise ValueError(
                "public_context_bytes does not match the supplied private context"
            )

    encrypted_query_200 = encrypt_tiled_feature_batch(query_cluster, context, layout)
    encrypted_query_50 = encrypt_tiled_feature_batch(query_50_norm, context, layout)

    first_round_req = TiledFirstRoundRequest(
        public_context_bytes=public_context_bytes,
        encrypted_query_200=encrypted_query_200,
        layout=layout,
    )

    local_state = TiledPartyALocalState(
        secret_context=context,
        encrypted_query_50=encrypted_query_50,
        layout=layout,
        query_50_norm=query_50_norm,
    )

    return first_round_req, local_state


def encode_query_batch(
    query_names: Sequence[str],
    scaler_mean: np.ndarray,
    scaler_scale: np.ndarray,
    *,
    projection_dim: int | None = None,
    projection_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate the clustering query matrix and 50-D fine-matching matrix for a batch."""
    if len(query_names) == 0:
        raise ValueError("query_names list cannot be empty")

    m = len(query_names)
    max_batch = POLY_MODULUS_DEGREE // 2
    if m > max_batch:
        raise ValueError(f"batch_size {m} exceeds maximum allowed {max_batch}")

    try:
        query_200_raw = batch_encode(list(query_names), NUM_PERMUTATIONS_CLUSTER)
        query_50_raw = query_200_raw[:, :NUM_PERMUTATIONS_MATCH].copy()
        query_200_norm_2d = l2_normalize(query_200_raw)
        query_50_norm_2d = l2_normalize(query_50_raw)
        query_cluster = _transform_cluster_query(
            query_200_norm_2d,
            scaler_mean,
            scaler_scale,
            projection_dim,
            projection_seed,
        )
        return query_cluster, query_50_norm_2d
    except Exception as e:
        if isinstance(e, ValueError):
            raise
        raise RuntimeError(f"Failed to batch-encode query vectors: {e}") from e


def prepare_encrypted_query_batch(
    query_names: Sequence[str],
    scaler_mean: np.ndarray,
    scaler_scale: np.ndarray,
    *,
    context: ts.Context | None = None,
    public_context_bytes: bytes | None = None,
    projection_dim: int | None = None,
    projection_seed: int = 42,
) -> tuple[BatchFirstRoundRequest, BatchPartyALocalState]:
    """Main Party A entry point for batch query prep: encode -> context -> vertical SIMD encrypt.

    Args:
        query_names: Sequence of m query names.
        scaler_mean: Party B StandardScaler mean_ of shape (200,).
        scaler_scale: Party B StandardScaler scale_ of shape (200,).
        context: Optional existing CKKS context (with secret key).
        public_context_bytes: Optional pre-serialized public context bytes.

    Returns:
        tuple[BatchFirstRoundRequest, BatchPartyALocalState]:
            - BatchFirstRoundRequest: Round-1 request payload.
            - BatchPartyALocalState: Party A local state.
    """
    query_200_std, query_50_norm = encode_query_batch(
        query_names,
        scaler_mean,
        scaler_scale,
        projection_dim=projection_dim,
        projection_seed=projection_seed,
    )
    m = len(query_names)

    if context is None:
        context = create_ckks_context()

    if public_context_bytes is None:
        # Generate relin keys once when creating a new public context;
        # avoid regenerating when reusing context + public_context_bytes across chunks.
        context.generate_relin_keys()
        public_context_bytes = serialize_public_context(context)

    encrypted_query_200 = encrypt_feature_batch(query_200_std, context)
    encrypted_query_50 = encrypt_feature_batch(query_50_norm, context)

    first_round_req = BatchFirstRoundRequest(
        public_context_bytes=public_context_bytes,
        encrypted_query_200=encrypted_query_200,
        batch_size=m,
    )

    local_state = BatchPartyALocalState(
        secret_context=context,
        encrypted_query_50=encrypted_query_50,
        batch_size=m,
    )

    return first_round_req, local_state
