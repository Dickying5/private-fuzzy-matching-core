"""Structurally refactored kernel: vectorized plaintext precomputation + balanced-tree reduction.

## Two structural changes (preserving semantics, shape, and leakage profile)

1. **Vectorized plaintext precomputation**: The original implementation computes
   `(B_tile[i,:,f] * Rm).reshape(-1)` separately for each (i, f), totaling
   k*d = 2,500 NumPy broadcasts. Here we compute the whole block per feature:
   `Pf = B_tile[:, :, f][:, None, :] * Rm[None, :, :]` -> (k, m*T),
   reducing 2,500 calls to 50.

2. **Balanced-tree selector reduction**: The original implementation uses a
   serial chain `((((t0+t1)+t2)+...)+t49)`. Pairwise tree reduction reduces the
   dependency depth from k-1 to ceil(log2 k). The number of additions stays
   unchanged (k-1), while ciphertext allocation order changes and may affect
   memory and cache behavior.

Semantics are identical: addition is associative, and ct-ct addition consumes no modulus levels.
"""
from __future__ import annotations

import numpy as np
import tenseal as ts

from ckks.tiling import iter_tile_slices, pack_candidate_tile
from config.params import SIMILARITY_THRESHOLD
from party_b import online_responder as R


def _tree_sum(terms):
    """Balanced-tree reduction (order-preserving pairwise summation)."""
    level = list(terms)
    while len(level) > 1:
        nxt = []
        for i in range(0, len(level) - 1, 2):
            nxt.append(level[i] + level[i + 1])
        if len(level) % 2:
            nxt.append(level[-1])
        level = nxt
    return level[0]


def tiled_batch_matching_struct(
    cluster_matrix, request, public_context, tau: float = SIMILARITY_THRESHOLD,
    *, serialize_output: bool = False,
):
    matrix = np.asarray(cluster_matrix, dtype=np.float64)
    k, L, d = matrix.shape
    layout = request.layout
    m, T = layout.batch_size, layout.tile_width
    ctx = R._load_tiled_public_context(public_context)
    enc_q = R._load_tiled_ciphertexts(request.encrypted_query_50, ctx, feature_count=d, layout=layout)
    enc_sel = R._load_tiled_ciphertexts(request.encrypted_selectors, ctx, feature_count=k, layout=layout)

    for _, start, vw in iter_tile_slices(L, layout):
        Rm = R._sample_positive_mask_matrix(m, T)
        Rm[:, vw:] = 1.0
        B = pack_candidate_tile(matrix, layout, start, vw)     # (k, T, d)

        feats = []
        for f in range(d):
            # Compute plaintexts for all clusters under this feature in one broadcast: (k, m, T) -> (k, m*T)
            Pf = (B[:, :, f][:, None, :] * Rm[None, :, :]).reshape(k, m * T)
            terms = [enc_sel[i] * ts.plain_tensor(Pf[i], dtype="float") for i in range(k)]
            feats.append(_tree_sum(terms))

        score = enc_q[0] * feats[0]
        for f in range(1, d):
            score += enc_q[f] * feats[f]
        score += ts.plain_tensor((Rm.reshape(-1) * -tau).astype(np.float64), dtype="float")
        yield score.serialize() if serialize_output else score


def tiled_batch_matching_struct_serial(
    cluster_matrix, request, public_context, tau: float = SIMILARITY_THRESHOLD,
    *, serialize_output: bool = False,
):
    """Keep only vectorized plaintext precomputation; keep incremental accumulation (avoids holding k ciphertexts at once)."""
    matrix = np.asarray(cluster_matrix, dtype=np.float64)
    k, L, d = matrix.shape
    layout = request.layout
    m, T = layout.batch_size, layout.tile_width
    ctx = R._load_tiled_public_context(public_context)
    enc_q = R._load_tiled_ciphertexts(request.encrypted_query_50, ctx, feature_count=d, layout=layout)
    enc_sel = R._load_tiled_ciphertexts(request.encrypted_selectors, ctx, feature_count=k, layout=layout)

    for _, start, vw in iter_tile_slices(L, layout):
        Rm = R._sample_positive_mask_matrix(m, T)
        Rm[:, vw:] = 1.0
        B = pack_candidate_tile(matrix, layout, start, vw)
        feats = []
        for f in range(d):
            Pf = (B[:, :, f][:, None, :] * Rm[None, :, :]).reshape(k, m * T)
            acc = enc_sel[0] * ts.plain_tensor(Pf[0], dtype="float")
            for i in range(1, k):
                acc += enc_sel[i] * ts.plain_tensor(Pf[i], dtype="float")
            feats.append(acc)
        score = enc_q[0] * feats[0]
        for f in range(1, d):
            score += enc_q[f] * feats[f]
        score += ts.plain_tensor((Rm.reshape(-1) * -tau).astype(np.float64), dtype="float")
        yield score.serialize() if serialize_output else score
