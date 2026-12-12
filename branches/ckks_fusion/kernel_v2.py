"""Experimental kernel branch: semantically identical to baseline, changing only how plaintext operands are passed.

## Motivation

In measurements (25 tiles -> 83.06 s online phase), `round2_b_kernel` accounts
for 96.5% of runtime; inside the kernel, each tile performs k*d = 2,500 ct-pt
multiplications, accounting for 98% of all multiplications (the dot product
takes only d = 50). A single ct-pt multiplication takes ~1.08 ms and barely
varies with plaintext length (500 -> 4000 elements differs by only 0.2 ms),
indicating execution is close to the NTT lower bound.

The remaining reducible cost is **per-call fixed overhead**: TenSEAL's `*`
converts a Python list into a `plain_tensor` internally. Passing
`ts.plain_tensor` directly avoids repeated list materialization.

## Semantic guarantees

- Same mask sampler, same tile order, and same accumulation order;
- Output remains one score ciphertext per tile with identical values (verified element-wise by `bench_kernel_v2.py`);
- Unchanged leakage profile: still an encrypted one-hot selector, so B does not learn the selected cluster.
"""

from __future__ import annotations

import numpy as np
import tenseal as ts

from ckks.tiling import iter_tile_slices, pack_candidate_tile
from config.params import SIMILARITY_THRESHOLD
from party_b import online_responder as R


def tiled_batch_matching_v2(
    cluster_matrix: np.ndarray,
    request,
    public_context,
    tau: float = SIMILARITY_THRESHOLD,
    *,
    serialize_output: bool = False,
):
    matrix = np.asarray(cluster_matrix, dtype=np.float64)
    if matrix.ndim != 3 or matrix.shape[2] != 50:
        raise ValueError("Invalid cluster_matrix shape")
    k, L, d = matrix.shape
    layout = request.layout
    m, T = layout.batch_size, layout.tile_width
    context = R._load_tiled_public_context(public_context)
    enc_query_50 = R._load_tiled_ciphertexts(
        request.encrypted_query_50, context, feature_count=50, layout=layout
    )
    enc_selectors = R._load_tiled_ciphertexts(
        request.encrypted_selectors, context, feature_count=k, layout=layout
    )
    for _, start, valid_width in iter_tile_slices(L, layout):
        Rm = R._sample_positive_mask_matrix(m, T)
        Rm[:, valid_width:] = 1.0
        B_tile = pack_candidate_tile(matrix, layout, start, valid_width)
        selected_features = []
        for f in range(d):
            acc_f = None
            for i in range(k):
                plain_i = (B_tile[i, :, f] * Rm).reshape(-1)
                # Sole change: pass plain_tensor directly to avoid TenSEAL re-converting Python lists
                term = enc_selectors[i] * ts.plain_tensor(plain_i, dtype="float")
                if acc_f is None:
                    acc_f = term
                else:
                    acc_f += term   # in-place to avoid k-1 extra ciphertext allocations
            selected_features.append(acc_f)
        score_tile = enc_query_50[0] * selected_features[0]
        for f in range(1, d):
            score_tile += enc_query_50[f] * selected_features[f]
        flat_R = (Rm.reshape(-1) * -tau).astype(np.float64)
        score_tile = score_tile + ts.plain_tensor(flat_R, dtype="float")
        yield score_tile.serialize() if serialize_output else score_tile
