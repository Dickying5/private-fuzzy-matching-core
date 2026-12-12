"""Computation-graph rewrite experiment: hoist random mask R from the inner loop to the outer layer.

## Algebraic derivation

Current kernel (per tile):
    selected_f = sum_i  Enc(sel_i) * (R * B[i,:,f])
    score      = sum_f  Enc(q_f) * selected_f - tau * R

Because R is **plaintext** and independent of i and f, it can be factored out:
    sum_f Enc(q_f) * ( sum_i Enc(sel_i) * (R * B[i,:,f]) )
  = R * sum_f Enc(q_f) * ( sum_i Enc(sel_i) * B[i,:,f] )
  = R * ( sum_f Enc(q_f) * selected'_f )

Thus score = R * (sim - tau), where sim = sum_f Enc(q_f) * selected'_f and selected'_f excludes R.

## Cost change

- Ciphertext-plaintext multiplications: still k*d (inner) plus 1 for outer R (+1/tile)
- Plaintext NumPy ops: reduced from k*d 4000-element multiplications to 1
- Output: element-wise proportional equivalence rather than bit-identical:
  score_v3 = R*(sim - tau), score_v2 = sum_f q*(R*B) - tau*R.
  Both are equal over the reals, but ciphertext evaluation order introduces small floating-point differences that must be measured.

    python fusion/kernel_v3.py --columns 20 --repeats 3
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

M, K, D = 200, 50, 50


def tiled_batch_matching_v3(cluster_matrix, request, public_context, tau, *, serialize_output=False):
    import tenseal as ts
    import party_b.online_responder as R
    from ckks.tiling import iter_tile_slices, pack_candidate_tile

    matrix = np.asarray(cluster_matrix, dtype=np.float64)
    k, L, d = matrix.shape
    layout = request.layout
    m, T = layout.batch_size, layout.tile_width
    ctx = R._load_tiled_public_context(public_context)
    eq = R._load_tiled_ciphertexts(request.encrypted_query_50, ctx, feature_count=50, layout=layout)
    enc_sel = R._load_tiled_ciphertexts(request.encrypted_selectors, ctx, feature_count=k, layout=layout)

    for _, start, vw in iter_tile_slices(L, layout):
        Rm = R._sample_positive_mask_matrix(m, T)
        Rm[:, vw:] = 1.0
        B_tile = pack_candidate_tile(matrix, layout, start, vw)
        sim = None
        for f in range(d):
            acc = None
            for i in range(k):
                # Do not multiply by R here: plaintext is just the broadcast slice of B
                plain = np.repeat(B_tile[i, :, f][None, :], m, axis=0).reshape(-1)
                term = enc_sel[i] * ts.plain_tensor(plain, dtype="float")
                acc = term if acc is None else acc + term
            term_f = eq[f] * acc
            sim = term_f if sim is None else sim + term_f
        # Once at the outer layer: R * (sim - tau)
        score = sim + ts.plain_tensor((-tau * np.ones(1)).repeat(1)[0:1].tolist() * (m * T), dtype="float")
        score = score * ts.plain_tensor(Rm.reshape(-1), dtype="float")
        yield score.serialize() if serialize_output else score


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--columns", type=int, default=20)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts" / "kernel_v3" / "compare.json")
    args = ap.parse_args()

    try:
        import tenseal as ts
    except ImportError:
        print("tenseal is not installed")
        return 2

    from fusion.bench_kernel_v2 import build_case, make_sampler
    from fusion.kernel_v2 import tiled_batch_matching_v2
    from ckks.tiling import decrypt_tiled_score_tile, iter_tile_slices, make_slot_tile_layout
    from config.params import SIMILARITY_THRESHOLD
    from unittest.mock import patch

    ctx, pub, matrix, req2 = build_case(args.columns)
    sampler, reset = make_sampler()
    layout = make_slot_tile_layout(M)

    def run(fn, **kw):
        reset()
        return list(fn(matrix, req2, pub, tau=SIMILARITY_THRESHOLD, serialize_output=True, **kw))

    def decrypt(tiles):
        return np.concatenate([
            decrypt_tiled_score_tile(b, ctx, layout, w)
            for b, (_, _, w) in zip(tiles, iter_tile_slices(args.columns, layout))
        ], axis=1)

    with patch.object(sys.modules["party_b.online_responder"],
                      "_sample_positive_mask_matrix", side_effect=sampler):
        t2, t3 = [], []
        for _ in range(args.repeats):
            s = time.perf_counter(); a = run(tiled_batch_matching_v2); t2.append(time.perf_counter() - s)
            s = time.perf_counter(); b = run(tiled_batch_matching_v3); t3.append(time.perf_counter() - s)
        da, db = decrypt(a), decrypt(b)

    # Both equal R*(sim - tau) but differ in evaluation order; check numerical agreement first
    diff = float(np.max(np.abs(da - db)))
    scale = float(np.max(np.abs(da))) or 1.0
    sign_agree = float(np.mean(np.sign(da) == np.sign(db)))
    payload = {
        "columns": args.columns, "repeats": args.repeats,
        "v2_median_s": statistics.median(t2), "v3_median_s": statistics.median(t3),
        "v2_all": t2, "v3_all": t3,
        "max_abs_diff": diff, "relative_diff": diff / scale, "sign_agreement": sign_agree,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"tiles={len(a)}  v2={statistics.median(t2):.3f}s  v3={statistics.median(t3):.3f}s  "
          f"ratio={statistics.median(t2)/statistics.median(t3):.3f}x")
    print(f"max|diff|={diff:.3e} (relative {diff/scale:.2e})  sign_agreement={sign_agree:.4f}")
    print(f"outputs -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
