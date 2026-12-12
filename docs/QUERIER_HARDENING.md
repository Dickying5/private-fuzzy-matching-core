# Querier Hardening: What a Dishonest Querier Can Still Learn

Status: implemented for the multi-attribute CKKS track (serial and batched),
budget/audit gate for both tracks, design only for the weighted-PSI in-circuit
input check. Code: `core_ckks/hardening/`, `core_ckks/multi_attribute/hardened.py`,
`core_psi/weighted_psi_py/budget_gate.py`. Tests: `tests/`.

## 1. Threat model

* **Querier (Party A) may deviate.** It controls everything it encrypts or
  inputs: the Round 1 cluster query, the Round 2 match query and selectors in
  the CKKS track, and Bob's query records in the weighted PSI track. Its goal
  is to learn database content (records, centroids) or to probe membership
  beyond legitimate screening. In AML sharing this is the main risk: the
  database is the valuable asset.
* **Database holder (Party B) is semi-honest**, as before. Nothing here adds
  protection against a malicious B.
* A *principal* is an authenticated querier identity supplied by the
  deployment (mTLS, API key owner). The code does not authenticate anyone.

## 2. What the legacy path gives a dishonest querier

| Leak | Where | Consequence |
| :--- | :--- | :--- |
| Raw centroid scores | `multi_attribute/batched_protocol.py` `compare_batch_centroids` + `_decrypt_tiles` (A decrypts and ranks itself); same in `protocol.py` `compare_multi_to_centroids` | Probing with basis vectors e_i recovers every centroid coordinate exactly (`test_legacy_round1_leaks_centroid_coordinates`). |
| Unchecked query norm | Round 2 accepts any encrypted match query | Scaling the query by λ lowers the effective threshold to τ/λ; binary search on λ reads `<V, u>` for any direction u, i.e. record coordinates (`test_norm_amplification`, legacy half). |
| Unchecked selector | Round 2 accepts any encrypted selector | `2·e_c` doubles every score; mixtures average candidates (`test_selector_amplification`, legacy half). |
| No budget | nowhere in the repo | Every one of the above can be repeated without limit, unlogged. |
| Track B admission | `weighted_psi_protocol.cpp` `decode()` + admission circuit ANDs two self-declared validity bits | A dishonest Bob declares "valid" and feeds out-of-range or over-norm name coordinates, with the same amplification effect. |

## 3. What is achievable without ZK proofs (implemented)

### 3.1 Round 1: rank-only scores

For each query (each batched lane) B draws a fresh permutation `π` of the k
centroids and a positive affine map `x ↦ a·x + b`
(`a` log-uniform in [1, 1000], `b` uniform in [−1000, 1000]). A decrypts
`a·<q, c_π(j)> + b` at position `j`. Because `a > 0`, the top-p positions are
exactly the legacy top-p clusters (`test_batch_matches_plaintext_reference`).
`a` is folded into the plaintext centroids; no extra multiplicative depth.

Still leaks: the ranking (needed), and every affine-invariant statistic of the
k masked scores of one query (ratios of gaps, skewness). Positions cannot be
lined up across queries because `π` is fresh, so the e_i attack yields k
shuffled, rescaled numbers per probe instead of a centroid column. Whether
many such multisets allow recovery of the centroid set by a moment method is
not analysed here; the budget bounds how many a querier gets. A also no longer
learns cluster IDs.

### 3.2 Round 2: validity binding

A appends a slack coordinate so that its match query has unit norm,
`q' = [q, sqrt(1 − ||q||²)]` (encoded records have `||q||² = Σ present weights ≤ 1`;
B's candidates carry 0 in the slack slot, so scores do not change). Selectors
are one-hot over positions. Each Round 2 output slot becomes

```
z = m·(<cand, q> − τ) + Σ_j r_j·s_j(s_j − 1) + r_0·(Σ_j s_j − 1)² + r_n·(||q'||² − 1)
```

with `m ∈ [1, 10]` as before and fresh `r_* ∈ [−20, 20]` per output slot.
All terms are at multiplicative depth 2, the same as the score (the CKKS chain
`[60, 40, 40, 60]` allows exactly 2). `s_j(s_j − 1) = 0` for all j with random
weights forces every entry to {0, 1}; with `Σ s_j = 1` that is exactly one-hot.

* Honest inputs: the extra terms are CKKS noise. Measured honest norm error
  ~3e-7 at match_dim ≈ 300, so the check contributes ≤ ~6e-6, well under the
  1e-4 decision epsilon. Hardened and legacy decisions were identical on every
  synthetic run (tests and `scripts/bench_querier_hardening.py`).
* A query with `||q|| > 1` cannot be padded (the slack would be imaginary); a
  non-binary selector cannot hide either. The output becomes noise of random
  sign, fresh per slot (`test_norm_amplification`, `test_selector_amplification`,
  `test_batched_round2_rejects_amplified_lane`).
* The check is soft, not a proof. A deviation δ in `||q'||²` lifts a score by a
  factor ≈ 1 + δ/2 while adding noise of magnitude up to 20·δ. Lifting a
  score `s` to τ needs `δ ≈ 2(τ − s)/s`, which buries the result under noise
  roughly 40·(τ − s)/s, far larger than the masked signal near the threshold.
  Raise `CHECK_MASK_MAX` only after re-measuring honest noise at the target
  match_dim (it grows with dimension; at match_dim ≈ 1900 it has not been
  measured here).

Cost: in the serial path the position-to-cluster mapping is free (B reorders
rows). In the batched path each lane has its own permutation, so the legacy
sparse cluster skipping is replaced by a dense loop over positions:

| synthetic run | k | legacy | hardened | decisions |
| :--- | :--- | :--- | :--- | :--- |
| 1,000 records, 20 queries, top-3 | 31 | 15.3 s, 3,198 ct-pt | 30.7 s, ≤ 9,486 ct-pt | identical |
| 4,000 records, 20 queries, top-3 | 63 | 30.1 s, 9,683 ct-pt | 110.1 s, ≤ 77,112 ct-pt | identical |

Wire size is unchanged within 0.2% (one extra slack feature). These are
synthetic names on a cloud VM; they show relative cost only. The slowdown
grows roughly with k (2.0x at k = 31, 3.7x at k = 63), so at the 10K-record
scale (k ≈ 100 to 140) expect several times the legacy Round 2 time. Options
if that is too slow: share one permutation across a batch (free, but positions
then line up across the lanes of one batch, which weakens 3.1 against a
querier that sends crafted probes in one batch), or smaller batches.

### 3.3 Budget, round binding, audit

`QueryGuard` runs before any homomorphic work:

* per-principal sliding-window budget and optional lifetime cap
  (one batched lane = one query), max lanes per request, max probes;
* Round 2 only with a single-use ticket from Round 1 for the same principal,
  CKKS session and lane count, before it expires; any mismatch burns the
  ticket. This stops skipping Round 1 (and the budget) and replaying Round 2;
* append-only JSON-lines audit log, each entry hashed with the previous one;
  `verify_audit_chain` detects edits and deletions. The log never holds query
  content or live tickets.

`budget_gate.admit_job` applies the same budget to weighted-PSI jobs (charges
`nq` from Alice's own header before the role process starts).

## 4. What needs heavier machinery (not done)

| Gap | Why it stays open | What would close it |
| :--- | :--- | :--- |
| Valid-looking adaptive queries | Any unit-norm vector passes the check, so a querier can still hill-climb on hit bits and read masked magnitudes, within its budget | ZK proof that the ciphertext encrypts the encoding of *some* string (MinHash + hashed blocks): research-level; practical step is lattice range/norm proofs |
| Masked magnitudes in Round 2 | A decrypts `m·(score − τ)` per candidate | Return only the hit bit: CKKS→Yao conversion or a comparison circuit so A gets one bit per query |
| Ranking and score-shape leakage in Round 1 | Order is needed for top-p | Calibrated noise on Round 1 (DP-style), trading cluster recall |
| Track B malicious Bob | Semi-honest Yao/ABY, no input consistency across chunks | Malicious-secure 2PC (authenticated garbling) or at least the in-circuit check below |
| Identity / Sybil | Budget is per principal | Deployment authentication and onboarding |

## 5. Track B: in-circuit input check (design, not implemented)

Not implemented because this repository cannot build the C++ track
(volePSI, a patched ABY image and the fixture generator are not included), and
an unbuilt change to garbled-circuit code would be worse than none.

Specification for `weighted_psi_protocol.cpp`:

1. Input Bob's 50 name coordinates **once per bin** as 16-bit Yao inputs
   (the bit width itself enforces `q_j < 65536`), and reuse those wires for all
   `cap` candidates of the bin instead of fresh `PutINGate` calls per pair.
2. Zero-extend to 38 bits, compute `Σ q_j²` in Yao (50 multiplications), and
   `valid_q = (Σ q_j² ≤ MAX_NORM) AND q[56]`.
3. AND `valid_q` into `eligible` for every pair of the bin, so an invalid
   query can never produce a hit or a gray bit.
4. Feed the same wires into the arithmetic dot product via Y2A instead of a
   separate arithmetic input, so the checked value is the scored value.
5. Keep the existing admission gate for public-shape errors only.

Expected cost ≈ 50 × 38² AND gates per bin plus one Y2A per coordinate; this
needs measuring. Bob can still use a different valid query per bin, which is
equivalent to asking a different valid question and is covered by the budget.

The gray-zone global abort (review item 2) is unchanged by this work.

## 6. Not covered by this change

* The single-attribute legacy path (`party_a/`, `party_b/online_responder.py`)
  still returns raw centroid scores. The same Round 1 masking applies there.
* `run_multi_attribute_batch` and `run_multi_attribute_protocol` are kept
  unchanged for comparison; production callers should use the `hardened`
  module.
* Numbers quoted elsewhere in `docs/` (RLdata, Fused-10K) come from the
  original experiment repository and cannot be reproduced here: the datasets
  are not included.

## 7. Running the tests

```
pip install -r core_ckks/requirements.txt scipy pytest
python -m pytest -q tests
python scripts/bench_querier_hardening.py --records 1000 --queries 20 --probes 3
```
