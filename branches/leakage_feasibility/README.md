# Round-1 Leakage Feasibility Study (Track A, clustered CKKS)

**Question.** Does Round 1 of the clustered CKKS protocol (arXiv:2407.19979 design, plus this project's multi-attribute Schema V2) let the querier, Party A, learn about records in Party B's database that A never matched?

**What A holds, per the code**
- B's `StandardScaler` mean and scale. `party_b/offline_prep.py::fit_scaler` exposes them so that A can standardize its queries.
- For every query, the plaintext scores `<(q - mu)/sd, c_j>` against all k centroids. `compare_multi_to_centroids` computes them without a mask, and A decrypts them with `_decrypt_centroid_scores`.

**Method**
- Round 1 is simulated in plaintext as `S = Q_std @ C.T + noise`. Party B's index is built with the project's own code: `prepare_party_b_multi_offline`, spherical k-means with k = sqrt(n).
- Simulated noise has std 3e-5. The real TenSEAL Round-1 path, run on 20 queries per setting, gave a max error of 5.0e-6 and an rms of 3.8e-6, so the simulation is about 8x noisier than the real protocol.
- **Passive attack.** Least squares over A's ordinary screening queries.
- **Active attack.** A encrypts standardized basis vectors instead of names, which takes d queries.
- **Membership test.** A robust lower-envelope fit separates occupied hash buckets from empty ones in each reconstructed centroid. The scaler converts the excess above the envelope into a member fraction.
- **Targets.** 2,000 members, all B records that A never queried, and 2,000 non-members.
- **Data.** A synthetic stand-in population (`synth_data.py`) with the same schema as Fused Multilingual 10K. Party B has n_B = 10,000 records. Party A has a 16,000-query stream with 1% true overlap.
- **Seeds.** Three seeds: 20261208, 7 and 1234.

## Results (mean ± std over 3 seeds; full table in `results_summary.md`)

| Setting | Leakage after saturation | Queries to saturate |
|---|---|---|
| Name only (original paper's setting), name membership | AUC 0.603 ± 0.012, TPR@1%FPR 2.7% | 200 (= dim) |
| Multi-attribute, scaler only (0 queries), tuple membership | AUC 0.592 ± 0.005 | 0 |
| Multi-attribute, passive, name + DOB + city + phone tuple (routed) | **AUC 0.990 ± 0.003**, TPR@1%FPR 0.93 ± 0.07, TPR@0.1%FPR 0.41 ± 0.09 | ~3,000 ordinary queries |
| Same, at the natural threshold `f > 0.5 / max_size` (A knows max_size) | **TPR 98.7%, FPR 1.1%** | ~3,000 |
| Multi-attribute, DOB + phone only, no name, scan all clusters | AUC 0.971 ± 0.006 | ~3,000 |
| Multi-attribute, name membership only | AUC 0.783 ± 0.011 | ~3,000 |
| Active attack (3,272 crafted queries) | same as passive saturation | 3,272 |

**Noise robustness (seed 20261208).** The passive tuple AUC stays at 0.98–0.985 for noise std from 1e-4 up to 1e-2, which is about 2,500x the real CKKS error. The active attack drops to AUC 0.79 at 1e-2, because each coordinate is observed only once.

**Closeness.** The Spearman correlation between A's best Round-1 score and the true best similarity, on non-hit queries, is 0.20 for name only and -0.39 for multi-attribute. This leak is weak to moderate, not the headline.

## Reading

1. The leak is real, but where it lives matters. The paper's original name-only design leaks weakly under this attack. The project's multi-attribute extension leaks almost completely: hashed one-hot blocks inside data-dependent centroids, combined with unmasked Round-1 scores, make each centroid a per-cluster histogram of DOB, phone and city buckets.
2. The attack needs no deviation from the protocol. About 3,000 ordinary screening queries are enough, and the test is offline, unlimited and invisible to Party B.

## After the engineering fixes (`after_fix/`, 3 seeds, same populations)

Two leaks were engineering bugs and are fixed in `core_ckks` (regression tests in `core_ckks/tests/test_leakage_fixes.py`; full diff in `engineering_fixes.patch`):

1. **Scaler sent to A.** B now folds its scaler into its centroids (`c'_j = c_j / sd`, offset `beta_j = -<mu, c'_j>`). Round-1 scores and rankings are unchanged; TenSEAL error on the fixed build is at most 1e-5.
2. **Early stop drove B.** B's Round-2 responders are lazy generators, and the drivers stopped pulling them at A's first hit. In a 64-record multi-attribute run with 4 probes, B shipped 131 KB for a matching query and 6.3 MB for a non-matching one, so B learned A's output from traffic volume. B now always runs `probes x max_size` columns; both cases ship 6,298,368 bytes.

What the fixes do to the Round-1 attack (`after_fix/results_summary.md`):

| Multi-attribute, tuple membership (routed) | Before | After, naive attacker | After, population-prior attacker |
|---|---|---|---|
| 0 queries (scaler only), AUC | 0.592 | 0.5 (nothing sent) | 0.5 (nothing sent) |
| Passive 4,000 queries, AUC | 0.990 | 0.939 | **0.988** |
| Passive 4,000 queries, TPR@1%FPR | 0.93 | 0.06 | **0.90** |
| Active, TPR@1%FPR | 0.94 | 0.06 | **0.94** |

The naive attacker's collapse at low FPR is an artifact of that attacker, not protection. A attacker that substitutes public population statistics for B's scaler recovers the pre-fix leak. **The main leak is the unmasked Round-1 scores, which is a protocol problem; the engineering fixes do not touch it.** Name-only leakage is unchanged (AUC 0.603).

`run_feasibility.py` models the pre-fix build and now refuses to run against the fixed core; use `run_after_fix.py` and `summarize_after_fix.py`.

## Limitations

- **Synthetic data.** Names are romanized combinations, DOB is uniform over 1940–2005, cities follow a Zipf distribution, and phones are unique. The exact-attribute result depends mainly on attribute cardinality, cluster size (44–220) and buckets per block (512). The name-part numbers may change on real names.
- **Exact attributes.** A is assumed to know the targets' attributes exactly, with no typos.
- **No full real-transcript attack.** The full-scale attack was not run on real TenSEAL transcripts. Only the error magnitude was verified, on 20 + 20 queries.
- **Single configuration.** Only one setup was tested: k = sqrt(n), 2 × 512 buckets, no aliases. Mitigations are not evaluated yet.

## Reproduce

```bash
cd private-fuzzy-matching-core
python3 -m venv .venv && .venv/bin/pip install -r core_ckks/requirements.txt
cd branches/leakage_feasibility
../../.venv/bin/python run_feasibility.py --seed 20261208 --noise 3e-5 --spotcheck 3 --out results_seed20261208.json
../../.venv/bin/python summarize.py            # pre-fix results (needs the pre-fix core)
for s in 7 20261208 1234; do ../../.venv/bin/python run_after_fix.py --seed $s --out after_fix/results_seed$s.json; done
../../.venv/bin/python summarize_after_fix.py
../../.venv/bin/python ../../core_ckks/tests/test_leakage_fixes.py
```
