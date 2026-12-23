# Private Fuzzy Matching Core

**Cross-institution name screening where neither side reveals its data, names may be misspelled or written in another script, and every query leaves signed, auditable evidence.**

[![tests](https://github.com/Dickying5/private-fuzzy-matching-core/actions/workflows/tests.yml/badge.svg)](https://github.com/Dickying5/private-fuzzy-matching-core/actions/workflows/tests.yml)
[![license](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)
![status](https://img.shields.io/badge/status-research%20prototype-orange)
![python](https://img.shields.io/badge/python-3.11-blue)
![c++](https://img.shields.io/badge/C%2B%2B-volePSI%20%7C%20EMP%20%7C%20ABY-blue)
![crypto](https://img.shields.io/badge/crypto-CKKS%20%7C%20circuit--PSI%20%7C%20garbled%20circuits-6f42c1)

English · [中文说明](README.zh-CN.md)

Bank A needs to know whether a person it is investigating is a customer of Bank B. Today that question is either not asked (privacy and secrecy law) or asked in plaintext (the subject leaks, and B's staff may tip the customer off). Exact hashing does not help, because the same person is *Mohammed Al-Hassan*, *Muhammad Alhasan* and *محمد الحسن* in three systems.

This repository implements the two-party protocols that answer the question privately and fuzzily, plus the accountability layer a regulated deployment needs around them:

- **A learns only the decision** for each subject it screens (hit or miss; hit, gray zone or miss on the three-way branch), never B's records or cluster structure.
- **B learns nothing about the subject**, the case, or whether anything matched, so its operational staff cannot tip anyone off.
- **After a hit**, A holds a pseudonymous token that only B's compliance unit can resolve, on a signed, case-bound request, after re-checking that the record really matched.
- **Every step is attributable**: signed authorizations, a Merkle transparency log, receipts and cosigned checkpoints that a regulator can audit without either party's secrets.

<p align="center"><img src="docs/figures/overview.svg" alt="Who learns what: Bank A, Bank B's matching service, B's compliance unit, the transparency log and a regulator" width="100%"></p>

## Contents

- [Why this is hard](#why-this-is-hard)
- [Highlights](#highlights)
- [Threat model](#threat-model)
- [Architecture](#architecture)
- [Results](#results)
- [What did not work](#what-did-not-work)
- [Status](#status)
- [Roadmap](#roadmap)
- [Quick start](#quick-start)
- [Repository layout](#repository-layout)
- [References](#references)

## Why this is hard

| Requirement | Why the obvious approach fails |
| :--- | :--- |
| Fuzzy, multilingual names | Hash-based PSI only finds byte-identical strings. Real lists differ by typos, transliteration, word order, missing middle names and script. |
| Multi-attribute evidence | A name alone produces too many false alerts. DOB, city and phone must be weighed, and any of them can be missing or wrong. |
| Querier privacy | The subject of an AML investigation is itself sensitive. Telling B who is being looked at can breach secrecy and anti-tipping-off rules. |
| List-holder privacy | B's customer list is the valuable asset. A must not be able to read it out through crafted queries. |
| Accountability | Regulators need to know who asked what, under which legal basis, and that nobody went fishing. Cryptography alone gives none of that. |
| Recall | In screening, a missed true match is a compliance incident; a false alert only costs review time. The candidate stage must not silently drop matches. |

## Highlights

1. **Two complete cryptographic back ends, compared head to head.** A homomorphic track (CKKS, Python/TenSEAL) and a circuit-PSI track (volePSI `RsCpsi` with EMP and ABY garbled circuits, C++), run on the same benchmarks. On single-attribute fuzzy names (RLdata10000) the PSI track answered **22x faster with higher F1** (7.7 s vs 169.8 s, F1 0.822 vs 0.781). [Details](docs/EXPLORATION_BRANCHES.md#branch-6-single-attribute-fused-secure-filter-vs-ckks-rldata10000)
2. **Multilingual, multi-attribute screening under real 2PC.** Names in accented and plain Latin, Arabic, Han, Burmese and mixed scripts, plus DOB, city and phone, scored as one weighted dot product. The full weighted-PSI protocol on 10,000 entities and 200 queries reached **100% precision and 84.4% recall** (86.3% with script aliases) and **matched a plaintext full scan on 200 of 200 queries**. [Details](docs/EXPLORATION_BRANCHES.md#branch-7-multi-attribute-weighted-psi-full-protocol-10k-entities--200-queries)
3. **Exact integer scoring with a lossless blocking guarantee.** The PSI track scores in Q16 fixed point inside a Yao circuit and derives its blocking keys from an exact integer inequality, so no accept or borderline pair can be pruned before scoring. Pairs inside a tolerance band trigger a gray-zone guard instead of a coin flip. [Details](docs/ARCHITECTURE_AND_METHODS.md#key-mathematical--engineering-details-track-b2)
4. **We attacked our own protocol, then closed the holes.** Against a dishonest querier the baseline CKKS protocol leaks every centroid coordinate (basis-vector probing) and lets the querier lower the threshold by inflating its query or selector. Each attack has a test that succeeds on the legacy path and fails on the hardened one. The fixes: rank-only Round 1 with a fresh permutation and affine mask per query, and a depth-2 validity check that turns any out-of-range input into random-sign noise. [Details](docs/QUERIER_HARDENING.md)
5. **Residual leakage is quantified.** For the optional speed switch (shared permutations in shuffle groups) we derive the attack cost, about `d·s/(s−1)` crafted queries to recover the centroids up to a per-coordinate affine map, and keep the safe setting as the default. Every remaining leak is listed with what would close it. [Details](docs/QUERIER_HARDENING.md#34-shuffle-groups-speed-switch-off-by-default)
6. **An accountability layer designed around AML rules.** Ed25519-signed, case-bound query authorizations with committed (not disclosed) case references; an RFC 6962 Merkle transparency log with signed checkpoints, receipts, inclusion and consistency proofs; cosigning by the querier and an optional regulator witness; X25519 escrow so that only the compliance unit can resolve a hit; and a disclosure desk with eight checks, including a plaintext re-check that blocks fishing. Measured overhead on the batch path: **about 1%** (16.2 s vs 16.0 s, receipts about 5 KB per batch, synthetic data). [Details](docs/ACCOUNTABILITY_AND_DISCLOSURE.md)
7. **Design decisions follow measurements, including negative results.** Balanced clusters matter more than better clusters for CKKS cost; aligned-character hashing hurt; random projection lost recall. These are documented next to the wins, and they drove the decision to make keyed PSI lookup the mainline. [Details](#what-did-not-work)

## Threat model

| Party | Assumed behaviour | Learns | Enforced by | Still open |
| :--- | :--- | :--- | :--- | :--- |
| **A, querier** | May deviate: crafted Round 1 vectors, inflated queries or selectors, unlimited querying | Per-subject decision; on the CKKS path also masked Round 2 magnitudes and the centroid *ranking* | Rank-only Round 1, Round 2 validity binding, per-principal budget with single-use tickets, signed case-bound authorizations | Adaptive valid-looking queries within budget; masked magnitudes (1-bit output is on the three-way branch) |
| **B, list holder** | Semi-honest | Who asked, when, batch size, legal-basis and purpose codes; never the subject or the result | CKKS semantic security or circuit-PSI; escrow sealed to compliance; digest-only log | Malicious B (completeness of its scan); timing and volume metadata |
| **B compliance unit** | Trusted for disclosure, audited | The subject and record, only after a valid disclosure request | Eight-check disclosure desk; signed, logged decisions | Retention and transfer rules are deployment policy |
| **Regulator or witness** | Honest auditor | Hashes, codes, signatures | Third-party verification with `audit_log()` | Key management and onboarding are deployment matters |

Full analysis: [QUERIER_HARDENING.md](docs/QUERIER_HARDENING.md) §1–4 and [ACCOUNTABILITY_AND_DISCLOSURE.md](docs/ACCOUNTABILITY_AND_DISCLOSURE.md) §3.3, §5.

## Architecture

<p align="center"><img src="docs/figures/pipeline.svg" alt="Matching pipeline: records, normalization, encoding, candidate recall on two tracks, private scoring, decision" width="100%"></p>

**Shared front end.** Unicode folding and `anyascii` transliteration put every script into one matching space; script-variant aliases index native and romanized forms of each entity (10,000 entities → 15,209 candidates). Names become character-trigram MinHash signatures, exact fields become hashed blocks, and each block is scaled by √wᵢ so that a single dot product equals the weighted score `S = Σ wᵢ · simᵢ`. Weights and thresholds are frozen on an entity-disjoint calibration split.

**Track A, CKKS** (`core_ckks/`). B clusters its records offline with spherical k-means and pads every cluster to one size. Round 1 routes the encrypted query to the top-p clusters; Round 2 scores the query against those clusters under an encrypted one-hot selector, with queries packed across SIMD slots in 2D tiles and a session-reused public context. The hardened and accountable variant is shown below.

**Track B, circuit PSI** (`core_psi/`). Candidate pairs are found by private keyed lookup (`RsCpsi` from volePSI), which outputs secret-shared hit indicators and payloads that are never opened. A Yao circuit (ABY, or EMP for the single-attribute filter) recomputes the exact score from the shares and opens only the decision. Cross-chunk state stays secret-shared, so nothing leaks between chunks.

<p align="center"><img src="docs/figures/protocol.svg" alt="Sequence diagram of the hardened, accountable CKKS batch" width="100%"></p>

<p align="center"><img src="docs/figures/accountability.svg" alt="Transparency log and the eight disclosure checks" width="100%"></p>

## Results

<p align="center"><img src="docs/figures/results.svg" alt="Four panels: CKKS vs PSI latency, weighted PSI accuracy, hardening cost, candidate-stage loss" width="100%"></p>

| Experiment | Setting | Result | Source |
| :--- | :--- | :--- | :--- |
| CKKS vs PSI, single attribute | RLdata10000, 200 fuzzy queries, top-1 | PSI 7.7 s and F1 0.822 vs CKKS 169.8 s and F1 0.781; traffic 300 vs 172 MB | [EXPLORATION_BRANCHES.md](docs/EXPLORATION_BRANCHES.md), branch 6 |
| Weighted PSI, 4 attributes | 10K multilingual entities, 200 queries, 2 vCPU and 3 GiB per party | P 100%, R 84.38%, F1 91.53%; 196.7 s, 8.34 GiB; 200/200 plaintext parity | same, branch 7 |
| Same, with script aliases | 15,209 candidates | R 86.25%, F1 92.62%; 347.9 s, 15.83 GiB | same, branch 7 |
| Querier hardening cost | synthetic, 4,000 records, k = 63, 20 queries | 35.0 s legacy, 108.7 s with per-query shuffles, 34.3 to 94.8 s with shuffle groups; identical decisions | [QUERIER_HARDENING.md](docs/QUERIER_HARDENING.md) §3.4 |
| Accountability overhead | synthetic, 1,000 records, 8 lanes, top-3 | 16.0 s → 16.2 s; receipts about 5 KB per batch | PR #2 |
| Candidate-stage loss | synthetic, 10,000 records | CKKS top-3 clusters miss 17.0% of true matches; PSI with name-LSH and DOB keys misses 0.17 to 0.33% while comparing about 1% of the list | [TRACK_COMPARISON.md](https://github.com/Dickying5/private-fuzzy-matching-core/blob/compare-tracks/docs/TRACK_COMPARISON.md) on branch `compare-tracks` |

How to read these numbers:

- The RLdata10000 and Fused Multilingual 10K results come from the project's original experiment repository. The datasets and the C++ build environment are not part of this export, so they cannot be re-run from this repository yet; making them reproducible is roadmap step 3.
- The hardening, accountability and candidate-loss numbers use synthetic names and can be re-run with the scripts named in their documents. They show relative cost on one cloud VM, not production latency.
- No result here comes from production data or a live deployment.

## What did not work

| Idea | Outcome | Lesson |
| :--- | :--- | :--- |
| FAISS E-Means instead of k-means | Faster offline, but the largest cluster grew from 323 to 476 and online CKKS time rose 1.52x | For private padded batching, cluster *balance* dominates cost |
| Aligned per-character hashing for near-exact fields | Net negative; off by default | Kept as opt-in only |
| Random projection to 128 dims in Round 2 | Recall 0.78 → 0.76 at k = 50; k = 100 recovers recall at twice the latency | Not worth it on this data |
| More Round 1 probes | Top-20 clusters still miss about 10% of true matches at 10K records | Cluster routing cannot reach 99% recall, which motivated the switch to keyed lookup |
| Raw MinHash values as cosine coordinates | Unrelated names score 0.55 at the median | The score must estimate Jaccard; fieldwise features cut review load (roadmap step 1) |

## Status

| Component | Language | State |
| :--- | :--- | :--- |
| Multilingual pipeline, Schema V2 encoder, calibration | Python | merged |
| CKKS two-round protocol, 2D tiling, batching | Python, TenSEAL | merged; frozen as the reference implementation |
| Querier hardening (`multi_attribute/hardened.py`, `hardening/`) | Python | merged (PR #1), tested |
| Accountability and disclosure (`accountability/`) | Python | merged (PR #2), tested |
| Approx-PSI reference (ePrint 2024/682, Algorithm 1) | C++ | plaintext algorithm complete; secure sub-protocols are interface stubs |
| Fused secure filter and weighted PSI (volePSI, EMP, ABY) | C++ | code present; build environment not yet in this repository |
| Three-way output with garbled-circuit comparison | Python | open draft PR #3 (reference GC and OT code, needs independent review) |
| CKKS vs PSI decision record | Python, doc | branch `compare-tracks` |

**Tests.** `python -m pytest -q tests` runs 43 tests in under a second without TenSEAL. With `core_ckks/requirements.txt` installed, the CKKS end-to-end tests run too. CI runs the full suite on every push and pull request.

## Roadmap

The December 2026 decision record makes keyed circuit PSI the mainline and freezes CKKS as a reference. In order:

1. **A better plaintext matching engine first.** Replace the cosine-of-MinHash name score with a Jaccard estimate plus fieldwise features (phonetic folding, word-order invariance, partial DOB credit, neutral handling of missing fields). On synthetic data this cut the share of non-matches sent to review at 99% recall from 100% to 20–49%. Calibrate on the real benchmarks.
2. **Two-stage matching.** Several exact keys (name LSH bands on raw and folded names, DOB) recall a small candidate set, and fine scoring runs only on that set. Set bucket capacities and split rules for oversized buckets.
3. **A reproducible PSI build.** A pinned Docker image with volePSI, EMP and the patched ABY; fix the exporter's missing modules; re-run the 10K × 200 benchmark from scratch.
4. **Per-query three-way output in the circuit.** Two output bits per query and no batch-wide gray-zone abort; move scoring circuits to a maintained library (EMP or MP-SPDZ).
5. **Large lists.** Unbalanced PSI or PIR, so that per-query cost stays flat as B's list grows; measure at 10K and 100K records with 1K and 10K queries.
6. **A malicious querier, handled in the circuit.** In-circuit input validity check (specified in [QUERIER_HARDENING.md §5](docs/QUERIER_HARDENING.md#5-track-b-in-circuit-input-check-design-not-implemented)) and malicious-secure OT extension.
7. **A governance layer decoupled from the protocol.** Port the budget, transparency log and disclosure flow to the PSI track, with circuit output labels as match tokens.

## Quick start

```bash
git clone https://github.com/Dickying5/private-fuzzy-matching-core
cd private-fuzzy-matching-core
python -m pip install -r core_ckks/requirements.txt pytest

python -m pytest -q tests
python scripts/bench_querier_hardening.py --records 1000 --queries 20 --probes 3 --groups 0 4 1
```

The accountability and budget tests need only `cryptography`; the CKKS tests need TenSEAL. The C++ track (`core_psi/`) needs volePSI, EMP-toolkit and ABY and is not built by CI yet.

## Repository layout

| Path | Contents |
| :--- | :--- |
| `core_ckks/` | CKKS track: pipeline, MinHash, Schema V2, clustering, tiled and batched protocol, Party A and B |
| `core_ckks/hardening/` | Query budget, Round 1 → Round 2 tickets, hash-chained audit log, mask samplers |
| `core_ckks/accountability/` | Signed envelopes, agreement, Merkle log, escrow, querier and responder, disclosure desk, audit |
| `core_psi/approx_psi_ref/` | C++ reproduction of ePrint 2024/682, Algorithm 1 |
| `core_psi/fused_secure_filter/` | C++ fused approx-PSI and EMP filter, and multi-attribute weighted PSI (`RsCpsi` → ABY Q16) |
| `core_psi/weighted_psi_py/` | Q16 codec, necessary-condition blocking planner, budget gate |
| `branches/` | Extracted exploration modules (candidate selection, kernels, E-Means study) |
| `tests/`, `scripts/` | Synthetic-fixture tests and benchmarks |
| `docs/` | Design documents; see the [docs index](docs/README.md). Figures are generated by `docs/figures/src/make_figures.py` |

## References

- *Privacy-preserving Fuzzy Name Matching for Sharing Financial Intelligence*, [arXiv:2407.19979](https://arxiv.org/abs/2407.19979). Basis of the CKKS track.
- W. Chongchitmate, S. Lu, R. Ostrovsky, *Approximate PSI with Near-Linear Communication*, [IACR ePrint 2024/682](https://eprint.iacr.org/2024/682). Basis of the PSI track.
- P. Rindal, P. Schoppmann, *VOLE-PSI*, EUROCRYPT 2021 · D. Demmler, T. Schneider, M. Zohner, *ABY*, NDSS 2015 · X. Wang, A. J. Malozemoff, J. Katz, *EMP-toolkit* · J. H. Cheon, A. Kim, M. Kim, Y. Song, *CKKS*, ASIACRYPT 2017 · B. Laurie, A. Langley, E. Kasper, *Certificate Transparency*, RFC 6962.

The full dataset and citation list is in [DATASETS_AND_REFERENCES.md](docs/DATASETS_AND_REFERENCES.md).

## License

[Apache License 2.0](LICENSE).

---

Research prototype. The protocols have not had an independent security review, and the regulatory assumptions follow common AML regimes rather than one jurisdiction's text. Do not use them with real customer data without both.
