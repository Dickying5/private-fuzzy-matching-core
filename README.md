# Private Fuzzy Entity & Name Matching — Core Architecture & Exploration Map

A minimal, self-contained research codebase for **two-party privacy-preserving fuzzy entity/name matching** under the semi-honest threat model.

---

## 1. Task Scenario & Threat Model

- **Problem**: Two mutually distrusting organizations (**Party A**: Querier; **Party B**: Database Holder) want to determine whether queried individuals/entities appear in Party B's watchlist/database without revealing either party's plaintext records.
- **Real-world motivation**: Anti-money laundering (AML) screening, financial intelligence sharing, and cross-institution compliance checks where exact string matching fails due to:
  - typos, spelling variants, abbreviations, and name-order variations;
  - cross-script / multilingual transliteration (e.g., accented Latin, Arabic, Burmese, logographic/Han, Cyrillic ↔ Latin);
  - multi-attribute records (name + date of birth + city + phone) with partial noise or missing fields.
- **Security model**: Semi-honest 2PC. Party B learns nothing about Party A's queries (and in the hardened protocol, no plaintext selected cluster IDs). An honest Party A learns the hit / miss decision per query (or a global abort in the gray-zone-guarded weighted PSI track), plus the per-candidate masked Round-2 values and, on the legacy CKKS path, raw centroid scores.
- **Dishonest querier**: the legacy CKKS path does not defend against a querier that deviates (centroid probing, query/selector amplification, unlimited queries). `core_ckks/multi_attribute/hardened.py` adds rank-only Round 1, Round-2 validity binding and a per-principal budget with an audit log; see `docs/QUERIER_HARDENING.md` for what still leaks and what needs ZK proofs or malicious-secure 2PC.
- **Regulated deployment**: `core_ckks/accountability/` adds signed, case-bound query authorizations, a Merkle transparency log with B-signed receipts and querier/witness cosignatures, and a post-hit exit: pseudonymous match tokens that only B's compliance unit can resolve, on a signed and logged disclosure request, after a plaintext re-check. Wired into the hardened batch path by `core_ckks/multi_attribute/accountable.py`; see `docs/ACCOUNTABILITY_AND_DISCLOSURE.md`.
- **Three-way output**: `core_ckks/multi_attribute/threeway.py` replaces the masked Round-2 values with a garbled comparison, so A learns only hit, gray zone or miss per query, with thresholds calibrated to a recall target and output labels that serve as disclosure proofs; see `docs/THREE_WAY_OUTPUT.md`. Reference implementation only, not for production: the garbled circuit and OT have had no independent review.

---

## 2. Reference Sources & Benchmarks

Two complementary cryptographic tracks inspired by two foundational papers (full citations, primitives, and benchmark dataset specs in `docs/DATASETS_AND_REFERENCES.md`):

| Track | Reference Paper | Core Paradigm | Codebase |
| :--- | :--- | :--- | :--- |
| **Track A: CKKS Homomorphic Matching** | *Privacy-preserving Fuzzy Name Matching for Sharing Financial Intelligence* ([arXiv:2407.19979](https://arxiv.org/abs/2407.19979)) | Character-trigram MinHash signatures + offline spherical clustering + two-round CKKS ciphertext similarity evaluation | `core_ckks/` |
| **Track B: Approximate PSI & Weighted PSI** | *Approximate PSI with Near-Linear Communication* (Chongchitmate, Lu, Ostrovsky, [IACR ePrint 2024/682](https://eprint.iacr.org/2024/682)) | Low-distortion projection + near-linear communication approximate PSI over Hamming distance; extended to EMP fused filtering & multi-attribute Q16 weighted PSI (`RsCpsi` + `ABY`) | `core_psi/` |

**Benchmarks covered** (excluded from export to keep the codebase minimal; full schemas, splits, and calibration protocols documented in `docs/DATASETS_AND_REFERENCES.md`):
- `NCVR 10K`, `SAGE Multilingual (120K, 23 regions)`, `FEBRL`, `RLdata10000`, `Fused Multilingual 10K (10K entities / 200 eval + 200 calibration queries)`, and `Synthetic Gap Dataset`.

---

## 3. Dual-Track System Overview

```mermaid
flowchart TB
    subgraph Scenario["Input: Multilingual / Multi-Attribute Records"]
        IN["Name (fuzzy, multi-script) + DOB + City + Phone"]
    end

    subgraph TrackA["Track A: CKKS Two-Round Tiled/Batched Protocol (core_ckks/)"]
        A1["Multilingual Normalization & Script Aliases\n(data_pipeline/, multi_attribute/aliases.py)"]
        A2["Declarative Schema V2 Weighted Embedding\nMinHash Trigram (200/50) + Hashed Exact/Date Blocks"]
        A3["Offline Spherical K-Means + Uniform max_size Padding\n(clustering/, party_b/)"]
        A4["Round 1: Encrypted Query vs Centroids -> Top-p Clusters"]
        A5["Round 2: Encrypted One-Hot Selector + 2D Slot-Tiled Batch\nMasked Inner Product -> Binary Hit/Miss"]
        A1 --> A2 --> A3 --> A4 --> A5
    end

    subgraph TrackB["Track B: Approx-PSI / Fused Filter / Weighted PSI (core_psi/)"]
        B1["Single-Attr Fused Secure Filter\nApprox-PSI + EMP Round-Fused Hamming + Payload Binding v2"]
        B2["Multi-Attr Weighted PSI (Q16)\nNecessary-Condition Exact Blocking (11/18 patterns)"]
        B3["Fixed-Capacity RsCpsi (add32 value + XOR hit shares)\n-> ABY 38-bit Yao Scoring + Private One-Hot Routing"]
        B4["Cross-Chunk XOR Secret-Shared State\n-> Final Gray-Zone-Gated Membership / Global Abort"]
        B2 --> B3 --> B4
    end

    IN --> A1
    IN --> B1
    IN --> B2
```

Detailed per-protocol flowcharts and sequence diagrams are in `docs/ARCHITECTURE_AND_METHODS.md`.

---

## 4. Repository Map

| Path | Contents |
| :--- | :--- |
| `docs/ARCHITECTURE_AND_METHODS.md` | Detailed technical specification & Mermaid flowcharts for all 3 core protocols (Track A CKKS, Track B1 Fused Filter v2, Track B2 Weighted PSI Q16) |
| `docs/DATASETS_AND_REFERENCES.md` | Complete benchmark dataset schemas, script distributions, calibration rules, and foundational paper/library citations |
| `docs/EXPLORATION_BRANCHES.md` | Synthesis of all 7 exploration branches, ablation studies, empirical trade-offs, and negative results |
| `core_ckks/` | Latest Track A Python/TenSEAL codebase (CKKS tiling/batching, clustering, MinHash, multilingual pipeline, declarative multi-attribute V2 + aliases + batched protocol, Party A/B, orchestrator, representative JSON schemas) |
| `core_psi/approx_psi_ref/` | Clean C++ reference reproduction of ePrint 2024/682 Algorithm 1 and secure subprotocol interfaces |
| `core_psi/fused_secure_filter/` | Latest C++ fused Approx-PSI + EMP payload-bound filter and full multi-attribute Weighted PSI (`RsCpsi` → `ABY` Q16) |
| `core_psi/weighted_psi_py/` | Python per-role exporters, Q16 fixed-point codec, and necessary-condition blocking planner |
| `branches/ckks_fusion/` | Extracted candidate-selection, leakage audit, and Round-2 kernel/truncation optimization modules |
| `docs/QUERIER_HARDENING.md` | Dishonest-querier threat model, what the hardened path fixes, residual leakage, Track B in-circuit check spec |
| `docs/THREE_WAY_OUTPUT.md` | Hit / gray / miss output: masked shares plus a garbled comparison, recall-target calibration, accountability changes, measured cost and accuracy |
| `core_ckks/twopc/`, `scripts/bench_three_way.py` | Reference garbled circuits (half-gates) and OT extension (IKNP + KOS); three-way accuracy and cost benchmark |
| `core_ckks/hardening/` | Party B query budget, Round1->Round2 tickets, hash-chained audit log; Round 1 / Round 2 mask samplers |
| `tests/`, `scripts/bench_querier_hardening.py` | Synthetic-fixture tests (`python -m pytest -q tests`) and legacy-vs-hardened benchmark |
| `branches/emeans_kmeans_cosine.py` | Extracted FAISS E-Means drop-in clustering adapter for the K-Means vs E-Means control-variable study |
