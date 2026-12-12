# Architecture & Implementation Methods

This document details the latest full architectures, end-to-end method flowcharts, mathematical formulations, and security boundaries across both cryptographic tracks.

---

## Track A: CKKS Homomorphic Fuzzy Matching (`core_ckks/`)

### 1. End-to-End Protocol Flowchart (Two-Round Tiled/Batched Multi-Attribute CKKS)

```mermaid
sequenceDiagram
    autonumber
    participant A as Party A (Querier, holds CKKS sk)
    participant B as Party B (Database Holder, holds DB)

    Note over B: Offline Indexing (party_b/offline_prep.py)
    B->>B: 1. Multilingual normalize + optional script aliases (10k -> 15.2k)
    B->>B: 2. Encode Schema V2 vectors: cluster_dim (3,272) & match_dim (3,122)
    B->>B: 3. Spherical K-Means (k = sqrt(n)) + pad ALL clusters to uniform max_size

    Note over A,B: Finite-Session Setup (once per session, multi_attribute/protocol.py)
    A->>B: public_context_bytes (Galois/Relin keys, no sk)

    Note over A,B: Round 1 - Coarse Cluster Routing (batch of m queries)
    A->>A: Normalize + encode cluster_dim vectors -> 2D slot-packed CKKS ciphertexts
    A->>B: Encrypted cluster-dim query batch
    B->>B: Homomorphic inner product vs all k centroids
    B-->>A: Encrypted centroid similarity scores
    A->>A: Decrypt centroid scores locally -> select top-p clusters per query (p=1 fast, p=3 balanced)

    Note over A,B: Round 2 - Private Multi-Probe Candidate Matching (no plaintext cluster IDs)
    A->>A: Encode encrypted one-hot cluster selector(s) + encrypted match_dim query batch
    A->>B: Probe-tagged (Enc(one_hot_selector), Enc(match_query))
    B->>B: Homomorphically select padded cluster matrix (width = max_size)
    B->>B: Compute tiled dot(q, c_j) - tau, multiply by positive random mask r_j > 0
    B-->>A: Streamed encrypted masked score tiles
    A->>A: Decrypt tiles -> hit iff any slot > eps (binary decision per query)
```

### 2. Representation & Multilingual Pipeline
- **Text cleaning & normalization** (`preprocessing/`, `data_pipeline/normalizers.py`): Unicode canonicalization, diacritic folding, and deterministic `anyascii` transliteration so native-script names (Latin diacritics, Arabic, Burmese, Han/logographic, Cyrillic) and romanized forms map into a shared matching space.
- **Script-variant aliases** (`multi_attribute/aliases.py`): Clusters source entities on their original geometry, then indexes separate native + romanized alias records inside each entity's cluster (`10,000` source entities → `15,209` encoded candidates on the 10K multilingual benchmark) so cross-script queries hit without leaking script identity.
- **Character-trigram MinHash** (`minhash/encoder.py`): Encodes fuzzy name strings into fixed-length signature vectors:
  - `cluster_dim = 200` (Round-1 coarse cluster routing);
  - `match_dim = 50` (prefix for Round-2 fine-grained matching).

### 3. Declarative Multi-Attribute Schema V2 (`multi_attribute/`)
Generalizes single-name matching into a weighted composite similarity:
$$S(q, r) = \sum_{i} w_i \cdot \operatorname{sim}_i(q_i, r_i)$$
- Each attribute block is L2-normalized, scaled by $\sqrt{w_i}$, and concatenated into a single vector. Because attribute blocks are disjoint, a single CKKS dot product evaluates the exact weighted sum $S$.
- **Built-in attribute kinds** (`multi_attribute/schema.py`, `encoder.py`, `hashing.py`):
  - `fuzzy_text`: character-trigram MinHash + L2 normalization (`cluster_dim <= 200`, `match_dim = 50`).
  - `exact`: multi-block random hashing (`blocks × buckets_per_block`, e.g., `2 × 512`) with normalization (`strip`, `casefold`, `digits` for phone numbers).
  - `date`: canonical DOB parsing (`normalize_dob`) + multi-block exact hashing.
- **Data-driven calibration** (`multi_attribute/calibration.py`): Weights $w_i$ and decision threshold $\tau$ are frozen strictly from an entity-disjoint calibration split (`max_impostor + 0.001`).
  - 10K multilingual 4-attribute config (`core_ckks/config/examples/`): `name=0.40`, `dob=0.25`, `city=0.15`, `phone=0.20`; `cluster_dim = 3,272`, `match_dim = 3,122` (`50 + 6 × 512`), both fitting within `4,096` CKKS SIMD slots (`poly_modulus_degree = 8192`).

### 4. 2D Slot-Tiled Batching & Security Boundaries
- **2D slot-tiled batching** (`ckks/tiling.py`, `ckks/batching.py`, `multi_attribute/batched_protocol.py`): Packs a batch of $m$ queries across CKKS SIMD slots so multiple queries and candidate columns execute in parallel, reducing per-query communication by ~2 orders of magnitude.
- **Hardened security boundaries**:
  - Plaintext selected-cluster IDs are absent from Round-2 requests; every probe scans the uniform padded `max_size` with probe-position tags only.
  - Sessions are finite and never shared across unrelated clients.
- **Explicit known limitations**:
  - Masked numeric decryptions reveal masked positive/negative magnitudes, not a formal sign-only privacy guarantee.
  - Optional zero-block skipping reflects Party B's padding structure and provides no formal constant-time side-channel guarantee.

---

## Track B: Approximate PSI, Fused Secure Filter & Weighted PSI (`core_psi/`)

### 1. Single-Attribute Fused Secure Filter (Protocol v2 Payload Binding)

Used for single-attribute fuzzy name matching (`core_psi/fused_secure_filter/include/secure/`, `src/secure/`), extending ePrint 2024/682 (`core_psi/approx_psi_ref/`) with real `volePSI` (`RsCpsi`) and `EMP-toolkit` garbled circuits:

```mermaid
flowchart LR
    subgraph Prep["Local Pre-Processing (Shared Normalization)"]
        P1["Name Normalization\n(Unicode / Transliteration)"] --> P2["b-bit MinHash\nBinary Hamming Vector"]
        P2 --> P3["Random Projection\n+ Representative Selection\n(ePrint 2024/682 Alg. 1)"]
    end

    subgraph PSI["Secret-Shared Circuit-PSI (volePSI RsCpsi)"]
        S1["Fixed-Schedule Binning\n(No Sender bin->ID Inversion)"] --> S2["RsCpsi Outputs:\nSecret-Shared Payload Vectors\n+ Match Indicators"]
    end

    subgraph GC["Round-Fused EMP Garbled Circuit (Protocol v2)"]
        G1["Recover Matched Vector\nInside GC from Payload Shares"] --> G2["Exact Hamming Distance\nvs Threshold Check"]
        G2 --> G3["Open Only Keep Bit\n(+ Masked Sender ID if enabled)"]
    end

    P3 --> S1
    S2 --> G1
```

- **Key correctness fix (Protocol v2, `bound_payload.h`, `sender_bin_mapping.h`)**: Eliminated unsound inversion of the sender's many-to-one `bin -> ID` mapping. Instead, `RsCpsi` passes secret-shared payload vectors directly into EMP garbled circuits, recovering the exact hit vector inside GC before Hamming verification.

### 2. Multi-Attribute Weighted PSI (Q16 Full Protocol)

Full end-to-end 2PC protocol for 4-attribute weighted fuzzy matching (`core_psi/fused_secure_filter/experiments/weighted_psi_protocol.cpp`, `q16_rscpsi_bridge.cpp`, `core_psi/weighted_psi_py/`):

```mermaid
flowchart TD
    subgraph Encode["1. Per-Role Local Encoding & Blocking (weighted_psi_py/)"]
        E1["Compact Q16 Encoding\n50-dim name + 6 exact buckets -> 57 x uint32 (228 B/rec)"]
        E2["Necessary-Condition Exact Blocking\nEnumerate minimal patterns with exact_units*2^32 > T - G - 40*MAX_NORM\n(11 public patterns orig / 18 aliases)"]
        E3["Fixed-Capacity Packing\nAlice: DB_cap=16 (3,648 B/key), replicate over rank=2\nBob: distinct rank per colliding key, injective receiver map only"]
        E1 --> E2 --> E3
    end

    subgraph Admit["2. Private Admission Gate"]
        AD["1-Bit Secure AND Circuit\nChecks both parties passed overflow/norm/config pre-checks\n(Neither party learns peer validity if own input is invalid)"]
    end

    subgraph Loop["3. Fixed Public Schedule over Patterns & Chunks (chunk_bins=4, NO Early Stop)"]
        L1["volePSI RsCpsi\nOutputs add32 value shares + XOR hit shares\n(Never opened between PSI and ABY)"]
        L2["ABY Mixed-Protocol Bridge (q16_rscpsi_bridge.cpp)\nA2Y conversion -> 32-bit dot product -> widen to 38-bit Yao"]
        L3["Exact Q16 Scoring & Gray-Zone Check\nR = 40*dot + exact_units*2^32\nCompare against [T - G, T + G]"]
        L4["Within-Bin Secret OR\n+ Bob Private One-Hot Routing"]
        L5["Cross-Chunk Secret State (Y2B -> G_SHARED_OUT)\nPer-party XOR shares of (membership, globalGray)\nRe-entered as private inputs to next chunk"]
        L1 --> L2 --> L3 --> L4 --> L5
    end

    subgraph Out["4. Final Gated Opening"]
        O1["Final Circuit Masks Membership by !globalGray\n-> Bob learns final membership\n-> Both parties learn global abort bit"]
    end

    E3 --> AD --> L1
    L5 -->|Next Chunk| L1
    L5 -->|After Last Chunk| O1
```

#### Key Mathematical & Engineering Details (Track B2)
- **Exact integer Q16 score & gray-zone guard** (`weighted_score_q16.py`, `weighted_score_impl.h`):
  - Fixed-point scale $2^{16} = 65{,}536$; valid name dot product $\le 1{,}718{,}280{,}017$.
  - Score formula:
    $$R = 40 \cdot \operatorname{dot}_{\text{name}} + \operatorname{exact\_units} \cdot 2^{32}$$
    with guard $G = \lceil 40 \cdot 2^{32} / 10000 \rceil$ (tolerance $10^{-4}$).
  - Any pair landing inside the gray zone $[T - G, T + G]$ triggers a batch-wide `globalGray` abort, suppressing all membership outputs (verified even when gray occurs on the very last pattern/chunk).
- **Necessary-condition blocking guarantee** (`ranked_blocking.py`):
  - Any non-reject pair (accept or gray) must satisfy $\operatorname{exact\_units} \cdot 2^{32} > T - G - 40 \cdot \text{MAX\_NORM}$.
  - Blocking is derived from this exact integer inequality (not floating-point $S > \tau$) so no borderline accept or gray-zone pair can ever be missed.
- **Overflow & domain discipline**:
  - Bucket/rank overflow aborts at the admission gate before any computation — never truncates, samples, or treats overflow as negative.
  - Keys bind public config digest and fresh bilateral session nonces; Alice and Bob dummy domains are disjoint.
  - Fresh ABY party/OT per chunk (no unauthorized reuse of one-time preprocessing).
- **Security assumptions**: Semi-honest security of underlying primitives (`RsCpsi`, `ABY` 128-bit security / 40-bit statistical PSI parameter) with composable secret-share bridging; does not claim malicious-input-domain proofs, TLS/remote attestation, or constant-time host isolation.
