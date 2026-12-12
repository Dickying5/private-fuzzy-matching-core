# Exploration Branches & Empirical Takeaways

This document summarizes all 7 exploration branches, their core ideas, code locations, and measured outcomes (including negative results and active bottlenecks) to support deeper architectural and algorithmic insights.

---

## Branch 1: Multi-Attribute Schema V2, Aliases & `tolerate` Encoding
- **Code**: `core_ckks/multi_attribute/` (`schema.py`, `aliases.py`, `calibration.py`, `hashing.py`)
- **Idea**: Move beyond single-language, single-name matching to declarative weighted multi-attribute schemas, cross-script alias expansion, and aligned per-character `tolerate` hashing for near-exact fields.
- **Measured takeaways**:
  - **Aliases**: Expanding 10,000 multilingual entities to 15,209 script-variant candidates improved Recall from `84.38% → 86.25%` and F1 from `91.53% → 92.62%` at `100%` precision on the 200-query 10K benchmark (at ~1.5×–1.9× protocol workload/comm cost).
  - **`tolerate` aligned-char encoding (negative result)**: Replacing cliff exact-hash with aligned per-position hashing was measured net-negative in practice (opt-in only, disabled by default).
  - **Top-k probe depth on 10K multi-attribute CKKS**: At calibrated $\tau = 0.6136$, Round-2 probe depth Top-1 / Top-2 / Top-3 achieved Recall `0.7647 / 0.8824 / 0.8824`, making **Top-2** the best recall/cost knee on this dataset (whereas naive $\tau = 0.9$ collapsed Recall to `0.1429`).

---

## Branch 2: 2D Slot-Tiled Batching & Session Context Reuse
- **Code**: `core_ckks/ckks/tiling.py`, `core_ckks/multi_attribute/batched_protocol.py`, `core_ckks/multi_attribute/protocol.py`
- **Idea**: Pack batches of queries across CKKS SIMD slots (2D tiling) and reuse a single finite-session public CKKS context across queries instead of regenerating keys per query.
- **Measured takeaways**:
  - Packing batches into tiled ciphertexts reduced per-query communication by ~2 orders of magnitude relative to naive per-query encryption.
  - Candidate depth profiles standardized to `fast` (1 probe) and `balanced` (3 probes, default); `high_recall=8` was retired due to diminishing returns vs latency.
  - Session reuse removed repeated setup overhead while preserving strict per-probe uniform `max_size` padding (no plaintext cluster ID leakage).

---

## Branch 3: CKKS Fusion, Candidate Selection & Round-2 Kernel Optimization
- **Code**: `branches/ckks_fusion/` (`adapter/`, `candidate_selection/`, `ckks_matching/`)
- **Idea**: Optimize single-attribute CKKS Round-2 cost via (a) candidate column truncation (`c: 483 → 400`), (b) `plain_tensor` kernel v2 optimization, and (c) random hyperplane projection (`RP128`) / intra-cluster filtering & Top-K / BadEvent / absolute-threshold cluster selection variants.
- **Measured takeaways**:
  - **Deterministic structural reduction**: Truncating padded candidate columns `483 → 400` reduced Round-2 tiles `25 → 20` (`-20%`) and selector multiplications `62,500 → 50,000` (`-20%`), with zero numerical divergence across the first 400 columns (80,000 slots).
  - **Wall-clock speedup**: Combined kernel v2 + truncation yielded `1.23×–1.38×` speedup depending on TenSEAL wheel/Python runtime (`plain_tensor` gain alone varied from `1.00×` to `1.11×` across builds, whereas tile truncation held universally).
  - **RP128 & zero-block skipping**: Zero-block skipping cut single-attribute median online time (`95.72s → 48.28s`, comm ~`132.3 MiB`) with exact output equivalence, though without formal constant-time side-channel guarantees. `RP128/k50` dropped test recall (`0.78 → 0.76`); `RP128/k100` reached `0.80` but at `168.03s` (`341.60s` with 2 probes).

---

## Branch 4: K-Means vs FAISS E-Means Clustering (Control-Variable Study)
- **Code**: `branches/emeans_kmeans_cosine.py`
- **Idea**: Replace offline spherical K-Means (`clustering/kmeans_cosine.py`) with `faiss.contrib.e_means.Emeans(spherical=True)` to test whether better/faster clustering improves end-to-end CKKS efficiency.
- **Measured takeaways (Negative Result for CKKS)**:

| Dataset (Queries) | Clusterer | Offline Build (s) | Round-1 (s/q) | Round-2 (s/q) | Total Latency (s) | Comm (MB) | Max Cluster Size |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| NCVR 10K (200, batch=200) | K-Means | 1.60 | 0.017 | 0.449 | **94.12** | 132.27 | **323** |
| NCVR 10K (200, batch=200) | E-Means | **1.31** | 0.017 | 0.694 | 143.09 | 133.15 | 476 |
| Multilingual 10K (60, serial) | K-Means | 6.14 | 4.231 | 28.711 | **1977.72** | 2934.43 | — |
| Multilingual 10K (60, serial) | E-Means | **3.15** | 4.420 | 30.380 | 2089.29 | 2947.57 | — |

- **Root cause insight**: Because private Round-2 batching must pad every cluster to `max_size`, cluster-size **balance (min-max cluster size)** dominates online CKKS cost far more than average distortion or offline clustering speed. E-Means increased `max_size` from `323 → 476` (Round-2 tiles `17 → 24`), causing a `1.52×` total slowdown. This directly points toward **capacity-constrained / balanced spherical clustering** as a high-leverage optimization!

---

## Branch 5: Approx-PSI Reference Reproduction (ePrint 2024/682)
- **Code**: `core_psi/approx_psi_ref/`
- **Idea**: Reproduce ePrint 2024/682 Algorithm 1 in C++ to test whether near-linear communication approximate PSI can replace or complement CKKS.
- **Status**: Plaintext algorithm (parameter derivation, gap-data generator, random projection, representative selection, FNR sweeps) is complete; secure subprotocols in this reference branch use plaintext fallbacks for interface validation, while real cryptographic backends live in Branch 6 & 7.

---

## Branch 6: Single-Attribute Fused Secure Filter vs CKKS (RLdata10000)
- **Code**: `core_psi/fused_secure_filter/` (`include/secure/`, `src/secure/`)
- **Idea**: Integrate real `volePSI` (`RsCpsi`) + `EMP-toolkit` with round-fused Hamming filtering and Protocol v2 payload binding, then benchmark head-to-head against CKKS on RLdata10000.
- **Measured takeaways**:

| Scheme | Query Set | Top-k | Accuracy | Precision | Recall | F1 | Online Latency (s) | Bidirectional Comm (MB) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Track A (CKKS) | Fuzzy names | Top-1 | 0.7950 | 0.8391 | 0.7300 | 0.7807 | 169.76 | **172.2** |
| Track B (Fused Filter) | Fuzzy names | Top-1 | **0.8217** | 0.8206 | **0.8233** | **0.8219** | **7.70** | 299.5 |
| Track A (CKKS) | Fuzzy names | Top-3 | 0.7900 | 0.8152 | 0.7500 | 0.7813 | 712.94 | **175.0** |
| Track B (Fused Filter) | Fuzzy names | Top-3 | **0.8217** | 0.8206 | **0.8233** | **0.8219** | **7.26** | 317.7 |
| Track A (CKKS) | Exact names | Top-1 | 0.8650 | 0.7874 | 1.0000 | 0.8811 | 212.32 | **172.3** |
| Track B (Fused Filter) | Exact names | Top-1 | **0.8767** | **0.8022** | 1.0000 | **0.8902** | **7.78** | 323.8 |

- **Insight**: On single-attribute fuzzy name matching, Track B achieves **~22×–98× lower online latency** and higher F1 (`0.8219` vs `0.7807`), trading off ~`1.8×` higher communication (`~300 MB` vs `~172 MB`).

---

## Branch 7: Multi-Attribute Weighted PSI Full Protocol (10K Entities / 200 Queries)
- **Code**: `core_psi/fused_secure_filter/experiments/weighted_psi_protocol.cpp`, `q16_rscpsi_bridge.cpp`, `core_psi/weighted_psi_py/`
- **Idea**: Extend Track B to full 4-attribute weighted fuzzy matching (`0.40 name + 0.25 DOB + 0.15 city + 0.20 phone`) with exact necessary-condition blocking, `RsCpsi`, `ABY` Q16 38-bit scoring, private one-hot routing, cross-chunk XOR secret state, and gray-zone abort.
- **Measured takeaways (Single full 10K/200 run in dual-container Linux environment, 2 vCPU / 3 GiB RAM per party)**:

| Dimension | Metric | Original (10,000 candidates) | Aliases (15,209 candidates) |
| :--- | :--- | ---: | ---: |
| **Accuracy (200q: 160 pos / 40 neg)** | Precision / Recall / F1 | `100.00%` / `84.38%` / `91.53%` | `100.00%` / `86.25%` / `92.62%` |
| **Oracle Parity** | Exact match vs Q16 plaintext full scan | `200 / 200` (0 gray, 0 errors) | `200 / 200` (0 gray, 0 errors) |
| **Workload** | Public patterns / Chunks / Padded slots | `11` / `847` / `53,856` | `18` / `1,386` / `88,128` |
| **Latency** | C++ protocol wall-clock (max of 2 parties) | `196.70 s` | `347.87 s` |
| **Communication** | Native PSI + Control / ABY / **Total** | `3.31` + `5.03` = **`8.34 GiB`** | `7.60` + `8.23` = **`15.83 GiB`** |
| **Memory** | Alice / Bob cgroup peak | `1.91` / `0.40 GiB` | `3.00 (cap)` / `0.55 GiB` |

- **Key Bottleneck & Open Research Questions**:
  1. **Communication explosion in multi-attribute PSI**: Fixed-capacity bucket lists (`16 × 228 B = 3,648 B/key`), query-rank replication (`rank=2`), and multi-pattern OPPRF (`11–18` patterns) push bidirectional communication to `8.34–15.83 GiB` (vs ~`132–300 MB` in single-attribute).
  2. **Memory pressure**: Alice hit the `3.00 GiB` cgroup cap in alias mode.
  3. **Cross-track synergy**: Single-attribute Track B crushes Track A on latency (`7.7s` vs `170s+`), whereas multi-attribute Track B suffers from multi-pattern + fixed-list OPPRF/ABY blowup (`8.34–15.83 GiB`, `197–348s`), while multi-attribute Track A suffers from unbatched/padded `max_size` CKKS rotations & depth. Hybridization, balanced clustering, compact quantization/dimensionality reduction, or amortized/batched multi-attribute protocols represent prime insight directions.
