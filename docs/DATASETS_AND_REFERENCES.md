# Datasets, Benchmarks & Reference Literature

This document catalogs every benchmark dataset, evaluation split, and foundational paper/library used across both tracks of this project. Raw CSV/RDA datasets are intentionally excluded from this minimal export to keep the context compact.

---

## 1. Benchmark Datasets & Evaluation Protocols

| Benchmark | Task Scope | Database Size | Query Sets & Splits | Perturbation / Matching Characteristics | Primary Usage |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **NCVR 10K** | Single-attribute English name | `10,000` records | `200` eval (`100` pos / `100` neg) | North Carolina Voter Registration subset; character-level spelling perturbations (insert/delete/substitute/swap); single-script Latin | Track A primary single-attribute latency/comm/accuracy benchmark; K-Means vs E-Means control-variable study; CKKS fusion & tiling ablation |
| **SAGE Multilingual** | Cross-script multilingual name | `120,000` records (`23` countries/regions) | Cross-script transliteration queries | Multi-script real names (Latin with diacritics, Arabic, Burmese, Han/logographic, Cyrillic, mixed scripts) normalized via `anyascii` + Unicode folding | Cross-script normalization validation and source pool for the 10K multilingual multi-attribute benchmark |
| **FEBRL** | Multi-attribute record linkage | Public synthetic/biomedical tables | Labeled multi-field linkage splits | Freely Extensible Biomedical Record Linkage; 6 structured attributes (name, DOB, address/city, phone, etc.) | Early multi-attribute Schema V1/V2 validation, weight/threshold calibration, and `tolerate` encoding ablation |
| **RLdata10000** | Single-attribute Track A vs Track B comparison | `10,000` records | `200` fuzzy (`100/100`) + `200` exact (`100/100`) + `200` disjoint calibration | Derived from the R `RecordLinkage` package (`RLdata10000.rda`); shared normalization across tracks; b-bit MinHash binary encoding for Track B | Controlled head-to-head Top-1 / Top-2 / Top-3 comparison of Track A (CKKS) vs Track B (Fused Approx-PSI + EMP) |
| **Fused Multilingual 10K** | Multilingual 4-attribute entity screening | `10,000` source entities (`15,209` with script aliases) | `200` eval (`160` pos / `40` neg) + `200` entity-disjoint calibration (`160` pos / `40` neg) | Real SAGE names across 21 regions & 6 script categories paired with synthetic DOB (`1900–2026`), city, and phone; symmetric single-script query perturbations; frozen seed `20261025` | Main multi-attribute benchmark for both Track A (CKKS V2) and Track B (Weighted PSI Q16) |
| **Synthetic Gap Dataset** | Theoretical Approx-PSI validation | Configurable (`n`, `ell`, `d`, `t`, `lambda`) | Monte Carlo trials (`500+`) | Generated under the `(d, t)` gap assumption of ePrint 2024/682 | FNR sweeps, Table-3 parameter verification, and scaling tests in `core_psi/approx_psi_ref/` |

### Fused Multilingual 10K — Detailed Composition & Calibration Protocol
- **Schema fields**: `record_id, name_local, name_romanized, dob, city, phone, country` (`country` is metadata only; protocol uses 4 weighted attributes: `name=0.40`, `dob=0.25`, `city=0.15`, `phone=0.20`).
- **Script distribution across the 10,000 database records**:
  - Accented Latin: `3,296` (eval: `30` pos / `8` neg)
  - Plain Latin: `2,286` (eval: `30` pos / `8` neg)
  - Arabic script: `1,545` (eval: `30` pos / `8` neg)
  - Logographic (Han) script: `1,517` (eval: `29` pos / `8` neg)
  - Burmese script: `1,334` (eval: `30` pos / `8` neg)
  - Mixed logographic + Latin: `22` (eval: `11` pos / `0` neg; calibration: `11` pos)
- **Leak-free query design**: Evaluation and calibration splits share zero source entities. Both positive and negative queries carry only a single name form with symmetric perturbations so labels cannot be inferred from column presence.
- **Frozen threshold calibration rule**:
  $$\tau = \max(\text{calibration non-target impostor scores}) + 0.001$$
  yielding $\tau_{\text{orig}} = 0.6135671549269659$ (original 10,000 records) and $\tau_{\text{alias}} = 0.6533689103246525$ (15,209 alias-expanded candidates).
- **Vector dimensions & cluster geometry**:
  - Clustering vector dim: `3,272` (`200` name MinHash + `6 × 512` exact/date hashed blocks) `< 4,096` CKKS slots.
  - Matching vector dim: `3,122` (`50` name MinHash + `6 × 512` exact/date blocks) in CKKS; compacted to `57 × uint32` (`228 B/record`) in Weighted PSI Q16.
  - Default spherical K-Means ($k = \sqrt{n} = 100$): cluster sizes range `26–331`, padded index matrix `~788.4 MiB`. Plaintext full-scan upper bound on eval: `TP=135, FN=25, FP=0, TN=40` (`Precision=1.0000, Recall=0.8438, F1=0.9153`); Top-3 cluster plaintext reference: `TP=133, FN=27` (`Recall=0.8313`, 2 positives lost to cluster pruning).

---

## 2. Reference Literature & Cryptographic Foundations

### Primary Foundational Papers

1. **Track A Foundation — Homomorphic Fuzzy Name Matching**
   - *Privacy-preserving Fuzzy Name Matching for Sharing Financial Intelligence* ([arXiv:2407.19979](https://arxiv.org/abs/2407.19979), 2024).
   - **Adopted mechanisms**: Character-trigram MinHash signature encoding (`EL=200` clustering / `EL=50` matching), offline spherical K-Means indexing at Party B, two-round CKKS homomorphic protocol (Round-1 centroid similarity → Round-2 encrypted one-hot cluster selector + positive random masking for binary decision).
   - **Our extensions**: Cross-script multilingual normalization & script aliases, declarative multi-attribute Schema V2 with calibrated weights/thresholds, 2D slot-tiled query batching, finite-session context reuse, uniform `max_size` private multi-probe hardening, and Round-2 candidate-column truncation / kernel optimization.

2. **Track B Foundation — Approximate Private Set Intersection**
   - W. Chongchitmate, S. Lu, R. Ostrovsky, *Approximate PSI with Near-Linear Communication* ([IACR ePrint 2024/682](https://eprint.iacr.org/2024/682), 2024).
   - **Adopted mechanisms**: Algorithm 1 parameter derivation under gap assumptions, random projection dimensionality reduction, representative selection, and near-linear communication approximate PSI over Hamming distance.
   - **Our extensions**: Real cryptographic integration (`volePSI RsCpsi` + `EMP-toolkit` round-fused Hamming garbled circuits), Protocol v2 payload-binding fix (eliminating unsound sender `bin→ID` inversion), and full multi-attribute Q16 Weighted PSI (`necessary-condition exact blocking` + `RsCpsi` + `ABY` 38-bit Yao scoring + private one-hot routing + cross-chunk XOR secret-shared state + gray-zone abort).

### Core Cryptographic, Algorithmic & Dataset References

| Component | Reference / Source | Role in This Project |
| :--- | :--- | :--- |
| **CKKS Scheme** | J. H. Cheon, A. Kim, M. Kim, Y. Song, *Homomorphic Encryption for Arithmetic of Approximate Numbers*, ASIACRYPT 2017 | Underlying approximate leveled HE scheme for inner-product scoring in Track A (`poly_modulus_degree=8192`, `4096` SIMD slots) |
| **TenSEAL / Microsoft SEAL** | A. Benaissa et al., *TenSEAL: A Library for Encrypted Tensor Operations Using Homomorphic Encryption* (arXiv:2104.03152) | Python/C++ CKKS runtime backend for `core_ckks/` and `branches/ckks_fusion/` |
| **volePSI (`RsCpsi`)** | P. Rindal, P. Schoppmann, *VOLE-PSI: Fast OPRF and Circuit-PSI from Vector-OLE*, EUROCRYPT 2021 | Secret-shared Circuit-PSI backend producing `add32` value shares and XOR hit shares in `core_psi/fused_secure_filter/` |
| **ABY Framework** | D. Demmler, T. Schneider, M. Zohner, *ABY — A Framework for Efficient Mixed-Protocol Secure Two-Party Computation*, NDSS 2015 | Mixed Arithmetic/Yao/Boolean 2PC engine (`A2Y`, `Y2B`, `G_SHARED_OUT`) for Q16 38-bit weighted scoring and cross-chunk secret state |
| **EMP-toolkit** | X. Wang, A. J. Malozemoff, J. Katz, *EMP-toolkit: Efficient MultiParty computation toolkit* | Garbled-circuit backend for single-attribute round-fused Hamming filtering and payload recovery |
| **MinHash & b-bit MinHash** | A. Z. Broder (1997); P. Li, A. C. König, *b-Bit Minwise Hashing*, WWW 2010 | Character-trigram Jaccard/cosine embedding in Track A and binary Hamming signatures in Track B RLdata comparison |
| **FAISS E-Means** | Meta FAIR FAISS (`faiss.contrib.e_means`) | Evaluated as a drop-in spherical clustering replacement in `branches/emeans_kmeans_cosine.py` |
| **FEBRL & RecordLinkage** | P. Christen (2008, FEBRL); M. Sariyar & A. Borg (`RecordLinkage` R package, `RLdata10000`) | Public record-linkage benchmark datasets |
| **AnyAscii** | `anyascii` (`v0.3.3`) | Deterministic Unicode-to-ASCII transliteration across multilingual scripts in `core_ckks/data_pipeline/normalizers.py` |
