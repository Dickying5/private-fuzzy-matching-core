"""
Global parameter configuration.
All modules import parameters from here rather than hardcoding values.
"""

# ==================== MinHash Parameters ====================
SHINGLE_SIZE = 3                  # character trigram (including spaces)
NUM_PERMUTATIONS_CLUSTER = 200    # EL=200, used for clustering / centroid matching
NUM_PERMUTATIONS_MATCH = 50       # EL=50, used for column-wise name matching
MAX_HASH = 2 ** 20                # 20-bit hash space
HASH_SEED = 42                    # fixed seed ensuring identical permutations across Party A / B

# ==================== Clustering Parameters ====================
K_CLUSTERS_FUNC = lambda n: int(n ** 0.5)   # k ~= sqrt(|N_B|)
KMEANS_ITERATIONS = 20
# Scaling factor for "auto" mode; see measured table in choose_k.
K_CLUSTERS_AUTO_FACTOR = 1.4


# Default number of clusters probed in round 2 on the multi-attribute path.
#
# Affects only multi_attribute/. The single-attribute name tiled path still
# defaults to top-1, though independent multi-probe can be configured explicitly
# in evaluate/benchmark; it does not use this multi-attribute default.
#
# Why 3 instead of exhaustive probing: exhaustive probing pushes cluster recall
# to 1.0000, but its savings rely on early stop, which requires a matching
# column to terminate. A negative query with no matching record in the database
# never hits, degrading exhaustive probing to a full linear scan (measured: on a
# 500-record database, all 20 negative queries scanned all 500 columns). Fixed
# top-3 imposes a hard cap of at most 3 clusters' columns at the cost of
# lowering recall from 1.0000 to top-3. This trade-off is deliberate: without a
# cost cap, exhaustive probing is unsuitable for production.
#
# Correction: early stop may only save Party A's decryptions. If B stops when A
# stops, B learns whether A's query matched (and where), so B always evaluates
# probes * max_size columns. Exhaustive probing is therefore a full padded scan
# for every query, matching or not; the early-stop savings quoted elsewhere in
# this repo are not available to a leak-free deployment.
DEFAULT_MULTI_ATTRIBUTE_PROBES = 3


def _k_log2(n: int) -> int:
    return max(1, int(n).bit_length() - 1)


def _k_auto(n: int) -> int:
    return max(1, int(round(K_CLUSTERS_AUTO_FACTOR * n ** 0.5)))


def choose_k(n: int, mode: str | int = "sqrt") -> int:
    """Choose the cluster count for the current baseline.

    Supported modes:
    - ``"sqrt"``: engineering baseline, k = floor(sqrt(n)).
    - ``"log2"``: k = floor(log2(n)).
    - ``"auto"``: k = floor(1.4 * sqrt(n)), the measured optimum under
      exhaustive probing (see below).
    - positive int or numeric string: explicit fixed k for experiments.
    - ``"fixed:<k>"``: explicit fixed k while keeping a string config shape.

    **Measured k policy (FEBRL 5000-record database, 500 labelled queries,
    exhaustive round-2 probing with early stop).** Cost is reported in round-2
    scan columns — ciphertext-ciphertext dots — because that is the expensive
    resource; the number of one-hot selectors A ships grows linearly in k and
    is reported separately.

    =======  =====  ==============  ==========  =========
    mode     k      mean columns    p95         selectors
    =======  =====  ==============  ==========  =========
    log2     12     621             1399        12
    sqrt     70     105             238         70
    1.4√n    100    72              163         100
    2.1√n    150    49              114         150
    =======  =====  ==============  ==========  =========

    A full linear scan is 5000 columns, so every row here is a >8x reduction.

    **Caveat:** these column counts assume B stops when A's early stop fires,
    which tells B whether the query matched. Under the leak-free fixed schedule
    B scans ``probes * max_size`` columns per query regardless of the outcome,
    so this table measures A's decryptions, not B's private Round-2 cost.
    Means over k-means seeds 7/13/42; ``p95`` is the per-seed p95 averaged, not a
    max (a max from one initialization is not a stable number).

    ``log2`` loses decisively: with ~417 records per cluster each probed cluster
    is expensive, and its 12-vs-70 selector saving is dwarfed by the column
    blowup. Beyond sqrt the columns keep falling roughly as 1/k while selectors
    cost grows as k, so the optimum sits near 1.4√n for a wide range of
    network-vs-compute weightings; the curve is flat enough between 70 and 150
    that anything in that band is defensible.

    Cluster recall is *not* what distinguishes these: top-1 recall is 0.84-0.89
    in every row. What changes is how much a *miss* costs when A probes
    exhaustively, because the tail is proportional to the per-cluster width.

    The spec mentions a future ``"paper"`` mode, but the paper experiment
    mapping is not present in this repository yet.
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if isinstance(mode, int):
        return _validate_fixed_k(mode, n)
    normalized_mode = mode.strip().lower()
    if normalized_mode == "sqrt":
        return max(1, K_CLUSTERS_FUNC(n))
    if normalized_mode == "log2":
        return _k_log2(n)
    if normalized_mode == "auto":
        return _validate_fixed_k(_k_auto(n), n)
    if normalized_mode.isdigit():
        return _validate_fixed_k(int(normalized_mode), n)
    if normalized_mode.startswith("fixed:"):
        fixed_value = normalized_mode.split(":", 1)[1]
        if not fixed_value.isdigit():
            raise ValueError(f"Invalid fixed k mode: {mode}")
        return _validate_fixed_k(int(fixed_value), n)
    if normalized_mode == "paper":
        raise NotImplementedError(
            "paper mode needs an explicit experiment-to-k mapping"
        )
    raise ValueError(f"Unsupported k selection mode: {mode}")


def _validate_fixed_k(k: int, n: int) -> int:
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    return min(k, n)

# ==================== CKKS Parameters ====================
POLY_MODULUS_DEGREE = 8192        # polynomial modulus degree (paper / baseline default)
COEFF_MOD_BIT_SIZES = [60, 40, 40, 60]  # CKKS coefficient modulus chain
SCALE = 2 ** 40             # scaling factor (fixed-point precision)

# ==================== Protocol Parameters ====================
SIMILARITY_THRESHOLD = 0.9        # cosine similarity threshold tau

# ==================== Paths ====================
ARTIFACTS_DIR = "./artifacts"
DATA_DIR = "./data"

# ==================== Multi-Attribute Matching ====================
# Maximum usable slots per ciphertext (CKKS plaintext slot cap). Both
# cluster_dim and match_dim of a multi-attribute schema must not exceed this
# limit, or encryption will fail immediately.
CKKS_SLOT_LIMIT = POLY_MODULUS_DEGREE // 2
MULTI_ATTRIBUTE_THRESHOLD = 0.80  # default threshold tau for multi-attribute prototype
ATTRIBUTE_WEIGHT_SUM_TOLERANCE = 1e-9  # max allowed deviation of attribute weight sum from 1.0
NAME_ATTRIBUTE = "name"  # default name attribute key bridging record objects to schema
DEFAULT_EXACT_HASH_BLOCKS = 2  # default hash block count for exact attributes
DEFAULT_EXACT_BUCKETS_PER_BLOCK = 128  # default buckets per hash block
DEFAULT_ATTRIBUTE_HASH_SEED = 20260904  # default hash seed for exact attributes
FUZZY_TEXT_CLUSTER_DIM = NUM_PERMUTATIONS_CLUSTER  # default clustering dimension for fuzzy text
FUZZY_TEXT_MATCH_DIM = NUM_PERMUTATIONS_MATCH  # default matching dimension for fuzzy text
# Under wide multi-attribute vectors, round-2 ct-ct dot-product error grows
# roughly as sqrt(dim) times the max mask (10). At match_dim ~= 1900, measured
# decryption error is ~2e-4, so 1e-4 is used as a safety bound (analogous to
# BATCH_DECRYPT_EPS).
MULTI_ATTRIBUTE_DECRYPT_EPS = 1e-4
# Memory warning threshold for _build_cluster_matrix: k * max_size * match_dim float64s.
CLUSTER_MATRIX_MAX_BYTES = 2 * 1024 ** 3

# ==================== Miscellaneous Parameters ====================
DECRYPT_EPS = 1e-6  # decryption error tolerance between CKKS output and exact value
# Vertical SIMD accumulates 50 ct-ct products in round 2, yielding higher noise
# than the single-query path. Worst-case error in full R1/R2 microbenchmarks is
# ~5.1e-5; 1e-4 is chosen as a safe upper bound. Absolute scores within this
# band are treated as the CKKS threshold gray zone.
BATCH_DECRYPT_EPS = 1e-4
RANDOM_MASK_MIN = 1.0  # lower bound for random multiplicative mask (hides raw similarity)
RANDOM_MASK_MAX = 10.0  # upper bound for random multiplicative mask (hides raw similarity)
