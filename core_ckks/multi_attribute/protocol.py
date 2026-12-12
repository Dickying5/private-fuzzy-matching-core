from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from random import SystemRandom
from typing import Any, Iterable

import numpy as np
import tenseal as ts
from sklearn.preprocessing import StandardScaler

from ckks.context import create_ckks_context
from ckks.keys import encrypt, serialize_public_context
from ckks.operations import add_plain, dot_ct_ct, dot_ct_pt, matmul_ct_pt
from clustering.kmeans_cosine import run_cosine_kmeans
from preprocessing.normalizer import fold_standardization
from config.params import (
    CLUSTER_MATRIX_MAX_BYTES,
    KMEANS_ITERATIONS,
    MULTI_ATTRIBUTE_DECRYPT_EPS,
    RANDOM_MASK_MAX,
    RANDOM_MASK_MIN,
    choose_k,
)

from .encoder import encode_record_vectors
from .schema import AttributeSchema, resolve_schema

_RNG = SystemRandom()


@dataclass(frozen=True)
class MultiClientSession:
    """A-owned state; never pass this object to Party B. One key per session."""

    secret_context: ts.Context = field(repr=False)
    public_context_bytes: bytes = field(repr=False)
    context_id: str


@dataclass(frozen=True)
class MultiPublicSession:
    """B-owned public evaluation context, loaded once at handshake."""

    context: ts.Context = field(repr=False)
    context_id: str


def create_multi_client_session() -> MultiClientSession:
    ctx = create_ckks_context()
    ctx.generate_relin_keys()
    public_bytes = serialize_public_context(ctx)
    return MultiClientSession(ctx, public_bytes, sha256(public_bytes).hexdigest())


def accept_multi_public_session(public_bytes: bytes) -> MultiPublicSession:
    # No process-global cache: lifetime and client/key isolation are explicit.
    ctx = _load_public_context(public_bytes)
    if not ctx.has_galois_keys() or not ctx.has_relin_keys():
        raise ValueError("public context needs Galois and relinearization keys")
    return MultiPublicSession(ctx, sha256(public_bytes).hexdigest())


@dataclass
class MultiOfflineArtifacts:
    centroids: np.ndarray
    cluster_matrix: np.ndarray
    # A-facing query transform: identity once B folds its private scaler into
    # ``centroids``/``centroid_offsets``. Never put B's real statistics here.
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    cluster_assignments: np.ndarray
    max_size: int
    # Schema used to build these offline artifacts. Party A checks this to
    # verify layout agreement (see prepare_party_a_multi_query). Defaults to
    # None for manually constructed test fixtures.
    schema: AttributeSchema | None = None
    # True member counts per cluster, for offline diagnostics/plaintext reference
    # only. Private Round 2 must always scan max_size columns rather than
    # truncating to a secret cluster's size, which would leak the chosen cluster.
    cluster_sizes: np.ndarray | None = None
    # Per-centroid plaintext offsets B adds in Round 1 (None = all zero).
    centroid_offsets: np.ndarray | None = None

    def width_of(self, cluster_index: int) -> int:
        """Return the number of occupied columns in the given cluster."""

        if self.cluster_sizes is None:
            return int(self.max_size)
        return int(self.cluster_sizes[int(cluster_index)])


@dataclass
class MultiFirstRoundRequest:
    public_context_bytes: bytes
    encrypted_cluster_query: bytes
    context_id: str = ""


@dataclass
class MultiPartyAState:
    secret_context: ts.Context
    encrypted_match_query: ts.CKKSVector
    context_id: str = ""


@dataclass
class MultiSecondRoundRequest:
    encrypted_match_query: bytes
    encrypted_selector: bytes
    # Multi-cluster probing: one encrypted one-hot selector per probe.
    # ``encrypted_selector`` holds the first (highest-ranked) probe to preserve
    # single-probe caller compatibility; an empty tuple means single-probe mode.
    encrypted_selectors: tuple[bytes, ...] = ()
    # The cluster ranking stays at A; never send plaintext selected cluster IDs.
    context_id: str = ""


@dataclass
class MultiProtocolRun:
    catch: bool
    selected_cluster: int
    # Columns A decrypted (A-local early stop may make this < scanned_columns).
    checked_columns: int
    first_positive_column: int | None
    artifacts: MultiOfflineArtifacts
    # Clusters probed in descending centroid-score order, and which cluster hit first.
    probed_clusters: tuple[int, ...] = ()
    first_positive_cluster: int | None = None
    communication: dict[str, int] = field(default_factory=dict)
    # Columns B evaluated and shipped: always probes * max_size (public schedule).
    scanned_columns: int = 0


def _build_cluster_matrix(
    match_vectors: np.ndarray,
    assignments: np.ndarray,
    k: int,
) -> tuple[np.ndarray, int, np.ndarray]:
    matrix = np.asarray(match_vectors, dtype=np.float64)
    assignments = np.asarray(assignments, dtype=np.int32)
    if matrix.ndim != 2:
        raise ValueError("match_vectors must be 2-D")
    if assignments.shape != (matrix.shape[0],):
        raise ValueError("cluster assignment count mismatch")

    sizes = np.bincount(assignments, minlength=k)
    max_size = int(sizes.max()) if len(sizes) else 0

    # Wide multi-attribute vectors expand this 3-D matrix linearly with
    # match_dim, and Round 2 performs max_size HE iterations. Fail fast with an
    # actionable error pointing to k_mode rather than risking OOM.
    nbytes = k * max_size * matrix.shape[1] * np.dtype(np.float64).itemsize
    if nbytes > CLUSTER_MATRIX_MAX_BYTES:
        raise ValueError(
            f"cluster matrix would need {nbytes / 1024 ** 3:.2f} GiB "
            f"(k={k}, max_size={max_size}, match_dim={matrix.shape[1]}); "
            "reduce k via k_mode or shrink the schema's match_dim"
        )

    out = np.zeros((k, max_size, matrix.shape[1]), dtype=np.float64)
    for cluster_idx in range(k):
        members = matrix[assignments == cluster_idx]
        out[cluster_idx, : len(members), :] = members
    return out, max_size, sizes


def prepare_party_b_multi_offline(
    records_b: Iterable[Any],
    *,
    cfg: Any = None,
    k_mode: str | int = "sqrt",
    random_state: int = 42,
) -> MultiOfflineArtifacts:
    from .aliases import AliasDatabase

    alias_database = records_b if isinstance(records_b, AliasDatabase) else None
    schema = resolve_schema(cfg)
    records = list(records_b)
    if not records:
        raise ValueError("records_b cannot be empty")

    if alias_database is None:
        cluster_vectors, match_vectors = encode_record_vectors(records, schema)
    else:
        owners = np.asarray(alias_database.entity_indices)
        if (owners.shape != (len(records),) or not np.issubdtype(owners.dtype, np.integer)
                or not alias_database.entity_records or owners.min() < 0
                or owners.max() >= len(alias_database.entity_records)):
            raise ValueError("invalid alias-to-entity clustering mapping")
        cluster_vectors, unused = encode_record_vectors(alias_database.entity_records, schema)
        del unused
        unused, match_vectors = encode_record_vectors(records, schema)
        del unused

    if schema.standardize_cluster:
        scaler = StandardScaler()
        standardized = scaler.fit_transform(cluster_vectors)
        scaler_mean = scaler.mean_.astype(np.float64)
        scaler_scale = scaler.scale_.astype(np.float64)
    else:
        # Without standardization, Party A's (v - mean) / scale reduces to identity.
        standardized = cluster_vectors
        scaler_mean = np.zeros(schema.cluster_dim, dtype=np.float64)
        scaler_scale = np.ones(schema.cluster_dim, dtype=np.float64)

    # StandardScaler may produce exact zero scale for a constant feature; sklearn
    # exposes scale_=1 for such features, so A-side division remains safe.
    k = choose_k(len(cluster_vectors), mode=k_mode)
    centroids, assignments = run_cosine_kmeans(
        standardized,
        k=k,
        iterations=KMEANS_ITERATIONS,
        random_state=random_state,
    )
    if alias_database is not None:
        assignments = assignments[owners]
    cluster_matrix, max_size, cluster_sizes = _build_cluster_matrix(
        match_vectors, assignments, centroids.shape[0]
    )

    # B's scaler statistics are per-bucket frequencies of B's own database
    # (for exact-hash attributes, mean_ is literally the bucket occupancy).
    # Fold them into the centroids so A encrypts its raw vector instead.
    centroids, centroid_offsets = fold_standardization(
        centroids, scaler_mean, scaler_scale
    )
    scaler_mean = np.zeros_like(scaler_mean)
    scaler_scale = np.ones_like(scaler_scale)

    return MultiOfflineArtifacts(
        centroids=centroids,
        cluster_matrix=cluster_matrix,
        scaler_mean=scaler_mean,
        scaler_scale=scaler_scale,
        cluster_assignments=assignments,
        max_size=max_size,
        schema=schema,
        cluster_sizes=cluster_sizes,
        centroid_offsets=centroid_offsets,
    )


def prepare_party_a_multi_query(
    query: Any,
    artifacts: MultiOfflineArtifacts,
    *,
    cfg: Any = None,
    session: MultiClientSession | None = None,
) -> tuple[MultiFirstRoundRequest, MultiPartyAState]:
    schema = resolve_schema(cfg)

    # Layout check must fail closed: two schemas with the same total dimension
    # but different attribute order or kinds would produce plausible-looking
    # wrong dot products.
    if artifacts.schema is not None and artifacts.schema != schema:
        raise ValueError(
            "schema mismatch between Party A query and Party B artifacts: "
            f"A fingerprint {schema.fingerprint()} != B fingerprint "
            f"{artifacts.schema.fingerprint()}"
        )

    cluster_vec, match_vec = encode_record_vectors([query], schema)
    cluster_vec = cluster_vec[0]
    match_vec = match_vec[0]

    if artifacts.scaler_mean.shape != cluster_vec.shape:
        raise ValueError(
            f"cluster vector dim {cluster_vec.shape} does not match scaler "
            f"{artifacts.scaler_mean.shape}"
        )
    query_cluster_std = (
        cluster_vec - artifacts.scaler_mean
    ) / artifacts.scaler_scale

    standalone = session is None
    if session is None:
        session = create_multi_client_session()
    ctx = session.secret_context
    if not ctx.is_private():
        raise ValueError("Party A session must contain a secret key")
    enc_cluster = encrypt(query_cluster_std, ctx)
    enc_match = encrypt(match_vec, ctx)

    return (
        MultiFirstRoundRequest(
            public_context_bytes=session.public_context_bytes if standalone else b"",
            encrypted_cluster_query=enc_cluster.serialize(),
            context_id=session.context_id,
        ),
        MultiPartyAState(
            secret_context=ctx,
            encrypted_match_query=enc_match,
            context_id=session.context_id,
        ),
    )


def _load_public_context(public_context: bytes | ts.Context) -> ts.Context:
    if isinstance(public_context, bytes):
        ctx = ts.Context.load(public_context)
    else:
        ctx = public_context
    if ctx.is_private():
        raise ValueError("Party B must receive a public-only CKKS context")
    return ctx


def _load_cipher(
    value: ts.CKKSVector | bytes, context: ts.Context
) -> ts.CKKSVector:
    if isinstance(value, bytes):
        return ts.ckks_vector_from(context, value)
    # Rebind even native ciphertexts to B's public context. Never retain A's key.
    return ts.ckks_vector_from(context, value.serialize())


def _request_context(
    public_context: bytes | ts.Context | MultiPublicSession, context_id: str
) -> ts.Context:
    if isinstance(public_context, MultiPublicSession):
        if context_id != public_context.context_id:
            raise ValueError("CKKS session/context mismatch")
        return _load_public_context(public_context.context)
    if isinstance(public_context, bytes) and context_id:
        if sha256(public_context).hexdigest() != context_id:
            raise ValueError("CKKS session/context mismatch")
    elif context_id:
        raise ValueError("identified requests require a bound public session")
    return _load_public_context(public_context)


def compare_multi_to_centroids(
    request: MultiFirstRoundRequest,
    centroids: np.ndarray,
    *,
    public_session: MultiPublicSession | None = None,
    offsets: np.ndarray | None = None,
) -> list[bytes]:
    """Round 1 on B: ``<Enc(q), c_j> + offset_j`` for every centroid.

    Pass ``artifacts.centroid_offsets`` together with ``artifacts.centroids``;
    folded centroids without their offsets give a wrong cluster ranking.
    """
    matrix = np.asarray(centroids, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("centroids must be 2-D")
    offs = None
    if offsets is not None:
        offs = np.asarray(offsets, dtype=np.float64)
        if offs.shape != (matrix.shape[0],) or not np.isfinite(offs).all():
            raise ValueError("offsets must be a finite vector with one entry per centroid")
    ctx = _request_context(
        public_session if public_session is not None else request.public_context_bytes,
        request.context_id,
    )
    enc_query = _load_cipher(request.encrypted_cluster_query, ctx)
    if enc_query.size() != matrix.shape[1]:
        raise ValueError(
            f"query dim {enc_query.size()} does not match centroid dim {matrix.shape[1]}"
        )
    scores = [dot_ct_pt(enc_query, centroid) for centroid in matrix]
    if offs is not None:
        scores = [add_plain(score, float(o)) for score, o in zip(scores, offs)]
    return [score.serialize() for score in scores]


def _decrypt_centroid_scores(
    encrypted_scores: list[ts.CKKSVector | bytes],
    state: MultiPartyAState,
) -> np.ndarray:
    if not encrypted_scores:
        raise ValueError("encrypted_scores cannot be empty")
    scores = []
    for item in encrypted_scores:
        if isinstance(item, bytes):
            item = ts.ckks_vector_from(state.secret_context, item)
        plain = np.asarray(item.decrypt(), dtype=np.float64).reshape(-1)
        if plain.size != 1 or not np.isfinite(plain[0]):
            raise ValueError("centroid score must decrypt to one finite scalar")
        scores.append(float(plain[0]))
    return np.asarray(scores, dtype=np.float64)


EXHAUSTIVE_PROBE_MODES = frozenset({"all", "exhaustive"})


def _resolve_probes(probes: int | str | None, k: int) -> int:
    """Normalize ``probes`` into an integer probe count in ``[1, k]``.

    ``None``, ``"all"``, or ``"exhaustive"`` probes all ``k`` clusters in
    ranked order -- the only setting guaranteeing 100% cluster recall, at the
    cost of scanning all clusters when a query has no match in the database.
    """

    if probes is None:
        return k
    if isinstance(probes, str):
        token = probes.strip().lower()
        if token in EXHAUSTIVE_PROBE_MODES:
            return k
        if not token.isdigit():
            raise ValueError(
                f"probes must be a positive int, None, or one of "
                f"{sorted(EXHAUSTIVE_PROBE_MODES)}, got {probes!r}"
            )
        probes = int(token)
    value = int(probes)
    if value < 1:
        raise ValueError(f"probes must be >= 1, got {value}")
    return max(1, min(value, k))


def choose_multi_clusters(
    encrypted_scores: list[ts.CKKSVector | bytes],
    state: MultiPartyAState,
    *,
    probes: int | str | None = 1,
) -> tuple[MultiSecondRoundRequest, tuple[int, ...]]:
    """Select clusters to probe and emit an encrypted one-hot selector per probe.

    Probes are ordered by descending centroid score so A's local early stop
    hits the true cluster as quickly as possible. On FEBRL, the true cluster's
    average rank is ~0.3.

    Cost caveat: the "scans only a small fraction" figures below were measured
    with B stopping when A stopped, which leaks the match outcome to B. Under
    the fixed public schedule B always evaluates ``probes * max_size`` columns,
    so exhaustive probing costs a full padded scan for every query.

    A fixed probe count is used rather than score-gap thresholding because on
    FEBRL (5000 DB), when the true cluster is not ranked first, its score gap
    from the top centroid varies widely (p50 ~0.16, p90 ~0.41-0.67, p99 up to
    12). A fixed probe knob therefore exposes a predictable recall/cost curve.

    Historical benchmark note (FEBRL 5000 DB / 500 queries, k=100, averaged
    over seeds 7/13/42): top-1 recall was 0.887, top-8 reached 0.988, and
    exhaustive probing (``probes=None``) reached 1.0000 while scanning ~72
    columns on average due to early stopping. That earlier experiment truncated
    probes to true cluster widths using plaintext cluster IDs, which has been
    removed; the current private path pads every probe to ``max_size``.

    Returns:
        ``(request, probed_clusters)``, where ``probed_clusters`` aligns
        one-to-one with ``request.encrypted_selectors``.
    """

    scores = _decrypt_centroid_scores(encrypted_scores, state)
    n_probes = _resolve_probes(probes, scores.size)
    order = np.argsort(scores)[::-1]
    probed = tuple(int(c) for c in order[:n_probes])

    selectors = []
    for cluster_idx in probed:
        selector = np.zeros(scores.size, dtype=np.float64)
        selector[cluster_idx] = 1.0
        selectors.append(encrypt(selector, state.secret_context).serialize())

    return (
        MultiSecondRoundRequest(
            encrypted_match_query=state.encrypted_match_query.serialize(),
            encrypted_selector=selectors[0],
            encrypted_selectors=tuple(selectors),
            context_id=state.context_id,
        ),
        probed,
    )


def choose_multi_cluster(
    encrypted_scores: list[ts.CKKSVector | bytes],
    state: MultiPartyAState,
) -> tuple[MultiSecondRoundRequest, int]:
    """Single-probe convenience wrapper (equivalent to ``choose_multi_clusters(..., probes=1)``)."""

    request, probed = choose_multi_clusters(encrypted_scores, state, probes=1)
    return request, probed[0]


def column_wise_multi_probe_matching(
    cluster_matrix: np.ndarray,
    request: MultiSecondRoundRequest,
    public_context: bytes | ts.Context | MultiPublicSession,
    *,
    tau: float,
    cluster_sizes: np.ndarray | None = None,
):
    """Stream encrypted ``mask * (score - tau)`` values column-by-column across probes.

    Yields:
        ``(probe_index, column_index, ciphertext_bytes)``. Only Party A can map
        ``probe_index`` back to a cluster ID. Every probe scans all
        ``max_size`` columns without secret-dependent truncation.
        ``cluster_sizes`` is kept only for backward compatibility and is unused.
    """

    matrix = np.asarray(cluster_matrix, dtype=np.float64)
    if matrix.ndim != 3:
        raise ValueError("cluster_matrix must be 3-D")
    k, max_size, match_dim = matrix.shape
    if not np.isfinite(tau) or not 0 < tau <= 1:
        raise ValueError("tau must be finite and in (0, 1]")
    ctx = _request_context(public_context, request.context_id)
    enc_query = _load_cipher(request.encrypted_match_query, ctx)
    if enc_query.size() != match_dim:
        raise ValueError(
            f"encrypted match query dim {enc_query.size()} != {match_dim}"
        )

    selectors = tuple(request.encrypted_selectors) or (request.encrypted_selector,)
    if len(selectors) > k:
        raise ValueError("probe count cannot exceed cluster count")
    for probe_idx, selector_bytes in enumerate(selectors):
        enc_selector = _load_cipher(selector_bytes, ctx)
        if enc_selector.size() != k:
            raise ValueError(f"selector dim {enc_selector.size()} != k={k}")
        for column_idx in range(max_size):
            # Every row is one cluster; encrypted one-hot selector privately picks
            # the candidate vector from the selected cluster in this column.
            mask = _RNG.uniform(RANDOM_MASK_MIN, RANDOM_MASK_MAX)
            # Apply the random mask to the plaintext column and plaintext threshold
            # rather than post-multiplying the ciphertext: after ct-ct dot product,
            # the CKKS scale is already 2^80 and another plaintext multiplication
            # would exceed the modulus chain ("scale out of bounds"). This is
            # algebraically equivalent to mask * (score - tau) and matches
            # party_b/online_responder.py.
            # Multiply the encrypted one-hot selector against all clusters'
            # vectors in this column to privately pick the probed cluster's
            # candidate without revealing cluster assignments to Party A.
            enc_candidate = matmul_ct_pt(
                enc_selector, mask * matrix[:, column_idx, :]
            )
            enc_score = dot_ct_ct(enc_candidate, enc_query)
            enc_score = add_plain(enc_score, -mask * float(tau))
            yield probe_idx, column_idx, enc_score.serialize()


def column_wise_multi_matching(
    cluster_matrix: np.ndarray,
    request: MultiSecondRoundRequest,
    public_context: bytes | ts.Context,
    *,
    tau: float,
):
    """Single-probe convenience wrapper yielding only serialized ciphertexts."""

    for _, _, item in column_wise_multi_probe_matching(
        cluster_matrix, request, public_context, tau=tau
    ):
        yield item


def decrypt_multi_probe(
    tagged_scores,
    state: MultiPartyAState,
    *,
    eps: float = MULTI_ATTRIBUTE_DECRYPT_EPS,
    early_stop: bool = True,
) -> tuple[bool, int, int | None, int | None]:
    """Consume a ``(cluster_index, column_index, ciphertext)`` stream to detect matches.

    With multi-probing, ``early_stop`` applies across clusters: decryption stops
    at the first column exceeding ``eps``. This saves A's decryptions only; B
    must still evaluate and ship every probe x column (see
    ``run_multi_attribute_protocol``), or B learns the match outcome.
    """

    if not np.isfinite(eps) or eps < 0:
        raise ValueError("eps must be finite and nonnegative")
    checked = 0
    first_positive = None
    first_cluster = None
    for cluster_idx, column_idx, item in tagged_scores:
        if isinstance(item, bytes):
            item = ts.ckks_vector_from(state.secret_context, item)
        plain = np.asarray(item.decrypt(), dtype=np.float64).reshape(-1)
        if plain.size != 1 or not np.isfinite(plain[0]):
            raise ValueError("match score must decrypt to one finite scalar")
        value = float(plain[0])
        checked += 1
        if value > eps and first_positive is None:
            first_positive = column_idx
            first_cluster = cluster_idx
            if early_stop:
                return True, checked, first_positive, first_cluster
    return first_positive is not None, checked, first_positive, first_cluster


def decrypt_multi_match(
    encrypted_scores,
    state: MultiPartyAState,
    *,
    eps: float = MULTI_ATTRIBUTE_DECRYPT_EPS,
    early_stop: bool = True,
) -> tuple[bool, int, int | None]:
    tagged = ((-1, i, item) for i, item in enumerate(encrypted_scores))
    catch, checked, first_positive, _ = decrypt_multi_probe(
        tagged, state, eps=eps, early_stop=early_stop
    )
    return catch, checked, first_positive


def run_multi_attribute_protocol(
    records_b: Iterable[Any],
    query: Any,
    *,
    cfg: Any = None,
    k_mode: str | int = "sqrt",
    random_state: int = 42,
    early_stop: bool = True,
    tau: float | None = None,
    eps: float | None = None,
    artifacts: MultiOfflineArtifacts | None = None,
    probes: int | str | None = 1,
    session: MultiClientSession | None = None,
    public_session: MultiPublicSession | None = None,
) -> MultiProtocolRun:
    """Run the complete two-round attribute-based privacy-preserving protocol.

    Preserves the exact V1 two-round flow with schema-derived vector widths:
    Round 1 sends an encrypted cluster-dimension query to rank clusters;
    Round 2 sends an encrypted match-dimension query plus encrypted one-hot
    selector(s) for column-wise threshold evaluation.

    Args:
        cfg: ``None``, ``AttributeSchema``, ``MultiAttributeConfig``, or mapping.
        tau: Optional override for ``schema.similarity_threshold``.
        eps: Optional override for decryption threshold tolerance.
        artifacts: Precomputed Party B offline artifacts (k-means centroids and
            plaintext cluster matrix) to reuse across multiple queries on the
            same database. Raises ``ValueError`` on schema mismatch.
        probes: Number of top-ranked clusters to probe in Round 2. ``1`` matches
            V1 single-cluster selection; ``None`` or ``"all"`` probes all
            clusters in descending centroid-score order (100% cluster recall).
        session/public_session: Optional paired client/server CKKS sessions to
            reuse keys without reusing query/selector ciphertexts. When omitted,
            a fresh standalone keypair is generated for the query.
    """

    schema = resolve_schema(cfg)
    if artifacts is None:
        artifacts = prepare_party_b_multi_offline(
            records_b,
            cfg=schema,
            k_mode=k_mode,
            random_state=random_state,
        )
    elif artifacts.schema is not None and artifacts.schema != schema:
        raise ValueError(
            "schema mismatch between cfg and the supplied artifacts: "
            f"cfg fingerprint {schema.fingerprint()} != "
            f"artifacts fingerprint {artifacts.schema.fingerprint()}"
        )
    if (session is None) != (public_session is None):
        raise ValueError("provide both client and public sessions, or neither")
    if session is not None and session.context_id != public_session.context_id:
        raise ValueError("CKKS session/context mismatch")
    first_req, state = prepare_party_a_multi_query(
        query, artifacts, cfg=schema, session=session
    )
    if public_session is None:
        public_session = accept_multi_public_session(first_req.public_context_bytes)
    enc_centroid_scores = compare_multi_to_centroids(
        first_req,
        artifacts.centroids,
        public_session=public_session,
        offsets=artifacts.centroid_offsets,
    )
    second_req, probed_clusters = choose_multi_clusters(
        enc_centroid_scores, state, probes=probes
    )
    enc_match_scores = column_wise_multi_probe_matching(
        artifacts.cluster_matrix,
        second_req,
        public_session,
        tau=schema.similarity_threshold if tau is None else tau,
    )
    communication = {
        "context_bytes": len(first_req.public_context_bytes),
        "up1_bytes": len(first_req.public_context_bytes)
        + len(first_req.encrypted_cluster_query) + len(first_req.context_id.encode("ascii")),
        "down1_bytes": sum(map(len, enc_centroid_scores)),
        "up2_bytes": len(second_req.encrypted_match_query)
        + sum(map(len, second_req.encrypted_selectors))
        + len(second_req.context_id.encode("ascii")),
        "down2_bytes": 0,
    }

    def counted_scores():
        try:
            for probe, column, cipher in enc_match_scores:
                communication["down2_bytes"] += len(cipher)
                yield probe, column, cipher
        finally:
            enc_match_scores.close()

    decrypt_kwargs = {"early_stop": early_stop}
    if eps is not None:
        decrypt_kwargs["eps"] = eps
    stream = counted_scores()
    try:
        catch, checked, first_positive, first_probe = decrypt_multi_probe(
            stream, state, **decrypt_kwargs,
        )
        # Fixed public schedule: B finishes every probe x max_size column even
        # after A has its answer. Stopping B here would tell B whether A's
        # query matched and at which (probe, column).
        scanned = checked + sum(1 for _ in stream)
    finally:
        stream.close()
    communication["total_bytes"] = sum(
        communication[key] for key in ("up1_bytes", "down1_bytes", "up2_bytes", "down2_bytes")
    )
    return MultiProtocolRun(
        catch=catch,
        selected_cluster=probed_clusters[0],
        checked_columns=checked,
        first_positive_column=first_positive,
        artifacts=artifacts,
        probed_clusters=probed_clusters,
        first_positive_cluster=None if first_probe is None else probed_clusters[first_probe],
        communication=communication,
        scanned_columns=scanned,
    )
