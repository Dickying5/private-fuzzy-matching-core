# Three-Way Output: Hit, Gray Zone or Miss, and Nothing Else

Status: implemented for the multi-attribute CKKS batched track, on top of the
hardened protocol (`docs/QUERIER_HARDENING.md`) and the accountability chain
(`docs/ACCOUNTABILITY_AND_DISCLOSURE.md`). Code:
`core_ckks/multi_attribute/threeway.py`, `threeway_calibration.py`,
`core_ckks/twopc/` (garbled comparison and oblivious transfer),
`run_accountable_threeway_batch` in `multi_attribute/accountable.py`. Tests:
`tests/test_threeway.py`. Benchmark: `scripts/bench_three_way.py`.

> **Reference only, not for production.** The garbled circuit, oblivious
> transfer and masking in `core_ckks/twopc/` were written for this repository
> and have had no independent security review. Review found and fixed one
> leak of the MAC key (unmasked padding slots, section 2), and the statistical
> hiding margins are below the usual 40 bits (section 7). Use this to evaluate
> the design, not to screen real customers.

Scenario: regulated institutions screening customers or counterparties against
each other's records for AML and sanctions purposes, where a missed true match
costs far more than an alert that an analyst clears.

## 1. What each side learns

| | Hardened path (before) | Three-way path (now) |
| :--- | :--- | :--- |
| Querier A, per Round 2 slot | `m·(score − τ) + check`, `m ∈ [1, 10]`: the sign, the distance to τ up to a factor of 10, which probe and column it came from, how many slots came close | nothing: every slot value is masked by a uniform `r` with `|r| < 2^32` |
| Querier A, per lane (query) | derived from the slots above | one of `hit` (some record ≥ τ_hi), `gray` (some record ≥ τ_lo, none ≥ τ_hi), `miss`, plus one batch-wide `ok` bit |
| Querier A, on cheating inputs | noise of random sign per slot | `aborted` for the whole batch (all outputs 0), and B logs that A reported an abort |
| Database holder B | nothing about the result | nothing about the result (B garbles; A evaluates). B learns that A completed or aborted, because A must prove completion |
| B's compliance, on disclosure | the slot (probe, position, column) the token names | the lane and bucket; it rescores in plaintext and returns up to `max_records_per_disclosure` records |
| Disclosure token | `MatchToken(request, lane, probe, position, column)` | `BucketToken(request, lane, bucket, proof)`; `proof` is the circuit's output label, which A can only hold if that lane really evaluated to that bucket |

Unchanged: Round 1 still gives A a masked ranking of centroids (needed for
top-p), the Round 2 validity checks still apply, the budget and audit gate
still apply. See section 7.

## 2. Protocol

Rounds 1 and 2 are those of the hardened batched path, with two differences:
the CKKS chain is `[39, 39, 40, 40, 60]` (218 bits, N = 8192, still the 128-bit
HE-standard limit) instead of `[60, 40, 40, 60]`, and Round 2 runs with unit
masks, so slot `i` holds `y_i = score_i − τ_hi + check_i`.

1. **Shares.** For every real slot B adds `r_i` (uniform, multiple of 2^-20,
   `|r_i| < 2^32`) and also returns `c_i = α·y_i + β_i` (α uniform in
   [2^9, 2^10) per batch, applied by ciphertext doubling and adding so it costs
   no level; β_i like r_i). A decrypts `a_i = y_i + r_i` and `c_i`. The larger
   chain is what makes room for 2^32 masks: on the old chain the bottom level
   holds only about 2^20, which would hide `y` poorly. Measured decode error at
   2^32 is about 6e-7 (it scales as `|r|·2^-50`).
2. **Comparison.** B garbles one Boolean circuit for the batch
   (free-XOR + half-gates, fixed-key AES as a tweakable correlation-robust
   hash). A gets the labels of its 58 input bits per slot by OT extension
   (Chou–Orlandi base OT in the RFC 3526 3072-bit group, IKNP extension with the
   KOS consistency check, so a receiver that sends inconsistent choice bits is
   caught). Per slot, with 20 fractional bits:
   * `d = a − r` and `e = a − (r − G·2^20)` in 24 bits, `G = τ_hi − τ_lo`;
     `hit = d ≥ 0`, `ge = e ≥ 0`;
   * range check: `|d| < 4`, which bounds the MAC product and catches inflated
     inputs (a non-one-hot selector or an over-norm query makes the check
     terms large);
   * MAC check: `|c − β − α·d| < 2^-4` in 34-bit arithmetic.
   Then `hit` and `ge` are ORed over the lane's `probes × max_size` slots, all
   checks are ANDed over the whole batch into `ok`, and the outputs are
   `hit ∧ ok`, `ge ∧ ok`, `ok`. Padding columns are not compared, but A
   still decrypts them, so B fills them with fresh `r` and `β` of the same
   size. Left unmasked, the `c` tile there holds `α·(check − τ_hi)` and gives
   A the MAC key, and with it the distance oracle the MAC exists to stop
   (`test_padding_slots_of_the_mac_share_are_masked`).
3. **Completion.** A decodes three bits per lane and keeps the output labels.
   It sends a signed completion with the `ok` label (or a signed "aborted").
   B checks the label against the digest it kept and logs the outcome.

Both the circuit and every message depend only on the public batch shape
(lanes, probes, `max_size`), never on scores or outcomes
(`test_messages_and_work_do_not_depend_on_the_outcome`).

## 3. Why this comparison mechanism

| Option | Why not chosen |
| :--- | :--- |
| Approximate the sign function in CKKS | Needs high-degree polynomials and bootstrapping at N = 8192 parameters this repo does not have; errors concentrate exactly at the threshold; A would still decrypt one value per slot unless the OR over a lane is also done homomorphically, which multiplies the depth again |
| Additive mask with no checks, then any comparison | A chooses its own comparison inputs after decrypting, so it can add `t` and learn `y ≥ −t`: a distance oracle per query, i.e. the leak we are removing |
| Function secret sharing (distributed comparison functions) | Needs a trusted dealer or a third server to deal keys; not available between two banks |
| DGK / Paillier comparison | Hundreds of public-key operations per slot; slower than a garbled circuit at these widths |
| **Masked shares + one garbled circuit (chosen)** | Standard HE-to-GC conversion (as in GAZELLE / Cheetah-style designs); exact at the threshold; per-lane OR inside the circuit so A never sees slot bits; output labels double as unforgeable proofs for disclosure; one round trip |

The MAC is what makes this sound against a deviating A without zero-knowledge
proofs: shifting `a` by `t` passes only if A also shifts `c` by `α·t` within
2^-4, without knowing α. Per attempt that succeeds with probability about
`max(2^-9, 2.4e-4 / t)` (t in score units), and a failed attempt aborts the
whole batch, is logged when A reports, and blocks every disclosure for that
request. The MAC is about 93% of the circuit (679 AND gates per slot in all).

The garbled circuit and OT in `core_ckks/twopc/` are a compact reference
implementation of the standard constructions, vectorized in numpy so a batch
garbles in well under a second. For production they should be replaced by an
audited library such as EMP-toolkit (already used by this repository's C++
track), which would also cut table size by a further 25% with three-halves
garbling. Installing it was out of scope for this change.

## 4. Calibration for recall

`threeway_calibration.calibrate_three_way` replaces the F1-style single
threshold:

* `τ_lo` is the order statistic of the positive calibration scores that,
  with the stated confidence (default 95%), keeps at least the recall target
  of true matches at or above it. It uses the exact binomial bound, so it
  assumes no distribution. 299 positives are the minimum for 99% at 95%
  confidence; with fewer it raises `CalibrationInfeasible` rather than
  returning a number that cannot meet the target.
* Recall is end to end: a true match whose cluster is not among the probed
  top-p counts as a miss at every threshold. If those misses alone exceed the
  allowed miss rate it also refuses, and says to probe more clusters.
  `within_probed=True` states the target over probed true matches only and
  reports the clustering cap next to it.
* `τ_hi` is the lowest threshold at which, with the same confidence, at most
  `negative_hit_rate` of queries without a true match would auto-escalate;
  never below `τ_lo`.
* Both thresholds leave the CKKS noise margin (1e-4) on the side of review.

## 5. Accountability changes

* `DataSharingAgreement.output_mode` (`masked_scores` | `three_way`) and
  `max_records_per_disclosure`.
* After Round 2, B garbles and **before sending any table** calls
  `AccountableResponder.comparison`, which seals the digests of every lane's
  `hit` and `gray` '1' labels to compliance, keeps the `ok` digest, and logs
  the garbled-payload digest and both thresholds (as integers in millionths).
* A's signed `comparison_completion` carries the `ok` label or "aborted".
  B verifies it, logs it, and returns a round-3 receipt that A checks and
  cosigns like the others. The request is disclosable only after an `ok`
  completion.
* `DisclosureDesk` accepts `BucketToken`s in three-way mode (and refuses slot
  tokens there): it checks the label against the sealed digest, then rescores
  the committed query in plaintext over its top-p clusters and returns at most
  `max_records_per_disclosure` records at or above the logged threshold for
  that bucket (minus the agreed margin), best first. A borrowed label from
  another lane, a guessed label, or a token for a request that aborted or never
  completed is refused and logged.
* `audit_log` checks that every logged completion is A's signed statement with
  the same outcome, and reports comparisons, aborted comparisons and
  comparisons never completed.

## 6. Measurements (synthetic, this machine)

`python scripts/bench_three_way.py --records 1000 --probes 3 --ckks-queries 32`.
Database: 1,000 synthetic people (pronounceable generated names, 40% with a
middle name, DOB). Positives: perturbed copies (typos, transliteration
variants, dropped middle names, surname-first order, initials; 15% DOB
day/month swaps, 5% missing DOB). Negatives: people not in the database, 30% sharing a
first or last name with a database record. 1,200 queries calibrate, a
disjoint 1,200 test. k = 31, `max_size` = 49, `match_dim` = 306, top-3.

Accuracy on the test split (lane level; precision = alerted lanes that are
positives, half the test queries are positive):

| Output | Thresholds | Recall of true match | Precision | Queries without a match sent to review |
| :--- | :--- | ---: | ---: | ---: |
| Current, schema τ | 0.80 | 71.2% | 100% | 0% |
| Current, F1-optimal τ | 0.70 | 80.7% | 94.6% | 4.7% |
| Three-way, auto-hit only | τ_hi = 0.756 | 75.8% | 98.7% | 1.0% (auto-hit) |
| Three-way, hit or gray, 99% target | τ_lo = 0.488 | 89.3% (99.8% of probed) | 49.9% | 98.8% gray |

What a recall target costs in review load on this data (target stated over
true matches in the probed clusters):

| Recall target | τ_lo | Test recall, probed | Test recall, end to end | Queries without a match sent to review |
| :--- | ---: | ---: | ---: | ---: |
| 90% | 0.700 | 90.3% | 80.8% | 4.7% |
| 95% | 0.624 | 95.2% | 85.2% | 40.2% |
| 98% | 0.533 | 99.6% | 89.2% | 97.5% |

Two findings matter more than the thresholds:

1. **Cluster routing caps recall.** With top-3 of 31 clusters, 10.5% of true
   matches are never compared, at any threshold; top-10 cuts that to 2.8%.
   The calibration refuses an end-to-end 99% target for this reason. A
   sanctions deployment should probe more clusters or use exhaustive probing
   for the screening list, accepting the cost.
2. **The score separates the hardest variants poorly.** An unrelated person's
   best candidate among the ~150 probed records scores around 0.61 (median),
   while the worst 2% of true variants (initial plus missing DOB, several
   edits at once) score below 0.54. Above about 95% recall, review load grows
   to nearly every query. That is a property of the scoring function, not of
   the output format; the three-way output makes the trade-off explicit and
   lets each institution set it, but better features for initials and
   transliteration would move the curve.

Cost, one batch of 32 queries (96 Round 2 rows, 4,704 compared slots):

| | Hardened | Three-way | Change |
| :--- | ---: | ---: | ---: |
| Total time | 30.7 s | 45.7 s | +49% |
| Round 1 / Round 2 | 4.2 s / 26.5 s | 6.6 s / 35.3 s | bigger chain |
| Garble + OT + evaluate | – | 0.7 s + 3.0 s | |
| Public context | 35 MB | 53 MB | |
| A → B ciphertexts | 263 MB | 312 MB | +19% |
| B → A ciphertexts | 0.5 MB | 1.1 MB | a and c |
| Garbled tables + labels | – | 108 MB | 23 KB per slot |
| OT | – | 13 MB | |
| Total | 299 MB | 488 MB | +63% |

The CKKS run gave exactly the plaintext reference's bucket for all 32 lanes,
and its hits equal the hardened path's hits at τ_hi.

## 7. What remains open

| Gap | Note |
| :--- | :--- |
| Round 1 ranking | A still sees a masked ranking of centroids per query; unchanged from the hardened path |
| Malicious B | B is semi-honest. A malicious B could garble a different circuit or mount selective failure on A's input labels, learning about A's bits. Authenticated garbling or dual execution would close this |
| Production 2PC library | Reference GC/OT here, not for production; replace with an audited library such as EMP-toolkit (install needs the operators' approval) |
| Adaptive valid-looking queries | Still bounded only by the budget, as before; A now gets three outcomes per query instead of slot values, which slows hill-climbing sharply |
| Small MAC shifts | A shift of `t` succeeds with probability about `2.4e-4 / t`; tiny shifts are likely to pass but move the threshold by tiny amounts. Every failure aborts and is logged |
| Gray-zone disclosure policy | Gray-zone records are less likely matches; the agreement caps them per lane, and a stricter deployment could require a different instrument for gray tokens |
| CKKS noise as a side channel | B's evaluation noise is not flooded; same as the existing paths |
| Statistical hiding below 40 bits | Masks are uniform with `|r|, |β| < 2^32`. Per slot, `a` hides `|y| < 4` to about 2^-31 statistical distance and `c` hides `|α·y| < 2^12` to about 2^-21. Over a batch of a few thousand slots the bound on `c` is only about 2^-9. Larger masks need a longer CKKS chain or a different packing; until then this is a known weakness, not a proof |
| Slots past the active layout | TenSEAL encrypts a vector into all 4096 slots, but plaintext additions reach only the vector's own length, so slots past the tile layout get no `r` or `β`. Measured values there were dominated by encoding noise and showed neither `y` nor `α`, but that is an observation, not a bound. Closing it needs slot-level control below TenSEAL's Python API (SEAL directly, or explicit masking of every slot) |
| Independent review | The GC, OT and HE-to-GC conversion need a review by someone other than the author before any production use |
