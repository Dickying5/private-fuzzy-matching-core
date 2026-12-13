# Accountability Chain and Post-Hit Disclosure

Status: implemented for the hardened multi-attribute CKKS batch path.
Code: `core_ckks/accountability/`, `core_ckks/multi_attribute/accountable.py`.
Tests: `tests/test_accountability.py`, `tests/test_disclosure.py`,
`tests/test_accountable_ckks.py` (the last needs TenSEAL). Synthetic data only.

This builds on `docs/QUERIER_HARDENING.md` (rank-only Round 1, Round 2
validity binding, `QueryGuard`). Read that first.

## 1. Setting and target

Two (or more) regulated financial institutions exchange screening queries
under a bilateral data-sharing agreement: anti-money-laundering (AML) due
diligence, sanctions screening, fraud prevention. Both are licensed, bound by
contract and inspected by supervisors. Party A (querier) screens subjects
against Party B's (database holder's) records.

Target: **covert security with accountability**. We do not try to make every
deviation impossible (that needs ZK proofs or malicious-secure 2PC). We make
every query, every response and every disclosure attributable: each step
leaves evidence that the acting institution signed and cannot later deny, and
that a third party (regulator, auditor, court) can check without trusting
either side. A deviation that the protocol cannot prevent is then caught and
provable, which is what contracts and supervision act on.

Two concrete goals:

1. **Accountability chain.** Every query is signed by the querying institution
   and bound to a case and a stated legal basis and purpose. The log of what
   happened can be verified by both parties and by a third party; neither side
   can silently rewrite it, drop entries or repudiate its own messages. Query
   content never enters a log.
2. **Compliant exit after a hit.** On a hit A gets a pseudonymous match token.
   It means nothing to anyone except B's compliance function, which resolves
   it only on a formal, signed, case-bound and logged disclosure request. B's
   operational staff and systems never learn that a query hit, so they cannot
   tip off the customer. Decrypted CKKS values never travel back to B.

## 2. Roles and keys

| Key | Holder | Used for |
| :--- | :--- | :--- |
| A institution signing key (Ed25519) | A | query authorizations, Round 2 authorizations, checkpoint cosignatures, disclosure requests |
| B responder signing key (Ed25519) | B's matching service | log checkpoints, receipts |
| B compliance signing key (Ed25519) | B's compliance unit (e.g. the MLRO function) | disclosure packages and refusals |
| B compliance escrow key (X25519) | B's compliance unit; **the matching service holds only the public half** | opening per-batch escrow records |
| Witness key (Ed25519, optional) | regulator, auditor or an agreed third party | checkpoint cosignatures |
| CKKS secret key | A, fresh per batch | unchanged from the hardened path |

`TrustStore` pins `(institution, role) -> public key`. How keys are issued and
rotated (a PKI, or keys exchanged when the agreement is signed) is a
deployment matter; the code only verifies against the pinned keys.

`DataSharingAgreement` is the machine-readable part of the bilateral
contract: agreement id, the two parties, permitted legal-basis codes and
purposes, permitted batch sizes, fields that may be disclosed, disclosure
instrument kinds, the retention period for escrow and evidence, and the
authorization freshness window. Both sides load the same agreement; its digest
is inside every signed message so a message cannot be replayed under another
agreement or to another institution.

## 3. Accountability chain

### 3.1 Signed query authorization (A -> B, with Round 1)

```
QueryAuthorization {
  type, version, agreement_digest, requester, responder,
  request_id (128-bit random), issued_at, expires_at,
  legal_basis, purpose,                # codes from the agreement, in clear
  case_commitment,                     # H(salt_c || case_ref), case_ref hidden
  query_commitments[lanes],            # H(salt_i || canonical(query_i)) per lane
  lanes, context_id,                   # context_id = H(CKKS public context)
  payload_digest                       # H(all Round 1 ciphertext bytes)
} + Ed25519 signature by A
```

B verifies, before any homomorphic work: signature against the pinned A key;
agreement digest, requester and responder; freshness window; request id not
seen before; legal basis and purpose permitted; lane count is one of the
agreed batch sizes; context id matches the session. The payload digest is
checked while B reads the stream; B refuses to release a response if it does
not match. Then `QueryGuard` charges the budget as before, with the verified
requester as principal (the guard no longer has to trust a deployment-supplied
name).

Round 2 is authorized the same way (`Round2Authorization`: request id, hash of
the Round 1 ticket, probes, digests of the match and selector streams). So B
can show that A sent exactly those ciphertexts, and A can show that B accepted
them.

Why the case reference is committed, not sent: a case reference often embeds
internal identifiers, sometimes customer names. B does not need it to answer.
B does need to know the legal basis and purpose (to apply the agreement), so
those stay in clear. A must open the commitment for a supervisor or in a
disclosure request; a commitment that opens to no real case is evidence of a
fishing query. Per-lane query commitments work the same way: they hide the
subject now and bind A to it later.

### 3.2 Transparency log

B's log is an append-only Merkle tree (RFC 6962 hashing). Every event is a
leaf: authorization accepted or refused, guard admission, response issued,
disclosure decided. Leaves hold digests, codes and counts only: no query
content, no ciphertexts, no case reference, no record identifiers.

* B signs **checkpoints** `(log_id, size, root, timestamp)`.
* After each round A gets a **receipt** signed by B: the indices and leaf
  hashes of its entries, a checkpoint, inclusion proofs, and the digest of the
  exact response bytes. A checks the proofs and keeps the receipt.
* A **cosigns** a checkpoint only after checking a consistency proof from the
  last checkpoint it cosigned. A **witness** (regulator or agreed third party)
  can do the same. Anyone holding two B-signed checkpoints that are not
  consistent holds proof that B rewrote history.
* Inclusion and consistency proofs reveal only hashes, so A never sees other
  queriers' entries.

The existing `QueryGuard` writes into the same log (`TransparencyLog` keeps the
`append(event, **fields)` interface), so budget refusals are covered too.

What each side can prove afterwards:

| Claim | Evidence |
| :--- | :--- |
| A asked this query, under this case, legal basis and purpose | A's signed authorization (kept by B in its evidence store) + log entry |
| B received it and answered with these bytes | B-signed receipt with request and response digests |
| B did not drop or edit log entries since | consistency proofs between cosigned checkpoints |
| A's query concerned this subject | opening of the query commitment (A reveals salt and query) |

`audit_log(...)` in `accountability/audit.py` runs the third-party checks:
every leaf hash, every checkpoint signature and root, consistency across
checkpoints, every cosignature, that each authorization leaf has a matching
signed envelope in the evidence store, and that each receipt A presents is
included.

### 3.3 Metadata B still sees

B's matching service sees which institution queried, when, how many lanes,
and the legal-basis and purpose codes. Volume and timing alone can suggest
that an investigation is under way.

Addressed here:

* case reference and subject are committed, not sent;
* the agreement fixes allowed batch sizes and A pads each batch with dummy
  queries to the next allowed size (`pad_batch`), so the lane count says
  less about how many subjects A is screening. Dummy lanes cost budget.

Not addressed: timing (A can submit on a fixed schedule; that is a deployment
choice), and the total volume per period, which the budget itself records.
Read access to B's log and evidence store should be restricted to compliance
and audit roles; the code does not enforce access control.

## 4. Compliant exit after a hit

### 4.1 Match token

A decrypts Round 2 and sees which output slot is positive. That slot is
identified by `(request_id, lane, probe, position, column)`. This tuple is
the match token. It is pseudonymous: `position` refers to B's secret,
per-lane centroid permutation, and nobody, A included, can map it to a cluster
or record without that permutation.

B's matching service does not keep the permutations in the clear. At Round 1
it seals them (per batch) to the compliance unit's X25519 public key and
stores only the sealed **escrow record**. The digest of the escrow record goes
into the log and into A's receipt, so B is committed to the mapping at query
time and cannot later point the token at a different record. The plaintext
permutations live only in the Round 1 ticket, which Round 2 consumes (or which
expires after `ticket_ttl_seconds`); after that the service holds nothing that
can resolve a token.

The token carries only indices that A already chose (positions it selected in
Round 2, the column where it saw a hit). No decrypted CKKS value, masked score
or noise is ever sent back to B (CKKS is not IND-CPA-D secure: decrypted
approximate values handed to the other party can leak the secret key). The
disclosure request schema is strict and rejects any field it does not know,
so a numeric score cannot be smuggled in.

### 4.2 Disclosure request (A -> B compliance)

```
DisclosureRequest {
  type, version, agreement_digest, requester, responder,
  disclosure_id, issued_at, expires_at,
  token { request_id, lane, probe, position, column },
  case_opening  { case_ref, salt },          # must open the commitment
  query_opening { salt, query },             # must open query_commitments[lane]
  instrument    { kind, reference },         # e.g. a production order, an FIU request
  requested_fields [ ... ]
} + Ed25519 signature by A
```

The `DisclosureDesk` (B's compliance unit) accepts only if all hold:

1. signature, agreement, parties, freshness, disclosure id unused;
2. the original authorization exists in the evidence store, is from the same
   requester, and is within the retention period;
3. the case opening matches the commitment, and the instrument kind is
   permitted by the agreement;
4. the query opening matches the commitment for that lane (A cannot swap in a
   different subject after the fact);
5. the escrow record opens, its digest matches the one logged at Round 1, and
   the token's position and column map to a real record (not padding);
6. **plaintext re-check**: for the opened query, the record's cluster is in
   the plaintext top-p ranking and the record's plaintext match score is at
   least `tau - recheck_margin`. A token for a slot that was not a hit is
   refused. This is what stops a querier from collecting tokens for every slot
   and fishing: it can only obtain records that genuinely match a subject it
   committed to before it queried;
7. requested fields are a subset of what the agreement allows;
8. the token has not been disclosed before.

The decision (accepted or refused, with a reason code) is logged as a leaf
holding only the digest of the request. An accepted request returns a
`DisclosurePackage` signed with the compliance key: the permitted fields of
the record, the disclosure id and request digest, and a handling marker
(`CONFIDENTIAL - NO CUSTOMER CONTACT`). A refusal is also signed, so A cannot
claim it was ignored and B cannot later claim it refused.

At disclosure B's compliance unit learns the subject (A reveals it in the
query opening). That is inherent: a formal request has to name its subject.

### 4.3 Tipping-off controls

* Matching service: never learns a hit. Round 2 outputs are encrypted under
  A's key; the escrow is sealed to compliance; the service keeps no plaintext
  permutation after the round.
* Compliance unit: learns a hit only when A files a disclosure request.
* Log: disclosure leaves hold a digest, never the record or the subject, so
  log readers on B's side do not see which customer was asked about.
* The package carries a no-customer-contact marker. Keeping it out of
  customer-facing systems is B's procedure; code cannot enforce it.

## 5. What is still open

| Gap | Status |
| :--- | :--- |
| A still decrypts masked magnitudes `m·(score − τ)` | unchanged; the 1-bit output needs a different protocol (see QUERIER_HARDENING section 4) |
| Hit decisions are derived from decryptions | A sends B indices of hit slots in a disclosure request. Against a **malicious** B that crafts Round 2 values near A's decision threshold, whether A files a request leaks a bit about decryption noise. Mitigation here: A uses a fresh CKKS key per batch (enforced by the adapter, and B refuses a reused context id), and disclosure requests are rare, human-initiated and logged. Not a proof |
| Malicious B (wrong or incomplete answers) | receipts make B's responses attributable, but A still cannot verify that B scanned its whole database (review item 2) |
| Timing and volume metadata | see 3.3 |
| Key management, onboarding, access control on B's log and evidence store | deployment |
| Retention, purpose limitation and transfer rules for centroids, signatures and escrow | the agreement carries a retention period that the desk enforces for escrow; the legal rules themselves are not modelled (review item 6) |
| Single-attribute and serial paths | not wired; only the hardened batch path is |

## 6. Assumptions about regulation

The design follows common features of AML regimes rather than one statute:
a prohibition on tipping off, a requirement to keep records of information
requests and disclosures, purpose limitation, and that inter-institution
information sharing runs under a legal gateway (for example, statutory
sharing provisions or a bilateral agreement). These were not checked against
a specific jurisdiction's text; the legal-basis, purpose and instrument codes
in the example agreement are placeholders to be replaced with the ones the
actual agreement and jurisdiction define.
