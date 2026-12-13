"""Toy CKKS, written out by hand for the teaching deck.

INSECURE ON PURPOSE. N = 8 (4 slots), power-of-two moduli, tiny key-switch
base. Every step that TenSEAL/SEAL does inside C++ is spelled out here with
Python integers so the deck can show real numbers:

  encode (canonical embedding) -> RLWE key gen -> encrypt -> decrypt
  add -> plaintext multiply -> rescale -> rotation (Galois automorphism +
  key switching) -> rotate-and-sum dot product -> masking.

Real CKKS (SEAL, used by TenSEAL) differs in: N = 8192, an RNS chain of
primes instead of powers of two, a special modulus P for key switching, and
NTT-based polynomial arithmetic. The algebra is the same.

Run:  python scripts/teaching/toy_ckks.py  > scripts/teaching/out/toy_ckks.json
"""

from __future__ import annotations

import json
import random
import sys

import numpy as np

N = 8                 # ring degree: polynomials mod X^8 + 1
SLOTS = N // 2        # 4 complex slots (we use real values)
LOG_DELTA = 24
DELTA = 2 ** LOG_DELTA
LOG_Q0 = 30           # base modulus after two rescales
LEVELS = 2            # like TenSEAL's [60, 40, 40, 60]: two multiplications
Q = [2 ** (LOG_Q0 + LOG_DELTA * level) for level in range(LEVELS + 1)]  # Q[0] < Q[1] < Q[2]
KS_BASE_LOG = 4       # key-switching digit base T = 2^4
SIGMA = 3.2
HAMMING = 4           # secret has 4 nonzero coefficients in {-1, +1}

rng = random.Random(20261213)
nprng = np.random.default_rng(20261213)

# primitive 2N-th root of unity and the slot evaluation points xi^(5^j)
XI = np.exp(1j * np.pi / N)
SLOT_EXP = [pow(5, j, 2 * N) for j in range(SLOTS)]           # 1, 5, 9, 13
ALL_EXP = SLOT_EXP + [(2 * N - e) % (2 * N) for e in SLOT_EXP]  # plus conjugates


# ----------------------------------------------------------------- polynomials
def centered(x: int, q: int) -> int:
    x %= q
    return x - q if x > q // 2 else x


def poly_mod(p, q):
    return [centered(c, q) for c in p]


def poly_add(a, b, q):
    return [centered(x + y, q) for x, y in zip(a, b)]


def poly_mul(a, b, q):
    """Negacyclic convolution: X^N = -1."""
    out = [0] * N
    for i, x in enumerate(a):
        if x == 0:
            continue
        for j, y in enumerate(b):
            k = i + j
            if k < N:
                out[k] += x * y
            else:
                out[k - N] -= x * y
    return [centered(c, q) for c in out]


def poly_scalar(a, s, q):
    return [centered(x * s, q) for x in a]


def automorphism(p, g, q):
    """p(X) -> p(X^g) mod X^N + 1 (g odd)."""
    out = [0] * N
    for i, c in enumerate(p):
        e = (i * g) % (2 * N)
        if e < N:
            out[e] += c
        else:
            out[e - N] -= c
    return [centered(c, q) for c in out]


# ----------------------------------------------------------------- encoding
def vandermonde(exps):
    return np.array([[XI ** (e * k) for k in range(N)] for e in exps])


V_ALL = vandermonde(ALL_EXP)


def encode(z, scale=DELTA):
    z = np.asarray(z, dtype=np.complex128)
    target = np.concatenate([z, np.conj(z)]) * scale
    coeffs = np.linalg.solve(V_ALL, target)
    real = np.real(coeffs)
    return [int(round(c)) for c in real], [float(c) for c in real]


def decode(p, scale):
    vals = vandermonde(SLOT_EXP) @ np.asarray(p, dtype=np.float64)
    return [float(v.real) / scale for v in vals]


# ----------------------------------------------------------------- sampling
def gauss():
    return [int(round(x)) for x in nprng.normal(0, SIGMA, N)]


def ternary():
    return [rng.choice((-1, 0, 1)) for _ in range(N)]


def sparse_secret():
    s = [0] * N
    for i in rng.sample(range(N), HAMMING):
        s[i] = rng.choice((-1, 1))
    return s


def uniform(q):
    return [centered(rng.randrange(q), q) for _ in range(N)]


# ----------------------------------------------------------------- scheme
def keygen():
    s = sparse_secret()
    a = uniform(Q[LEVELS])
    e = gauss()
    b = poly_add(poly_scalar(poly_mul(a, s, Q[LEVELS]), -1, Q[LEVELS]), e, Q[LEVELS])
    return s, (b, a), e


def ksk_gen(s_from, s, q):
    """Key-switching key: encryptions of T^i * s_from under s (digit decomposition)."""
    digits = (q.bit_length() + KS_BASE_LOG - 1) // KS_BASE_LOG
    keys = []
    for i in range(digits):
        a = uniform(q)
        e = gauss()
        b = poly_add(poly_add(poly_scalar(poly_mul(a, s, q), -1, q), e, q),
                     poly_scalar(s_from, 2 ** (KS_BASE_LOG * i), q), q)
        keys.append((b, a))
    return keys


def key_switch(c0, c1_from, ksk, q):
    """Turn (c0, c1_from) decryptable with s_from into (c0', c1') decryptable with s."""
    T = 2 ** KS_BASE_LOG
    digits_used = (q.bit_length() + KS_BASE_LOG - 1) // KS_BASE_LOG
    rem = [c % q for c in c1_from]          # non-negative representatives
    new0, new1 = list(c0), [0] * N
    for i in range(digits_used):
        d = [(r >> (KS_BASE_LOG * i)) & (T - 1) for r in rem]
        kb, ka = ksk[i]
        new0 = poly_add(new0, poly_mul(d, [centered(x, q) for x in kb], q), q)
        new1 = poly_add(new1, poly_mul(d, [centered(x, q) for x in ka], q), q)
    return new0, new1


def encrypt(m, pk, q):
    b, a = pk
    v, e0, e1 = ternary(), gauss(), gauss()
    c0 = poly_add(poly_add(poly_mul(v, [centered(x, q) for x in b], q), m, q), e0, q)
    c1 = poly_add(poly_mul(v, [centered(x, q) for x in a], q), e1, q)
    return (c0, c1), dict(v=v, e0=e0, e1=e1)


def decrypt_poly(ct, s, q):
    c0, c1 = ct
    return poly_add(c0, poly_mul(c1, s, q), q)


def rescale(ct, q):
    """Divide by Delta and round; modulus drops from q to q / Delta."""
    q_new = q // DELTA
    return tuple([centered(int(round(c / DELTA)), q_new) for c in part] for part in ct), q_new


def main():
    out: dict = dict(
        warning="INSECURE toy parameters for teaching only",
        params=dict(N=N, slots=SLOTS, log_delta=LOG_DELTA, delta=DELTA,
                    log_q=[q.bit_length() - 1 for q in Q], ks_base_log=KS_BASE_LOG,
                    sigma=SIGMA, secret_hamming_weight=HAMMING,
                    slot_exponents=SLOT_EXP, all_exponents=ALL_EXP),
    )

    # --- encoding
    x = [0.50, 0.30, 0.70, 0.40]          # "query"
    y = [0.45, 0.35, 0.65, 0.50]          # "candidate"
    mx, mx_real = encode(x)
    my, my_real = encode(y)
    out["encode"] = dict(
        x=x, y=y, x_coeffs_unrounded=mx_real, x_coeffs=mx, y_coeffs=my,
        x_decoded=decode(mx, DELTA), y_decoded=decode(my, DELTA),
        x_rounding_error=[a - b for a, b in zip(decode(mx, DELTA), x)],
        roots=[dict(exponent=e, re=float((XI ** e).real), im=float((XI ** e).imag)) for e in SLOT_EXP],
        exact_dot=float(np.dot(x, y)),
    )
    # sanity: slotwise product property
    prod_poly = poly_mul(mx, my, 2 ** 200)
    out["encode"]["product_decoded"] = decode(prod_poly, DELTA * DELTA)
    out["encode"]["slotwise_product"] = [a * b for a, b in zip(x, y)]
    # rotation property on plaintext
    rot = automorphism(mx, 5, 2 ** 200)
    out["encode"]["x_rot5_decoded"] = decode(rot, DELTA)

    # --- keys
    s, pk, e_pk = keygen()
    qL = Q[LEVELS]
    s2 = poly_mul(s, s, qL)
    rlk = ksk_gen(s2, s, qL)
    gal = {g: ksk_gen(automorphism(s, g, qL), s, Q[LEVELS - 1]) for g in (5, 25)}
    out["keys"] = dict(secret=s, pk_b=[str(c) for c in pk[0]], pk_a=[str(c) for c in pk[1]],
                       pk_error=e_pk,
                       check_b_plus_a_s=poly_add(pk[0], poly_mul(pk[1], s, qL), qL),
                       relin_key_parts=len(rlk), galois_key_parts=len(gal[5]))

    # --- encrypt x
    ct, enc_noise = encrypt(mx, pk, qL)
    raw = decrypt_poly(ct, s, qL)
    out["encrypt"] = dict(
        q_bits=qL.bit_length() - 1,
        c0=[str(c) for c in ct[0]], c1=[str(c) for c in ct[1]],
        v=enc_noise["v"], e0=enc_noise["e0"], e1=enc_noise["e1"],
        decrypted_poly=raw, message_poly=mx,
        noise_poly=[a - b for a, b in zip(raw, mx)],
        decoded=decode(raw, DELTA),
        decode_error=[a - b for a, b in zip(decode(raw, DELTA), x)],
    )

    # --- add a fresh encryption of y
    ct_y, _ = encrypt(my, pk, qL)
    ct_sum = (poly_add(ct[0], ct_y[0], qL), poly_add(ct[1], ct_y[1], qL))
    dec_sum = decrypt_poly(ct_sum, s, qL)
    out["add"] = dict(decoded=decode(dec_sum, DELTA), exact=[a + b for a, b in zip(x, y)],
                      noise_poly=[a - b - c for a, b, c in zip(dec_sum, mx, my)])

    # --- plaintext multiply by y, then rescale
    ct_mul = (poly_mul(ct[0], my, qL), poly_mul(ct[1], my, qL))
    dec_mul = decrypt_poly(ct_mul, s, qL)
    target = poly_mul(mx, my, qL)
    ct_rs, q1 = rescale(ct_mul, qL)
    dec_rs = decrypt_poly(ct_rs, s, q1)
    out["mul_plain"] = dict(
        scale_before=f"2^{2 * LOG_DELTA}", q_bits_before=qL.bit_length() - 1,
        decoded_before_rescale=decode(dec_mul, DELTA * DELTA),
        noise_before_rescale=[a - b for a, b in zip(dec_mul, target)],
        q_bits_after=q1.bit_length() - 1,
        decoded_after_rescale=decode(dec_rs, DELTA),
        exact=[a * b for a, b in zip(x, y)],
        error_after_rescale=[a - b * c for a, b, c in zip(decode(dec_rs, DELTA), x, y)],
        c0_after_rescale_first2=[str(c) for c in ct_rs[0][:2]],
    )

    # --- rotate and sum: slot j <- sum of all slots
    def rotate(ct_in, g, q):
        c0g = automorphism(ct_in[0], g, q)
        c1g = automorphism(ct_in[1], g, q)
        # (c0g, c1g) decrypts under s(X^g); switch back to s with the Galois key
        return key_switch(c0g, c1g, gal[g], q)

    steps = []
    acc = ct_rs
    acc_dec = decode(decrypt_poly(acc, s, q1), DELTA)
    steps.append(dict(label="after multiply + rescale", decoded=acc_dec))
    for g, shift in ((5, 1), (25, 2)):
        r = rotate(acc, g, q1)
        r_dec = decode(decrypt_poly(r, s, q1), DELTA)
        acc = (poly_add(acc[0], r[0], q1), poly_add(acc[1], r[1], q1))
        acc_dec = decode(decrypt_poly(acc, s, q1), DELTA)
        steps.append(dict(label=f"rotate by {shift} (X -> X^{g}) and add", rotated=r_dec, decoded=acc_dec))
    exact_dot = float(np.dot(x, y))
    out["rotate_sum"] = dict(steps=steps, exact_dot=exact_dot,
                             final_errors=[v - exact_dot for v in acc_dec])

    # --- mask like Round 2: m * (dot - tau), m folded into the plaintext
    tau, m = 0.80, 3.7
    my_masked, _ = encode([m * v for v in y])
    ct_m = (poly_mul(ct[0], my_masked, qL), poly_mul(ct[1], my_masked, qL))
    ct_m, q1 = rescale(ct_m, qL)
    acc = ct_m
    for g in (5, 25):
        r = rotate(acc, g, q1)
        acc = (poly_add(acc[0], r[0], q1), poly_add(acc[1], r[1], q1))
    shift_poly, _ = encode([-m * tau] * SLOTS)
    acc = (poly_add(acc[0], shift_poly, q1), acc[1])
    dec = decode(decrypt_poly(acc, s, q1), DELTA)
    out["masked"] = dict(tau=tau, m=m, exact=m * (exact_dot - tau), decoded=dec)

    # --- noise budget table
    out["noise_summary"] = dict(
        fresh=max(abs(v) for v in out["encrypt"]["noise_poly"]),
        after_add=max(abs(v) for v in out["add"]["noise_poly"]),
        before_rescale=max(abs(v) for v in out["mul_plain"]["noise_before_rescale"]),
    )
    json.dump(out, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
