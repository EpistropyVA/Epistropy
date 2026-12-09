"""Where does p = 23 first appear in the BCC gap-prime scan?  Exact mod-p version (no floats).

Object (prime_generation_L_scan.py): H(k) = sum_R T[R] z^R, 20x20, z = (z1,z2,z3) on the L-grid of the torus.
  det(xI - H) = (x+3)^m G(x, z)   (m = number of exactly flat bands at -3)
  "p appears at L"  <=>  p | Norm( G(-3, zeta) ) for some L-grid point zeta
                    <=>  G(-3, .) mod p vanishes at a point whose coordinates are L-th roots of unity in F_pbar (p not | L).
Hence the first L for p divides p^f - 1 for some f; a true hole needs G(-3,.) mod p to have no torus zero at all.

Method: over F_q (q = p, and p^2 via F_p[t]/(t^2 - nonresidue)), for every torus point with coordinates in mu_d^3,
compute det(xI - H) at 21 values of x (q >= 23 > 20 points available), interpolate the degree-20 char poly,
shift to the (x+3)-basis, check the first m coefficients vanish (flatness exact), read G(-3) = coefficient m.
Report, for each divisor d of q-1, whether a zero exists on mu_d^3 but not on any mu_e^3 with e | d, e < d.

Calibration (can FAIL; scan values at L=3,4,6 are exact integers):
  p = 13: scan says first at L=4 -> need zero on mu_4^3, none on mu_3^3, none on mu_2^3 / mu_1^3.
          ⚠ the mu_2^3 clause is a spec error: the scan starts at L=3, L=2 was never scanned, and 13 appears at
          every even L (4, 6, 8). A zero on mu_2^3 (6/8 observed) is consistent. The reported CALIBRATION FAIL is
          this spec error; the other three cells (13 none on mu_3^3, 13 some on mu_4^3, 7 some on mu_3^3) pass.
  p = 7 : scan says first at L=3 -> need zero on mu_3^3.
Scope: F_p only for p=23 in this pass (L | 22). F_{p^2} extension deferred unless F_p has no zero.
"""
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prime_generation_L_scan import build_transfer_blocks_L3  # noqa: E402

T = {R: np.rint(B).astype(np.int64) for R, B in build_transfer_blocks_L3().items() if np.any(B != 0)}

# flat multiplicity m at generic k (float, only to fix m)
kg = np.array([0.37, 1.13, 2.71])
Hg = sum(B * np.exp(1j * np.dot(kg, R)) for R, B in T.items())
m = int(np.sum(np.abs(np.linalg.eigvalsh(Hg) + 3) < 1e-8))
print(f"nonzero T blocks: {len(T)}; flat multiplicity m = {m}")

def det_mod(A, p):
    A = A.copy() % p
    n = A.shape[0]; d = 1
    for c in range(n):
        piv = next((r for r in range(c, n) if A[r, c]), None)
        if piv is None:
            return 0
        if piv != c:
            A[[c, piv]] = A[[piv, c]]; d = -d
        d = d * int(A[c, c]) % p
        inv = pow(int(A[c, c]), p - 2, p)
        f = (A[c + 1:, c] * inv) % p
        A[c + 1:] = (A[c + 1:] - np.outer(f, A[c])) % p
    return d % p

def charpoly_mod(A, p):
    A = A.copy() % p
    n = A.shape[0]
    for j in range(n - 2):
        piv = next((i for i in range(j + 1, n) if A[i, j]), None)
        if piv is None:
            continue
        if piv != j + 1:
            A[[j + 1, piv]] = A[[piv, j + 1]]
            A[:, [j + 1, piv]] = A[:, [piv, j + 1]]
        inv = pow(int(A[j + 1, j]), p - 2, p)
        for i in range(j + 2, n):
            if A[i, j]:
                f = int(A[i, j]) * inv % p
                A[i] = (A[i] - f * A[j + 1]) % p
                A[:, j + 1] = (A[:, j + 1] + f * A[:, i]) % p
    # recurrence on upper Hessenberg (0-indexed): P[k] = char poly of leading k x k block
    P = [np.array([1], dtype=np.int64)]
    for k in range(1, n + 1):
        h = A[k - 1, k - 1]
        pk = np.zeros(k + 1, dtype=np.int64)
        pk[1:] = P[k - 1]
        pk[:k] = (pk[:k] - h * P[k - 1]) % p
        prod = 1
        for i in range(k - 1, 0, -1):
            prod = prod * int(A[i, i - 1]) % p
            t = int(A[i - 1, k - 1]) * prod % p
            if t:
                pk[: i] = (pk[: i] - t * P[i - 1]) % p
        P.append(pk % p)
    return P[n]

def taylor_shift(c, a, p):
    """coefficients of f(y - a) in powers of y, given f(x) = sum c_j x^j (so y = x + a)."""
    c = [int(v) % p for v in c]
    n = len(c)
    out = c[:]
    for i in range(n):
        for j in range(n - 2, i - 1, -1):
            out[j] = (out[j] - a * out[j + 1]) % p
    return out

def G_at(zs, p):
    """zs: (z1,z2,z3) in F_p^*. Returns G(-3) mod p, and whether flatness is exact."""
    H = np.zeros((20, 20), dtype=np.int64)
    for R, B in T.items():
        ph = 1
        for zi, ri in zip(zs, R):
            ph = ph * pow(zi, ri % (p - 1), p) % p
        H = (H + ph * B) % p
    # char poly via Hessenberg reduction over F_p (valid for any p; interpolation needs p > 20)
    cp = charpoly_mod(H, p)                 # coefficients low->high in x
    coef = taylor_shift(cp, 3, p)           # coefficients in y = x + 3
    flat_ok = all(coef[j] == 0 for j in range(m))
    return int(coef[m]), flat_ok

def mu(d, p):
    g = next(g for g in range(2, p) if all(pow(g, (p - 1) // q, p) != 1 for q in set(sympy_factors(p - 1))))
    h = pow(g, (p - 1) // d, p)
    return [pow(h, i, p) for i in range(d)]

def sympy_factors(n):
    out, d = [], 2
    while d * d <= n:
        while n % d == 0:
            out.append(d); n //= d
        d += 1
    if n > 1:
        out.append(n)
    return out

def divisors(n):
    return [d for d in range(1, n + 1) if n % d == 0]

def scan(p, ds):
    res = {}
    for d in ds:
        pts = list(itertools.product(mu(d, p), repeat=3))
        zeros, bad = 0, 0
        for z in pts:
            g, ok = G_at(z, p)
            bad += (not ok)
            zeros += (g == 0)
        res[d] = (zeros, len(pts), bad)
        print(f"  p={p} d={d:3d}: zeros of G(-3) on mu_d^3 = {zeros}/{len(pts)}   flatness-violations {bad}")
    return res

print("calibration p=13 (scan: first at L=4):")
c13 = scan(13, [1, 2, 3, 4])
print("calibration p=7 (scan: first at L=3):")
c7 = scan(7, [1, 2, 3])
cal = (c13[1][0] == 0 and c13[2][0] == 0 and c13[3][0] == 0 and c13[4][0] > 0 and c7[3][0] > 0)
print("CALIBRATION", "PASS" if cal else "FAIL")
print("p=23 on F_23 (d | 22):")
r23 = scan(23, divisors(22))
first = [d for d in divisors(22) if r23[d][0] > 0]
print(f"p=23: first d with a zero on mu_d^3 = {first[0] if first else None}  (-> predicted first L = that d, if the scan were exact)")

# ---- independent re-check of 互洽（全）「L=11 p=23 桥」: 33 size-24 orbits, 20 lit, rule = no zero coordinate ----
# 23 = 1 mod 11 splits completely in Q(zeta_11) => a Galois class is lit iff some exponent vector n in it has
# G(-3, h^n) = 0 mod 23 (h a primitive 11th root of unity in F_23). Classes are closed under n -> a n, a in (Z/11)^*.
from prime_generation_L_scan import compute_oh_orbits  # noqa: E402
L, p = 11, 23
h = mu(11, 23)[1]
zero_n = set()
for n in itertools.product(range(L), repeat=3):
    g, ok = G_at(tuple(pow(h, ni, p) for ni in n), p)
    assert ok
    if g == 0:
        zero_n.add(n)
orbits = compute_oh_orbits(L)
lit_sizes = {}
lit, lit_nozero, size24, size24_lit = 0, 0, 0, 0
for rep, orb in orbits:
    cls = {tuple((a * x) % L for x in pt) for pt in orb for a in range(1, L)}
    on = bool(cls & zero_n)
    nozero = all(x != 0 for x in rep)
    if len(orb) == 24:
        size24 += 1
        size24_lit += on
        lit_nozero += (on and nozero)
    lit_sizes.setdefault(len(orb), [0, 0])
    lit_sizes[len(orb)][0] += 1
    lit_sizes[len(orb)][1] += on
nozero24 = sum(1 for rep, orb in orbits if len(orb) == 24 and all(x != 0 for x in rep))
print(f"L=11, p=23: zero points {len(zero_n)}/1331; zero points with a zero coordinate: "
      f"{sum(1 for n in zero_n if 0 in n)}")
print(f"  orbits by size -> [count, lit]: {dict(sorted(lit_sizes.items()))}")
print(f"  size-24 orbits: {size24} (claim 33); lit: {size24_lit} (claim 20); lit & no-zero-coordinate: {lit_nozero}; "
      f"no-zero-coordinate size-24 orbits in total: {nozero24}")
