"""Where do the last eleven primes <= 100 appear in the BCC gap-prime scan?  Exact, no floats.

Object (prime_generation_L_scan.py): H(z) = sum_R T[R] z^R, 20x20, det(xI - H) = (x+3)^m G(x, z).
"p appears at L" <=> G(-3, .) mod p vanishes at a point of mu_L^3 in F_{p^f}, f = ord_L(p), p not | L
(derivation and the p = 23 instance: where_does_p23_first_appear_exact_mod_p.py; 互洽（全） ⟦锚:范数闸空转⟧).

Why: 互洽（全）§45 claims zero primes <= 100 are missed by L <= 30. Exactly settled so far: the 13 from the
rational orbits at L = 3, 4, 6 plus 23 (L = 11). The other 11 -- 37 43 53 59 67 71 73 79 83 89 97 -- rest on the
float64 norm pipeline whose gate is always true. This script settles each of them exactly for L <= 30 with f <= 2.

Fields: f = 1 -> F_p, 20x20 Hessenberg char poly. f = 2 -> F_{p^2} = F_p[s]/(s^2 - nr); H is realified to a 40x40
matrix over F_p (u = a + b s  ->  [[a, nr b], [b, a]]); its char poly is N(cp) = cp * Frob(cp), -3 is F_p-rational
==> mult_{-3} N(cp) = 2 mult_{-3} cp ==> G(-3) = 0  <=>  coefficient 2m of N(cp) in the (x+3)-basis vanishes.

Pre-registered gates (each can FAIL):
  CAL-1  p=13, L=4, f=1: 6 zeros / 64 (p23 script's reading); p=13, L=3: 0.
  CAL-2  p=23, L=11, f=1: 160 / 1331 (p23 script's reading).
  CAL-3  realified path on an f=1 cell: p=13, L=4 through F_{13^2} gives the same 6 / 64.
  CAL-4  realified path, positive f=2 cell: 11 and 5 are in the exact L=3 set and 11, 5 = 2 mod 3 -> zeros > 0.
  CAL-5  realified path, negative f=2 cells: p=23 at L=3, 4, 8 (f=2) -> 0 (the independent arm's GF(23^f) reading).
  NEG    for each of the 11: every L in {3, 4, 6} it can reach with f <= 2 must give 0 (exact scan: absent there).
Scope: L <= 30, f <= 2. "first L" below is the first among the f <= 2 cells; a smaller L with f >= 3 is not checked.
Output: per prime, the f <= 2 cells in ascending L with zero counts (early exit at the first zero unless --full).
Usage: python where_do_the_last_eleven_primes_appear_exact.py [--jobs 8]
"""
import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prime_generation_L_scan import build_transfer_blocks_L3  # noqa: E402  (module has a __main__ guard)

T = {R: np.rint(B).astype(np.int64) for R, B in build_transfer_blocks_L3().items() if np.any(B != 0)}
kg = np.array([0.37, 1.13, 2.71])
M_FLAT = int(np.sum(np.abs(np.linalg.eigvalsh(sum(B * np.exp(1j * np.dot(kg, R)) for R, B in T.items())) + 3) < 1e-8))

ELEVEN = [37, 43, 53, 59, 67, 71, 73, 79, 83, 89, 97]
LMAX = 30


def charpoly_mod(A, p):
    """Char poly over F_p via Hessenberg reduction; coefficients low -> high. Same algorithm as the p23 script."""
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
                pk[:i] = (pk[:i] - t * P[i - 1]) % p
        P.append(pk % p)
    return P[n]


def shifted_coef(cp, k, p):
    """First k+1 coefficients of cp(y - 3) in powers of y (y = x + 3)."""
    c = [int(v) % p for v in cp]
    n = len(c)
    for i in range(min(k + 1, n)):
        for j in range(n - 2, i - 1, -1):
            c[j] = (c[j] - 3 * c[j + 1]) % p
    return c[:k + 1]


def ord_mod(p, L):
    f, x = 1, p % L
    while x != 1:
        x, f = x * p % L, f + 1
    return f


def prime_factors(n):
    out, d = set(), 2
    while d * d <= n:
        while n % d == 0:
            out.add(d); n //= d
        d += 1
    if n > 1:
        out.add(n)
    return out


# ---- F_{p^2} = F_p[s]/(s^2 - nr), elements (a, b) = a + b s ----
def nonresidue(p):
    return next(a for a in range(2, p) if pow(a, (p - 1) // 2, p) == p - 1)


def mul2(u, v, p, nr):
    return ((u[0] * v[0] + nr * u[1] * v[1]) % p, (u[0] * v[1] + u[1] * v[0]) % p)


def pow2(u, e, p, nr):
    r = (1, 0)
    while e:
        if e & 1:
            r = mul2(r, u, p, nr)
        u = mul2(u, u, p, nr); e >>= 1
    return r


def root_of_unity(p, L, f):
    """An element of exact order L in F_{p^f}^*, f in {1, 2}."""
    if f == 1:
        for g in range(2, p):
            h = pow(g, (p - 1) // L, p)
            if all(pow(h, L // q, p) != 1 for q in prime_factors(L)):
                return h
    nr = nonresidue(p)
    for a, b in itertools.product(range(p), range(1, p)):
        h = pow2((a, b), (p * p - 1) // L, p, nr)
        if all(pow2(h, L // q, p, nr) != (1, 0) for q in prime_factors(L)):
            return h
    raise ValueError((p, L, f))


def G_is_zero(exps, h, p, L, f, nr):
    """exps: (a1, a2, a3) in Z/L, point z = h^exps. Returns (G(-3) == 0, flatness exact)."""
    if f == 1:
        H = np.zeros((20, 20), dtype=np.int64)
        for R, B in T.items():
            e = sum(a * r for a, r in zip(exps, R)) % L
            H = (H + pow(h, e, p) * B) % p
        c = shifted_coef(charpoly_mod(H, p), M_FLAT, p)
        return c[M_FLAT] == 0, all(v == 0 for v in c[:M_FLAT])
    H = np.zeros((40, 40), dtype=np.int64)
    for R, B in T.items():
        a, b = pow2(h, sum(x * r for x, r in zip(exps, R)) % L, p, nr)
        H = (H + np.kron(B, np.array([[a, nr * b % p], [b, a]], dtype=np.int64))) % p
    c = shifted_coef(charpoly_mod(H, p), 2 * M_FLAT, p)
    return c[2 * M_FLAT] == 0, all(v == 0 for v in c[:2 * M_FLAT])


def cell(args):
    p, L, f, full = args
    h = root_of_unity(p, L, f)
    nr = nonresidue(p) if f == 2 else None
    zeros = n = 0
    for exps in itertools.product(range(L), repeat=3):
        z, ok = G_is_zero(exps, h, p, L, f, nr)
        assert ok, ('flatness broken', p, L, f, exps)
        n += 1
        zeros += z
        if z and not full:
            break
    return p, L, f, zeros, n, full


def main():
    jobs = int(sys.argv[sys.argv.index('--jobs') + 1]) if '--jobs' in sys.argv else 8
    print(f'nonzero T blocks {len(T)} · flat multiplicity m = {M_FLAT}')
    cal = [(13, 4, 1, True), (13, 3, 1, True), (23, 11, 1, True), (13, 4, 2, True),
           (11, 3, 2, True), (5, 3, 2, True), (23, 3, 2, True), (23, 4, 2, True), (23, 8, 2, True)]
    with ProcessPoolExecutor(jobs) as ex:
        r = {(p, L, f): z for p, L, f, z, n, _ in ex.map(cell, cal)}
    gates = {
        'CAL-1': r[13, 4, 1] == 6 and r[13, 3, 1] == 0,
        'CAL-2': r[23, 11, 1] == 160,
        'CAL-3': r[13, 4, 2] == 6,
        'CAL-4': r[11, 3, 2] > 0 and r[5, 3, 2] > 0,
        'CAL-5': r[23, 3, 2] == 0 and r[23, 4, 2] == 0 and r[23, 8, 2] == 0,
    }
    for (p, L, f), z in r.items():
        print(f'  cal p={p:3d} L={L:2d} f={f}: zeros {z}/{L ** 3}')
    for g, ok in gates.items():
        print(f'{g} {"PASS" if ok else "FAIL"}')
    if not all(gates.values()):
        print('calibration failed -> no readings reported'); return

    tasks = [(p, L, ord_mod(p, L), L in (3, 4, 6))
             for p in ELEVEN for L in range(3, LMAX + 1) if ord_mod(p, L) <= 2]
    with ProcessPoolExecutor(jobs) as ex:
        res = sorted(ex.map(cell, tasks))
    neg_ok = True
    print('\nper prime: f<=2 cells, ascending L (zeros / points scanned; early exit at first zero except L in 3,4,6)')
    for p in ELEVEN:
        rows = [x for x in res if x[0] == p]
        lit = [L for _, L, _, z, _, _ in rows if z]
        neg = [L for _, L, _, z, _, _ in rows if L in (3, 4, 6) and z]
        neg_ok &= not neg
        cells = ' '.join(f'L{L}(f{f}):{z}/{n}' for _, L, f, z, n, _ in rows)
        print(f'p={p:3d}  first lit f<=2 L = {lit[0] if lit else None:>4}  · {cells}')
    print('NEG', 'PASS' if neg_ok else 'FAIL')
    missed = [p for p in ELEVEN if not any(z for q, _, _, z, _, _ in res if q == p)]
    print(f'missed by L<=30 within f<=2: {missed or "none"}')


if __name__ == '__main__':
    main()
