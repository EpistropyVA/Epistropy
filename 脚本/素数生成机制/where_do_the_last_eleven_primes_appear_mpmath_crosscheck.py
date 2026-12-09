"""Cross-check of where_do_the_last_eleven_primes_appear_exact.py by an independent method (mpmath, 80 digits).

For cells where the exact mod-p scan finds p lit but the float64 L-scan (prime_generation_L_scan_results.txt)
does not list p at that L, take the exact scan's first zero point n in (Z/L)^3, and compute
  Norm = prod_{a in (Z/L)^*} G(-3, zeta^(a n)),   G(-3, z) = prod over non-flat eigenvalues of (lambda + 3),
with H(z) Hermitian on the torus (eigenvalues real). p must divide round(Norm); a control point the exact scan
calls unlit for its whole Galois class (G(-3, h^(a n)) != 0 mod p for every a in (Z/L)^*) must give Norm not
divisible by p.  Either can FAIL.  (First run picked the control by n alone; p | Norm means some conjugate a n is a
zero, so (53, L=9, f=2) control (1,1,1) was lit through a conjugate -- a gate-spec error, fixed here.)
"""
import itertools
from math import gcd
import os
import sys

import mpmath as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import where_do_the_last_eleven_primes_appear_exact as w  # noqa: E402  (__main__-guarded)

mp.mp.dps = 80
CELLS = [(37, 9), (79, 8), (71, 7), (53, 9), (73, 9)]


def G_complex(n, L):
    z = [mp.expjpi(2 * mp.mpf(k) / L) for k in n]
    H = mp.zeros(20, 20)
    for R, B in w.T.items():
        ph = mp.mpf(1)
        for zi, r in zip(z, R):
            ph *= zi ** r
        for i in range(20):
            for j in range(20):
                if B[i, j]:
                    H[i, j] += int(B[i, j]) * ph
    ev = mp.eighe(H, eigvals_only=True)
    ev = sorted(ev, key=lambda x: abs(x + 3))
    assert all(abs(x + 3) < mp.mpf(10) ** -60 for x in ev[:w.M_FLAT])
    out = mp.mpf(1)
    for x in ev[w.M_FLAT:]:
        out *= x + 3
    return out


def norm(n, L):
    from math import gcd
    v = mp.mpf(1)
    for a in range(1, L):
        if gcd(a, L) == 1:
            v *= G_complex(tuple(a * k % L for k in n), L)
    return v


ok_all = True
for p, L in CELLS:
    f = w.ord_mod(p, L)
    h = w.root_of_unity(p, L, f)
    nr = w.nonresidue(p) if f == 2 else None
    lit = unlit = None
    for n in itertools.product(range(L), repeat=3):
        z, _ = w.G_is_zero(n, h, p, L, f, nr)
        if z and lit is None:
            lit = n
        if unlit is None and all(n) and not any(
                w.G_is_zero(tuple(a * k % L for k in n), h, p, L, f, nr)[0] for a in range(1, L) if gcd(a, L) == 1):
            unlit = n
        if lit and unlit:
            break
    for tag, n, want in (('lit', lit, True), ('unlit', unlit, False)):
        N = norm(n, L)
        Ni = int(mp.nint(N))
        frac = abs(N - Ni)
        got = Ni % p == 0
        ok = (got == want) and frac < mp.mpf(10) ** -30
        ok_all &= ok
        print(f'p={p} L={L} f={f} {tag:5s} n={n}: Norm={Ni} (|frac|<1e-30: {frac < mp.mpf(10) ** -30}) '
              f'p|Norm={got}  {"OK" if ok else "FAIL"}')
print('CROSSCHECK', 'PASS' if ok_all else 'FAIL')
