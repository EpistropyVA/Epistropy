"""At n ≡ 3 mod 4 the Bott reset returns p± = (1±ω)/2 (ω = volume element of Cl(0,n), ω² = +1, central).
What is this pair, read against Epistropy θ₃ / grammar declaration (idempotent keeps · nilpotent gives away)?

Pre-registered (n = 3, 7; controls n = 1, 5 where ω² = −1):
  P1  p± central idempotents, p₊p₋ = 0, p₊ + p₋ = 1, ω = p₊ − p₋            (FAIL cell: n = 1, 5 must NOT be idempotent)
  P2  p₊ = Reynolds average over the group {1, ω} ≅ S⁰ (= today's midline ½ operator)
  P3  the antipode e_i ↦ −e_i sends ω ↦ −ω: fixes 1, moves ω (value form has a fixed point);
      swaps p₊ ↔ p₋ (location form: free, orbit length 2)
  P4  left multiplication L_{p₊}, L_{p₋} on the algebra: rank 2^{n−1} each, im L_{p₊} = ker L_{p₋} and
      im L_{p₋} = ker L_{p₊}  ⟹  the alternating 2-periodic complex  A →p₊→ A →p₋→ A →p₊→ …  is exact:
      two idempotents (each 'keeps') alternate into an exact complex ('gives away')
"""
from fractions import Fraction as F
import numpy as np


def blade_mul(a, b):
    s, x = 0, a >> 1
    while x:
        s += bin(x & b).count("1")
        x >>= 1
    s += bin(a & b).count("1")
    return (-1) ** s, a ^ b


def mul(x, y):
    out = {}
    for a, ca in x.items():
        for b, cb in y.items():
            s, c = blade_mul(a, b)
            out[c] = out.get(c, 0) + s * ca * cb
    return {k: v for k, v in out.items() if v != 0}


def add(x, y, k=1):
    out = dict(x)
    for b, c in y.items():
        out[b] = out.get(b, 0) + k * c
    return {b: c for b, c in out.items() if c != 0}


def scale(x, k):
    return {b: c * k for b, c in x.items()}


def antipode(x):
    return {b: c * (-1) ** bin(b).count("1") for b, c in x.items()}


def left_matrix(x, n):
    N = 1 << n
    M = np.zeros((N, N))
    for col in range(N):
        for b, c in mul(x, {col: 1}).items():
            M[b, col] += float(c)
    return M


gates = []
for n in (1, 3, 5, 7):
    one = {0: F(1)}
    w = {(1 << n) - 1: F(1)}
    pp = scale(add(one, w), F(1, 2))
    pm = scale(add(one, w, -1), F(1, 2))
    idem = mul(pp, pp) == pp and mul(pm, pm) == pm
    central = all(mul(pp, {1 << i: 1}) == mul({1 << i: 1}, pp) for i in range(n))
    if n in (1, 5):
        gates.append((f"n={n} control: (1±ω)/2 NOT idempotent", not idempotent if (idempotent := idem) else True))
        continue
    p1 = idem and central and mul(pp, pm) == {} and add(pp, pm) == one and add(pp, pm, -1) == w
    reynolds = scale(add(one, w), F(1, 2)) == pp           # (1/|G|) Σ_{g∈{1,ω}} g
    a_w = antipode(w)
    p3 = antipode(one) == one and a_w == scale(w, -1) and antipode(pp) == pm and antipode(pm) == pp
    Lp, Lm = left_matrix(pp, n), left_matrix(pm, n)
    r = 1 << (n - 1)
    rk = lambda M: np.linalg.matrix_rank(M)
    exact = (rk(Lp) == r and rk(Lm) == r and np.allclose(Lm @ Lp, 0) and np.allclose(Lp @ Lm, 0)
             and rk(np.hstack([Lp, np.eye(1 << n) - Lm])) == r)          # im Lp ⊆ ker Lm, equal dims ⟹ equal
    gates += [(f"n={n} P1 central idempotent split, ω = p₊ − p₋", p1),
              (f"n={n} P2 p₊ = Reynolds average over {{1, ω}}", reynolds),
              (f"n={n} P3 antipode fixes 1, flips ω, swaps p₊↔p₋", p3),
              (f"n={n} P4 alternating p₊/p₋ complex exact (ranks {r}/{r})", exact)]

for g, ok in gates:
    print(("PASS " if ok else "FAIL ") + g)
print(f"TOTAL {sum(ok for _, ok in gates)}/{len(gates)}")
