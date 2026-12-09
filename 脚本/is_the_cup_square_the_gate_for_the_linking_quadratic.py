# -*- coding: utf-8 -*-
"""
is_the_cup_square_the_gate_for_the_linking_quadratic.py

Question (D4 "two Z/2", reading B):
  (2) cup square mod 2 on L          : x -> x.x mod 2,  x in L
  (q) quadratic refinement on L*/L   : y -> y.y mod 2Z, y in L*
Are they "the same Z/2"?

Claim tested: both are restrictions of ONE function phi(y) = y.y mod 2Z on L*.
  (2) = phi|_L, landing in Z/2Z inside Q/2Z
  q   = phi descended to L*/L; descent holds  <=>  (2) vanishes on L (L even)
since phi(y+l) - phi(y) = 2 y.l + l.l and 2 y.l in 2Z for y in L*, l in L.

Gates:
  G1  D4: (2) is identically 0 on L (even lattice)
  G2  D4: phi descends: phi(y+l) == phi(y) for all reps y, all basis l (and sums)
  G3  D4: q on the three nonzero classes = (1,1,1)   [reproduces S0 sec 1b.25]
  G4  falsification arm, odd lattice diag(1,4): (2) not identically 0 AND descent FAILS
      (q only defined mod Z there). If G4 passed with descent holding, the claim is wrong.
  G5  other even lattices D_n, n=3..8 and A1+A1: descent holds; reproduce sec 1b.25 q-tuples
      for D3 (1,3/4,3/4), D6 (1,3/2,3/2), D8 (1,0,0), A1+A1 (1/2,1/2,1)

Arithmetic: exact Fractions. Scope: the lattices listed; L*/L reps by enumerating
  y = G^{-1} a with a in Z^n, 0 <= a_i < det (enough to hit every class), dedup mod L.
"""
from fractions import Fraction as F
from itertools import product
import sympy as sp

PASS = []


def gate(name, ok):
    PASS.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")


def cartan_D(n):
    G = [[0] * n for _ in range(n)]
    for i in range(n):
        G[i][i] = 2
    for i in range(n - 2):
        G[i][i + 1] = G[i + 1][i] = -1
    G[n - 3][n - 1] = G[n - 1][n - 3] = -1
    return G


def analyse(G, label):
    n = len(G)
    M = sp.Matrix(G)
    Ginv = M.inv()
    det = abs(int(M.det()))

    def dot(u, v):
        return sum(u[i] * G[i][j] * v[j] for i in range(n) for j in range(n))

    def mod2(x):
        x = F(x)
        return x - 2 * (x.numerator // (2 * x.denominator)) if True else x

    def m2(x):
        x = F(x)
        r = x % 2
        return r

    # cup square mod 2 on L: x.x mod 2 on basis is enough? x.x mod 2 is additive mod 2
    # (x+y).(x+y) = x.x + y.y + 2x.y ; so check basis and report vector.
    sq = [G[i][i] % 2 for i in range(n)]
    even = all(s == 0 for s in sq)
    # reps of L*/L in L-basis coordinates (rational)
    reps = {}
    rng = range(det) if det <= 8 else range(det)
    for a in product(range(det), repeat=n):
        y = [F(int(sp.numer(e)), int(sp.denom(e))) for e in (Ginv * sp.Matrix(a))]
        key = tuple(yi % 1 for yi in y)
        if key not in reps:
            reps[key] = key
        if len(reps) == det:
            break
    reps = list(reps.values())
    # descent check: phi(y + e_k) vs phi(y), and phi(y + e_k + e_m)
    basis = [[1 if i == k else 0 for i in range(n)] for k in range(n)]
    shifts = basis + [[basis[k][i] + basis[m][i] for i in range(n)] for k in range(n) for m in range(k + 1, n)]
    desc = all(m2(dot([y[i] + l[i] for i in range(n)], [y[i] + l[i] for i in range(n)])) == m2(dot(y, y))
               for y in reps for l in shifts)
    qs = sorted(m2(dot(y, y)) for y in reps if any(c != 0 for c in y))
    print(f"  {label}: det={det} |L*/L|={len(reps)} cup-square-on-basis={sq} even={even} descends={desc} q(nonzero)={[str(x) for x in qs]}")
    return even, desc, qs


print("=" * 72)
print("is_the_cup_square_the_gate_for_the_linking_quadratic.py")
print("=" * 72)
even, desc, qs = analyse(cartan_D(4), "D4")
gate("G1 D4 cup square mod 2 identically 0 on L", even)
gate("G2 D4 phi descends to L*/L", desc)
gate("G3 D4 q on nonzero classes = (1,1,1)", qs == [1, 1, 1])
even, desc, qs = analyse([[1, 0], [0, 4]], "diag(1,4)")
gate("G4 falsification arm diag(1,4): odd AND descent fails", (not even) and (not desc))
expect = {3: [F(3, 4), F(3, 4), 1], 6: [1, F(3, 2), F(3, 2)], 8: [0, 0, 1]}
ok5 = True
for n in range(3, 9):
    e, d, q = analyse(cartan_D(n), f"D{n}")
    ok5 &= e and d
    if n in expect:
        ok5 &= sorted(q) == sorted(expect[n])
e, d, q = analyse([[2, 0], [0, 2]], "A1+A1")
ok5 &= e and d and sorted(q) == [F(1, 2), F(1, 2), 1]
gate("G5 D3..D8, A1+A1 even, descend, and sec 1b.25 q-tuples reproduced", ok5)
print(f"\n  {sum(PASS)}/{len(PASS)} PASS")
