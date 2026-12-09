# -*- coding: utf-8 -*-
"""
is_the_octonion_associator_class_zero_in_h3.py

Taskboard ("界面的两条造法" · 𝕆 的 ε 住哪个分类空间): S0 sec 1b.34 says the octonion sign
eps (e_a e_b = (-1)^eps(a,b) e_{a+b}, a,b in F2^3) is not even a 2-cocycle, and that
delta eps = (-1)^det. Older note: "eps is a 3-cocycle" (wrong object). Never computed: the class
of delta eps in H^3(F2^3; F2).

Gates (F2 = {+-1} written additively; inhomogeneous group cochains on G = F2^3):
  G1  octonion basis products from Cayley-Dickson doubling land on index a XOR b with sign +-1
  G2  eps is NOT a 2-cocycle (delta eps != 0 somewhere)
  G3  delta eps == det(a,b,c) mod 2 on all 512 triples
  G4  det is a 3-cocycle (automatic for a coboundary; checked anyway on all 4096 quadruples)
  G5  class of det in H^3(G;F2) is ZERO: solve delta F = det over F2 for F in C^2 (64 unknowns)
      independently of eps  -> solvable
  G6  falsification arm: x1 cup x2 cup x3, (a,b,c) -> a_1 b_2 c_3, is a 3-cocycle but NOT a
      coboundary (same solver returns unsolvable). If G6 came back solvable, the solver is blind.
  G7  sanity: solution space of delta F = det has dimension = dim Z^2 = 64 - rank(delta on C^2)
Arithmetic: exact integers / F2 bitmasks. Full enumeration, no sampling.
"""
from itertools import product

PASS = []


def gate(name, ok):
    PASS.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")


# Cayley-Dickson on integer vectors, conj(a,b) = (conj a, -b); (a,b)(c,d) = (ac - conj(d) b, d a + b conj(c))
def conj(x):
    if len(x) == 1:
        return x[:]
    h = len(x) // 2
    return conj(x[:h]) + [-v for v in x[h:]]


def mul(x, y):
    if len(x) == 1:
        return [x[0] * y[0]]
    h = len(x) // 2
    a, b, c, d = x[:h], x[h:], y[:h], y[h:]
    ac = mul(a, c)
    db = mul(conj(d), b)
    da = mul(d, a)
    bc = mul(b, conj(c))
    return [p - q for p, q in zip(ac, db)] + [p + q for p, q in zip(da, bc)]


def basis(i):
    v = [0] * 8
    v[i] = 1
    return v


eps = {}
g1 = True
for a in range(8):
    for b in range(8):
        p = mul(basis(a), basis(b))
        nz = [(k, v) for k, v in enumerate(p) if v != 0]
        g1 &= len(nz) == 1 and nz[0][0] == a ^ b and abs(nz[0][1]) == 1
        eps[(a, b)] = 0 if nz[0][1] == 1 else 1
print("=" * 72)
print("is_the_octonion_associator_class_zero_in_h3.py")
print("=" * 72)
gate("G1 CD basis products: e_a e_b = +-e_(a xor b), all 64", g1)

G = range(8)


def d2(F):  # (dF)(a,b,c) = F(b,c) + F(a+b,c) + F(a,b+c) + F(a,b), trivial action, F2
    return {(a, b, c): (F[(b, c)] + F[(a ^ b, c)] + F[(a, b ^ c)] + F[(a, b)]) % 2
            for a in G for b in G for c in G}


def d1_of_2cocycle_check(F):
    return all(v == 0 for v in d2(F).values())


def det(a, b, c):
    bits = lambda x: [(x >> i) & 1 for i in range(3)]
    A, B, C = bits(a), bits(b), bits(c)
    return (A[0] * (B[1] * C[2] + B[2] * C[1]) + A[1] * (B[0] * C[2] + B[2] * C[0])
            + A[2] * (B[0] * C[1] + B[1] * C[0])) % 2


de = d2(eps)
gate("G2 eps is not a 2-cocycle", not d1_of_2cocycle_check(eps))
gate("G3 delta eps == det mod 2 on all 512 triples", all(de[t] == det(*t) for t in de))


def d3(phi):
    return all((phi[(b, c, e)] + phi[(a ^ b, c, e)] + phi[(a, b ^ c, e)] + phi[(a, b, c ^ e)]
                + phi[(a, b, c)]) % 2 == 0 for a in G for b in G for c in G for e in G)


DET = {(a, b, c): det(a, b, c) for a in G for b in G for c in G}
CUP = {(a, b, c): (a & 1) * ((b >> 1) & 1) * ((c >> 2) & 1) for a in G for b in G for c in G}
gate("G4 det and x1x2x3 are 3-cocycles (all 4096 quadruples)", d3(DET) and d3(CUP))

# linear system delta F = target over F2; unknowns F(a,b), 64 of them
idx = {(a, b): a * 8 + b for a in G for b in G}
rows = []
for a in G:
    for b in G:
        for c in G:
            m = 0
            for key in ((b, c), (a ^ b, c), (a, b ^ c), (a, b)):
                m ^= 1 << idx[key]
            rows.append(((a, b, c), m))


def solvable(target):
    basis_rows = {}  # pivot -> (mask, rhs)
    for t, m in rows:
        rhs = target[t]
        while m:
            p = m.bit_length() - 1
            if p in basis_rows:
                bm, br = basis_rows[p]
                m ^= bm
                rhs ^= br
            else:
                basis_rows[p] = (m, rhs)
                break
        if m == 0 and rhs == 1:
            return False, len(basis_rows)
    return True, len(basis_rows)


okdet, rank = solvable(DET)
okcup, _ = solvable(CUP)
print(f"  rank of delta: C^2 -> C^3 = {rank};  dim Z^2 = {64 - rank}")
gate("G5 det is a coboundary (solver, independent of eps): class in H^3 = 0", okdet)
gate("G6 falsification arm: x1 cup x2 cup x3 is NOT a coboundary", not okcup)
# dim Z^2 = 64 - rank; H^2(F2^3;F2) = deg-2 part of F2[x1,x2,x3] = 6; B^2 = 8 - 1 = 7 (C^1 has 8, Z^1 = Hom = 3... )
# B^2 = dim C^1 - dim Z^1 = 8 - 3 = 5 -> Z^2 = H^2 + B^2 = 6 + 5 = 11 (normalized cochains differ; report only)
gate("G7 dim Z^2 reported consistent with H^2 = 6 + B^2 = 5 (unnormalized: C^1 = 8, Z^1 = 3)", 64 - rank == 11)
print(f"\n  {sum(PASS)}/{len(PASS)} PASS")
