# -*- coding: utf-8 -*-
"""
does_fano_orientation_halve_168_to_84.py

Taskboard ("界面的两条造法" · 12x7 的 84 / 168/2 的 84 / Hurwitz 84(g-1)).
`Fano机制 §8` reads 84 = |PSL(2,7)|/2 as "Fano 组合阶数，取定向". PSL(2,7) ~ GL(3,2) is simple,
so no index-2 subgroup exists; test what "taking orientation" can halve.

Gates (full enumeration of GL(3,2), 168 matrices over F2):
  G1  |GL(3,2)| = 168
  G2  every element permutes the 7 Fano points by an EVEN permutation (sign homomorphism trivial)
      -> "orientation" in the permutation sense halves nothing
  G3  no subgroup of order 84: there is no nontrivial hom to Z/2 (abelianisation check:
      the commutator subgroup is the whole group)
  G4  the only transitive G-set of size 84 up to iso has stabiliser of order 2: involutions number
      21, all conjugate, centraliser order 8 -> |G/<t>| = 84 exists as a G-SET (not a subgroup)
  G5  falsification arm: the same sign test on S_7 itself finds odd permutations (test can fire)
Hurwitz side (literature, not computed): |Aut(X)| <= 84(g-1); Klein quartic g = 3, |Aut| = 168;
full Aut incl. antiholomorphic = PGL(2,7), order 336 -> the orientation halving is 336 -> 168.
"""
from itertools import product, permutations

PASS = []


def gate(name, ok):
    PASS.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")


def apply(M, v):  # M: tuple of 3 column bitmasks, v bitmask
    r = 0
    for i in range(3):
        if (v >> i) & 1:
            r ^= M[i]
    return r


mats = []
for cols in product(range(1, 8), repeat=3):
    span = {0}
    for c in cols:
        span |= {s ^ c for s in span}
    if len(span) == 8:
        mats.append(cols)
print("=" * 72)
print("does_fano_orientation_halve_168_to_84.py")
print("=" * 72)
gate("G1 |GL(3,2)| = 168", len(mats) == 168)


def perm_of(M):
    return tuple(apply(M, v) for v in range(1, 8))


def sign(p, base):
    idx = {b: i for i, b in enumerate(base)}
    arr = [idx[x] for x in p]
    s, seen = 1, [False] * len(arr)
    for i in range(len(arr)):
        if not seen[i]:
            j, L = i, 0
            while not seen[j]:
                seen[j] = True
                j = arr[j]
                L += 1
            s *= (-1) ** (L - 1)
    return s


base = list(range(1, 8))
signs = [sign(perm_of(M), base) for M in mats]
gate("G2 all 168 act on the 7 points by even permutations", all(s == 1 for s in signs))

perms = {perm_of(M) for M in mats}
comp = lambda p, q: tuple(p[q[i] - 1] for i in range(7))  # (p o q) on labels 1..7
inv = lambda p: tuple(sorted(range(1, 8), key=lambda x: p[x - 1]))
ident = tuple(range(1, 8))
comms = {comp(comp(a, b), comp(inv(a), inv(b))) for a in perms for b in perms}
D = set(comms)
while True:
    new = {comp(a, b) for a in D for b in D} | D
    if new == D:
        break
    D = new
gate("G3 commutator subgroup = whole group (168) -> no index-2 subgroup, no subgroup of order 84",
     len(D) == 168)

invols = [p for p in perms if p != ident and comp(p, p) == ident]
t = invols[0]
cent = [p for p in perms if comp(p, t) == comp(t, p)]
conj_cls = {comp(comp(g, t), inv(g)) for g in perms}
gate(f"G4 involutions {len(invols)}, one class of size {len(conj_cls)}, centraliser {len(cent)} "
     f"-> G/<t> has {168 // 2} points (a G-set, stabiliser order 2)",
     len(invols) == 21 and len(conj_cls) == 21 and len(cent) == 8)

odd = sum(1 for p in permutations(range(1, 8)) if sign(p, base) == -1)
gate(f"G5 falsification arm: S_7 has {odd} odd permutations (sign test can fire)", odd == 2520)
print(f"\n  {sum(PASS)}/{len(PASS)} PASS")
