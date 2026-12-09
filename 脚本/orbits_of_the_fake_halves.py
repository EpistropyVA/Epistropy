"""m=4 fake-half sets (cube embedding), split by #explaining w (0 / 1 / 3). Orbit decomposition under the cube
symmetry group B4 = coordinate permutations x coordinate complements (|B4| = 384), acting on subsets of F_2^4.
Also: for the 52 sets with 3 explaining w, do the 3 w + 0 form a 2-dim subspace?
Pre-registered FAIL cell: some class is not a union of B4-orbits (would mean the classification is not cube-invariant
-> bug).
"""
from fractions import Fraction as F
from itertools import combinations, product, permutations
from collections import Counter

m = 4
def vecs(m): return list(product([0, 1], repeat=m))
def dot(a, v): return sum(x * y for x, y in zip(a, v)) % 2
def add(u, v): return tuple((x + y) % 2 for x, y in zip(u, v))
def is_affine(S):
    Ss = set(S)
    return len(S) & (len(S) - 1) == 0 and all(add(add(x, y), z) in Ss for x in S for y in S for z in S)
def half_ok(S, fs):
    return all(F(sum(dot(a, v) for v in S), len(S)).denominator in (1, 2) for a in fs)

pts = vecs(m)
coord = [tuple(1 if j == i else 0 for j in range(m)) for i in range(m)]
nz = [a for a in pts if any(a)]
cls = {0: [], 1: [], 3: []}
plane3 = 0
for k in range(1, 17):
    for S in combinations(pts, k):
        if not half_ok(S, coord) or is_affine(S):
            continue
        E = [a for a in nz if not half_ok(S, [a])]
        ws = [w for w in nz if all(dot(a, w) == 0 for a in E)]
        cls[len(ws)].append(frozenset(S))
        if len(ws) == 3 and add(ws[0], ws[1]) == ws[2]:
            plane3 += 1

G = [(p, c) for p in permutations(range(m)) for c in pts]
def act(g, v):
    p, c = g
    return tuple((v[p[i]] + c[i]) % 2 for i in range(m))
def orbit(S):
    return frozenset(frozenset(act(g, v) for v in S) for g in G)

for n, sets in cls.items():
    seen, orbs = set(), []
    for S in sets:
        if S in seen:
            continue
        o = orbit(S)
        assert o <= set(sets), f"FAIL class {n} not B4-invariant"
        seen |= o
        rep = sorted(next(iter(o)))
        orbs.append((len(o), len(rep)))
    print(f"#w={n}: {len(sets)} sets -> orbits (orbit size, set size): {sorted(orbs)}")
print(f"3-w sets whose w's form a plane: {plane3}/{len(cls[3])}")
