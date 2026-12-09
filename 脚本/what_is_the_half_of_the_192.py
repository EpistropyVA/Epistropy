"""The 192 m=4 fake-half sets with no single explaining translation (two B4-orbits of 96: sizes 6 and 10).
For each set S: barycenter b; exposer set E (nonzero functionals with non-half barycenter) and its span rank;
is S centrally symmetric about b in R^4 (2b - v in S for all v)? is S a union of pairs with midpoint b?
Do the 6-sets and 10-sets correspond by complement?
Prediction (pre-registered, may FAIL): b is the body center 1/2*1 for all 192 and S is NOT centrally symmetric
(the half is an average without a pairing).
"""
from fractions import Fraction as F
from itertools import combinations, product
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
def rank(vs):
    rows = [int(''.join(map(str, v)), 2) for v in vs]
    r = 0
    for bit in reversed(range(m)):
        piv = next((x for x in rows if x >> bit & 1), None)
        if piv is None: continue
        rows = [x ^ piv if x >> bit & 1 else x for x in rows if x != piv]
        r += 1
    return r

pts = vecs(m)
coord = [tuple(1 if j == i else 0 for j in range(m)) for i in range(m)]
nz = [a for a in pts if any(a)]
sets = []
for k in range(1, 17):
    for S in combinations(pts, k):
        if not half_ok(S, coord) or is_affine(S):
            continue
        E = [a for a in nz if not half_ok(S, [a])]
        if not [w for w in nz if all(dot(a, w) == 0 for a in E)]:
            sets.append((S, E))

stats = Counter()
exp_weights = Counter()
for S, E in sets:
    b = tuple(F(sum(v[i] for v in S), len(S)) for i in range(m))
    kind = "body" if all(x == F(1, 2) for x in b) else "other " + str(tuple(str(x) for x in b))
    sym = all(tuple(2 * b[i] - v[i] for i in range(m)) in set(map(lambda u: tuple(F(x) for x in u), S)) for v in S)
    stats[(len(S), kind, f"|E|={len(E)}", f"rankE={rank(E)}", f"centrally_sym={sym}")] += 1
    exp_weights[(len(S), tuple(sorted(Counter(sum(a) for a in E).items())))] += 1
for k, v in sorted(stats.items()):
    print(v, k)
print("exposer weight profile (set size, {weight: count}):")
for k, v in sorted(exp_weights.items()):
    print("  ", v, k)
six = {frozenset(S) for S, _ in sets if len(S) == 6}
ten = {frozenset(S) for S, _ in sets if len(S) == 10}
comp = {frozenset(set(pts) - S) for S in six}
print("10-sets == complements of 6-sets:", comp == ten)
S0, E0 = next((S, E) for S, E in sets if len(S) == 6)
print("example 6-set:", S0)
print("   exposers:", E0)
