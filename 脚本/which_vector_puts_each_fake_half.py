"""m=4 cube-embedding fake-half sets (barycenter denominators | 2 in the 4 coordinate functionals, but not affine).
For each, exposer set E = nonzero functionals a with a non-half barycenter. Ask: which nonzero w have E subset of w^perp
(w 'puts' the half: every exposer is blind to w)? Tally by weight of w; count sets with no such w.
m=3 calibration: expect every extra explained by w=111 only (4/4).
Pre-registered FAIL cell (calibration): m=3 gives anything other than {111: 4}.
"""
from fractions import Fraction as F
from itertools import combinations, product
from collections import Counter

def vecs(m): return list(product([0, 1], repeat=m))
def dot(a, v): return sum(x * y for x, y in zip(a, v)) % 2
def add(u, v): return tuple((x + y) % 2 for x, y in zip(u, v))
def is_affine(S):
    Ss = set(S)
    return len(S) & (len(S) - 1) == 0 and all(add(add(x, y), z) in Ss for x in S for y in S for z in S)
def half_ok(S, fs):
    return all(F(sum(dot(a, v) for v in S), len(S)).denominator in (1, 2) for a in fs)

for m in (3, 4):
    pts = vecs(m)
    coord = [tuple(1 if j == i else 0 for j in range(m)) for i in range(m)]
    nz = [a for a in pts if any(a)]
    tally, unexplained, invariant = Counter(), 0, 0
    nw = Counter()
    for k in range(1, len(pts) + 1):
        for S in combinations(pts, k):
            if not half_ok(S, coord) or is_affine(S):
                continue
            E = [a for a in nz if not half_ok(S, [a])]
            ws = [w for w in nz if all(dot(a, w) == 0 for a in E)]
            nw[len(ws)] += 1
            if not ws:
                unexplained += 1
            for w in ws:
                tally[(sum(w), w if sum(w) == m else '...')] += 1
            # is S invariant under translation by some w in ws?
            Ss = set(S)
            if any(all(add(v, w) in Ss for v in S) for w in ws):
                invariant += 1
    total = sum(nw.values())
    print(f"m={m}: extras {total}; no explaining w: {unexplained}; #explaining-w distribution {dict(nw)}")
    print(f"   explaining w by weight: {dict(Counter(k[0] for k in tally.elements()))}")
    print(f"   sets invariant under translation by an explaining w: {invariant}/{total}")
    if m == 3:
        assert unexplained == 0 and set(k[0] for k in tally) == {3} and total == 4, "FAIL calibration"
print("done")
