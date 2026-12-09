"""Split the non-centrally-symmetric body-center subsets (m=3,4) into: affine flat / fake-half explained by some w /
fake-half with no w. Fake-half = coordinate-half-ok but not affine (cube embedding). One-off."""
from itertools import product
from fractions import Fraction as F
from collections import Counter
def dot(a, v): return sum(x * y for x, y in zip(a, v)) % 2
def add(u, v): return tuple((x + y) % 2 for x, y in zip(u, v))
def is_affine(S):
    Ss = set(S)
    return len(S) & (len(S) - 1) == 0 and all(add(add(x, y), z) in Ss for x in S for y in S for z in S)
for m in (3, 4):
    pts = list(product([0, 1], repeat=m)); n = len(pts)
    nz = [a for a in pts if any(a)]
    c = Counter()
    for mask in range(1, 1 << n):
        S = [pts[i] for i in range(n) if mask >> i & 1]
        k = len(S)
        if not all(2 * sum(v[i] for v in S) == k for i in range(m)):
            continue
        Ss = set(S)
        if all(tuple(1 - x for x in v) in Ss for v in S):
            continue
        if is_affine(S):
            c[("affine", k)] += 1; continue
        E = [a for a in nz if F(sum(dot(a, v) for v in S), k).denominator > 2]
        ws = [w for w in nz if all(dot(a, w) == 0 for a in E)]
        c[(f"fake, #w={len(ws)}", k)] += 1
    print(f"m={m}:", dict(sorted(c.items())), "total", sum(c.values()))
