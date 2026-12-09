"""What denominators do the new vertices of a refinement need, cube format vs simplex format?
Cube [0,1]^n: barycenters of all faces (= barycentric subdivision vertices) vs the doubled grid {0,1/2,1}^n.
Simplex: standard n-simplex embedded as the corner of the cube (0, e1, e1+e2, ...)? No -- use the
tetrahedral embedding where it exists: vertices = even-weight points of {0,1}^3 for n=3; generic: standard
basis of R^{n+1}. Report lcm of denominators of all face barycenters.
Pre-registered FAIL cells: (C) cube barycenters != doubled grid for some n<=6; (S) simplex lcm == 2 for n=2.
"""
from fractions import Fraction as F
from itertools import combinations, product
from math import lcm

def bary(pts):
    k = len(pts)
    return tuple(sum(F(p[i]) for p in pts) / k for i in range(len(pts[0])))

out = []
for n in range(1, 7):
    verts = list(product([0, 1], repeat=n))
    # faces of cube: fix some coords to 0/1, free the rest
    bs = set()
    for free in range(n + 1):
        for S in combinations(range(n), free):
            for fixed in product([0, 1], repeat=n - free):
                it = iter(fixed)
                base = [None if i in S else next(it) for i in range(n)]
                pts = [v for v in verts if all(base[i] is None or v[i] == base[i] for i in range(n))]
                bs.add(bary(pts))
    grid = set(product([F(0), F(1, 2), F(1)], repeat=n))
    cube_ok = bs == grid
    sv = [tuple(1 if j == i else 0 for j in range(n + 1)) for i in range(n + 1)]
    dens = {x.denominator for k in range(1, n + 2) for f in combinations(sv, k) for x in bary(f)}
    L = lcm(*dens)
    out.append((n, len(bs), 3 ** n, cube_ok, sorted(dens), L))
    print(f"n={n}: cube barycenters {len(bs)} vs 3^n {3**n} equal={cube_ok} | simplex denominators {sorted(dens)} lcm {L}")

# tetrahedron inside the cube (n=3): even-weight vertices
tet = [v for v in product([0, 1], repeat=3) if sum(v) % 2 == 0]
for k in range(1, 5):
    ds = sorted({x.denominator for f in combinations(tet, k) for x in bary(f)})
    print(f"tetra-in-cube, {k}-vertex faces: denominators {ds}", [bary(f) for f in combinations(tet, k)][:1])

assert all(r[3] for r in out), "FAIL (C)"
assert out[1][5] != 2, "FAIL (S)"
print("gates passed")
