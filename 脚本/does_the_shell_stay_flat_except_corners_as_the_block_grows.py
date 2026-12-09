# k x k x k SC block. P1: curvature on the boundary shell stays on the 8 corners (pi/2 each), new territory flat.
# P2: surface (2D book) ~ k^2 vs bulk (3D run) ~ k^3 -- is the crossing k canonical across counting conventions?
# P3: fraction of non-flat shell vertices -> 0 while their curvature stays 4pi.
import math, itertools
from fractions import Fraction as Fr

def shell(k):
    # boundary vertices of the grid {0..k}^3 and their incident boundary squares
    pts = [p for p in itertools.product(range(k + 1), repeat=3) if any(c in (0, k) for c in p)]
    squares = []
    for axis in range(3):
        for side in (0, k):
            for a, b in itertools.product(range(k), repeat=2):
                q = []
                for da, db in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    c = [0, 0, 0]; o = [i for i in range(3) if i != axis]
                    c[axis] = side; c[o[0]] = a + da; c[o[1]] = b + db
                    q.append(tuple(c))
                squares.append(q)
    deg = {p: 0 for p in pts}
    for q in squares:
        for v in q: deg[v] += 1
    E = len(squares) * 2
    kap = {p: 1 - Fr(deg[p], 2) + Fr(deg[p], 4) for p in pts}   # squares, combinatorial curvature
    geo = {p: 2 * math.pi - deg[p] * math.pi / 2 for p in pts}  # every corner angle of a unit square is pi/2
    return pts, squares, E, kap, geo

print(" k |  V    E    F  chi | non-flat(kappa) non-flat(geo) curvature sum | frac non-flat")
for k in range(1, 13):
    pts, sq, E, kap, geo = shell(k)
    V, F = len(pts), len(sq)
    nf_k = [p for p in pts if kap[p] != 0]; nf_g = [p for p in pts if abs(geo[p]) > 1e-12]
    corners_only = set(nf_k) == set(nf_g) == {p for p in pts if all(c in (0, k) for c in p)}
    print(f"{k:2d} | {V:4d} {E:4d} {F:4d} {V - E + F:3d} | {len(nf_k):3d} {len(nf_g):3d} "
          f"{round(sum(geo.values()) / math.pi, 9)}pi corners-only={corners_only} | {len(nf_k) / V:.4f}")

print("\nP2 crossing k (first k where 3D count exceeds 2D count), by convention:")
conv = {
    "cubes k^3  vs  surface squares 6k^2": (lambda k: k ** 3, lambda k: 6 * k * k),
    "interior cubes (k-2)^3  vs  surface-touching cubes": (lambda k: max(k - 2, 0) ** 3, lambda k: k ** 3 - max(k - 2, 0) ** 3),
    "interior vertices (k-1)^3  vs  shell vertices 6k^2+2": (lambda k: max(k - 1, 0) ** 3, lambda k: 6 * k * k + 2),
    "all vertices (k+1)^3  vs  shell vertices": (lambda k: (k + 1) ** 3, lambda k: 6 * k * k + 2),
}
for name, (bulk, surf) in conv.items():
    ks = [k for k in range(1, 60) if bulk(k) > surf(k)]
    print(f"  {name:55s}: k = {ks[0] if ks else None}")
