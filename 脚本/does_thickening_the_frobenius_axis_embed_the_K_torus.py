"""K cube + one Frobenius-INVARIANT 4th coordinate: vertex k -> (K(k), t_k), t constant on phi-orbits {0}, {1,2,4}, {3,6,5}.
(The midpoint lift put the new dimension on collision points; here it goes on the fixed axis — v562 reading 'the borrowed
dimension = trivial component = fixed axis'.) In this model the fixed set of phi is the plane P = span(111-axis, e4).
Step 1: winding of vertex 0's link (1 3 2 6 4 5) around the 111 axis in the plane ⟂ 111. Parity theorem of
`does_the_intersection_parity_predict_the_equivariant_hits`: w must be -2 (in R's orientation) for any equivariant embedding.
   ⟹ if |w| = 1, no choice of (t0, a, b) can embed (pre-registered); if |w| = 2, scan.
Step 2: scan t0, a, b on a grid (affine freedom: shift of t is irrelevant ⟹ set a = 0).
"""
import itertools

import numpy as np

import does_the_next_period_plug_in_through_the_body_centre as M

LINK = [1, 3, 2, 6, 4, 5]
ax = np.ones(3) / np.sqrt(3)
u = np.array([1, -1, 0]) / np.sqrt(2)
v = np.cross(ax, u)


def winding():
    o = np.array(M.coord[0], float)
    ang = []
    for k in LINK:
        d = np.array(M.coord[k], float) - o
        ang.append(np.arctan2(d @ v, d @ u))
    tot = sum(((b - a + np.pi) % (2 * np.pi) - np.pi) for a, b in zip(ang, ang[1:] + ang[:1]))
    return tot / (2 * np.pi)


def embeds(t0, a, b):
    t = {0: t0, 1: a, 2: a, 4: a, 3: b, 5: b, 6: b}
    V = {k: np.array([*M.coord[k], t[k]], float) for k in range(7)}
    return all(not (M.bad_pair(V, x, y) or M.bad_pair(V, y, x)) for x, y in itertools.combinations(M.faces, 2))


if __name__ == "__main__":
    w = winding()
    print(f"K: vertex 0 = {M.coord[0]} · winding of its link around the 111 axis: {w:.6f}")
    grid = [x / 4 for x in range(-12, 13)]
    hits = [(t0, b) for t0 in grid for b in grid if embeds(t0, 0.0, b)]
    print(f"scan t0, b in [-3,3] step 1/4 (a = 0): embedding {len(hits)} / {len(grid) ** 2}")
    print("   first hits:", hits[:10])
