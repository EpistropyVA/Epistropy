"""Trade-off: embed the 7-vertex handshake torus T with more of Aut(T) acting as isometries, at the cost of dimension.

T = A ∪ B on Z/7, A = {i, i+1, i+3}, B = {i, i+2, i+3}  (`谱序列 ⟦锚:握手环面是Heegaard面⟧`).
Aut(T) = {x -> a x + b}, 42.  Colour-preserving a in {1,2,4} (21, contains Frobenius x2); colour-swapping a in {3,5,6}.
Trigonometric model M_S: k -> (cos 2pi f k/7, sin 2pi f k/7)_{f in S} in R^{2|S|}.
x -> x+1 is a rotation; x -> a x is an isometry iff a·(±S) = ±S mod 7 (frequency -f is the same plane reflected).
Pre-registered (D2 corrected before running: {1,2,4} ∪ -{1,2,4} = all units, so it is the same as {1,2,3}):
    D1  S = {1,2} (R^4, cyclic polytope C(7,4)): isometric Aut = {1,6} x Z/7 = 14 (Frobenius x2 NOT isometric);
        every triangle of T is a 2-face of conv(M_S)  ->  T embeds linearly in R^4
    D3  S = {1,2,3} (R^6): all 42 isometric, all 21 pairwise distances equal (regular 6-simplex) -> zero metric information
    X1  falsification of D1's face test: a random non-T triangle set of the same size must NOT be all boundary faces
        (the facet test can say no)
"""
import itertools
import random

import numpy as np

N = 7
A = [tuple(sorted({i % N, (i + 1) % N, (i + 3) % N})) for i in range(N)]
B = [tuple(sorted({i % N, (i + 2) % N, (i + 3) % N})) for i in range(N)]
T = A + B


def pts(S):
    th = 2 * np.pi / N
    return np.array([[c for f in S for c in (np.cos(f * k * th), np.sin(f * k * th))] for k in range(N)])


def iso_a(S):
    pm = {f % N for f in S} | {(-f) % N for f in S}
    return [a for a in range(1, N) if {(a * f) % N for f in pm} == pm]


def boundary_triangles(P):
    """2-faces of conv(P) for P in R^4 in general position: triangles lying in some facet (4 points, all others on one side)."""
    tri = set()
    for quad in itertools.combinations(range(N), 4):
        M = np.hstack([P[list(quad)], np.ones((4, 1))])
        _, s, vt = np.linalg.svd(M)
        n = vt[-1]
        vals = [np.append(P[j], 1) @ n for j in range(N) if j not in quad]
        if all(v > 1e-9 for v in vals) or all(v < -1e-9 for v in vals):
            tri |= set(itertools.combinations(quad, 3))
    return tri


if __name__ == "__main__":
    for name, S in (("D1 R^4 S={1,2}", (1, 2)), ("D3 R^6 S={1,2,3}", (1, 2, 3))):
        P = pts(S)
        a = iso_a(S)
        d = sorted({round(float(np.sum((P[i] - P[j]) ** 2)), 9) for i, j in itertools.combinations(range(N), 2)})
        print(f"{name}: isometric a = {a} -> |isometric Aut| = {len(a) * N} · Frobenius x2 isometric: {2 in a} · "
              f"distinct squared distances {len(d)} {d}")
        if len(S) == 2:
            bt = boundary_triangles(P)
            print(f"   conv boundary 2-faces: {len(bt)} · all 14 T-triangles among them: {all(t in bt for t in T)}")
            rng = random.Random(0)
            allt = list(itertools.combinations(range(N), 3))
            fails = sum(not all(t in bt for t in rng.sample(allt, 14)) for _ in range(200))
            print(f"X1 random 14-triangle sets rejected by the face test: {fails}/200")
