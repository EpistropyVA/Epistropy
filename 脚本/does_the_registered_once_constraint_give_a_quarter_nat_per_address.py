# G2: global average content per address on the SC-read interface. Target (Bekenstein, accepted as physics input):
# 1/4 nat per Planck area; on 4-valent tilings F = V, so target = 1/4 nat per section vertex.
# Constraint derived, not chosen: each vertex registered exactly once (边界层析 BZ: 每可区分虚关系登记恰一次) +
# every cell reads (Kalman minimality) + F = V  =>  perfect matchings of the cell–vertex incidence graph.
# Method: Kasteleyn signs (each quadrilateral face: sign product -1) + KOS: entropy per domain = mean log|det K(θ,φ)|.
# Control arm: square-lattice interface must give 2G/π = 0.583121808 nat per vertex (Catalan G).
# FAIL: entropy per vertex != 0.25 nat.
import itertools, cmath, math
import numpy as np

def solve_signs(n_edges, faces):
    # GF(2) solve: for each face, xor of sign bits = 1 (product of signs = -1)
    rows = [(sum(1 << e for e in f), 1) for f in faces]
    piv = {}
    for mask, rhs in rows:
        for b in sorted(piv, reverse=True):
            if mask >> b & 1: mask ^= piv[b][0]; rhs ^= piv[b][1]
        if mask == 0:
            assert rhs == 0, "inconsistent Kasteleyn system"; continue
        b = mask.bit_length() - 1; piv[b] = (mask, rhs)
    sol = 0
    for b in sorted(piv):
        mask, rhs = piv[b]
        val = rhs ^ (bin((mask & ~(1 << b)) & sol).count("1") & 1)
        if val: sol |= 1 << b
    return [-1 if sol >> e & 1 else 1 for e in range(n_edges)]

def entropy_per_domain(nv, nc, edges, signs, N=400):
    tot = 0.0
    for a in range(N):
        for b in range(N):
            th, ph = 2 * math.pi * (a + 0.5) / N, 2 * math.pi * (b + 0.5) / N
            K = np.zeros((nv, nc), complex)
            for (i, j, t), s in zip(edges, signs):
                K[i, j] += s * cmath.exp(1j * (th * t[0] + ph * t[1]))
            tot += math.log(abs(np.linalg.det(K)))
    return tot / N / N

# --- control: square lattice. vertex v at integer points; cell c(t) = square with lower-left corner t.
sq_edges = [(0, 0, (0, 0)), (0, 0, (-1, 0)), (0, 0, (0, -1)), (0, 0, (-1, -1))]   # vertex 0 -> its 4 cells
# faces = lattice edges. horizontal edge v(0)–v(1,0): cells c(0) [above] and c(0,-1) [below]
# as edge indices from each vertex's viewpoint: v(0)–c(0)=e0, v(1,0)–c(0)=edge of v(1,0) to cell at rel (-1,0)=e1,
# v(1,0)–c(0,-1)=rel (-1,-1)=e3, v(0)–c(0,-1)=e2
sq_faces = [[0, 1, 3, 2],  # horizontal
            [0, 2, 3, 1]]  # vertical edge v(0)–v(0,1): cells c(0) and c(-1,0): v0–c0=e0, v(0,1)–c0=rel(0,-1)=e2, v(0,1)–c(-1,0)=rel(-1,-1)=e3, v0–c(-1,0)=e1
# (each face uses edges by type; the GF(2) system only sees edge types per domain)
s_sq = solve_signs(4, sq_faces)
h_sq = entropy_per_domain(1, 1, sq_edges, s_sq)
G = 0.915965594177219
print(f"control square: entropy per vertex = {h_sq:.9f}   2G/pi = {2 * G / math.pi:.9f}   signs {s_sq}")

# --- Kagome (SC read along e7): vertices m1,m2,m3 = midpoints of triangular-lattice edges 0–a1, 0–a2, a1–a2;
# cells H(t) hexagon at lattice point t, U(t) = {t,t+a1,t+a2}, D(t) = {t+a1,t+a2,t+a1+a2}. cell index H=0,U=1,D=2.
kg_edges = [(0, 0, (0, 0)), (0, 0, (1, 0)), (0, 1, (0, 0)), (0, 2, (0, -1)),   # m1: H(0),H(a1),U(0),D(-a2)
            (1, 0, (0, 0)), (1, 0, (0, 1)), (1, 1, (0, 0)), (1, 2, (-1, 0)),   # m2: H(0),H(a2),U(0),D(-a1)
            (2, 0, (1, 0)), (2, 0, (0, 1)), (2, 1, (0, 0)), (2, 2, (0, 0))]    # m3: H(a1),H(a2),U(0),D(0)
def eid(v, c, rel):  # edge type index given vertex type v, cell type c, cell translation relative to the vertex
    for k, (i, j, t) in enumerate(kg_edges):
        if i == v and j == c and t == rel: return k
    raise KeyError((v, c, rel))
# faces = Kagome edges u–v: (u,T),(v,T),(v,H),(u,H); vertices placed at translations tu, tv
kg_face_list = [  # (u, tu, v, tv, T, tT, H, tH)
    (0, (0, 0), 1, (0, 0), 1, (0, 0), 0, (0, 0)),
    (1, (0, 0), 2, (0, 0), 1, (0, 0), 0, (0, 1)),
    (0, (0, 0), 2, (0, 0), 1, (0, 0), 0, (1, 0)),
    (2, (0, 0), 1, (1, 0), 2, (0, 0), 0, (1, 0)),
    (1, (1, 0), 0, (0, 1), 2, (0, 0), 0, (1, 1)),
    (0, (0, 1), 2, (0, 0), 2, (0, 0), 0, (0, 1)),
]
sub = lambda a, b: (a[0] - b[0], a[1] - b[1])
kg_faces = [[eid(u, T, sub(tT, tu)), eid(v, T, sub(tT, tv)), eid(v, 0, sub(tH, tv)), eid(u, 0, sub(tH, tu))]
            for (u, tu, v, tv, T, tT, H, tH) in kg_face_list]
s_kg = solve_signs(12, kg_faces)
h_kg = entropy_per_domain(3, 3, kg_edges, s_kg) / 3
print(f"Kagome: entropy per vertex = {h_kg:.9f} nat")
print(f"target 1/4 nat per vertex | free 2-bit register ln4 = {math.log(4):.6f} nat")
print(f"ratios to target: square {h_sq / 0.25:.4f}, Kagome {h_kg / 0.25:.4f}")
