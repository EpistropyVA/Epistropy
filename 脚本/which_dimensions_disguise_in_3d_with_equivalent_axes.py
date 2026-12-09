"""Which n can be disguised in R^3 with all n axes equivalent?

Hadwiger: vectors v_1..v_n in R^3 are the orthogonal projection of an orthonormal basis of R^n
  <=>  sum v_i v_i^T = I_3  (Parseval tight frame)  <=>  Gram G = V^T V is a rank-3 orthogonal projection.
"All axes equivalent" ⟹ the n lines form one orbit of a finite group acting irreducibly on R^3 (T, O, I families).
Pre-registered:
  O_h line-orbit sizes from integer points ⊂ {3,4,6,12,24}; icosahedral line-orbit sizes ⊂ {6,10,15,30};
  every orbit, rescaled, passes Hadwiger (G^2 = G, rank 3); 5 occurs in neither list.
FAIL cells: an orbit failing Hadwiger; a 5-line orbit.
"""
import itertools
import numpy as np

PHI = (1 + 5 ** 0.5) / 2


def lines_of(points):
    out = []
    for p in points:
        p = np.array(p, float)
        p = p / np.linalg.norm(p)
        if not any(np.allclose(p, q) or np.allclose(p, -q) for q in out):
            out.append(p)
    return out


def hadwiger(lines):
    V = np.array(lines).T                      # 3 x n, unit columns
    S = V @ V.T
    c = np.trace(S) / 3
    tight = np.allclose(S, c * np.eye(3), atol=1e-9)
    G = (V.T @ V) / c
    return tight and np.allclose(G @ G, G, atol=1e-9) and round(np.trace(G)) == 3


def cos_set(lines):
    return sorted({round(abs(float(a @ b)), 6) for a, b in itertools.combinations(lines, 2)})


# ---- O_h orbits of integer points ----
Oh = []
for perm in itertools.permutations(range(3)):
    for s in itertools.product((1, -1), repeat=3):
        Oh.append((perm, s))
act = lambda g, p: tuple(g[1][k] * p[g[0][k]] for k in range(3))

seen, oh_rows = set(), []
for p in itertools.product(range(0, 4), repeat=3):
    if p == (0, 0, 0):
        continue
    key = tuple(sorted(p))
    if key in seen or np.gcd.reduce(p) != 1:
        continue
    seen.add(key)
    L = lines_of({act(g, p) for g in Oh})
    oh_rows.append((key, len(L), hadwiger(L), cos_set(L)))

# ---- icosahedral orbits: generate group from two rotations ----
def rot(axis, ang):
    a = np.array(axis, float); a /= np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K

g1 = rot((0, 1, PHI), 2 * np.pi / 5)          # 5-fold through an icosahedron vertex
g2 = rot((1, 1, 1), 2 * np.pi / 3)            # 3-fold through a dodecahedron vertex
I = [np.eye(3)]
frontier = [np.eye(3)]
while frontier:
    nxt = []
    for M in frontier:
        for g in (g1, g2):
            N = g @ M
            if not any(np.allclose(N, X) for X in I):
                I.append(N); nxt.append(N)
    frontier = nxt
ico_rows = []
for name, p in [("icosahedron vertex", (0, 1, PHI)), ("dodecahedron vertex", (1, 1, 1)),
                ("edge midpoint", (0, 0, 1)), ("perpendicular to a 2-fold axis", (1, 1, 0)),
                ("generic", (0.3, 0.7, 1.9))]:
    L = lines_of([M @ np.array(p) for M in I])
    ico_rows.append((name, len(L), hadwiger(L), cos_set(L) if len(L) <= 15 else "…"))

print("O_h line orbits (representative, #lines, Hadwiger, |cos| set):")
for r in oh_rows:
    print("  ", r)
print(f"icosahedral group order {len(I)}; line orbits:")
for r in ico_rows:
    print("  ", r)

oh_sizes = {r[1] for r in oh_rows}
ico_sizes = {r[1] for r in ico_rows}
gates = [
    ("O_h orbit sizes ⊂ {3,4,6,12,24}", oh_sizes <= {3, 4, 6, 12, 24}),
    ("icosahedral rotation group order 60, line-orbit sizes = {6,10,15,30,60} (30: lines ⟂ a 2-fold axis)",
     len(I) == 60 and ico_sizes == {6, 10, 15, 30, 60}),
    ("every orbit passes Hadwiger (rank-3 projection Gram)", all(r[2] for r in oh_rows + ico_rows)),
    ("no 5-line orbit in either family", 5 not in oh_sizes | ico_sizes),
    ("(1,1,1) orbit = 4 lines, |cos| = 1/3 (4D calibration)",
     any(r[0] == (1, 1, 1) and r[1] == 4 and r[3] == [round(1 / 3, 6)] for r in oh_rows)),
]
for g, ok in gates:
    print(("PASS " if ok else "FAIL ") + g)
print(f"TOTAL {sum(ok for _, ok in gates)}/{len(gates)}")
