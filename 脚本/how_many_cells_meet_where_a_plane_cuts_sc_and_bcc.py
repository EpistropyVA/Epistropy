# G1 test: how does a 3D lattice "read" a 2D interface? Multiplicity of the plane section of the Voronoi tessellation
# (= number of 3D cells meeting at a section vertex). Lebesgue bound for a surface = 3 (minimal reading);
# 互洽（二）: SC pays one extra bit for addressability (8 vs 4 in 3D). Prediction: generic planes -> SC 4, BCC 3, all normals.
# Control: SC (111) plane through a lattice point -> 6. FAIL: SC 3 or BCC 4 on a generic plane.
import itertools
import numpy as np

def lattice(kind, R):
    pts = [np.array(p, float) for p in itertools.product(range(-3, 4), repeat=3)]
    if kind == "BCC":
        pts += [np.array(p, float) + 0.5 for p in itertools.product(range(-3, 3), repeat=3)]
    return [p for p in pts if np.linalg.norm(p) <= R]

def section(kind, normal, c, R=2.3, window=0.75):
    # plane: n.x = c with n the UNIT normal (c = signed distance from origin)
    P = lattice(kind, R); n = np.array(normal, float); n /= np.linalg.norm(n)
    centre = c * n
    found = {}
    for i, j, k in itertools.combinations(range(len(P)), 3):
        a, b, d = P[i], P[j], P[k]
        A = np.array([2 * (b - a), 2 * (d - a), n])
        if abs(np.linalg.det(A)) < 1e-9: continue
        q = np.linalg.solve(A, np.array([b @ b - a @ a, d @ d - a @ a, c]))
        if np.linalg.norm(q - centre) > window: continue
        dist = np.array([np.linalg.norm(q - p) for p in P])
        ties = tuple(np.where(dist < dist.min() + 1e-9)[0])
        if i in ties and j in ties and k in ties:
            found[tuple(np.round(q, 7))] = ties
    return found, P, n

for kind in ("SC", "BCC"):
    for normal in ((1, 0, 0), (1, 1, 0), (1, 1, 1)):
        f, _, _ = section(kind, normal, 0.3711)
        print(f"{kind:3s} normal {normal} generic offset 0.3711: multiplicities {sorted({len(t) for t in f.values()})}  ({len(f)} section vertices)")
# note: SC Voronoi cells are cubes CENTRED on lattice points; their vertices sit at half-integers.
f, _, _ = section("SC", (1, 1, 1), 1.5 / np.sqrt(3))
print(f"special SC plane x+y+z=1.5 through a Voronoi vertex (cube corner): tie counts {sorted({len(t) for t in f.values()})}  (measure-zero case)")

# Kagome check: plane x+y+z = 0 through cell centres; expect hexagons (centre on plane) + triangles (centre sum ±1)
s = 0.0
f, P, n = section("SC", (1, 1, 1), s / np.sqrt(3), window=1.5)
cell_vertices = {}
for q, ties in f.items():
    for t in ties: cell_vertices.setdefault(t, set()).add(q)
sizes = {}
for t, vs in cell_vertices.items():
    p = P[t]
    if np.linalg.norm(p - s / np.sqrt(3) * n) < 1.01:  # cells whose centre is near the window centre (complete polygons)
        sizes[len(vs)] = sizes.get(len(vs), 0) + 1
print(f"SC cut by x+y+z={s}: polygon sizes of central cells {dict(sorted(sizes.items()))}; vertex multiplicities {sorted({len(t) for t in f.values()})}")
def cube_section_size(p, c):
    # number of edges of the unit cube centred at p crossed by the plane n.x = c (= sides of the section polygon)
    cnt = 0
    for ax in range(3):
        others = [i for i in range(3) if i != ax]
        for s1, s2 in itertools.product((-0.5, 0.5), repeat=2):
            a = p.copy(); a[others[0]] += s1; a[others[1]] += s2
            lo, hi = a.copy(), a.copy(); lo[ax] -= 0.5; hi[ax] += 0.5
            if (n @ lo - c) * (n @ hi - c) < 0: cnt += 1
    return cnt
c0 = s / np.sqrt(3)
configs = set()
for q, ties in f.items():
    if np.linalg.norm(np.array(q) - c0 * n) < 0.75:
        # cyclic order of the 4 cells around the vertex, by angle in the plane
        u = np.cross(n, [1, 0, 0]); u /= np.linalg.norm(u); w = np.cross(n, u)
        ang = sorted(ties, key=lambda t: np.arctan2((P[t] - np.array(q)) @ w, (P[t] - np.array(q)) @ u))
        seq = [cube_section_size(P[t], c0) for t in ang]
        configs.add(min(tuple(seq[i:] + seq[:i]) for i in range(len(seq))))
print("vertex configurations (cyclic, analytic polygon sizes):", sorted(configs), " Kagome = (3, 6, 3, 6)")
