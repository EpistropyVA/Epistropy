"""Is the factor 2 in the construction midline (barycentre of a sigma-invariant measure on [0,1] = 1/2)
the group order |G| (Reynolds 1/|G|) or the orbit length |G|/|G_x|?

Object: affine action of a finite group G on R^n permuting a vertex set; Reynolds image of a vertex
  R(v) = (1/|G|) * sum_g g.v   (exact Fractions)
Read-out: lcm of the denominators of R(v) in barycentric (vertex-indicator) coordinates.
Two competing models:
  M1  denominator = |G|
  M2  denominator = |G.v| = |G| / |G_v|
On S^0 acting on {0,1} both give 2 (free action) -> undecidable there.
Discriminating cells (pre-registered, M1 must FAIL there): stabiliser non-trivial.
  S3 on triangle vertices   : M1 6, M2 3
  D4 on square vertices     : M1 8, M2 4
  O_h on cube vertices      : M1 48, M2 8
Control cells (free actions, both models agree): S^0 on {0,1}, Z3 on triangle, Z4 on square.
"""
from fractions import Fraction
from itertools import permutations, product
from math import lcm


def closure(gens, n):
    idp = tuple(range(n))
    seen = {idp}
    frontier = [idp]
    while frontier:
        nxt = []
        for p in frontier:
            for g in gens:
                q = tuple(g[i] for i in p)
                if q not in seen:
                    seen.add(q)
                    nxt.append(q)
        frontier = nxt
    return seen


def reynolds_vertex(G, n, v=0):
    acc = [Fraction(0)] * n
    for g in G:
        acc[g[v]] += Fraction(1, len(G))
    return acc


def cube_Oh():
    # vertices = {0,1}^3 indexed by bits; O_h = signed permutations of coordinates
    verts = list(product((0, 1), repeat=3))
    idx = {p: i for i, p in enumerate(verts)}
    G = set()
    for perm in permutations(range(3)):
        for flips in product((0, 1), repeat=3):
            img = []
            for p in verts:
                q = tuple(p[perm[k]] ^ flips[k] for k in range(3))
                img.append(idx[q])
            G.add(tuple(img))
    return G, 8


CASES = []
CASES.append(("S0 on {0,1}", closure([(1, 0)], 2), 2))
CASES.append(("Z3 on triangle", closure([(1, 2, 0)], 3), 3))
CASES.append(("S3 on triangle", closure([(1, 2, 0), (1, 0, 2)], 3), 3))
CASES.append(("Z4 on square", closure([(1, 2, 3, 0)], 4), 4))
CASES.append(("D4 on square", closure([(1, 2, 3, 0), (3, 2, 1, 0)], 4), 4))
G_oh, n_oh = cube_Oh()
CASES.append(("O_h on cube vertices", G_oh, n_oh))

EXPECT_GROUP_ORDER = {"S0 on {0,1}": 2, "Z3 on triangle": 3, "S3 on triangle": 6,
                      "Z4 on square": 4, "D4 on square": 8, "O_h on cube vertices": 48}

rows = []
m1_fail = []
for name, G, n in CASES:
    R = reynolds_vertex(G, n)
    den = lcm(*[x.denominator for x in R if x != 0])
    orbit = sum(1 for x in R if x != 0)
    stab = len(G) // orbit
    assert len(G) == EXPECT_GROUP_ORDER[name], (name, len(G))
    assert den == orbit, f"M2 FAIL {name}: den {den} orbit {orbit}"          # M2 gate
    if den != len(G):
        m1_fail.append(name)
    rows.append((name, len(G), stab, orbit, den, R[0]))

for r in rows:
    print(f"{r[0]:<22} |G|={r[1]:<3} |G_v|={r[2]:<3} orbit={r[3]:<2} denominator={r[4]:<3} R(v)_v={r[5]}")

# pre-registered: M1 must fail exactly on the non-free cells, and only there
assert set(m1_fail) == {"S3 on triangle", "D4 on square", "O_h on cube vertices"}, m1_fail
print("M1 (|G|) fails on:", m1_fail)
print("M2 (orbit length) holds on all", len(rows), "cells")
print("PASS 3/3 gates (group orders, M2 everywhere, M1 fails exactly on stabiliser cells)")
