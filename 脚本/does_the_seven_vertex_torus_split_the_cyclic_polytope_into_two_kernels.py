"""
does_the_seven_vertex_torus_split_the_cyclic_polytope_into_two_kernels.py

What it computes
  Carrier: boundary of the cyclic 4-polytope C(7,4), a 7-vertex triangulated S^3
  (facets by Gale's evenness condition).
  Torus: the 7-vertex (Moebius / K7) torus with triangles
      A = {i, i+1, i+3}  (a Fano plane)      B = {i, i+2, i+3}  (its partner),  i in Z/7,
  i.e. the framework's handshake torus A u B.  All 5040 relabellings are tried; the
  distinct labelled tori whose 14 triangles all lie in dC(7,4) are kept.
  For each kept torus T: the tetrahedra of dC(7,4) are split into the components of
  "tetrahedra adjacent across a triangle not in T"; for each side V_s the script checks
  H_1(V_s) = Z (torsion-free, rank 1) and computes phi_s : H_1(T) -> H_1(V_s) = Z via an
  integer 1-cocycle generating H^1(V_s; Z).
  Readouts: number of sides, tetrahedra per side, rank ker phi_s, whether
  Psi = (phi_1, phi_2) is a Z-isomorphism (genus-1 Heegaard criterion, standard),
  and, per side, how many A-triangles / B-triangles each tetrahedron carries.

Scope
  One carrier (dC(7,4)), Z coefficients, exact integer arithmetic.  The A/B labels are
  face colours of T; whether they relate to the two sides is exactly what is being read,
  not assumed.  Kernel code shares its criterion with the 16-cell machinery control
  (does_the_sixteen_cell_split_into_two_solid_tori_each_killing_one_z.py).

Gates (pre-registered)
  G0  dC(7,4) is a closed pseudomanifold: 14 facets, every triangle in exactly 2 facets.
  G1  at least one relabelled torus lies in dC(7,4).
  G2  for each such torus: exactly 2 sides, each with H_1 = Z.
  G3  for each such torus: Psi is a Z-isomorphism.
  G4  negative control: Psi' = (phi_1, phi_1) fails G3.
"""
from itertools import combinations, permutations
from math import gcd
from sympy import Matrix
from sympy.matrices.normalforms import smith_normal_form

n = 7

# ---- dC(7,4) by Gale evenness ----------------------------------------------
def gale(S):
    S = set(S)
    out = [x for x in range(n) if x not in S]
    for i, j in combinations(out, 2):
        if sum(1 for s in S if i < s < j) % 2:
            return False
    return True

facets = [tuple(S) for S in combinations(range(n), 4) if gale(S)]
tri_count = {}
for f in facets:
    for t in combinations(f, 3):
        tri_count[t] = tri_count.get(t, 0) + 1
G0 = len(facets) == 14 and all(v == 2 for v in tri_count.values())
cyc_tris = set(tri_count)

# ---- labelled 7-vertex tori inside dC(7,4) ---------------------------------
A0 = [tuple(sorted(((i) % n, (i + 1) % n, (i + 3) % n))) for i in range(n)]
B0 = [tuple(sorted(((i) % n, (i + 2) % n, (i + 3) % n))) for i in range(n)]
seen, tori = set(), []
for p in permutations(range(n)):
    A = frozenset(tuple(sorted(p[x] for x in t)) for t in A0)
    B = frozenset(tuple(sorted(p[x] for x in t)) for t in B0)
    key = (A, B)
    if key in seen:
        continue
    seen.add(key)
    if all(t in cyc_tris for t in A | B):
        tori.append((A, B))
n_labelled = len({A | B for A, B in seen})

# ---- homology helpers -------------------------------------------------------
def boundary(simplices_k, simplices_km1):
    idx = {s: i for i, s in enumerate(simplices_km1)}
    M = Matrix.zeros(len(simplices_km1), len(simplices_k))
    for j, s in enumerate(simplices_k):
        for r in range(len(s)):
            face = s[:r] + s[r + 1:]
            M[idx[face], j] += (-1) ** r
    return M

def faces_of(tops, k):
    out = set()
    for s in tops:
        out.update(combinations(s, k + 1))
    return sorted(out)

def fundamental_cycles(verts, edges):
    adj = {v: [] for v in verts}
    for p, q in edges:
        adj[p].append(q); adj[q].append(p)
    parent, order = {verts[0]: None}, [verts[0]]
    for v in order:
        for w in adj[v]:
            if w not in parent:
                parent[w] = v; order.append(w)
    tree = {tuple(sorted((w, parent[w]))) for w in verts if parent[w] is not None}
    eidx = {e: i for i, e in enumerate(edges)}
    def root_path(v):
        out = [v]
        while parent[out[-1]] is not None:
            out.append(parent[out[-1]])
        return out
    cyc = []
    for (p, q) in edges:
        if (p, q) in tree:
            continue
        pp, qq = root_path(p), root_path(q)
        common = next(x for x in pp if x in set(qq))
        walk = [p, q] + qq[1:qq.index(common) + 1] + list(reversed(pp[:pp.index(common)]))
        vec = {}
        for i in range(len(walk) - 1):
            a, b = walk[i], walk[i + 1]
            e = tuple(sorted((a, b)))
            vec[e] = vec.get(e, 0) + (1 if e == (a, b) else -1)
        cyc.append(vec)
    return cyc

def generating_cocycle(tets):
    """integer 1-cocycle generating H^1(V;Z) when H_1(V) = Z; returns (dict, H1 info)."""
    V0 = faces_of(tets, 0); V0 = [v[0] for v in V0]
    E1 = faces_of(tets, 1)
    T2 = faces_of(tets, 2)
    d1 = boundary(E1, [(v,) for v in V0])
    d2 = boundary(T2, E1)
    rank1 = (len(E1) - d1.rank()) - d2.rank()
    snf = smith_normal_form(d2)
    tors = [abs(snf[i, i]) for i in range(min(snf.shape)) if snf[i, i] not in (0, 1, -1)]
    if rank1 != 1 or tors:
        return None, (rank1, tors)
    # cocycles: c with c . d2 = 0  (c is a row vector on edges)
    Z1 = (d2.T).nullspace()
    cob = [d1[i, :] for i in range(d1.rows)]           # rows = coboundaries of vertices
    cyc_fund = fundamental_cycles(V0, E1)
    eidx = {e: i for i, e in enumerate(E1)}
    for z in Z1:
        den = 1
        for x in z:
            den = den * x.q // gcd(den, x.q)
        c = [int(x * den) for x in z]
        vals = [sum(c[eidx[e]] * k for e, k in cyc.items()) for cyc in cyc_fund]
        g = 0
        for v in vals:
            g = gcd(g, abs(v))
        if g:
            c = [x // g for x in c]
            return {e: c[eidx[e]] for e in E1}, (rank1, tors)
    return None, (rank1, tors)

def minors_gcd(rows):
    g = 0
    for (a, b), (c, d) in combinations(rows, 2):
        g = gcd(g, abs(a * d - b * c))
    return g

# ---- per torus --------------------------------------------------------------
results = []
for A, B in tori:
    T = A | B
    # sides: facets connected across triangles not in T
    comp = {}
    for f in facets:
        if f in comp:
            continue
        cid = len(set(comp.values()))
        stack = [f]; comp[f] = cid
        while stack:
            g = stack.pop()
            for t in combinations(g, 3):
                if t in T:
                    continue
                for h in facets:
                    if h not in comp and t in combinations(h, 3):
                        comp[h] = cid; stack.append(h)
    sides = {}
    for f, c in comp.items():
        sides.setdefault(c, []).append(f)
    sides = list(sides.values())
    cocycles, h1info = [], []
    for s in sides:
        c, info = generating_cocycle(s)
        cocycles.append(c); h1info.append(info)
    TV = sorted({v for t in T for v in t})
    TE = faces_of(list(T), 1)
    tcyc = fundamental_cycles(TV, TE)
    ok_sides = len(sides) == 2 and all(c is not None for c in cocycles)
    psi = neg = None
    rankK = None
    if ok_sides:
        psi = [tuple(sum(c[e] * k for e, k in z.items()) for c in cocycles) for z in tcyc]
        neg = [(r[0], r[0]) for r in psi]
        rankK = [2 - Matrix([[r[s]] for r in psi]).rank() for s in range(2)]
    colour = []
    for s in sides:
        colour.append(sorted((sum(1 for t in combinations(f, 3) if t in A),
                              sum(1 for t in combinations(f, 3) if t in B)) for f in s))
    results.append(dict(nsides=len(sides), sizes=[len(s) for s in sides], h1=h1info,
                        rankK=rankK, g=minors_gcd(psi) if psi else None,
                        gneg=minors_gcd(neg) if neg else None, colour=colour))

G1 = len(tori) > 0
G2 = G1 and all(r["nsides"] == 2 and all(i[0] == 1 and not i[1] for i in r["h1"]) for r in results)
G3 = G2 and all(r["g"] == 1 for r in results)
G4 = G2 and all(r["gneg"] == 0 for r in results)

print(f"dC(7,4): facets={len(facets)}  triangles={len(tri_count)}  closed pseudomanifold={G0}")
print(f"labelled 7-vertex tori (A,B ordered pairs tried): {len(seen)}  distinct tori: {n_labelled}")
print(f"(A,B) pairs lying in dC(7,4): {len(tori)}")
shapes = {}
for r in results:
    key = (r["nsides"], tuple(sorted(r["sizes"])), str(r["h1"]), str(r["rankK"]), r["g"], r["gneg"],
           str(sorted(map(str, r["colour"]))))
    shapes[key] = shapes.get(key, 0) + 1
for k, v in shapes.items():
    print(f"  x{v}: sides={k[0]} tets/side={k[1]} H1(side)=(rank,torsion) {k[2]} "
          f"rank ker phi={k[3]} gcd minors={k[4]} neg-control gcd={k[5]}")
    print(f"       per-side list of (A-triangles, B-triangles) carried by each tet: {k[6]}")
for name, ok in [("G0 carrier closed", G0), ("G1 torus found", G1), ("G2 two solid-torus sides", G2),
                 ("G3 kernels span H_1 over Z", G3), ("G4 negative control fails", G4)]:
    print(f"{name}: {'PASS' if ok else 'FAIL'}")
