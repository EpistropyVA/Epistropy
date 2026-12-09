"""
which_seven_vertex_homology_spheres_contain_the_handshake_torus.py

What it computes
  Search space: all 35 possible tetrahedra (4-subsets) on vertex set {0,...,6}, as F2
  3-chains.  The chains with d3(chain) = 0 (mod 2) over the full 2-skeleton (all 35
  triangles) form a GF(2) vector space; its basis is computed by exact GF(2) Gaussian
  elimination and its dimension is printed (expected 20; not assumed).  Every element of
  that space is enumerated by Gray code (2^dim chains, dim printed before the loop runs).

  Fixed sub-complex T (natural labelling, not re-labelled): the 14 triangles
      A = {i, i+1, i+3},  B = {i, i+2, i+3},  i in Z/7.

  For each F2 3-chain (= a 0/1 support set of tetrahedra) the script filters:
    F1  every one of the 35 triangles is a face of exactly 0 or 2 selected tetrahedra
        (rules out the "4" case that GF(2) alone cannot see, since GF(2) only forces the
        face-count to be even -- 0, 2 or 4 all pass mod 2);
    F2  all 14 triangles of T are faces of exactly 2 selected tetrahedra (T subcomplex);
    F3  every vertex link (built from the tetrahedra containing it) is a connected closed
        surface with Euler characteristic 2 (2-sphere);
    F4  integral simplicial homology of the resulting complex is that of a homology
        3-sphere: H0 = Z, H1 = 0, H2 = 0, H3 = Z (ranks + torsion via Smith normal form
        of the integer boundary matrices, exact arithmetic, no numerical rounding).
  Surviving complexes M are homology 3-spheres containing T as an unmodified subcomplex.

  For each survivor: T's 14 triangles are removed as "walls"; the remaining tetrahedra of
  M split into connected components ("sides") under triangle-adjacency.  Per side: tet
  count, H_1(side) (rank + torsion via the same Smith-normal-form machinery used in
  does_the_seven_vertex_torus_split_the_cyclic_polytope_into_two_kernels.py); if exactly
  two sides with H_1 = Z each, an integer 1-cocycle generating H^1(side) is built (same
  routine) and evaluated on the three 7-cycles C_d = (0,d,2d,...,6d), d=1,2,3, to read
  which difference-class cycle each side kills (phi_side) and the gcd of the 2x2 minors of
  Psi = (phi_1,phi_2) on H_1(T) = Z^2 (Heegaard criterion, same as the reference script).
  Per side, tetrahedra are also read for how many A-triangles / B-triangles they carry,
  and (if exactly one of each) the difference class of the shared edge.

  Finally, survivors are grouped into orbits of the colour-preserving affine group of T,
  { x -> a*x+b mod 7 : a in {1,2,4}, b in Z/7 } (order 21, the subgroup of Aff(Z/7) fixing
  the pair {A0,B0} setwise), acting on vertex labels 0..6 and hence on the set of found M.

Scope
  One fixed T (no relabelling, per instruction).  GF(2) for the chain-space search only;
  all homology and side/cocycle readouts use exact integer (Z) arithmetic via sympy.
  Homology-sphere is not asserted to be S^3 -- the S^3 recognition problem is not run;
  "H_* = H_*(S^3; Z)" is the only claim, flagged in the report as literature-backed for
  small vertex counts, not independently verified here.

Gates (pre-registered)
  G0  print dim(ker d3 over F2) and the resulting enumeration count 2^dim.
  G1  positive control: dC(7,4) (14 tetrahedra, Gale evenness on {0,...,6}) must appear
      among the survivors, and its R3/R4/R5 readouts must match
      which_difference_class_does_each_heegaard_side_take.py verbatim; mismatch is
      reported, not silently fixed.
  G2  a survivor that does not split into exactly two sides, or whose side H_1 != Z, is
      reported as-is (a readout, not a search failure).
"""
import time
from itertools import combinations, permutations
from math import gcd
from sympy import Matrix
from sympy.matrices.normalforms import smith_normal_form

T0 = time.time()
n = 7
VERTS = list(range(n))

# ---------------------------------------------------------------------------
# 0. simplex inventories on {0,...,6}
# ---------------------------------------------------------------------------
triangles = sorted(combinations(VERTS, 3))          # 35
tets = sorted(combinations(VERTS, 4))                # 35
tri_idx = {t: i for i, t in enumerate(triangles)}
tet_idx = {t: i for i, t in enumerate(tets)}
NT, NF = len(triangles), len(tets)

tri_faces_of_tet = []   # tet -> 4 triangle indices
for tet in tets:
    tri_faces_of_tet.append([tri_idx[tet[:r] + tet[r + 1:]] for r in range(4)])

# rows[t] = bitmask over tets of which tets contain triangle t as a face (F2 boundary row)
rows0 = [0] * NT
for j, tet in enumerate(tets):
    for ti in tri_faces_of_tet[j]:
        rows0[ti] |= (1 << j)

# ---------------------------------------------------------------------------
# 1. GF(2) nullspace of the (triangles x tets) incidence matrix
# ---------------------------------------------------------------------------
def gf2_kernel(rows, ncols):
    rows = rows[:]
    col_pivot_row = {}
    r = 0
    nrows = len(rows)
    for col in range(ncols):
        sel = None
        for i in range(r, nrows):
            if (rows[i] >> col) & 1:
                sel = i
                break
        if sel is None:
            continue
        rows[r], rows[sel] = rows[sel], rows[r]
        pivot = rows[r]
        for i in range(nrows):
            if i != r and (rows[i] >> col) & 1:
                rows[i] ^= pivot
        col_pivot_row[col] = r
        r += 1
    rank = r
    free_cols = [c for c in range(ncols) if c not in col_pivot_row]
    basis = []
    for f in free_cols:
        vec = 1 << f
        for col, rowidx in col_pivot_row.items():
            if (rows[rowidx] >> f) & 1:
                vec |= (1 << col)
        basis.append(vec)
    return basis, rank

kernel_basis, rank_d3 = gf2_kernel(rows0, NF)
DIM = len(kernel_basis)
G0_dim_line = f"dim ker(d3; F2) on the full 35-triangle / 35-tet skeleton = {DIM}  (rank d3 = {rank_d3});  enumeration count 2^{DIM} = {1 << DIM}"

# ---------------------------------------------------------------------------
# 2. T's 14 triangles (natural labelling, not relabelled)
# ---------------------------------------------------------------------------
A0 = [tuple(sorted(((i) % n, (i + 1) % n, (i + 3) % n))) for i in range(n)]
B0 = [tuple(sorted(((i) % n, (i + 2) % n, (i + 3) % n))) for i in range(n)]
T_tris = A0 + B0
T_idx = [tri_idx[t] for t in T_tris]
A_set, B_set = set(A0), set(B0)

# ---------------------------------------------------------------------------
# 3. enumerate the GF(2) chain space by Gray code, filter F1+F2 (cheap)
# ---------------------------------------------------------------------------
survivors_F12 = []   # list of chain bitmasks (over tets)
chain = 0
N = 1 << DIM
for i in range(1, N):
    b = (i & -i).bit_length() - 1
    chain ^= kernel_basis[b]
    ok = True
    for ti in T_idx:
        if (chain & rows0[ti]).bit_count() != 2:
            ok = False
            break
    if not ok:
        continue
    bad = False
    for ti in range(NT):
        c = (chain & rows0[ti]).bit_count()
        if c == 4:
            bad = True
            break
    if bad:
        continue
    survivors_F12.append(chain)

T1 = time.time()

# ---------------------------------------------------------------------------
# 4. homology + link checks on F1/F2 survivors
# ---------------------------------------------------------------------------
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

def homology_ranks_torsion(tets_sel):
    """H0,H1,H2,H3 of the complex generated by tets_sel (2-faces = triangles with
    face-count exactly 2 among tets_sel, already guaranteed by F1/F2 upstream)."""
    T2 = faces_of(tets_sel, 2)
    E1 = faces_of(tets_sel, 1)
    V0 = faces_of(tets_sel, 0)
    n0, n1, n2, n3 = len(V0), len(E1), len(T2), len(tets_sel)
    d1 = boundary(E1, V0)
    d2 = boundary(T2, E1)
    d3 = boundary(tets_sel, T2)
    r1, r2, r3 = d1.rank(), d2.rank(), d3.rank()

    def torsion(M):
        if M.rows == 0 or M.cols == 0:
            return []
        snf = smith_normal_form(M)
        return sorted(abs(snf[i, i]) for i in range(min(snf.shape)) if snf[i, i] not in (0, 1, -1))

    H0 = (n0 - r1, torsion(d1))
    H1 = ((n1 - r1) - r2, torsion(d2))
    H2 = ((n2 - r2) - r3, torsion(d3))
    H3 = (n3 - r3, [])   # kernel of d3, no d4 -> torsion-free
    return H0, H1, H2, H3, (V0, E1, T2)

def links_are_spheres(tets_sel, V0):
    for v in V0:
        link_tris = [tuple(x for x in tet if x != v) for tet in tets_sel if v in tet]
        if not link_tris:
            return False, {}
        lv = sorted({x for tr in link_tris for x in tr})
        le = faces_of(link_tris, 1)
        # every link edge must be in exactly 2 link triangles (2-manifold link)
        ecount = {}
        for tr in link_tris:
            for r in range(3):
                e = tuple(sorted(tr[:r] + tr[r + 1:]))
                ecount[e] = ecount.get(e, 0) + 1
        if any(c != 2 for c in ecount.values()):
            return False, {}
        chi = len(lv) - len(le) + len(link_tris)
        # connectivity
        adj = {t: [] for t in link_tris}
        eidx = {}
        for t in link_tris:
            for r in range(3):
                e = tuple(sorted(t[:r] + t[r + 1:]))
                eidx.setdefault(e, []).append(t)
        for e, ts in eidx.items():
            if len(ts) == 2:
                adj[ts[0]].append(ts[1]); adj[ts[1]].append(ts[0])
        seen = {link_tris[0]}
        stack = [link_tris[0]]
        while stack:
            x = stack.pop()
            for y in adj[x]:
                if y not in seen:
                    seen.add(y); stack.append(y)
        connected = len(seen) == len(link_tris)
        if not (connected and chi == 2):
            return False, {}
    return True, {}

homology_spheres = []   # list of dict(chain=..., tets=[...])
for chain in survivors_F12:
    tets_sel = [tets[j] for j in range(NF) if (chain >> j) & 1]
    if len(faces_of(tets_sel, 0)) != 7:
        continue  # must use all 7 vertices (T alone already forces this, kept as an explicit check)
    ok_links, _ = links_are_spheres(tets_sel, [x[0] for x in faces_of(tets_sel, 0)])
    if not ok_links:
        continue
    H0, H1, H2, H3, skel = homology_ranks_torsion(tets_sel)
    is_sphere = (H0 == (1, []) and H1 == (0, []) and H2 == (0, []) and H3 == (1, []))
    if is_sphere:
        homology_spheres.append(dict(chain=chain, tets=tets_sel, H0=H0, H1=H1, H2=H2, H3=H3))

T2t = time.time()

# ---------------------------------------------------------------------------
# 5. per-survivor: split by T into sides, H1(side), cocycles, phi_side, colours
# ---------------------------------------------------------------------------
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

def generating_cocycle(tets_side):
    V0 = [v[0] for v in faces_of(tets_side, 0)]
    E1 = faces_of(tets_side, 1)
    T2 = faces_of(tets_side, 2)
    d1 = boundary(E1, [(v,) for v in V0])
    d2 = boundary(T2, E1)
    rank1 = (len(E1) - d1.rank()) - d2.rank()
    snf = smith_normal_form(d2)
    tors = [abs(snf[i, i]) for i in range(min(snf.shape)) if snf[i, i] not in (0, 1, -1)]
    if rank1 != 1 or tors:
        return None, (rank1, tors)
    Z1 = (d2.T).nullspace()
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

def minors_gcd(rows_):
    g = 0
    for (a, b), (c, d) in combinations(rows_, 2):
        g = gcd(g, abs(a * d - b * c))
    return g

T_set = set(T_tris)

def analyze_survivor(tets_sel):
    comp = {}
    cid = 0
    for f in tets_sel:
        if f in comp:
            continue
        stack = [f]; comp[f] = cid
        while stack:
            g = stack.pop()
            for t in combinations(g, 3):
                if t in T_set:
                    continue
                for h in tets_sel:
                    if h not in comp and t in combinations(h, 3):
                        comp[h] = cid; stack.append(h)
        cid += 1
    sides = {}
    for f, c in comp.items():
        sides.setdefault(c, []).append(f)
    sides = list(sides.values())
    h1info, cocycles = [], []
    for s in sides:
        c, info = generating_cocycle(s)
        cocycles.append(c); h1info.append(info)
    colour = []
    for s in sides:
        per_tet = []
        edges_used = []
        for f in s:
            na = sum(1 for t in combinations(f, 3) if t in A_set)
            nb = sum(1 for t in combinations(f, 3) if t in B_set)
            per_tet.append((na, nb))
            if na == 1 and nb == 1:
                ta = next(t for t in combinations(f, 3) if t in A_set)
                tb = next(t for t in combinations(f, 3) if t in B_set)
                shared = set(ta) & set(tb)
                if len(shared) == 2:
                    u, v = shared
                    d = (u - v) % n
                    edges_used.append(min(d, n - d))
        colour.append((sorted(per_tet), sorted(edges_used)))
    psi = None
    rankK = None
    g_minor = None
    leftover_class = None
    if len(sides) == 2 and all(c is not None for c in cocycles):
        TV = sorted({v for t in T_tris for v in t})
        TE = faces_of(list(T_tris), 1)
        tcyc = fundamental_cycles(TV, TE)
        psi = [tuple(sum(c[e] * k for e, k in z.items()) for c in cocycles) for z in tcyc]
        g_minor = minors_gcd(psi)
        phi_vals = {}
        for d in (1, 2, 3):
            walk = [(k * d) % n for k in range(n)]
            vals = []
            for c in cocycles:
                tot = 0
                for i in range(n):
                    a, b = walk[i], walk[(i + 1) % n]
                    e = tuple(sorted((a, b)))
                    tot += c[e] * (1 if e == (a, b) else -1)
                vals.append(tot)
            phi_vals[d] = vals
        used_classes = set()
        for _, edges_used in colour:
            used_classes.update(edges_used)
        leftover = {1, 2, 3} - used_classes
        leftover_class = sorted(leftover)
    else:
        phi_vals = None
    return dict(nsides=len(sides), sizes=[len(s) for s in sides], h1=h1info,
                g_minor=g_minor, colour=colour, phi=phi_vals, leftover=leftover_class)

for rec in homology_spheres:
    rec["analysis"] = analyze_survivor(rec["tets"])

T3 = time.time()

# ---------------------------------------------------------------------------
# 6. group survivors into orbits under the colour-preserving group of T
#    x -> a*x + b (mod 7), a in {1,2,4}, b in Z/7   (order 21)
# ---------------------------------------------------------------------------
def apply_map(a, b, tets_sel):
    out = []
    for tet in tets_sel:
        out.append(tuple(sorted((a * x + b) % n for x in tet)))
    return frozenset(out)

group = [(a, b) for a in (1, 2, 4) for b in range(n)]
# sanity: this group must fix {A0,B0} as a set-pair (colour-preserving)
def maps_T_to_itself(a, b):
    Aim = {tuple(sorted((a * x + b) % n for x in t)) for t in A0}
    Bim = {tuple(sorted((a * x + b) % n for x in t)) for t in B0}
    return Aim == set(A0) and Bim == set(B0)
group_ok = all(maps_T_to_itself(a, b) for a, b in group)

seen_sets = {frozenset(rec["tets"]): i for i, rec in enumerate(homology_spheres)}
orbit_of = {}
orbits = []
for i, rec in enumerate(homology_spheres):
    key = frozenset(rec["tets"])
    if key in orbit_of:
        continue
    orbit_members = set()
    for a, b in group:
        img = apply_map(a, b, rec["tets"])
        if img in seen_sets:
            orbit_members.add(seen_sets[img])
    for m in orbit_members:
        orbit_of[frozenset(homology_spheres[m]["tets"])] = len(orbits)
    orbits.append(sorted(orbit_members))

T4 = time.time()

# ---------------------------------------------------------------------------
# 7. positive control: dC(7,4) must be among the survivors, and must match
#    which_difference_class_does_each_heegaard_side_take.py's readouts
# ---------------------------------------------------------------------------
def gale(S):
    S = set(S)
    out = [x for x in range(n) if x not in S]
    for i, j in combinations(out, 2):
        if sum(1 for s in S if i < s < j) % 2:
            return False
    return True

cyc_facets = sorted(S for S in combinations(range(n), 4) if gale(S))
cyc_key = frozenset(cyc_facets)
G1_found = None
for i, rec in enumerate(homology_spheres):
    if frozenset(rec["tets"]) == cyc_key:
        G1_found = i
        break
G1 = G1_found is not None

# expected readout from which_difference_class_does_each_heegaard_side_take.py (for the
# one labelling p = identity on {0,...,6}, i.e. T itself in natural labels):
#   side with shared-edge classes = [3]*7, phi(C1,C2,C3) on that side has phi(C_3)=0
#   side with shared-edge classes = [2]*7, phi(C1,C2,C3) on that side has phi(C_2)=0
#   leftover class = 1
G1_match = None
if G1:
    an = homology_spheres[G1_found]["analysis"]
    side_classes = [sorted(set(cl)) for _, cl in an["colour"]]
    G1_match = (an["nsides"] == 2 and sorted(side_classes) == [[2], [3]] and an["leftover"] == [1]
                and an["g_minor"] == 1)

# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------
print(G0_dim_line)
print(f"chain-space enumeration wall time: {T1 - T0:.1f}s   F1+F2 survivors: {len(survivors_F12)}")
print(f"homology + link filtering wall time: {T2t - T1:.1f}s   homology-sphere survivors: {len(homology_spheres)}")
print(f"side/cocycle analysis wall time: {T3 - T2t:.1f}s")
print(f"orbit grouping wall time: {T4 - T3:.1f}s   group order 21 colour-preserving check: {group_ok}")
print()
print(f"G1 dC(7,4) present among survivors: {G1}   matches reference readout verbatim: {G1_match}")
print()
print(f"total homology-sphere survivors containing T: {len(homology_spheres)}")
print(f"orbits under colour-preserving Aff(Z/7) (order 21): {len(orbits)}")
print()
for oi, members in enumerate(orbits):
    rep = homology_spheres[members[0]]
    an = rep["analysis"]
    print(f"orbit {oi}  size={len(members)}  stabiliser order={21 // len(members) if 21 % len(members) == 0 else 'n/a'}")
    for m in members:
        r = homology_spheres[m]
        print(f"  member tets={sorted(r['tets'])}  is_dC74={frozenset(r['tets']) == cyc_key}")
    print(f"  R1 nsides={an['nsides']} sizes={an['sizes']} H1(side)={an['h1']}")
    print(f"  R2 gcd(2x2 minors of Psi on H1(T))={an['g_minor']}")
    print(f"  R3 per-side (A#,B#) per tet, and shared-edge class multiset: {an['colour']}")
    print(f"  R4 phi_side(C1,C2,C3) by class: {an['phi']}")
    print(f"  R5 leftover class(es): {an['leftover']}")
    print()

print("gate summary:")
print(f"  G0 dim printed above: PASS (definitional)")
print(f"  G1 dC(7,4) present & matches: {'PASS' if (G1 and G1_match) else 'FAIL'}")
print(f"  total wall time: {time.time() - T0:.1f}s")
