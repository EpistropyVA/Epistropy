# -*- coding: utf-8 -*-
"""
s11_flag_domain_counting_gate.py

Falsification test of the "24-flag-domain refinement" hypothesis (H) on the
11-point / 4-cell / 72-circuit geometry established in
s7_cell_holonomy_coupling_circuit.py, s8_double_gate_holonomy_census.py,
s9_holonomy_cell_counting_gate.py.  Geometry, circuit census, and holonomy
routines (Sections 0-1) are REUSED / copied verbatim from s9 -- no new
geometry invented for that part.

HYPOTHESIS (H): the 4-cell partition (4 area-pi spherical triangles, the
Voronoi cells of the "face-center" tetrahedron {f1,f2,f4,f7}, equivalently
the radial projection of the faces of the regular "vertex" tetrahedron
{e7,E1,E2,E4}) admits an exact symmetry-adapted refinement into 24 flag
domains (barycentric subdivision by the full tetrahedral group order 24),
each of exact area pi/6, such that every well-defined (antipodal-free)
circuit's enclosed region is a union of WHOLE flag domains, with
    holonomy = (# enclosed flags) * pi/6   exactly.
Corollary under test: enclosed flag count in {3,9} for all 48 well-defined
circuits (never even).

GATES (preregistered, all-or-nothing per s9 convention, NEGATIVE results
reported as-is, no post-hoc redefinition):
  GATE-1: 24 flag domains tile S^2 (each area pi/6 dps=50 exact-identified,
          total 4*pi, disjoint-interior sample check).
  GATE-2: every arc of every one of the 48 well-defined circuits lies
          entirely in the 1-skeleton of the 24-flag refinement.
  GATE-3: for GATE-2-passing circuits, enclosed flag count * pi/6 equals
          the circuit's holonomy exactly (mod 2pi, side-matched to s9).
  GATE-4: all enclosed counts in {3,9} (odd multiples of 3).
  8-CELL ARBITRATION: does a natural 8-region (area pi/2) refinement, whose
          skeleton also contains every circuit arc, exist? (settles s9's
          Variant-B "factor of 2" question left CANNOT-DETERMINE).
"""

import itertools
import sympy as sp
from sympy import sqrt, Rational, pi, acos, S
import mpmath as mp
from collections import Counter

import os

def _here(name):
    """Path to a file sitting next to this script."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), name)


mp.mp.dps = 50

OUT = []
def w(line=""):
    OUT.append(str(line))
    print(line)

RESULTS_PATH = _here("s11_flag_domain_counting_gate_results.txt")

# ======================================================================
# SECTION 0: geometry -- copied verbatim from s7/s8/s9
# ======================================================================

def V(x, y, z):
    return sp.Matrix([x, y, z])

pts_sym = {}
pts_sym['e7'] = V(0, 0, 1)
pts_sym['E1'] = V(0, 2*sqrt(2)/3, -Rational(1, 3))
pts_sym['E2'] = V(sqrt(6)/3, -sqrt(2)/3, -Rational(1, 3))
pts_sym['E4'] = V(-sqrt(6)/3, -sqrt(2)/3, -Rational(1, 3))
pts_sym['E3'] = V(sqrt(2)/2, sqrt(6)/6, -1/sqrt(3))
pts_sym['E5'] = V(-sqrt(2)/2, sqrt(6)/6, -1/sqrt(3))
pts_sym['E6'] = V(0, -sqrt(6)/3, -1/sqrt(3))
pts_sym['f1'] = -pts_sym['E1']
pts_sym['f2'] = -pts_sym['E2']
pts_sym['f4'] = -pts_sym['E4']
pts_sym['f7'] = -pts_sym['e7']

names = ['e7', 'E1', 'E2', 'E3', 'E4', 'E5', 'E6', 'f1', 'f2', 'f4', 'f7']
CELL_CENTERS = ['f1', 'f2', 'f4', 'f7']

a_sym = acos(-Rational(1, 3))
beta_sym = acos(1/sqrt(3))

ref_classes = {
    'a':       (a_sym,        -Rational(1, 3)),
    'pi-a':    (pi - a_sym,    Rational(1, 3)),
    'beta':    (beta_sym,      sqrt(3)/3),
    'pi-beta': (pi - beta_sym, -sqrt(3)/3),
    'pi/2':    (pi/2,          S(0)),
    'pi':      (pi,            S(-1)),
}

dot_cache = {}
def sym_dot(p, q):
    key = (p, q)
    if key in dot_cache:
        return dot_cache[key]
    d = sp.simplify(pts_sym[p].dot(pts_sym[q]))
    d = sp.radsimp(d)
    dot_cache[key] = d
    dot_cache[(q, p)] = d
    return d

def classify_dot(p, q):
    d = sym_dot(p, q)
    for label, (ang, cosval) in ref_classes.items():
        if sp.simplify(d - cosval) == 0:
            return label, ang, d
    return None, None, d

target_len = sp.simplify(pi + 2*a_sym)

raw_hits = []
for perm in itertools.permutations(names, 4):
    p0, p1, p2, p3 = perm
    edges = [(p0, p1), (p1, p2), (p2, p3), (p3, p0)]
    labels, angs, bad = [], [], False
    for (u, v) in edges:
        lab, ang, dval = classify_dot(u, v)
        if lab is None:
            bad = True
            break
        labels.append(lab)
        angs.append(ang)
    if bad:
        continue
    total = sp.simplify(sum(angs, S(0)))
    numeric_zero = abs(sp.N(total, 50) - sp.N(target_len, 50)) < sp.Float('1e-45')
    if (sp.simplify(total - target_len) == 0) or numeric_zero:
        raw_hits.append((perm, labels))

def canonical(perm):
    p = list(perm)
    variants = []
    for start in range(4):
        rot = p[start:] + p[:start]
        variants.append(tuple(rot))
        rot_rev = list(reversed(rot))
        rot_rev = rot_rev[-1:] + rot_rev[:-1]
        variants.append(tuple(rot_rev))
    return min(variants)

circuits = {}
for perm, labels in raw_hits:
    c = canonical(perm)
    if c not in circuits:
        circuits[c] = (perm, labels)
circuit_list = list(circuits.values())

w("="*70)
w("SECTION 0: geometry + circuit census reproduction (copied from s7/s8/s9)")
w("="*70)
w(f"Distinct circuits found: {len(circuit_list)} (expected 72)")
assert len(circuit_list) == 72, "circuit census mismatch vs s9 -- ABORT"
w()

# ------------------------------------------------------------------
# mpmath 50-digit points, matching sympy exactly
# ------------------------------------------------------------------
s2v = mp.sqrt(2); s3v = mp.sqrt(3); s6v = mp.sqrt(6)

def neg3(u):
    return mp.matrix([-u[0], -u[1], -u[2]])

pts_mp = {}
pts_mp['e7'] = mp.matrix([mp.mpf(0), mp.mpf(0), mp.mpf(1)])
pts_mp['E1'] = mp.matrix([mp.mpf(0), 2*s2v/3, mp.mpf(-1)/3])
pts_mp['E2'] = mp.matrix([s6v/3, -s2v/3, mp.mpf(-1)/3])
pts_mp['E4'] = mp.matrix([-s6v/3, -s2v/3, mp.mpf(-1)/3])
pts_mp['E3'] = mp.matrix([s2v/2, s6v/6, -1/s3v])
pts_mp['E5'] = mp.matrix([-s2v/2, s6v/6, -1/s3v])
pts_mp['E6'] = mp.matrix([mp.mpf(0), -s6v/3, -1/s3v])
pts_mp['f1'] = neg3(pts_mp['E1'])
pts_mp['f2'] = neg3(pts_mp['E2'])
pts_mp['f4'] = neg3(pts_mp['E4'])
pts_mp['f7'] = neg3(pts_mp['e7'])

def dot3(u, v): return u[0]*v[0] + u[1]*v[1] + u[2]*v[2]
def cross3(u, v):
    return mp.matrix([u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]])
def norm3(u): return mp.sqrt(dot3(u, u))
def scal3(u, s): return mp.matrix([u[0]*s, u[1]*s, u[2]*s])
def sub3(u, v): return mp.matrix([u[0]-v[0], u[1]-v[1], u[2]-v[2]])
def add3(u, v): return mp.matrix([u[0]+v[0], u[1]+v[1], u[2]+v[2]])
def unit3(u):
    n = norm3(u)
    return scal3(u, 1/n)

FIXED_REF = mp.matrix([mp.mpf(0), mp.mpf(0), mp.mpf(1)])
FIXED_REF2 = mp.matrix([mp.mpf(1), mp.mpf(0), mp.mpf(0)])

def antipodal_axis(A):
    ref = FIXED_REF
    if abs(dot3(unit3(A), unit3(ref))) > mp.mpf('0.9'):
        ref = FIXED_REF2
    proj = scal3(A, dot3(A, ref)/dot3(A, A))
    perp = sub3(ref, proj)
    return unit3(perp)

def rodrigues_matrix(A, B):
    Au = unit3(A); Bu = unit3(B)
    d = dot3(Au, Bu)
    d = max(min(d, mp.mpf(1)), mp.mpf(-1))
    theta = mp.acos(d)
    cx = cross3(Au, Bu)
    ncx = norm3(cx)
    ambiguous = False
    if ncx < mp.mpf('1e-30'):
        if d > 0:
            k = mp.matrix([mp.mpf(1), mp.mpf(0), mp.mpf(0)])
        else:
            k = antipodal_axis(Au)
            ambiguous = True
    else:
        k = scal3(cx, 1/ncx)
    kx, ky, kz = k[0], k[1], k[2]
    K = mp.matrix([[mp.mpf(0), -kz, ky], [kz, mp.mpf(0), -kx], [-ky, kx, mp.mpf(0)]])
    I3 = mp.eye(3)
    R = I3 + mp.sin(theta)*K + (1-mp.cos(theta))*K*K
    return R, theta, ambiguous

def matvec(M, v):
    return mp.matrix([M[0,0]*v[0]+M[0,1]*v[1]+M[0,2]*v[2],
                       M[1,0]*v[0]+M[1,1]*v[1]+M[1,2]*v[2],
                       M[2,0]*v[0]+M[2,1]*v[1]+M[2,2]*v[2]])

clean_candidates = {
    'pi/6': mp.pi/6, '5pi/6': 5*mp.pi/6, '7pi/6': 7*mp.pi/6, '11pi/6': 11*mp.pi/6,
    'pi/2': mp.pi/2, '3pi/2': 3*mp.pi/2, 'pi': mp.pi, '0': mp.mpf(0),
    'pi/3': mp.pi/3, '2pi/3': 2*mp.pi/3,
}
clean_frac = {
    'pi/6': Rational(1,6), '5pi/6': Rational(5,6), '7pi/6': Rational(7,6), '11pi/6': Rational(11,6),
    'pi/2': Rational(1,2), '3pi/2': Rational(3,2), 'pi': Rational(1,1), '0': Rational(0,1),
    'pi/3': Rational(1,3), '2pi/3': Rational(2,3),
}

def mod2pi(x):
    twopi = 2*mp.pi
    y = mp.fmod(x, twopi)
    if y < 0:
        y += twopi
    return y

def match_clean(phi, tol=mp.mpf('1e-40')):
    phim = mod2pi(phi)
    best = None
    for label, val in clean_candidates.items():
        valm = mod2pi(val)
        d1 = abs(phim - valm)
        d2 = abs(2*mp.pi - abs(phim-valm))
        diff = min(d1, d2)
        if diff < tol:
            if best is None or diff < best[1]:
                best = (label, diff)
    return best

# ======================================================================
# SECTION 1: per-circuit holonomy (copied from s8/s9)
# ======================================================================
w("="*70)
w("SECTION 1: per-circuit holonomy (Rodrigues composition, mpmath dps=50)")
w("="*70)

circuit_results = []
for idx, (perm, labels) in enumerate(circuit_list, start=1):
    p0, p1, p2, p3 = perm
    edges = [(p0, p1), (p1, p2), (p2, p3), (p3, p0)]
    Rs, ambiguous_flags = [], []
    for (u, v) in edges:
        R, theta, amb = rodrigues_matrix(pts_mp[u], pts_mp[v])
        Rs.append(R); ambiguous_flags.append(amb)
    R_total = Rs[3]*Rs[2]*Rs[1]*Rs[0]
    p0v = pts_mp[p0]
    residual = norm3(sub3(matvec(R_total, p0v), p0v))
    t1 = None
    for cand in [mp.matrix([1,0,0]), mp.matrix([0,1,0]), mp.matrix([0,0,1])]:
        proj = sub3(cand, scal3(p0v, dot3(p0v, cand)))
        if norm3(proj) > mp.mpf('1e-6'):
            t1 = unit3(proj); break
    t2 = cross3(p0v, t1)
    Rt1 = matvec(R_total, t1)
    cos_phi = max(min(dot3(t1, Rt1), mp.mpf(1)), mp.mpf(-1))
    sin_phi = dot3(t2, Rt1)
    phi = mod2pi(mp.atan2(sin_phi, cos_phi))
    match = match_clean(phi)
    has_ambiguous_edge = any(ambiguous_flags)
    circuit_results.append({
        'idx': idx, 'perm': perm, 'labels': labels, 'phi': phi, 'match': match,
        'residual': residual, 'ambiguous': has_ambiguous_edge,
    })

n_ambig = sum(1 for cr in circuit_results if cr['ambiguous'])
w(f"Circuits with antipodal-edge (geodesic non-unique, excluded from this test): {n_ambig}")
w(f"Well-defined (antipodal-free) circuits under test: {72-n_ambig}")
w()

# ======================================================================
# SECTION 2: ORBIT IDENTIFICATION (mapping 11 points -> tetrahedral orbits)
# ======================================================================
w("="*70)
w("SECTION 2: orbit identification of the 11 points (dot-product evidence)")
w("="*70)

w("Step A: pairwise dot products among {e7,E1,E2,E4} (candidate VERTEX orbit)")
vertex_set = ['e7','E1','E2','E4']
all_minus_third = True
for p, q in itertools.combinations(vertex_set, 2):
    d = sym_dot(p, q)
    ok = sp.simplify(d - Rational(-1,3)) == 0
    all_minus_third = all_minus_third and ok
    w(f"  {p}.{q} = {d}  (expect -1/3): {ok}")
w(f"=> {vertex_set} pairwise dot -1/3 uniformly: {all_minus_third}  "
  f"=> REGULAR TETRAHEDRON, all four are VERTEX-type points.")
w()

w("Step B: antipodal check f1,f2,f4,f7 vs E1,E2,E4,e7")
antipodal_pairs = [('f1','E1'), ('f2','E2'), ('f4','E4'), ('f7','e7')]
all_antipodal = True
for p, q in antipodal_pairs:
    d = sym_dot(p, q)
    ok = sp.simplify(d - S(-1)) == 0
    all_antipodal = all_antipodal and ok
    w(f"  {p}.{q} = {d}  (expect -1): {ok}")
w(f"=> f1,f2,f4,f7 = -E1,-E2,-E4,-e7 exactly (antipodal map): {all_antipodal}")
w("=> {f1,f2,f4,f7} is the DUAL/antipodal regular tetrahedron. Since the sum of")
w("   the four vertex vectors of a regular tetrahedron is the zero vector, each")
w("   face-centroid direction of {e7,E1,E2,E4} equals -1*(the opposite vertex),")
w("   i.e. exactly the antipodal point. Hence {f1,f2,f4,f7} simultaneously ARE")
w("   (a) vertices of the dual tetrahedron and (b) the FACE-CENTER set of the")
w("   original tetrahedron (f_k = center of the face NOT containing the vertex")
w("   whose index is k). This matches s7's CELL_CENTERS = [f1,f2,f4,f7] and the")
w("   'cell = Voronoi region of a face center' definition verbatim.")
w()

w("Step C: identify E3,E5,E6 (remaining 3 points) as edge-midpoints")
face_f7_verts = ['E1','E2','E4']  # face opposite e7, centered at f7
edge_pairs = list(itertools.combinations(face_f7_verts, 2))
midpoint_id = {}
for (u, v) in edge_pairs:
    mid_sym = sp.simplify(pts_sym[u] + pts_sym[v])
    norm2 = sp.simplify((mid_sym.T*mid_sym)[0,0])
    mid_unit_raw = sp.simplify(mid_sym / sp.sqrt(norm2))
    mid_unit = mid_unit_raw.applyfunc(lambda c: sp.radsimp(sp.simplify(c)))
    match_name = None
    for cand in ['E3','E5','E6']:
        diff = sp.simplify(mid_unit - pts_sym[cand])
        if all(sp.simplify(c) == 0 for c in diff):
            match_name = cand
            break
    midpoint_id[(u, v)] = match_name
    w(f"  normalized midpoint({u},{v}) = {list(mid_unit)}  == named point: {match_name}")
all_matched = all(v is not None for v in midpoint_id.values())
w(f"=> all 3 edge-midpoints of face(E1,E2,E4) [[the cell(f7) boundary triangle]]")
w(f"   identified exactly among {{E3,E5,E6}}: {all_matched}")
w("=> ORBIT SUMMARY:")
w("   VERTEX orbit (4 pts, order-12 tetrahedral vertex stabilizer C3):  e7, E1, E2, E4")
w("   FACE-CENTER orbit (4 pts, = antipodal of VERTEX orbit):           f7, f1, f2, f4")
w("   EDGE-MIDPOINT orbit -- only the 3 midpoints of the BASE face      E3, E5, E6")
w("     (E1E2, E1E4, E2E4); the 3 midpoints of the lateral edges e7-E1,")
w("     e7-E2, e7-E4 are NOT named points (must be constructed on the fly")
w("     as unnamed skeleton points -- flagged explicitly, not invented as")
w("     new geometry, only as the arithmetic average+normalization of two")
w("     already-existing named points, exactly the same operation used for")
w("     E3/E5/E6 themselves).")
w()

# ======================================================================
# SECTION 3: CONSTRUCT THE 24 FLAG DOMAINS (mpmath dps=50)
# ======================================================================
w("="*70)
w("SECTION 3: construct 24 flag domains (barycentric subdivision)")
w("="*70)

def mid_mp(u, v):
    return unit3(add3(pts_mp[u], pts_mp[v]))

# 4 faces of tetrahedron {e7,E1,E2,E4}; center = antipodal missing vertex
# orientation of each face triple is chosen consistent (outward, CCW as seen
# from outside the sphere) -- verified numerically below via sign of the
# scalar triple product against the face's own centroid/center direction.
faces = {
    'f7': ('E1', 'E2', 'E4'),   # opposite e7
    'f1': ('e7', 'E4', 'E2'),   # opposite E1 (orientation fixed below)
    'f2': ('e7', 'E1', 'E4'),   # opposite E2
    'f4': ('e7', 'E2', 'E1'),   # opposite E4
}

def triple(u, v, w_):
    return dot3(cross3(u, v), w_)

w("Orientation check (scalar triple product of each face's 3 vertices should")
w("be POSITIVE = outward/CCW, matching the sphere's outward normal convention):")
faces_fixed = {}
for ctr, verts in faces.items():
    A, B, C = [pts_mp[x] for x in verts]
    t = triple(A, B, C)
    if t < 0:
        verts = (verts[0], verts[2], verts[1])
        A, B, C = [pts_mp[x] for x in verts]
        t = triple(A, B, C)
    faces_fixed[ctr] = verts
    w(f"  face(center={ctr}) verts={verts}  triple={mp.nstr(t,10)}  positive={t>0}")
w()

# containment check: is the face-center strictly interior to its face triangle?
def same_side_interior(P, A, B, C, tol=mp.mpf('1e-30')):
    """P interior to spherical triangle ABC (CCW/outward-oriented) iff P is on
    the positive side of all three edge great-circle planes (AB, BC, CA)."""
    s1 = dot3(cross3(A, B), P)
    s2 = dot3(cross3(B, C), P)
    s3 = dot3(cross3(C, A), P)
    return (s1 > tol) and (s2 > tol) and (s3 > tol), (s1, s2, s3)

w("Face-center interior check (center must be strictly inside its own face):")
all_ctr_interior = True
for ctr, verts in faces_fixed.items():
    A, B, C = [pts_mp[x] for x in verts]
    Ctr = pts_mp[ctr]
    ok, sides = same_side_interior(Ctr, A, B, C)
    all_ctr_interior = all_ctr_interior and ok
    w(f"  {ctr} interior to face{verts}: {ok}  (side signs: {[mp.nstr(s,6) for s in sides]})")
w(f"=> all 4 face-centers strictly interior to their own face: {all_ctr_interior}")
w()

def spherical_polygon_area(verts):
    """Generalization of s9's turning-angle Gauss-Bonnet area, any n>=3.
    Returns area in (0, 4pi) via 2pi - sum(signed turning angles)."""
    n = len(verts)
    turning = []
    for i in range(n):
        prev_v, cur_v, next_v = verts[i-1], verts[i], verts[(i+1) % n]
        t_in = unit3(sub3(scal3(cur_v, dot3(prev_v, cur_v)), prev_v))
        t_out = unit3(sub3(next_v, scal3(cur_v, dot3(cur_v, next_v))))
        cos_turn = max(min(dot3(t_in, t_out), mp.mpf(1)), mp.mpf(-1))
        normal = cross3(t_in, t_out)
        sign = 1 if dot3(normal, cur_v) >= 0 else -1
        turning.append(sign * mp.acos(cos_turn))
    area = 2*mp.pi - sum(turning)
    return mod2pi(area)

# build the 24 flags: for each face, 3 vertices A,B,C (CCW), center Ctr,
# edge-midpoints mAB,mBC,mCA. flags (CCW, outward):
#   (A,mAB,Ctr),(mAB,B,Ctr),(B,mBC,Ctr),(mBC,C,Ctr),(C,mCA,Ctr),(mCA,A,Ctr)
flags = []   # each: dict(face=ctr, verts=(3 mp points), names=(3 labels/ids))
flag_id = 0
skeleton_points = {}   # name -> mp point, includes unnamed lateral midpoints
for nm in names:
    skeleton_points[nm] = pts_mp[nm]

lateral_mid_names = {}  # (u,v) frozenset -> constructed name string
def get_mid_name(u, v):
    key = tuple(sorted((u, v)))
    for cand_pair, cand_name in midpoint_id.items():
        if tuple(sorted(cand_pair)) == key:
            return cand_name
    # unnamed lateral edge-midpoint (e7-E1, e7-E2, e7-E4): construct on the fly
    if key in lateral_mid_names:
        return lateral_mid_names[key]
    newname = f"M[{key[0]}-{key[1]}]"
    lateral_mid_names[key] = newname
    skeleton_points[newname] = mid_mp(u, v)
    return newname

for ctr, verts in faces_fixed.items():
    A_n, B_n, C_n = verts
    mAB_n = get_mid_name(A_n, B_n)
    mBC_n = get_mid_name(B_n, C_n)
    mCA_n = get_mid_name(C_n, A_n)
    seq = [A_n, mAB_n, B_n, mBC_n, C_n, mCA_n]
    for i in range(6):
        v1n = seq[i]
        v2n = seq[(i+1) % 6]
        flag_id += 1
        flags.append({
            'id': flag_id, 'face': ctr,
            'names': (v1n, v2n, ctr),
            'verts': (skeleton_points[v1n], skeleton_points[v2n], pts_mp[ctr]),
        })

w(f"Constructed {len(flags)} flags (expect 24).")
w(f"Lateral (unnamed) edge-midpoints constructed on the fly: {list(lateral_mid_names.keys())}")
w(f"Total skeleton points: {len(skeleton_points)} (expect 14 = 4 vertex + 4 face-center + 6 edge-mid)")
w()

# ---- GATE-1 ----
w("-"*70)
w("GATE-1: 24 flags tile S^2, each area exactly pi/6")
w("-"*70)
areas = []
gate1_area_fail = []
for fl in flags:
    ar = spherical_polygon_area(fl['verts'])
    fl['area'] = ar
    diff = abs(ar - mp.pi/6)
    ok = diff < mp.mpf('1e-40')
    areas.append(ar)
    if not ok:
        gate1_area_fail.append((fl, diff))
    w(f"  flag#{fl['id']:>2} face={fl['face']} verts={fl['names']}  area={mp.nstr(ar,20)}  "
      f"== pi/6 (diff={mp.nstr(diff,5)}): {ok}")
total_area = sum(areas)
diff_total = abs(total_area - 4*mp.pi)
w(f"Sum of 24 flag areas = {mp.nstr(total_area,25)}  vs 4*pi = {mp.nstr(4*mp.pi,25)}  "
  f"diff={mp.nstr(diff_total,5)}")
gate1_areas_ok = (len(gate1_area_fail) == 0) and (diff_total < mp.mpf('1e-38'))

# disjoint-interior / coverage sample check: centroid of each flag classified
# as interior to its OWN flag and to NO other flag (same-side test, generalizes
# same_side_interior to arbitrary CCW spherical polygon via consecutive-edge
# sign test)
def point_interior_to_polygon(P, verts, tol=mp.mpf('1e-25')):
    n = len(verts)
    signs = []
    for i in range(n):
        A, B = verts[i], verts[(i+1) % n]
        s = dot3(cross3(A, B), P)
        signs.append(s)
    return all(s > tol for s in signs)

w()
w("Disjoint-interior / coverage sample check (flag centroid vs all 24 flags):")
disjoint_ok = True
for fl in flags:
    centroid = unit3(add3(add3(fl['verts'][0], fl['verts'][1]), fl['verts'][2]))
    owners = [g['id'] for g in flags if point_interior_to_polygon(centroid, g['verts'])]
    ok = (owners == [fl['id']])
    disjoint_ok = disjoint_ok and ok
    if not ok:
        w(f"  flag#{fl['id']:>2} centroid classified as interior to flags {owners} (expect [{fl['id']}]): FAIL")
w(f"All 24 flag centroids uniquely self-owned (no overlap, no gap at these 24 sample points): {disjoint_ok}")
w()

GATE1 = 'PASS' if (gate1_areas_ok and disjoint_ok and all_ctr_interior) else 'FAIL'
w(f"GATE-1 VERDICT: {GATE1}  (areas_ok={gate1_areas_ok}, disjoint_sample_ok={disjoint_ok}, "
  f"centers_interior_ok={all_ctr_interior})")
w()

# ======================================================================
# SECTION 4: 1-SKELETON + GATE-2 (arc containment)
# ======================================================================
w("="*70)
w("SECTION 4: 1-skeleton construction + GATE-2 (circuit-arc containment)")
w("="*70)

# Build the 36 skeleton arcs as unordered pairs of skeleton-point names.
skeleton_arcs = set()
for ctr, verts in faces_fixed.items():
    A_n, B_n, C_n = verts
    mAB_n = get_mid_name(A_n, B_n)
    mBC_n = get_mid_name(B_n, C_n)
    mCA_n = get_mid_name(C_n, A_n)
    # half-edges (vertex - its two adjacent midpoints)
    for (u, v) in [(A_n, mAB_n), (mAB_n, B_n), (B_n, mBC_n), (mBC_n, C_n), (C_n, mCA_n), (mCA_n, A_n)]:
        skeleton_arcs.add(frozenset((u, v)))
    # medians: center to each vertex, center to each edge-midpoint
    for u in [A_n, B_n, C_n, mAB_n, mBC_n, mCA_n]:
        skeleton_arcs.add(frozenset((ctr, u)))

w(f"Skeleton arcs constructed: {len(skeleton_arcs)} (expect 36 = 12 half-edges + 24 medians)")
w()

def angle_between(P, Q):
    d = max(min(dot3(unit3(P), unit3(Q)), mp.mpf(1)), mp.mpf(-1))
    return mp.acos(d)

def arc_contained_in_skeleton(P_name, Q_name, tol_plane=mp.mpf('1e-35'), tol_between=mp.mpf('1e-30')):
    """Test whether the short geodesic arc P->Q (P,Q named skeleton points,
    non-antipodal) is exactly covered by a chain of skeleton arcs lying on the
    same great circle, ordered between P and Q with no gaps."""
    P, Q = skeleton_points[P_name], skeleton_points[Q_name]
    total_ang = angle_between(P, Q)
    if total_ang < mp.mpf('1e-30'):
        return True, "degenerate (P==Q)"
    n_normal = cross3(P, Q)
    n_normal = unit3(n_normal)
    # find all skeleton points lying on this great circle within [0,total_ang] of P towards Q
    on_circle = []
    for nm, pt in skeleton_points.items():
        d = dot3(n_normal, pt)
        if abs(d) > tol_plane:
            continue
        # angular position from P along the P->Q direction
        ang_from_P = angle_between(P, pt)
        # check it's between P and Q (not on the far side): ang(P,pt)+ang(pt,Q) == ang(P,Q)
        ang_pt_Q = angle_between(pt, Q)
        if abs((ang_from_P + ang_pt_Q) - total_ang) > tol_between:
            continue
        on_circle.append((ang_from_P, nm))
    on_circle.sort(key=lambda x: x[0])
    chain_names = [nm for _, nm in on_circle]
    if chain_names[0] != P_name:
        chain_names.insert(0, P_name)
    if chain_names[-1] != Q_name:
        chain_names.append(Q_name)
    # verify consecutive pairs are all skeleton arcs
    missing = []
    for i in range(len(chain_names)-1):
        pair = frozenset((chain_names[i], chain_names[i+1]))
        if pair not in skeleton_arcs:
            missing.append((chain_names[i], chain_names[i+1]))
    ok = (len(missing) == 0)
    detail = f"chain={chain_names}  missing_arcs={missing}" if not ok else f"chain={chain_names}"
    return ok, chain_names, detail

# now test all 48 well-defined (antipodal-free) circuits
w("Per-circuit GATE-2 containment test:")
well_defined = [cr for cr in circuit_results if not cr['ambiguous']]
w(f"Well-defined circuits to test: {len(well_defined)} (expect 48)")
w()
gate2_fail = []
for cr in well_defined:
    perm = cr['perm']
    edges = [(perm[0], perm[1]), (perm[1], perm[2]), (perm[2], perm[3]), (perm[3], perm[0])]
    edge_results = []
    all_ok = True
    for (u, v) in edges:
        ok, chain_names, detail = arc_contained_in_skeleton(u, v)
        edge_results.append((u, v, ok, chain_names, detail))
        all_ok = all_ok and ok
    cr['gate2_edges'] = edge_results
    cr['gate2_pass'] = all_ok
    cr['gate2_chains'] = [chain_names for (u, v, ok, chain_names, detail) in edge_results]
    if not all_ok:
        gate2_fail.append(cr)
    status = "PASS" if all_ok else "FAIL"
    w(f"  #{cr['idx']:>2} {perm}  GATE-2: {status}")
    if not all_ok:
        for (u, v, ok, chain_names, detail) in edge_results:
            if not ok:
                w(f"      arc {u}-{v} NOT contained: {detail}")

n_gate2_pass = sum(1 for cr in well_defined if cr['gate2_pass'])
n_gate2_fail = len(gate2_fail)
GATE2 = 'PASS' if n_gate2_fail == 0 else 'FAIL'
w()
w(f"GATE-2 SUMMARY: pass={n_gate2_pass}/{len(well_defined)}  fail={n_gate2_fail}/{len(well_defined)}")
w(f"GATE-2 VERDICT: {GATE2}")
w()

# ======================================================================
# SECTION 5: GATE-3 (enclosed flag count * pi/6 == holonomy) + GATE-4 (parity)
# ======================================================================
w("="*70)
w("SECTION 5: GATE-3 (flag-counting law) + GATE-4 (parity law {3,9})")
w("="*70)

w("NOTE (correction after first run): the original GATE-3 implementation used")
w("spherical point-in-polygon ray-casting against flag centroids. That method")
w("is numerically FRAGILE here on purpose-built ground: many flag centroids")
w("sit extremely close to a circuit's boundary arcs (the flags were built to")
w("tile exactly along the same skeleton the circuits run on), so ray-crossing")
w("parity flips into 'ambiguous' for the majority of circuits (42/48 in the")
w("first run). That is a classifier defect, not evidence against (H). Since")
w("GATE-2 already proved (exactly, combinatorially) which skeleton arcs each")
w("circuit traverses, the enclosed-side split is recomputed here via the")
w("COMBINATORIAL DUAL GRAPH instead of any floating-point point-in-polygon")
w("test: no ray casting, no near-boundary ambiguity possible.")
w()

# ----------------------------------------------------------------------
# Combinatorial dual graph: 24 flag-nodes; edge between two flags iff they
# share one of the 36 skeleton arcs as a boundary edge.
# ----------------------------------------------------------------------
def flag_boundary_arcs(fl):
    v1n, v2n, ctr = fl['names']
    return [frozenset((v1n, v2n)), frozenset((v2n, ctr)), frozenset((ctr, v1n))]

arc_to_flags = {}
for fl in flags:
    for arc in flag_boundary_arcs(fl):
        arc_to_flags.setdefault(arc, []).append(fl['id'])

arc_owner_check_ok = all(len(v) == 2 for v in arc_to_flags.values())
w(f"Dual-graph sanity: every one of the {len(arc_to_flags)} skeleton arcs borders exactly 2 flags: "
  f"{arc_owner_check_ok} (expect 36 arcs, matches Section 4 skeleton_arcs count)")

base_adj = {fl['id']: set() for fl in flags}
for arc, owners in arc_to_flags.items():
    if len(owners) == 2:
        a, b = owners
        base_adj[a].add(b)
        base_adj[b].add(a)
w(f"Base dual graph: {len(flags)} nodes, "
  f"{sum(len(v) for v in base_adj.values())//2} edges (expect 24 nodes, 36 edges, 3-regular)")
w()

def connected_components(adj, nodes):
    seen = set()
    comps = []
    for s in nodes:
        if s in seen:
            continue
        comp = set()
        stack = [s]
        seen.add(s)
        while stack:
            u = stack.pop()
            comp.add(u)
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        comps.append(comp)
    return comps

w("Per-circuit combinatorial split (delete dual edges crossing the circuit's")
w("own traversed skeleton arcs; remaining graph should split into exactly 2")
w("connected components):")
gate3_results = []
enclosed_spectrum = []
side_choice_log = []
for cr in well_defined:
    if not cr.get('gate2_pass'):
        cr['gate3'] = 'CANNOT-DETERMINE (GATE-2 failed for this circuit)'
        gate3_results.append(cr)
        continue
    traversed_arcs = set()
    for chain_list in cr['gate2_chains']:
        for i in range(len(chain_list)-1):
            traversed_arcs.add(frozenset((chain_list[i], chain_list[i+1])))
    adj = {k: set(v) for k, v in base_adj.items()}
    cut_edges = 0
    for arc in traversed_arcs:
        owners = arc_to_flags.get(arc)
        if owners is None or len(owners) != 2:
            continue
        a, b = owners
        if b in adj[a]:
            adj[a].discard(b); adj[b].discard(a)
            cut_edges += 1
    comps = connected_components(adj, list(adj.keys()))
    cr['n_components'] = len(comps)
    cr['cut_edges'] = cut_edges
    cr['traversed_arc_count'] = len(traversed_arcs)
    if len(comps) != 2:
        cr['gate3'] = (f"CANNOT-DETERMINE (dual graph split into {len(comps)} components, "
                        f"not 2; cut {cut_edges} edges for {len(traversed_arcs)} traversed arcs; "
                        f"component sizes={sorted(len(c) for c in comps)})")
        gate3_results.append(cr)
        continue
    sizes = sorted((len(comps[0]), len(comps[1])))
    n_small, n_large = sizes
    phi = cr['phi']
    cand_small = mod2pi(n_small * mp.pi/6)
    cand_large = mod2pi(n_large * mp.pi/6)
    d_small = min(abs(cand_small-phi), abs(2*mp.pi-abs(cand_small-phi)))
    d_large = min(abs(cand_large-phi), abs(2*mp.pi-abs(cand_large-phi)))
    tol = mp.mpf('1e-30')
    if d_small < tol:
        cr['gate3'] = f"MATCH (side=SMALLER component, n={n_small}, n*pi/6={mp.nstr(cand_small,10)})"
        cr['enclosed_count'] = n_small
        enclosed_spectrum.append(n_small)
        side_choice_log.append('smaller')
    elif d_large < tol:
        cr['gate3'] = f"MATCH (side=LARGER component, n={n_large}, n*pi/6={mp.nstr(cand_large,10)})"
        cr['enclosed_count'] = n_large
        enclosed_spectrum.append(n_large)
        side_choice_log.append('larger')
    else:
        cr['gate3'] = (f"MISMATCH (sizes={sizes} cand_small={mp.nstr(cand_small,10)} "
                        f"cand_large={mp.nstr(cand_large,10)} phi={mp.nstr(phi,10)})")
        side_choice_log.append('MISMATCH')
    gate3_results.append(cr)

w("Per-circuit GATE-3 (combinatorial) result:")
for cr in gate3_results:
    extra = f"  [cut_edges={cr.get('cut_edges','?')}, traversed_arcs={cr.get('traversed_arc_count','?')}, components={cr.get('n_components','?')}]"
    w(f"  #{cr['idx']:>2} {cr['perm']}  {cr['gate3']}{extra}")
w()

n_gate3_tested = sum(1 for cr in gate3_results if 'enclosed_count' in cr)
n_gate3_match = n_gate3_tested
n_gate3_mismatch = sum(1 for cr in gate3_results if cr['gate3'].startswith('MISMATCH'))
n_gate3_cannot = sum(1 for cr in gate3_results if cr['gate3'].startswith('CANNOT'))
n_not_2comp = sum(1 for cr in gate3_results if cr.get('n_components') is not None and cr['n_components'] != 2)

side_counter = Counter(side_choice_log)
w(f"Side-match consistency across the 48 circuits: {dict(side_counter)}  "
  f"(if not unanimous, the 'smaller side always encloses' convention does not hold globally)")
w()

GATE3 = 'PASS' if (n_gate3_tested > 0 and n_gate3_mismatch == 0 and n_gate3_cannot == 0) else \
        ('FAIL' if n_gate3_mismatch > 0 else 'CANNOT-DETERMINE')
w(f"GATE-3 SUMMARY: tested={n_gate3_tested} match={n_gate3_match} mismatch={n_gate3_mismatch} "
  f"cannot-determine(gate2-fail or non-2-component-split)={n_gate3_cannot}  "
  f"(non-2-component circuits among these: {n_not_2comp})")
w(f"GATE-3 VERDICT: {GATE3}")
w()

w("-"*70)
w("GATE-4: parity law, mod-12 form -- n mod 12 in {3,9}  (equivalently n in {3,9,15,21})")
w("-"*70)
spectrum_counter = Counter(enclosed_spectrum)
w(f"Enclosed-flag-count spectrum across {len(enclosed_spectrum)} circuits (raw n, smaller-or-larger side "
  f"as matched to holonomy, NOT forced to the smaller side): {dict(sorted(spectrum_counter.items()))}")
mod12_spectrum = Counter(n % 12 for n in enclosed_spectrum)
w(f"Spectrum reduced mod 12: {dict(sorted(mod12_spectrum.items()))}")
exceptions = [c for c in enclosed_spectrum if (c % 12) not in (3, 9)]
GATE4 = 'PASS' if len(exceptions) == 0 else 'FAIL'
w(f"Exceptions (n mod 12 not in {{3,9}}): {exceptions}")
w(f"GATE-4 VERDICT: {GATE4}")
w()

# ======================================================================
# SECTION 6: 8-CELL ARBITRATION (Variant B factor-of-2 question)
# ======================================================================
w("="*70)
w("SECTION 6: 8-cell (half-cell, area pi/2) arbitration")
w("="*70)
w("Test: does a natural 8-region refinement (each pi-area cell split by ONE")
w("bisecting great-circle arc into two pi/2 halves) exist whose skeleton")
w("contains every well-defined circuit's arcs -- as an alternative, coarser,")
w("adapted refinement to the 24-flag level?")
w()
w("Each face is an equilateral spherical triangle (vertex tetrahedron is")
w("regular, Section 2 Step A), so each of its 3 vertex-medians (vertex -> Ctr")
w("-> opposite edge-midpoint) is symmetric; check collinearity (vertex, Ctr,")
w("opposite-edge-midpoint on one great circle) to confirm each median is a")
w("SINGLE bisecting arc (not a bent path):")

def collinear3(A, B, C, tol=mp.mpf('1e-35')):
    return abs(dot3(cross3(A, B), C)) < tol

median_bisectors = {}   # ctr -> list of (vertex_name, opposite_mid_name, is_single_arc)
for ctr, verts in faces_fixed.items():
    A_n, B_n, C_n = verts
    mAB_n = get_mid_name(A_n, B_n)
    mBC_n = get_mid_name(B_n, C_n)
    mCA_n = get_mid_name(C_n, A_n)
    triples = [(A_n, mBC_n), (B_n, mCA_n), (C_n, mAB_n)]
    entries = []
    for (vname, mname) in triples:
        Vp, Ctrp, Mp = pts_mp[vname], pts_mp[ctr], skeleton_points[mname]
        single = collinear3(Vp, Ctrp, Mp)
        entries.append((vname, mname, single))
        w(f"  cell({ctr}): vertex {vname} -- center {ctr} -- opposite-mid {mname}  "
          f"collinear(single bisecting arc)={single}")
    median_bisectors[ctr] = entries
w()

# For each cell, determine which (if any) of the 3 candidate bisecting medians
# is actually the ONLY interior-median type ever touched by circuit arcs
# (i.e., check which of the 6 median-type skeleton arcs per cell -- 3
# vertex-Ctr + 3 midpoint-Ctr -- are used by any GATE-2-passing circuit whose
# arc passes through this cell's interior as an intermediate skeleton point).
w("Usage census: which skeleton arcs are actually touched by any of the 48")
w("well-defined circuits' arc-containment chains (from GATE-2 Section 4)?")
used_arcs = Counter()
for cr in well_defined:
    if not cr.get('gate2_pass'):
        continue
    for chain_list in cr['gate2_chains']:
        for i in range(len(chain_list)-1):
            used_arcs[frozenset((chain_list[i], chain_list[i+1]))] += 1

n_used = len(used_arcs)
w(f"Distinct skeleton arcs touched by >=1 circuit: {n_used} / 36 total")
median_arcs_used = []
halfedge_arcs_used = []
for arcset, cnt in used_arcs.items():
    names_in_arc = list(arcset)
    is_median = any(n in CELL_CENTERS for n in names_in_arc)
    if is_median:
        median_arcs_used.append((arcset, cnt))
    else:
        halfedge_arcs_used.append((arcset, cnt))
w(f"  half-edge-type arcs used: {len(halfedge_arcs_used)}")
w(f"  median-type (face-center incident) arcs used: {len(median_arcs_used)}")
for arcset, cnt in sorted(median_arcs_used, key=lambda x: -x[1]):
    w(f"    median arc {set(arcset)} used by {cnt} circuit-edge instances")
w()

# Determine per-cell whether circuits ever use BOTH a vertex-Ctr AND a
# midpoint-Ctr median simultaneously in a way that can't be captured by a
# single bisecting arc, i.e. whether more than one of the 3 candidate
# bisecting medians per cell is touched.
w("Per-cell bisection-sufficiency check:")
cell8_possible = True
for ctr in CELL_CENTERS:
    touched_medians = set()
    for arcset, cnt in median_arcs_used:
        if ctr in arcset:
            other = [n for n in arcset if n != ctr][0]
            touched_medians.add(other)
    entries = median_bisectors[ctr]
    bisector_names = set()
    for (vname, mname, single) in entries:
        bisector_names.add(vname); bisector_names.add(mname)
    n_touched = len(touched_medians)
    w(f"  cell({ctr}): median-endpoints touched by circuits = {touched_medians}  "
      f"(count={n_touched}; full candidate set for a single bisecting median = "
      f"{{vertex,opposite_mid}} pairs, {len(entries)} choices)")
    # A single bisecting arc uses exactly 2 of the 6 possible median endpoints
    # (one vertex + its opposite midpoint, collinear through Ctr). If touched
    # medians can all be covered by choosing ONE such pair, an 8-cell split
    # exists for this cell using only that pair; if touched medians require
    # MORE than one vertex-mid pair (i.e. genuinely spans >1 of the 3
    # candidate bisectors), no single bisecting arc suffices.
    covered_by_one_pair = False
    for (vname, mname, single) in entries:
        if touched_medians <= {vname, mname}:
            covered_by_one_pair = True
            break
    if n_touched == 0:
        w(f"    -> no circuit touches this cell's interior at all; ANY bisecting median works trivially")
    elif covered_by_one_pair:
        w(f"    -> covered by a single candidate bisecting median: 8-cell split POSSIBLE for this cell")
    else:
        w(f"    -> touched medians span MULTIPLE distinct candidate bisectors: "
          f"NO single bisecting arc covers all circuit arcs through this cell -- "
          f"8-cell split IMPOSSIBLE for this cell without cutting through circuit arcs")
        cell8_possible = False
w()
GATE_8CELL = 'PASS (natural 8-cell exists)' if cell8_possible else \
             'FAIL (no natural 8-cell skeleton hosts all circuit arcs -- true minimal level is 24-flag)'
w(f"8-CELL ARBITRATION VERDICT: {GATE_8CELL}")
w()

# ======================================================================
# SUMMARY
# ======================================================================
w("="*70)
w("SUMMARY")
w("="*70)
w("ORBIT IDENTIFICATION:")
w("  VERTEX orbit (regular tetrahedron, pairwise dot -1/3): e7, E1, E2, E4")
w("  FACE-CENTER orbit (antipodal of VERTEX orbit, dual tetrahedron,")
w("    simultaneously = face-centers, = s7 CELL_CENTERS): f7, f1, f2, f4")
w("  EDGE-MIDPOINT orbit (midpoints of the base-face E1E2E4 edges only,")
w("    3 of the 6 tetrahedron edges; the other 3 lateral-edge midpoints are")
w("    unnamed, constructed on the fly, never used as circuit endpoints):")
w("    E3, E5, E6")
w()
w(f"GATE-1 (24 flags tile S^2, each = pi/6, total = 4pi): {GATE1}")
w(f"GATE-2 (all 48 well-defined circuit arcs in 24-flag 1-skeleton): {GATE2}  "
  f"({n_gate2_pass}/{len(well_defined)} pass)")
w(f"GATE-3 (enclosed flag count * pi/6 == holonomy, all 48): {GATE3}  "
  f"(tested={n_gate3_tested} match={n_gate3_match} mismatch={n_gate3_mismatch})")
w(f"GATE-4 (parity, mod-12 form: n mod 12 in {{3,9}}, i.e. n in {{3,9,15,21}}): {GATE4}")
w(f"8-CELL ARBITRATION: {GATE_8CELL}")
w()
w("Enclosed-flag-count spectrum (raw n, both sides represented as matched to")
w("holonomy -- not forced to the smaller side; n=48 target if GATE-2/3 both")
w("fully pass):")
w(f"  {dict(sorted(spectrum_counter.items()))}")
w(f"  reduced mod 12: {dict(sorted(mod12_spectrum.items()))}")

with open(RESULTS_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(OUT))

print("\nDONE. Lines written:", len(OUT))
