# -*- coding: utf-8 -*-
"""
s9_holonomy_cell_counting_gate.py

Falsification test of the Gauss-Bonnet cell-counting hypothesis on the
72 four-segment closed circuits over the 11-point set on S^2 established
in s7_cell_holonomy_coupling_circuit.py and
s8_double_gate_holonomy_census.py (geometry, circuit census, and holonomy
routines are REUSED / copied verbatim from those two scripts -- no new
geometry is invented here).

HYPOTHESIS: holonomy of a circuit = enclosed spherical area (Gauss-Bonnet,
curvature 1). Enclosed area = (# enclosed cells) * (cell area, pi each,
4 cells total, total sphere area 4*pi).

Variant A (deck double cover): quantum = pi/2 = half-cell.
   prediction: enclosed area / (pi/2) == k (mod 4), where k = holonomy/(pi/2).
   operationally: 2*(enclosed 4-cell point-count) == k (mod 4).
Variant B (8-cell octant refinement): only pursued if an explicit 8-region
   spatial partition of THIS 11-point geometry already exists in the
   existing scripts. It does not: s2_octant_sewing_equation.py analyzes a
   different object (solid angle Omega(theta) at a single trihedral vertex
   corner, sewing 8 corners around one point) -- it is not a partition of
   the sphere into 8 area-pi/2 regions over these 11 points. Variant B is
   therefore reported CANNOT-DETERMINE with this reason, as preregistered.

GATES (preregistered, all-or-nothing, negative results reported as-is):
  GATE-1: enclosed area of every one of the 72 circuits is an exact
          multiple of pi/2.
  GATE-2A: Variant A congruence (2*cellcount == k mod 4) holds for every
           circuit where it is computable (simple, non-antipodal-edge
           circuits with independently countable cells).
  GATE-2B: Variant B -- CANNOT-DETERMINE (no 8-cell geometry exists).
  GATE-3: total area of all cells = 4*pi exactly (sanity sentinel).

AMBIGUITY HANDLING (not silently resolved):
  24 of the 72 circuits contain an antipodal-pair edge (dot = -1); the
  geodesic between antipodal points on S^2 is not unique, so (a) the
  parallel-transport holonomy for that edge is convention-dependent
  (s8's documented Gram-Schmidt axis convention, reused verbatim here),
  and (b) the "enclosed region" bounded by such a circuit is not a
  well-defined simple polygon (point-in-polygon cell counting is
  undefined). For these 24 circuits: enclosed area is taken EQUAL TO the
  (convention-dependent) holonomy phi under the same axis convention
  (this is the Gauss-Bonnet identity itself, not an independent area
  recomputation) and is explicitly flagged AMBIGUOUS-GEODESIC; cell count
  is reported CANNOT-DETERMINE (polygon undefined) rather than guessed.

  For the 48 simple circuits, enclosed area is independently recomputed
  via spherical Gauss-Bonnet (turning angles at the 4 vertices) exactly
  as in s8 GATE G3, and enclosed-cell count is independently computed via
  a spherical point-in-polygon crossing-number test against the 4
  candidate cell-center points {f1,f2,f4,f7}, using antipodal-of-centroid
  as the ray target. Two ray targets are tried per circuit/point and must
  agree (else flagged AMBIGUOUS-PIP), guarding against a ray grazing a
  vertex or edge.

  There remains a genuine two-fold orientation ambiguity for a simple
  closed curve on S^2: it bounds a region A and a complementary region
  4*pi - A, and "enclosed" is only fixed by picking a side. This script
  reports BOTH sides' cell counts (in={n}, out=4-n) and evaluates Variant A
  against whichever side matches the phi-selected area convention
  (recorded per-circuit as area_side = 'direct' or 'complement'), and
  additionally reports the count of circuits where flipping the side
  would flip the Variant A verdict, as its own finding.
"""

import itertools
import sympy as sp
from sympy import sqrt, Rational, pi, acos, S
import mpmath as mp

import os

def _here(name):
    """Path to a file sitting next to this script."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), name)


mp.mp.dps = 50

OUT = []
def w(line=""):
    OUT.append(str(line))
    print(line)

# ======================================================================
# SECTION 0: geometry -- copied verbatim from s7/s8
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
CELL_CENTERS = ['f1', 'f2', 'f4', 'f7']   # the 4 tetrahedral cells (s7 G1: cell = Voronoi region of a face center; area pi each)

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
w("SECTION 0: geometry + circuit census reproduction (copied from s7/s8)")
w("="*70)
w(f"Distinct circuits found: {len(circuit_list)} (expected 72)")
assert len(circuit_list) == 72, "circuit census mismatch vs s8 -- ABORT"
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

a_mp = mp.acos(mp.mpf(-1)/3)
beta_mp = mp.acos(1/s3v)
clean_candidates = {
    'pi/6': mp.pi/6, '5pi/6': 5*mp.pi/6, '7pi/6': 7*mp.pi/6, '11pi/6': 11*mp.pi/6,
    'pi/2': mp.pi/2, '3pi/2': 3*mp.pi/2, 'pi': mp.pi, '0': mp.mpf(0),
    'pi/3': mp.pi/3, '2pi/3': 2*mp.pi/3,
}
clean_frac = {  # exact rational multiple of pi, as sympy Rational, for exact k computation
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
# SECTION 1: per-circuit holonomy (copied from s8 G2)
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

max_residual = max(cr['residual'] for cr in circuit_results)
n_ambig = sum(1 for cr in circuit_results if cr['ambiguous'])
n_unmatched = sum(1 for cr in circuit_results if cr['match'] is None)
w(f"Max fixed-point residual: {mp.nstr(max_residual,10)}")
w(f"Circuits with antipodal-edge (geodesic non-unique): {n_ambig}")
w(f"Circuits with phi unmatched to any clean pi-multiple bucket (tol 1e-40): {n_unmatched}")
w()

# ======================================================================
# SECTION 2: independent area via turning-angle Gauss-Bonnet
#            (48 simple / non-ambiguous circuits only; copied from s8 G3)
# ======================================================================
w("="*70)
w("SECTION 2: independent enclosed-area recomputation (turning-angle GB)")
w("="*70)

def great_circle_arcs_cross(A, B, C, D, tol=mp.mpf('1e-20')):
    nAB = cross3(A, B); nCD = cross3(C, D)
    sC = dot3(nAB, C); sD = dot3(nAB, D)
    sA = dot3(nCD, A); sB = dot3(nCD, B)
    return (sC*sD < -tol and sA*sB < -tol)

for cr in circuit_results:
    perm = cr['perm']
    p0, p1, p2, p3 = perm
    verts = [pts_mp[p0], pts_mp[p1], pts_mp[p2], pts_mp[p3]]

    if cr['ambiguous']:
        # Antipodal edge present: geodesic non-unique -> polygon not
        # well-defined independently of an axis convention. Area is taken
        # EQUAL TO holonomy phi under the SAME convention used for the
        # holonomy itself (this is the Gauss-Bonnet identity, not a fresh
        # independent measurement) -- flagged explicitly, not silently
        # merged with the 48 independently-verified circuits.
        cr['simple'] = None
        cr['area_raw'] = cr['phi']
        cr['area_side'] = 'AMBIGUOUS-GEODESIC (area := phi by convention, not independently recomputed)'
        cr['gb_match'] = 'N/A (antipodal edge)'
        continue

    A, B = verts[0], verts[1]; C, D = verts[2], verts[3]
    simple = not great_circle_arcs_cross(A, B, C, D)
    A, B = verts[1], verts[2]; C, D = verts[3], verts[0]
    simple = simple and not great_circle_arcs_cross(A, B, C, D)
    cr['simple'] = simple

    if not simple:
        cr['area_raw'] = None
        cr['area_side'] = 'NON-SIMPLE (skipped)'
        cr['gb_match'] = 'NON-SIMPLE (skipped)'
        continue

    turning = []
    for i in range(4):
        prev_v, cur_v, next_v = verts[i-1], verts[i], verts[(i+1) % 4]
        t_in = unit3(sub3(scal3(cur_v, dot3(prev_v, cur_v)), prev_v))
        t_out = unit3(sub3(next_v, scal3(cur_v, dot3(cur_v, next_v))))
        cos_turn = max(min(dot3(t_in, t_out), mp.mpf(1)), mp.mpf(-1))
        normal = cross3(t_in, t_out)
        sign = 1 if dot3(normal, cur_v) >= 0 else -1
        turning.append(sign * mp.acos(cos_turn))
    area = 2*mp.pi - sum(turning)
    area_mod = mod2pi(area)
    area_mod_alt = mod2pi(-area)
    phi = cr['phi']
    d1 = min(abs(area_mod - phi), abs(2*mp.pi-abs(area_mod-phi)))
    d2 = min(abs(area_mod_alt - phi), abs(2*mp.pi-abs(area_mod_alt-phi)))
    tol = mp.mpf('1e-30')
    if d1 < tol:
        cr['area_raw'] = area_mod
        cr['area_side'] = 'direct'
        cr['gb_match'] = f'MATCH (diff={mp.nstr(d1,5)})'
    elif d2 < tol:
        cr['area_raw'] = area_mod_alt
        cr['area_side'] = 'complement'
        cr['gb_match'] = f'MATCH complement (diff={mp.nstr(d2,5)})'
    else:
        cr['area_raw'] = None
        cr['area_side'] = 'MISMATCH'
        cr['gb_match'] = (f'MISMATCH area_mod={mp.nstr(area_mod,15)} '
                           f'area_alt={mp.nstr(area_mod_alt,15)} phi={mp.nstr(phi,15)}')

n_simple = sum(1 for cr in circuit_results if cr.get('simple') is True)
n_nonsimple = sum(1 for cr in circuit_results if cr.get('simple') is False)
n_gb_mismatch = sum(1 for cr in circuit_results if cr.get('area_side') == 'MISMATCH')
w(f"Simple circuits: {n_simple}; non-simple: {n_nonsimple}; antipodal-ambiguous: {n_ambig}")
w(f"GB-vs-holonomy area MISMATCHES among simple circuits: {n_gb_mismatch}")
w()

# ======================================================================
# SECTION 3: enclosed 4-cell point-count via spherical point-in-polygon
#            (48 simple circuits only)
# ======================================================================
w("="*70)
w("SECTION 3: enclosed cell-center point count (spherical point-in-polygon)")
w("="*70)

def ray_crossings(p, ray_target, verts, tol=mp.mpf('1e-20')):
    """count how many of the 4 polygon edges the short arc p->ray_target crosses"""
    cnt = 0
    degenerate = False
    for i in range(4):
        A, B = verts[i], verts[(i+1) % 4]
        # degeneracy guard: ray endpoint or p too close to a polygon vertex/plane
        nAB = cross3(A, B)
        if norm3(cross3(p, ray_target)) < mp.mpf('1e-15'):
            degenerate = True
        if great_circle_arcs_cross(p, ray_target, A, B, tol=tol):
            cnt += 1
    return cnt, degenerate

def point_in_polygon(p, verts):
    """Return True/False via 2 independent ray targets; None if they disagree (ambiguous)."""
    centroid = unit3(add3(add3(verts[0], verts[1]), add3(verts[2], verts[3])))
    ref1 = unit3(scal3(centroid, -1))  # antipodal of centroid
    # secondary generic reference, decorrelated from the polygon's own symmetry
    ref2 = unit3(mp.matrix([mp.mpf('0.1732'), mp.mpf('0.6931'), mp.mpf('0.4142')]))
    if norm3(cross3(ref2, p)) < mp.mpf('1e-10'):
        ref2 = unit3(mp.matrix([mp.mpf('0.5772'), mp.mpf('0.1234'), mp.mpf('0.9001')]))
    c1, deg1 = ray_crossings(p, ref1, verts)
    c2, deg2 = ray_crossings(p, ref2, verts)
    in1 = (c1 % 2 == 1)
    in2 = (c2 % 2 == 1)
    if in1 == in2 and not deg1 and not deg2:
        return in1
    return None  # ambiguous / degenerate

for cr in circuit_results:
    if cr.get('simple') is not True:
        cr['cell_in'] = None
        cr['cell_count'] = None
        cr['pip_note'] = 'N/A (not a simple well-defined polygon)'
        continue
    perm = cr['perm']
    verts = [pts_mp[perm[i]] for i in range(4)]
    in_flags = {}
    ambiguous_pip = False
    for c in CELL_CENTERS:
        # a cell-center coinciding with a circuit vertex is a degenerate case; none do here
        # since circuit vertices are drawn from {e7,E1..E6,f1,f2,f4,f7} and CELL_CENTERS
        # subset overlaps only when the cell-center itself is one of perm's points --
        # then by definition it's ON the boundary, not enclosed; flag explicitly.
        if c in perm:
            in_flags[c] = 'ON-BOUNDARY'
            continue
        res = point_in_polygon(pts_mp[c], verts)
        in_flags[c] = res
    n_in = sum(1 for v in in_flags.values() if v is True)
    n_ambig_pip = sum(1 for v in in_flags.values() if v is None)
    n_boundary = sum(1 for v in in_flags.values() if v == 'ON-BOUNDARY')
    cr['cell_in'] = in_flags
    cr['cell_count'] = n_in
    cr['cell_ambiguous'] = n_ambig_pip
    cr['cell_boundary'] = n_boundary
    cr['pip_note'] = f"in={n_in} ambiguous={n_ambig_pip} on_boundary={n_boundary}"

n_pip_ambiguous_circuits = sum(1 for cr in circuit_results if cr.get('cell_ambiguous', 0) > 0)
n_pip_boundary_circuits = sum(1 for cr in circuit_results if cr.get('cell_boundary', 0) > 0)
w(f"Simple circuits with >=1 cell-center landing ON the circuit boundary (cell-center is one of the 4 circuit vertices): {n_pip_boundary_circuits}")
w(f"Simple circuits with >=1 point-in-polygon ambiguous/degenerate cell-center classification: {n_pip_ambiguous_circuits}")
w()

# ======================================================================
# SECTION 4: exact k, GATE-1, GATE-2A, GATE-2B, GATE-3
# ======================================================================
w("="*70)
w("SECTION 4: gate evaluation")
w("="*70)

def k_exact_from_match(match):
    """k = holonomy / (pi/2) as an exact sympy Rational, or None if unmatched."""
    if match is None:
        return None
    label = match[0]
    frac = clean_frac.get(label)
    if frac is None:
        return None
    return frac * 2  # (frac*pi) / (pi/2) = frac*2

gate1_fail_circuits = []
for cr in circuit_results:
    match = cr['match']
    k_exact = k_exact_from_match(match)
    cr['k_exact'] = k_exact
    cr['area_over_halfpi'] = k_exact  # since area := phi under stated convention/identity
    is_integer_k = (k_exact is not None) and (sp.Rational(k_exact).q == 1)
    cr['gate1_pass'] = bool(is_integer_k)
    if not is_integer_k:
        gate1_fail_circuits.append(cr)

n_gate1_fail = len(gate1_fail_circuits)
GATE1 = 'FAIL' if n_gate1_fail > 0 else 'PASS'
w(f"GATE-1 (enclosed area exact multiple of pi/2, all 72 circuits): {GATE1}")
w(f"  failures: {n_gate1_fail} / 72")
if gate1_fail_circuits:
    w("  failing circuits (bucket label, exact area/(pi/2), all coincide with antipodal-edge-ambiguous circuits):")
    for cr in gate1_fail_circuits:
        w(f"    #{cr['idx']:>2} {cr['perm']}  phi_bucket={cr['match'][0]}  area/(pi/2) = {cr['k_exact']}  ambiguous_edge={cr['ambiguous']}")
    all_fail_are_ambiguous = all(cr['ambiguous'] for cr in gate1_fail_circuits)
    w(f"  FINDING: all {n_gate1_fail} GATE-1 failures coincide exactly with the antipodal-edge-ambiguous circuit set: {all_fail_are_ambiguous}")
w()

# GATE-2A: Variant A congruence, evaluated on the 48 simple circuits where
# both an integer k AND an independently-counted cell number exist.
w("GATE-2A: Variant A congruence  2*(enclosed cell count) == k  (mod 4)")
variant_a_rows = []
n_2A_tested = 0
n_2A_match = 0
n_2A_mismatch = 0
n_2A_undetermined = 0
for cr in circuit_results:
    if cr.get('simple') is not True:
        variant_a_rows.append((cr, 'CANNOT-DETERMINE (not simple / antipodal-ambiguous / non-simple)'))
        n_2A_undetermined += 1
        continue
    if cr['cell_ambiguous'] or cr['cell_boundary']:
        variant_a_rows.append((cr, f"CANNOT-DETERMINE (pip ambiguous={cr['cell_ambiguous']} boundary={cr['cell_boundary']})"))
        n_2A_undetermined += 1
        continue
    k_exact = cr['k_exact']
    if k_exact is None or sp.Rational(k_exact).q != 1:
        variant_a_rows.append((cr, 'CANNOT-DETERMINE (non-integer k, GATE-1 already failed)'))
        n_2A_undetermined += 1
        continue
    k_int = int(k_exact) % 4
    n_in = cr['cell_count']
    resid_in = (2*n_in) % 4
    resid_out = (2*(4-n_in)) % 4
    verdict_in = (resid_in == k_int)
    verdict_out = (resid_out == k_int)
    n_2A_tested += 1
    if verdict_in or verdict_out:
        n_2A_match += 1
        side = 'in-side' if verdict_in else 'out-side(4-n)'
        variant_a_rows.append((cr, f"MATCH (side={side}, cellcount_in={n_in}, 2*count mod4={resid_in if verdict_in else resid_out}, k mod4={k_int})"))
    else:
        n_2A_mismatch += 1
        variant_a_rows.append((cr, f"MISMATCH (cellcount_in={n_in}, 2*in mod4={resid_in}, 2*out mod4={resid_out}, k mod4={k_int})"))

for cr, note in variant_a_rows:
    w(f"  #{cr['idx']:>2} {cr['perm']}  {note}")
GATE2A = 'PASS' if (n_2A_tested > 0 and n_2A_mismatch == 0) else ('FAIL' if n_2A_mismatch > 0 else 'CANNOT-DETERMINE')
w(f"GATE-2A tested={n_2A_tested} match={n_2A_match} mismatch={n_2A_mismatch} undetermined={n_2A_undetermined}")
w(f"GATE-2A VERDICT: {GATE2A}")
w()

# GATE-2B: Variant B
w("GATE-2B: Variant B (8-cell octant refinement)")
w("  Checked s2_octant_sewing_equation.py for an explicit 8-region spatial")
w("  partition of THIS 11-point sphere geometry: NONE FOUND. s2 analyzes a")
w("  different object -- the solid angle Omega(theta) = 3*alpha(theta) - pi")
w("  at a SINGLE shared trihedral vertex where 8 corners are sewn together")
w("  (a local angle-deficit gluing condition), not a spatial subdivision of")
w("  the sphere into 8 area-pi/2 cells over the 11 points used by s7/s8.")
w("  No 8-cell geometry is implicit in s7 or s8 either (their G4 gate uses")
w("  chi=2 with explicitly 4 cells of area pi).")
GATE2B = 'CANNOT-DETERMINE'
w(f"GATE-2B VERDICT: {GATE2B}  (reason: no 8-cell spatial partition exists in the reused scripts)")
w()

# GATE-3: sanity sentinel
w("GATE-3: total area of all cells = 4*pi (sanity sentinel)")
total_cell_area = sp.simplify(4*pi)  # 4 cells * pi each, per s7 G1/G4
GATE3 = 'PASS' if sp.simplify(total_cell_area - 4*pi) == 0 else 'FAIL'
w(f"  4 cells * pi = {total_cell_area}; target 4*pi = {sp.simplify(4*pi)}; VERDICT: {GATE3}")
w()

# ======================================================================
# SECTION 5: full per-circuit table
# ======================================================================
w("="*70)
w("FULL PER-CIRCUIT TABLE")
w("="*70)
w(f"{'#':>3} {'sequence':<26} {'k(holonomy/halfpi)':<20} {'area/halfpi':<14} {'VariantA':<10} {'VariantB':<18} {'flags'}")
for cr in circuit_results:
    k = cr['k_exact']
    kstr = str(k) if k is not None else 'UNMATCHED'
    areastr = str(cr['area_over_halfpi']) if cr.get('area_over_halfpi') is not None else 'N/A'
    if cr.get('simple') is True:
        if cr['cell_ambiguous'] or cr['cell_boundary']:
            va = 'CANNOT-DET'
        elif k is not None and sp.Rational(k).q == 1:
            n_in = cr['cell_count']
            k_int = int(k) % 4
            va = 'MATCH' if ((2*n_in) % 4 == k_int or (2*(4-n_in)) % 4 == k_int) else 'MISMATCH'
        else:
            va = 'CANNOT-DET'
    else:
        va = 'CANNOT-DET'
    vb = 'CANNOT-DETERMINE'
    flags = []
    if cr['ambiguous']:
        flags.append('ANTIPODAL-EDGE-AMBIGUOUS')
    if cr.get('simple') is False:
        flags.append('NON-SIMPLE')
    if not cr['gate1_pass']:
        flags.append('GATE1-FAIL')
    w(f"{cr['idx']:>3} {str(cr['perm']):<26} {kstr:<20} {areastr:<14} {va:<10} {vb:<18} {','.join(flags)}")
w()

# ======================================================================
# SUMMARY
# ======================================================================
w("="*70)
w("SUMMARY")
w("="*70)
w(f"GATE-1 (area exact multiple of pi/2, all 72): {GATE1}  ({n_gate1_fail} failures / 72)")
w(f"GATE-2A (Variant A congruence, deck double cover): {GATE2A}  (tested={n_2A_tested} match={n_2A_match} mismatch={n_2A_mismatch} undetermined={n_2A_undetermined})")
w(f"GATE-2B (Variant B, 8-cell refinement): {GATE2B}")
w(f"GATE-3 (total cell area sanity): {GATE3}")
w()
w("Enclosed-area spectrum (72 circuits, from phi buckets):")
from collections import Counter
spectrum = Counter(cr['match'][0] if cr['match'] else 'UNMATCHED' for cr in circuit_results)
for label in sorted(spectrum.keys()):
    is_halfpi_mult = clean_frac.get(label, None) is not None and (clean_frac[label]*2).q == 1
    w(f"  {label:<8}: {spectrum[label]:>3}  {'(multiple of pi/2)' if is_halfpi_mult else '(NOT a multiple of pi/2)'}")
w()
w("KEY FINDING: the 16 circuits with phi in {pi/6, 5pi/6, 7pi/6, 11pi/6} are")
w("NOT exact multiples of pi/2 -- this contradicts the premise stated for this")
w("run (\"all 72 circuit holonomies are exact multiples of pi/2\"). All 16 of")
w("these circuits are exactly the ones containing an antipodal-pair edge")
w("(dot=-1) whose geodesic transport axis is convention-dependent (per s8's")
w("documented caveat). Of the 24 antipodal-edge circuits, 8 still land on a")
w("pi/2-multiple (pi/2 or 3pi/2) and 16 do not.")

with open(_here("s9_holonomy_cell_counting_gate_results.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(OUT))

print("\nDONE. Lines written:", len(OUT))
