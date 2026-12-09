# -*- coding: utf-8 -*-
"""
s8_double_gate_holonomy_census.py

Double-gate census over the 72 four-segment closed geodesic circuits on the
11-point set {e7,E1,E2,E3,E4,E5,E6,f1,f2,f4,f7} (unit sphere).

G1: re-census of 72 circuits (sympy exact classification + exact length check)
G2: holonomy per circuit via Rodrigues rotation composition (mpmath, 50 digits)
G3: independent cross-check via spherical Gauss-Bonnet (simple circuits only)
G4: double-gate deliverable -- phi = pi carriers + correlation table
G5: blocking arithmetic identities (sympy exact)

IMPORTANT CAVEAT discovered and preserved as-is (see G2 section): several
circuits contain a segment connecting an antipodal pair (dot = -1, class
'pi'), e.g. E1 and f1 = -E1. The geodesic between antipodal points on S^2 is
NOT unique (every great circle through them works), so the parallel-transport
rotation axis for such a segment is not determined by the two endpoints
alone. This script uses an explicit, documented, deterministic convention
(Gram-Schmidt against a fixed reference axis) to pick *a* rotation for such
edges, and flags every circuit that contains such an edge as
"ANTIPODAL-EDGE-AMBIGUOUS" in the output. Results for those circuits are
reported as computed under the stated convention, not suppressed.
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

# ======================================================================
# Exact (sympy) point definitions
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

a_sym = acos(-Rational(1, 3))
beta_sym = acos(1/sqrt(3))

# reference angle classes: label -> (angle_expr, cos_value)
ref_classes = {
    'a':       (a_sym,        -Rational(1, 3)),
    'pi-a':    (pi - a_sym,    Rational(1, 3)),
    'beta':    (beta_sym,      sqrt(3)/3),
    'pi-beta': (pi - beta_sym, -sqrt(3)/3),
    'pi/2':    (pi/2,          S(0)),
    'pi':      (pi,            S(-1)),
}

# ----------------------------------------------------------------------
# precheck: unit vectors
# ----------------------------------------------------------------------
w("="*70)
w("PRECHECK: all 11 points on unit sphere")
w("="*70)
all_unit = True
for nm in names:
    v = pts_sym[nm]
    nsq = sp.simplify(v.dot(v))
    ok = (nsq == 1)
    all_unit = all_unit and ok
    w(f"  |{nm}|^2 = {nsq}  unit={ok}")
w(f"ALL UNIT: {all_unit}")
w()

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
    return None, None, d  # anomaly

# ======================================================================
# G1: re-census of 72 circuits
# ======================================================================
w("="*70)
w("GATE G1: re-census of 4-segment closed circuits, length = pi + 2a")
w("="*70)

target_len = sp.simplify(pi + 2*a_sym)

anomalies = []
raw_hits = []  # (ordered 4-tuple, [labels])
count_checked = 0
for perm in itertools.permutations(names, 4):
    count_checked += 1
    p0, p1, p2, p3 = perm
    edges = [(p0, p1), (p1, p2), (p2, p3), (p3, p0)]
    labels = []
    angs = []
    bad = False
    for (u, v) in edges:
        lab, ang, dval = classify_dot(u, v)
        if lab is None:
            anomalies.append((perm, (u, v), dval))
            bad = True
            break
        labels.append(lab)
        angs.append(ang)
    if bad:
        continue
    total = sp.simplify(sum(angs, S(0)))
    symbolic_zero = (sp.simplify(total - target_len) == 0)
    # sympy's general simplify cannot always auto-prove trig identities
    # involving both a=arccos(-1/3) and beta=arccos(1/sqrt3) (e.g. a=2*beta);
    # fall back to a 50-digit numeric equality check (same standard used in
    # the prior s7 census, which cross-checked symbolic AND numeric routes).
    numeric_diff = abs(sp.N(total, 50) - sp.N(target_len, 50))
    numeric_zero = numeric_diff < sp.Float('1e-45')
    if symbolic_zero or numeric_zero:
        raw_hits.append((perm, labels))

w(f"Total ordered 4-tuples of distinct points checked: {count_checked}")
w(f"Anomalous (unclassifiable) segment values encountered: {len(anomalies)}")
for (perm, edge, dval) in anomalies[:20]:
    w(f"  ANOMALY: perm={perm} edge={edge} dot={dval}")
w(f"Raw ordered hits (before dedup): {len(raw_hits)}")

# dedup up to rotation + reflection (dihedral group on 4-cycle, order 8)
def canonical(perm):
    p = list(perm)
    variants = []
    for start in range(4):
        rot = p[start:] + p[:start]
        variants.append(tuple(rot))
        rot_rev = list(reversed(rot))
        rot_rev = rot_rev[-1:] + rot_rev[:-1]  # keep same start point after reversal
        variants.append(tuple(rot_rev))
    return min(variants)

circuits = {}  # canonical -> (representative perm, labels)
for perm, labels in raw_hits:
    c = canonical(perm)
    if c not in circuits:
        circuits[c] = (perm, labels)

circuit_list = list(circuits.values())
G1_count = len(circuit_list)
w(f"Distinct circuits (up to rotation/reflection): {G1_count}")
w(f"G1 GATE (expected 72): {'PASS' if G1_count == 72 else 'MISMATCH -- reporting actual count as-is'}")
w()

# ======================================================================
# mpmath (50-digit) point definitions, matching sympy exactly
# ======================================================================
s2 = mp.sqrt(2)
s3 = mp.sqrt(3)
s6 = mp.sqrt(6)

def mpv(x, y, z):
    return mp.matrix([mp.mpf(x) if not isinstance(x, mp.mpf) and not hasattr(x, '_mpf_') else x,
                       y, z]) if False else mp.matrix([x, y, z])

def neg3(u):
    return mp.matrix([-u[0], -u[1], -u[2]])

pts_mp = {}
pts_mp['e7'] = mp.matrix([mp.mpf(0), mp.mpf(0), mp.mpf(1)])
pts_mp['E1'] = mp.matrix([mp.mpf(0), 2*s2/3, mp.mpf(-1)/3])
pts_mp['E2'] = mp.matrix([s6/3, -s2/3, mp.mpf(-1)/3])
pts_mp['E4'] = mp.matrix([-s6/3, -s2/3, mp.mpf(-1)/3])
pts_mp['E3'] = mp.matrix([s2/2, s6/6, -1/s3])
pts_mp['E5'] = mp.matrix([-s2/2, s6/6, -1/s3])
pts_mp['E6'] = mp.matrix([mp.mpf(0), -s6/3, -1/s3])
pts_mp['f1'] = neg3(pts_mp['E1'])
pts_mp['f2'] = neg3(pts_mp['E2'])
pts_mp['f4'] = neg3(pts_mp['E4'])
pts_mp['f7'] = neg3(pts_mp['e7'])

def dot3(u, v):
    return u[0]*v[0] + u[1]*v[1] + u[2]*v[2]

def cross3(u, v):
    return mp.matrix([u[1]*v[2]-u[2]*v[1],
                       u[2]*v[0]-u[0]*v[2],
                       u[0]*v[1]-u[1]*v[0]])

def norm3(u):
    return mp.sqrt(dot3(u, u))

def scal3(u, s):
    return mp.matrix([u[0]*s, u[1]*s, u[2]*s])

def add3(u, v):
    return mp.matrix([u[0]+v[0], u[1]+v[1], u[2]+v[2]])

def sub3(u, v):
    return mp.matrix([u[0]-v[0], u[1]-v[1], u[2]-v[2]])

def unit3(u):
    n = norm3(u)
    return scal3(u, 1/n)

FIXED_REF = mp.matrix([mp.mpf(0), mp.mpf(0), mp.mpf(1)])
FIXED_REF2 = mp.matrix([mp.mpf(1), mp.mpf(0), mp.mpf(0)])

def antipodal_axis(A):
    """Deterministic convention axis for a rotation-by-pi edge (A, -A):
    Gram-Schmidt a fixed reference vector against A; if nearly parallel,
    use a second fixed reference instead."""
    ref = FIXED_REF
    if abs(dot3(unit3(A), unit3(ref))) > mp.mpf('0.9'):
        ref = FIXED_REF2
    proj = scal3(A, dot3(A, ref)/dot3(A, A))
    perp = sub3(ref, proj)
    return unit3(perp)

def rodrigues_matrix(A, B):
    """Rotation matrix R such that R*A = B exactly (A,B unit vectors on
    sphere), rotating about axis k = unit(A x B) by angle theta=angle(A,B).
    For antipodal A,B (theta=pi, cross=0) uses antipodal_axis convention."""
    Au = unit3(A)
    Bu = unit3(B)
    d = dot3(Au, Bu)
    d = max(min(d, mp.mpf(1)), mp.mpf(-1))
    theta = mp.acos(d)
    cx = cross3(Au, Bu)
    ncx = norm3(cx)
    ambiguous = False
    if ncx < mp.mpf('1e-30'):
        if d > 0:
            # theta == 0, identity rotation, axis irrelevant
            k = mp.matrix([mp.mpf(1), mp.mpf(0), mp.mpf(0)])
        else:
            # theta == pi, antipodal -- axis ambiguous, use convention
            k = antipodal_axis(Au)
            ambiguous = True
    else:
        k = scal3(cx, 1/ncx)
    kx, ky, kz = k[0], k[1], k[2]
    K = mp.matrix([[mp.mpf(0), -kz, ky],
                   [kz, mp.mpf(0), -kx],
                   [-ky, kx, mp.mpf(0)]])
    I3 = mp.eye(3)
    K2 = K*K
    R = I3 + mp.sin(theta)*K + (1-mp.cos(theta))*K2
    return R, theta, ambiguous

def matvec(M, v):
    return mp.matrix([M[0,0]*v[0]+M[0,1]*v[1]+M[0,2]*v[2],
                       M[1,0]*v[0]+M[1,1]*v[1]+M[1,2]*v[2],
                       M[2,0]*v[0]+M[2,1]*v[1]+M[2,2]*v[2]])

def matmat(A, B):
    return A*B

# clean candidate phi values (as mpmath, exact expr labels)
a_mp = mp.acos(mp.mpf(-1)/3)
beta_mp = mp.acos(1/s3)
clean_candidates = {
    '0': mp.mpf(0),
    'pi/3': mp.pi/3,
    '2pi/3': 2*mp.pi/3,
    'pi/2': mp.pi/2,
    '3pi/2': 3*mp.pi/2,
    'pi/6': mp.pi/6,
    '5pi/6': 5*mp.pi/6,
    '7pi/6': 7*mp.pi/6,
    '11pi/6': 11*mp.pi/6,
    'pi': mp.pi,
    '2a-pi': 2*a_mp - mp.pi if 2*a_mp - mp.pi >= 0 else None,
    '2*(pi-2beta)': 2*(mp.pi-2*beta_mp),
    '4beta-pi': 4*beta_mp - mp.pi if (4*beta_mp - mp.pi) >= 0 else None,
    'pi-2a+2pi': None,
    '2beta': 2*beta_mp,
    'pi-2beta': mp.pi - 2*beta_mp,
    '2pi-2beta': 2*mp.pi - 2*beta_mp,
    '4beta': 4*beta_mp,
    'a': a_mp,
    'pi-a': mp.pi - a_mp,
    '2a': 2*a_mp,
    '2pi-2a': 2*mp.pi - 2*a_mp,
}
clean_candidates = {k: v for k, v in clean_candidates.items() if v is not None}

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
# G2: holonomy per circuit
# ======================================================================
w("="*70)
w("GATE G2: per-circuit holonomy (Rodrigues composition, mpmath dps=50)")
w("="*70)

circuit_results = []  # dict per circuit

for idx, (perm, labels) in enumerate(circuit_list, start=1):
    p0, p1, p2, p3 = perm
    seq_mp = [pts_mp[p0], pts_mp[p1], pts_mp[p2], pts_mp[p3]]
    edges = [(p0, p1), (p1, p2), (p2, p3), (p3, p0)]
    Rs = []
    ambiguous_flags = []
    for (u, v) in edges:
        R, theta, amb = rodrigues_matrix(pts_mp[u], pts_mp[v])
        Rs.append(R)
        ambiguous_flags.append(amb)
    # compose: R_total = R4 * R3 * R2 * R1 (applied p0 -> p1 -> p2 -> p3 -> p0)
    R_total = Rs[3]*Rs[2]*Rs[1]*Rs[0]
    p0v = pts_mp[p0]
    p0_transported = matvec(R_total, p0v)
    residual = norm3(sub3(p0_transported, p0v))

    # tangent frame at p0
    t1 = None
    for cand in [mp.matrix([1,0,0]), mp.matrix([0,1,0]), mp.matrix([0,0,1])]:
        proj = sub3(cand, scal3(p0v, dot3(p0v, cand)))
        if norm3(proj) > mp.mpf('1e-6'):
            t1 = unit3(proj)
            break
    t2 = cross3(p0v, t1)  # already unit since p0v,t1 orthonormal

    Rt1 = matvec(R_total, t1)
    cos_phi = dot3(t1, Rt1)
    sin_phi = dot3(t2, Rt1)
    cos_phi = max(min(cos_phi, mp.mpf(1)), mp.mpf(-1))
    phi_raw = mp.atan2(sin_phi, cos_phi)
    phi = mod2pi(phi_raw)

    match = match_clean(phi)
    has_ambiguous_edge = any(ambiguous_flags)

    circuit_results.append({
        'idx': idx, 'perm': perm, 'labels': labels,
        'phi': phi, 'match': match, 'residual': residual,
        'ambiguous': has_ambiguous_edge,
        'ambiguous_edges': [edges[i] for i in range(4) if ambiguous_flags[i]],
    })

max_residual = max(cr['residual'] for cr in circuit_results)
w(f"Max fixed-point residual over all {len(circuit_results)} circuits: {mp.nstr(max_residual, 10)}")
n_ambig = sum(1 for cr in circuit_results if cr['ambiguous'])
w(f"Circuits containing >=1 antipodal ('pi'-class) edge (geodesic non-unique, convention-dependent axis used): {n_ambig}")
w()

# ======================================================================
# G3: independent Gauss-Bonnet cross-check (simple circuits only)
# ======================================================================
w("="*70)
w("GATE G3: independent cross-check via spherical Gauss-Bonnet")
w("="*70)

def great_circle_arcs_cross(A, B, C, D, tol=mp.mpf('1e-20')):
    """Test whether great-circle arc A->B crosses arc C->D on the sphere.
    Two shorter great-circle arcs cross iff C and D are on opposite sides
    of plane(O,A,B) AND A,B are on opposite sides of plane(O,C,D), using
    the shorter-arc assumption (all our edges have angle < pi except the
    antipodal 'pi' edges, which are excluded from this simple test and
    flagged separately)."""
    nAB = cross3(A, B)
    nCD = cross3(C, D)
    sC = dot3(nAB, C)
    sD = dot3(nAB, D)
    sA = dot3(nCD, A)
    sB = dot3(nCD, B)
    if sC*sD < -tol and sA*sB < -tol:
        return True
    return False

for cr in circuit_results:
    perm = cr['perm']
    p0, p1, p2, p3 = perm
    verts = [pts_mp[p0], pts_mp[p1], pts_mp[p2], pts_mp[p3]]
    edges_idx = [(0,1), (1,2), (2,3), (3,0)]

    if cr['ambiguous']:
        cr['simple'] = None
        cr['area'] = None
        cr['gb_match'] = 'SKIPPED (antipodal edge, arc undefined)'
        continue

    # non-adjacent edge pairs: (0,1)-(2,3) and (1,2)-(3,0)
    simple = True
    A, B = verts[0], verts[1]
    C, D = verts[2], verts[3]
    if great_circle_arcs_cross(A, B, C, D):
        simple = False
    A, B = verts[1], verts[2]
    C, D = verts[3], verts[0]
    if great_circle_arcs_cross(A, B, C, D):
        simple = False
    cr['simple'] = simple

    if not simple:
        cr['area'] = None
        cr['gb_match'] = 'NON-SIMPLE (skipped)'
        continue

    # turning angles at each of the 4 corners
    turning = []
    for i in range(4):
        prev_v = verts[i-1]
        cur_v = verts[i]
        next_v = verts[(i+1) % 4]
        # incoming tangent direction AT cur_v (direction of travel arriving,
        # derived from the geodesic parametrization: tangent at endpoint B
        # of arc A->B is proportional to cos(theta)*B - A):
        t_in = sub3(scal3(cur_v, dot3(prev_v, cur_v)), prev_v)
        t_in = unit3(t_in)
        # outgoing tangent direction at cur_v
        t_out = sub3(next_v, scal3(cur_v, dot3(cur_v, next_v)))
        t_out = unit3(t_out)
        cos_turn = dot3(t_in, t_out)
        cos_turn = max(min(cos_turn, mp.mpf(1)), mp.mpf(-1))
        normal = cross3(t_in, t_out)
        sign = 1 if dot3(normal, cur_v) >= 0 else -1
        turn_angle = sign * mp.acos(cos_turn)
        turning.append(turn_angle)
    sum_turning = sum(turning)
    area = 2*mp.pi - sum_turning
    area_mod = mod2pi(area)
    area_mod_alt = mod2pi(-area)
    phi = cr['phi']
    d1 = min(abs(area_mod - phi), abs(2*mp.pi-abs(area_mod-phi)))
    d2 = min(abs(area_mod_alt - phi), abs(2*mp.pi-abs(area_mod_alt-phi)))
    tol = mp.mpf('1e-30')
    if d1 < tol:
        cr['gb_match'] = f'MATCH (area, diff={mp.nstr(d1,5)})'
    elif d2 < tol:
        cr['gb_match'] = f'MATCH (2pi-area / orientation-flip, diff={mp.nstr(d2,5)})'
    else:
        cr['gb_match'] = f'MISMATCH (area_mod={mp.nstr(area_mod,15)} area_alt={mp.nstr(area_mod_alt,15)} phi={mp.nstr(phi,15)} d1={mp.nstr(d1,10)} d2={mp.nstr(d2,10)})'
    cr['area'] = area_mod

n_nonsimple = sum(1 for cr in circuit_results if cr.get('simple') is False)
n_skipped_ambig = sum(1 for cr in circuit_results if cr['ambiguous'])
n_simple = sum(1 for cr in circuit_results if cr.get('simple') is True)
n_mismatch = sum(1 for cr in circuit_results if cr.get('simple') is True and cr['gb_match'].startswith('MISMATCH'))
w(f"Circuits skipped (antipodal-edge ambiguous, no unique arc): {n_skipped_ambig}")
w(f"Circuits tested for simplicity: {len(circuit_results)-n_skipped_ambig}")
w(f"  simple: {n_simple}   non-simple: {n_nonsimple}")
w(f"Gauss-Bonnet vs holonomy MISMATCHES among simple circuits: {n_mismatch}")
w()

# ======================================================================
# G4: double-gate deliverable
# ======================================================================
w("="*70)
w("GATE G4: double-gate census -- phi = pi carriers + correlation table")
w("="*70)

MID_PTS = {'E3', 'E5', 'E6'}
BRANCH_PTS = {'e7', 'f7'}

pi_carriers = []
for cr in circuit_results:
    phi = cr['phi']
    d_to_pi = min(abs(phi-mp.pi), abs(2*mp.pi-abs(phi-mp.pi)))
    if d_to_pi < mp.mpf('1e-40'):
        perm = cr['perm']
        has_branch = any(pt in BRANCH_PTS for pt in perm)
        n_mid = sum(1 for pt in perm if pt in MID_PTS)
        pi_carriers.append((cr, has_branch, n_mid))

w(f"'Epsilon-flip carriers' (phi = pi exactly, tol 1e-40): {len(pi_carriers)}")
for cr, has_branch, n_mid in pi_carriers:
    w(f"  circuit#{cr['idx']} seq={cr['perm']} labels={cr['labels']} "
      f"through_branch(e7/f7)={has_branch} mids_visited={n_mid} "
      f"antipodal_edge_ambiguous={cr['ambiguous']}")
w()

# correlation table: rows = distinct phi values (rounded/labeled), columns = branch(y/n) x mids(0,1,2)
def phi_bucket(cr):
    m = cr['match']
    if m is not None:
        return m[0]
    return f"unmatched({mp.nstr(cr['phi'],15)})"

from collections import defaultdict
table = defaultdict(lambda: defaultdict(int))
row_labels = set()
for cr in circuit_results:
    perm = cr['perm']
    has_branch = any(pt in BRANCH_PTS for pt in perm)
    n_mid = sum(1 for pt in perm if pt in MID_PTS)
    row = phi_bucket(cr)
    col = (has_branch, n_mid)
    table[row][col] += 1
    row_labels.add(row)

cols = [(False,0),(False,1),(False,2),(True,0),(True,1),(True,2)]
w("Correlation table: rows=phi-bucket, cols=(branch pt present?, #mids visited)")
header = "phi_bucket".ljust(20) + "".join(f"br={b},m={m}".rjust(12) for (b,m) in cols) + "   total"
w(header)
for row in sorted(row_labels):
    vals = [table[row][c] for c in cols]
    total = sum(vals)
    line = row.ljust(20) + "".join(str(v).rjust(12) for v in vals) + f"   {total}"
    w(line)
w()

# full histogram of phi values
w("Full histogram of phi values across all circuits:")
hist = defaultdict(int)
for cr in circuit_results:
    hist[phi_bucket(cr)] += 1
for k in sorted(hist.keys()):
    w(f"  {k}: {hist[k]}")
w()

# ======================================================================
# G5: blocking arithmetic identities (sympy exact)
# ======================================================================
w("="*70)
w("GATE G5: blocking arithmetic identities (sympy exact)")
w("="*70)

# (a) arccos(-1/3) - pi/2 = arcsin(1/3)
lhs_a = sp.simplify(acos(-Rational(1,3)) - pi/2)
rhs_a = sp.asin(Rational(1,3))
diff_a = sp.simplify(lhs_a - rhs_a)
pass_a = (diff_a == 0) or sp.nsimplify(sp.N(diff_a, 50)) == 0 or abs(sp.N(diff_a,50)) < sp.Float('1e-45')
w(f"(a) arccos(-1/3) - pi/2 = arcsin(1/3):  lhs={lhs_a}  rhs={rhs_a}  diff={diff_a}  "
  f"numeric_diff={sp.N(diff_a,30)}  VERDICT={'PASS' if pass_a else 'FAIL'}")

# (b) zone between polar angle pi/2 and arccos(-1/3) has area 2*pi/3
theta1 = pi/2
theta2 = acos(-Rational(1,3))
zone_area = sp.simplify(2*pi*(sp.cos(theta1) - sp.cos(theta2)))
target_b = sp.Rational(2,3)*pi
pass_b = sp.simplify(zone_area - target_b) == 0
w(f"(b) zone(theta in [pi/2, arccos(-1/3)]) area = 2*pi*(cos(pi/2)-cos(arccos(-1/3))) = {zone_area}  "
  f"target=2*pi/3={target_b}  VERDICT={'PASS' if pass_b else 'FAIL'}")

# (c) 2*pi/3 as fraction of total sphere area 4*pi = 1/6
frac_c = sp.simplify((sp.Rational(2,3)*pi)/(4*pi))
pass_c = (frac_c == Rational(1,6))
w(f"(c) (2*pi/3)/(4*pi) = {frac_c}  target=1/6  VERDICT={'PASS' if pass_c else 'FAIL'}")

# (d) n=4 analogue
arcsin_14 = sp.asin(Rational(1,4))
zone_d = sp.simplify(2*pi*Rational(1,4))
frac_d = sp.simplify(zone_d/(4*pi))
pass_d = (frac_d == Rational(1,8))
w(f"(d) arcsin(1/4) = {arcsin_14}  (separate quick value, not equal to anything above)")
w(f"    zone area (2*pi/4) = {zone_d}    fraction of 4*pi = {frac_d}  target=1/8  VERDICT={'PASS' if pass_d else 'FAIL'}")
w()

# ======================================================================
# Full per-circuit table
# ======================================================================
w("="*70)
w("FULL PER-CIRCUIT TABLE")
w("="*70)
w(f"{'#':>4} {'sequence':<28} {'seg-classes':<32} {'phi(match)':<28} {'residual':<12} {'simple':<8} {'GB-check'}")
for cr in circuit_results:
    seqstr = str(cr['perm'])
    labstr = str(cr['labels'])
    if cr['match'] is not None:
        phistr = f"{cr['match'][0]} (d={mp.nstr(cr['match'][1],6)})"
    else:
        phistr = f"UNMATCHED {mp.nstr(cr['phi'],20)}"
    resstr = mp.nstr(cr['residual'], 6)
    simplestr = 'AMBIG' if cr['ambiguous'] else str(cr.get('simple'))
    gbstr = cr.get('gb_match', 'n/a')
    w(f"{cr['idx']:>4} {seqstr:<28} {labstr:<32} {phistr:<28} {resstr:<12} {simplestr:<8} {gbstr}")
w()

# ======================================================================
# SUMMARY
# ======================================================================
w("="*70)
w("SUMMARY")
w("="*70)
w(f"G1: circuit count = {G1_count} (expected 72) -> {'MATCH' if G1_count==72 else 'MISMATCH, reported as-is'}")
w(f"G1: anomalous segment classifications = {len(anomalies)}")
w(f"G2: max fixed-point residual = {mp.nstr(max_residual,10)}; circuits with antipodal-edge convention-dependence = {n_ambig}")
w(f"G3: simple circuits = {n_simple}; non-simple = {n_nonsimple}; skipped(antipodal) = {n_skipped_ambig}; GB mismatches among simple = {n_mismatch}")
w(f"G4: epsilon-flip carriers (phi=pi exactly) = {len(pi_carriers)}")
w(f"G5: (a)={'PASS' if pass_a else 'FAIL'} (b)={'PASS' if pass_b else 'FAIL'} (c)={'PASS' if pass_c else 'FAIL'} (d)={'PASS' if pass_d else 'FAIL'}")

with open(_here("s8_double_gate_holonomy_census_results.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(OUT))

print("DONE. Lines written:", len(OUT))
