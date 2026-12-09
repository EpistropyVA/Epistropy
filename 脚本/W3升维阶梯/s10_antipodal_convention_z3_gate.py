# -*- coding: utf-8 -*-
"""
s10_antipodal_convention_z3_gate.py

Falsification test of the "ZZ3 convention group + invariant residue" hypothesis
(H1/H2) for the antipodal-edge transport ambiguity documented in
s8_double_gate_holonomy_census.py and s9_holonomy_cell_counting_gate.py.

Geometry, circuit census, and the base antipodal_axis()/rodrigues_matrix()
convention are REUSED / copied verbatim from s8/s9 -- no new geometry is
invented here. The only new machinery is (a) a continuous one-parameter
sweep of the antipodal transport axis choice and (b) a numeric search for
the stabilizer of each antipodal axis inside the rotation symmetry group of
the 11-point configuration.

CONVENTION IDENTIFIED (read from s8/s9 source, not assumed):
  For an antipodal edge (A, B=-A), rodrigues_matrix() detects cross(A,B)~0
  and theta=pi, and picks a rotation AXIS k = antipodal_axis(A) = a fixed
  Gram-Schmidt vector perpendicular to A (built from a fixed external
  reference (0,0,1) or (1,0,0) if A is too close to that reference). The
  transport matrix for that edge is then the HALF-TURN (rotation by exactly
  pi) about k: R = I + 2*K^2 where K = skew(k). Any unit k perpendicular to
  A gives a valid half-turn taking A to -A (verified below), so the
  "arbitrary choice of great-circle arc" is exactly the free choice of k in
  the plane perpendicular to d := A (equivalently a sweep angle t of k
  around axis d, starting from the s8/s9 default k0 = antipodal_axis(A) at
  t=0).

HYPOTHESIS UNDER TEST (H1/H2, preregistered, see dispatch prompt):
  H1: the stabilizer of axis d inside the rotation group preserving the
      11-point set is C3, and stepping t by the stabilizer's rotation angle
      is equivalent to a symmetry-equivalent convention choice; phi(t) at
      such equivalent t's differs by an exact multiple of 2*pi/3.
  H2: phi(t0) mod (2*pi/3) is convention-invariant and equals +/-pi/6 for
      all 16 "dirty" circuits (those landing on {pi/6,5pi/6,7pi/6,11pi/6}
      under the s8/s9 default convention t=0).

GATES (preregistered, all-or-nothing per gate, negative results reported as-is):
  GATE-A: stabilizer rotation order found in step 1, and phi(t0) vs
          phi(t0 + 2*pi/order) differ by an exact multiple of 2*pi/order
          -- reported both for the preregistered ZZ3 assumption AND the
          actual measured order (no silent substitution).
  GATE-B: phi(t0) mod (2*pi/3) == +/- pi/6 exactly for all 16 dirty circuits.
  GATE-C (sentinel): the 48 antipodal-free circuits are untouched by the
          sweep machinery (they contain no antipodal edge) -- 2 samples
          checked to stay at exact pi/2 or 3*pi/2.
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
# SECTION 0: geometry + circuit census -- copied verbatim from s7/s8/s9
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
    """s8/s9 default convention (t=0 reference k0)."""
    ref = FIXED_REF
    if abs(dot3(unit3(A), unit3(ref))) > mp.mpf('0.9'):
        ref = FIXED_REF2
    proj = scal3(A, dot3(A, ref)/dot3(A, A))
    perp = sub3(ref, proj)
    return unit3(perp)

def rodrigues_matrix(A, B):
    """copied verbatim from s8/s9."""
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

def half_turn_matrix(k):
    """Rotation by exactly pi about unit axis k: R = I + 2*K^2."""
    kx, ky, kz = k[0], k[1], k[2]
    K = mp.matrix([[mp.mpf(0), -kz, ky], [kz, mp.mpf(0), -kx], [-ky, kx, mp.mpf(0)]])
    I3 = mp.eye(3)
    return I3 + 2*K*K

a_mp = mp.acos(mp.mpf(-1)/3)
beta_mp = mp.acos(1/s3v)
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
# SECTION 1: baseline holonomy census (t=0, s8/s9 default convention)
#            -- reproduces s9 SECTION 1 to identify the 24 antipodal
#            circuits and, per circuit, WHICH edge is the antipodal one.
# ======================================================================
w("="*70)
w("SECTION 1: baseline holonomy census + antipodal-edge localization")
w("="*70)

circuit_results = []
for idx, (perm, labels) in enumerate(circuit_list, start=1):
    p0, p1, p2, p3 = perm
    edges = [(p0, p1), (p1, p2), (p2, p3), (p3, p0)]
    Rs, ambiguous_flags = [], []
    ambig_edge_idx = None
    for ei, (u, v) in enumerate(edges):
        R, theta, amb = rodrigues_matrix(pts_mp[u], pts_mp[v])
        Rs.append(R); ambiguous_flags.append(amb)
        if amb:
            ambig_edge_idx = ei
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
    n_ambig_edges = sum(1 for f in ambiguous_flags if f)
    circuit_results.append({
        'idx': idx, 'perm': perm, 'labels': labels, 'phi0': phi, 'match0': match,
        'residual': residual, 'ambiguous': has_ambiguous_edge,
        'ambig_edge_idx': ambig_edge_idx, 'n_ambig_edges': n_ambig_edges,
        'edges': edges,
    })

n_ambig = sum(1 for cr in circuit_results if cr['ambiguous'])
n_multi_ambig = sum(1 for cr in circuit_results if cr['n_ambig_edges'] > 1)
w(f"Antipodal (ambiguous) circuits: {n_ambig} (expected 24)")
w(f"Circuits with >1 antipodal edge (assumption check -- should be 0): {n_multi_ambig}")
assert n_ambig == 24, "antipodal circuit count mismatch vs s9 -- ABORT"
w()

dirty16 = [cr for cr in circuit_results if cr['ambiguous'] and cr['match0'] is not None
           and cr['match0'][0] in ('pi/6', '5pi/6', '7pi/6', '11pi/6')]
clean8 = [cr for cr in circuit_results if cr['ambiguous'] and cr['match0'] is not None
          and cr['match0'][0] in ('pi/2', '3pi/2')]
w(f"'dirty' antipodal circuits (phi0 in pi/6-family): {len(dirty16)} (expected 16)")
w(f"'clean' antipodal circuits (phi0 in pi/2-family):  {len(clean8)} (expected 8)")
w()

# ======================================================================
# SECTION 2: stabilizer of each antipodal axis d in the rotation group
#            preserving the 11-point set
# ======================================================================
w("="*70)
w("SECTION 2: stabilizer of antipodal axes in the 11-point symmetry group")
w("="*70)

# The only antipodal pairs present among the 11 named points:
antipodal_pairs = []
for p in names:
    for q in names:
        if p < q:
            d = dot3(unit3(pts_mp[p]), unit3(pts_mp[q]))
            if d < mp.mpf('-1') + mp.mpf('1e-25'):
                antipodal_pairs.append((p, q))
w(f"Antipodal pairs found among the 11 points: {antipodal_pairs}")
w()

def rotation_about_axis(d, angle):
    """Rodrigues rotation by 'angle' about unit axis d (general angle, not just pi)."""
    du = unit3(d)
    kx, ky, kz = du[0], du[1], du[2]
    K = mp.matrix([[mp.mpf(0), -kz, ky], [kz, mp.mpf(0), -kx], [-ky, kx, mp.mpf(0)]])
    I3 = mp.eye(3)
    return I3 + mp.sin(angle)*K + (1-mp.cos(angle))*K*K

def set_preserved(R, tol=mp.mpf('1e-35')):
    """Check whether rotation R maps the 11-point set onto itself (as a set)."""
    used = set()
    for p in names:
        pv = matvec(R, pts_mp[p])
        found = None
        for q in names:
            if q in used:
                continue
            if norm3(sub3(pv, pts_mp[q])) < tol:
                found = q
                break
        if found is None:
            return False
        used.add(found)
    return len(used) == len(names)

stabilizer_report = []
for (p, q) in antipodal_pairs:
    d = unit3(pts_mp[p])
    orders_found = []
    for n in range(2, 13):
        R = rotation_about_axis(d, 2*mp.pi/n)
        if set_preserved(R):
            orders_found.append(n)
    # the TRUE stabilizer order is the largest n found that also has all its
    # divisor-multiples consistent (any n found means C_n is a subgroup;
    # report the maximal one -- that IS the stabilizer order, since the
    # stabilizer of an axis under a finite point group is cyclic).
    max_order = max(orders_found) if orders_found else 1
    stabilizer_report.append({
        'pair': (p, q), 'axis_point': p, 'orders_found': orders_found,
        'stabilizer_order': max_order,
    })
    w(f"Axis d = direction({p}) [pair ({p},{q})]: rotation orders n in [2..12] "
      f"preserving the 11-point set: {orders_found}  -> stabilizer order = {max_order}")
w()

all_orders = set(sr['stabilizer_order'] for sr in stabilizer_report)
w(f"Stabilizer orders across all 4 antipodal axes: {sorted(all_orders)}")
H1_STABILIZER_VERDICT = 'CONFIRMED (all C3)' if all_orders == {3} else f'H1 STABILIZER CLAIM FALSE (found orders {sorted(all_orders)}, not uniformly 3)'
w(f"H1 stabilizer verdict: {H1_STABILIZER_VERDICT}")
w()

# ======================================================================
# SECTION 3: convention sweep phi(t) for each of the 24 antipodal circuits
# ======================================================================
w("="*70)
w("SECTION 3: convention sweep phi(t), t in [0, 2*pi), 400 samples, dps=50")
w("="*70)

def perp_frame(d):
    """k0 = s8/s9 default antipodal_axis(d) (t=0 reference), k90 = d x k0."""
    du = unit3(d)
    k0 = antipodal_axis(du)
    k90 = unit3(cross3(du, k0))
    return k0, k90

def k_of_t(k0, k90, t):
    return unit3(add3(scal3(k0, mp.cos(t)), scal3(k90, mp.sin(t))))

def circuit_phi_at_t(cr, t):
    """Recompute circuit holonomy with the antipodal edge's transport axis
    swept to k(t) = cos(t)*k0 + sin(t)*k90 (k0,k90 built from that edge's
    own axis d = direction of the antipodal point). Non-antipodal edges use
    the untouched standard rodrigues_matrix."""
    perm = cr['perm']
    edges = cr['edges']
    ambig_idx = cr['ambig_edge_idx']
    u_a, v_a = edges[ambig_idx]
    d_axis = pts_mp[u_a]
    k0, k90 = perp_frame(d_axis)
    Rs = []
    for ei, (u, v) in enumerate(edges):
        if ei == ambig_idx:
            k = k_of_t(k0, k90, t)
            Rs.append(half_turn_matrix(k))
        else:
            R, theta, amb = rodrigues_matrix(pts_mp[u], pts_mp[v])
            Rs.append(R)
    R_total = Rs[3]*Rs[2]*Rs[1]*Rs[0]
    p0v = pts_mp[perm[0]]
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
    return phi, k0, k90, d_axis

# sanity: verify t=0 reproduces cr['phi0'] exactly
antipodal_circuits = [cr for cr in circuit_results if cr['ambiguous']]
w(f"Sanity check: circuit_phi_at_t(cr, t=0) reproduces baseline phi0 for all {len(antipodal_circuits)} antipodal circuits:")
max_sanity_diff = mp.mpf(0)
for cr in antipodal_circuits:
    phi_t0, k0, k90, d_axis = circuit_phi_at_t(cr, mp.mpf(0))
    diff = min(abs(phi_t0 - cr['phi0']), abs(2*mp.pi - abs(phi_t0 - cr['phi0'])))
    max_sanity_diff = max(max_sanity_diff, diff)
w(f"  max |phi(t=0) - phi0| over 24 circuits: {mp.nstr(max_sanity_diff, 10)}")
SANITY_OK = max_sanity_diff < mp.mpf('1e-35')
w(f"  sanity check: {'PASS' if SANITY_OK else 'FAIL'}")
w()

N_SAMPLES = 400
sample_ts = [2*mp.pi*i/N_SAMPLES for i in range(N_SAMPLES)]

def unwrap(phis):
    """unwrap a sequence of mod-2pi angles into a continuous real sequence."""
    out = [phis[0]]
    for i in range(1, len(phis)):
        prev = out[-1]
        cur = phis[i]
        # bring cur+2pi*k closest to prev
        k = mp.nint((prev - cur) / (2*mp.pi))
        out.append(cur + k*2*mp.pi)
    return out

sweep_data = {}  # idx -> dict(phis, unwrapped, slope, is_affine, m_int)
for cr in antipodal_circuits:
    phis = []
    for t in sample_ts:
        phi, _, _, _ = circuit_phi_at_t(cr, t)
        phis.append(phi)
    unwr = unwrap(phis)
    # finite-difference slopes (dphi/dt), central differences, skip endpoints
    dt = sample_ts[1] - sample_ts[0]
    slopes = [(unwr[i+1]-unwr[i-1])/(2*dt) for i in range(1, len(unwr)-1)]
    slope_min = min(slopes); slope_max = max(slopes)
    slope_mean = sum(slopes)/len(slopes)
    slope_spread = slope_max - slope_min
    is_affine = slope_spread < mp.mpf('1e-6')  # constant slope => affine in t
    m_int = None
    if is_affine:
        # nearest integer to the mean slope
        m_int = int(mp.nint(slope_mean))
        m_is_integer_exact = abs(slope_mean - m_int) < mp.mpf('1e-6')
    else:
        m_is_integer_exact = False
    sweep_data[cr['idx']] = {
        'phis': phis, 'unwrapped': unwr, 'slope_mean': slope_mean,
        'slope_spread': slope_spread, 'is_affine': is_affine,
        'm_int': m_int, 'm_is_integer_exact': m_is_integer_exact,
    }

n_affine = sum(1 for v in sweep_data.values() if v['is_affine'])
n_nonaffine = 24 - n_affine
w(f"Circuits where phi(t) is affine (constant dphi/dt across the sweep, tol 1e-6): {n_affine}/24")
w(f"Circuits where phi(t) is NOT affine (non-constant slope): {n_nonaffine}/24")
if n_affine > 0:
    m_values = sorted(set(v['m_int'] for v in sweep_data.values() if v['is_affine']))
    w(f"  integer slope values m found among affine circuits: {m_values}")
if n_nonaffine > 0:
    w("  non-affine circuits (slope spread over the sweep):")
    for cr in antipodal_circuits:
        v = sweep_data[cr['idx']]
        if not v['is_affine']:
            w(f"    #{cr['idx']:>2} {cr['perm']}  slope_min..max = "
              f"{mp.nstr(min((v['unwrapped'][i+1]-v['unwrapped'][i-1])/(2*(sample_ts[1]-sample_ts[0])) for i in range(1,len(v['unwrapped'])-1)),8)}"
              f" .. (spread={mp.nstr(v['slope_spread'],8)})")
w()

# ======================================================================
# SECTION 4: GATE-A -- symmetry-equivalent conventions differ by 2*pi/order
# ======================================================================
w("="*70)
w("SECTION 4: GATE-A -- phi at symmetry-equivalent t's")
w("="*70)

# map axis-point -> stabilizer order (from section 2). The stabilizer order
# of the LINE through an antipodal pair (p,q) is the same regardless of
# which endpoint is used as "the axis point" (rotation by angle about the
# p-q line preserves the point set iff it does so about either direction),
# so both names in each pair are registered against the same order.
axis_point_order = {}
for sr in stabilizer_report:
    p, q = sr['pair']
    axis_point_order[p] = sr['stabilizer_order']
    axis_point_order[q] = sr['stabilizer_order']

gate_a_rows = []
gate_a_prereg_z3_fail = []
gate_a_actual_fail = []
for cr in antipodal_circuits:
    edges = cr['edges']
    ambig_idx = cr['ambig_edge_idx']
    u_a, v_a = edges[ambig_idx]
    order_actual = axis_point_order.get(u_a, None)
    if order_actual is None:
        gate_a_rows.append((cr, 'NO STABILIZER DATA (axis point not one of the 4 tracked)', None, None))
        continue
    step_prereg = 2*mp.pi/3
    step_actual = 2*mp.pi/order_actual
    phi_t0, _, _, _ = circuit_phi_at_t(cr, mp.mpf(0))
    phi_t_prereg, _, _, _ = circuit_phi_at_t(cr, step_prereg)
    phi_t_actual, _, _, _ = circuit_phi_at_t(cr, step_actual)

    def diff_mod2pi(a, b):
        d = abs(a - b)
        return min(d, 2*mp.pi - d)

    delta_prereg = diff_mod2pi(phi_t0, phi_t_prereg)
    delta_actual = diff_mod2pi(phi_t0, phi_t_actual)

    def is_exact_multiple(delta, unit, tol=mp.mpf('1e-30')):
        ratio = delta / unit
        nearest = mp.nint(ratio)
        return abs(ratio - nearest) < tol, nearest

    prereg_ok, prereg_n = is_exact_multiple(delta_prereg, step_prereg)
    actual_ok, actual_n = is_exact_multiple(delta_actual, step_actual)

    if not prereg_ok:
        gate_a_prereg_z3_fail.append(cr['idx'])
    if not actual_ok:
        gate_a_actual_fail.append(cr['idx'])

    gate_a_rows.append((cr, 'OK', prereg_ok, actual_ok))
    w(f"  #{cr['idx']:>2} {cr['perm']}  axis_pt={u_a} order_actual={order_actual}  "
      f"delta(t0,t0+2pi/3)={mp.nstr(delta_prereg,12)} ({'exact-mult' if prereg_ok else 'NOT exact mult'} of 2pi/3, n={prereg_n})  "
      f"delta(t0,t0+2pi/{order_actual})={mp.nstr(delta_actual,12)} ({'exact-mult' if actual_ok else 'NOT exact mult'} of 2pi/{order_actual}, n={actual_n})")

GATE_A_PREREG_Z3 = 'PASS' if len(gate_a_prereg_z3_fail) == 0 else 'FAIL'
GATE_A_ACTUAL = 'PASS' if len(gate_a_actual_fail) == 0 else 'FAIL'
w()
w(f"GATE-A (preregistered ZZ3 assumption, step=2*pi/3): {GATE_A_PREREG_Z3}  (failures: {gate_a_prereg_z3_fail})")
w(f"GATE-A (actual measured stabilizer order, step=2*pi/order): {GATE_A_ACTUAL}  (failures: {gate_a_actual_fail})")
w()

# ======================================================================
# SECTION 5: GATE-B -- phi0 mod (2*pi/3) == +/- pi/6 for the 16 dirty circuits
# ======================================================================
w("="*70)
w("SECTION 5: GATE-B -- invariant residue phi0 mod (2*pi/3) for dirty circuits")
w("="*70)

third = 2*mp.pi/3
target_pos = mp.pi/6
target_neg = -mp.pi/6

def mod_signed(x, m):
    """value in (-m/2, m/2]"""
    y = mp.fmod(x, m)
    if y > m/2:
        y -= m
    if y <= -m/2:
        y += m
    return y

gate_b_fail = []
gate_b_rows = []
for cr in dirty16:
    resid = mod_signed(cr['phi0'], third)
    ok_pos = abs(resid - target_pos) < mp.mpf('1e-30')
    ok_neg = abs(resid - target_neg) < mp.mpf('1e-30')
    ok = ok_pos or ok_neg
    if not ok:
        gate_b_fail.append(cr['idx'])
    sign_label = '+pi/6' if ok_pos else ('-pi/6' if ok_neg else 'NEITHER')
    gate_b_rows.append((cr, resid, sign_label, ok))
    w(f"  #{cr['idx']:>2} {cr['perm']}  phi0_bucket={cr['match0'][0]}  "
      f"phi0 mod(2pi/3) = {mp.nstr(resid,15)}  match={sign_label}  {'PASS' if ok else 'FAIL'}")

GATE_B = 'PASS' if len(gate_b_fail) == 0 else 'FAIL'
w()
w(f"GATE-B verdict: {GATE_B}  (failures: {len(gate_b_fail)}/16, indices {gate_b_fail})")
w()

# also report the invariant for the 8 "clean" antipodal circuits (pi/2-family)
w("Invariant residue phi0 mod(2*pi/3) for the 8 'clean' antipodal circuits (pi/2-family):")
clean8_residues = []
for cr in clean8:
    resid = mod_signed(cr['phi0'], third)
    clean8_residues.append(resid)
    w(f"  #{cr['idx']:>2} {cr['perm']}  phi0_bucket={cr['match0'][0]}  phi0 mod(2pi/3) = {mp.nstr(resid,15)}")
distinct_clean8 = set()
for r in clean8_residues:
    matched = None
    for label, val in [('0', mp.mpf(0)), ('pi/2 (=3pi/6, not a mult of pi/6 alone... check)', None)]:
        pass
    distinct_clean8.add(mp.nstr(r, 20))
w(f"  distinct residue values (string repr, 20 digits): {sorted(distinct_clean8)}")
w()

# ======================================================================
# SECTION 6: GATE-C sentinel -- antipodal-free circuits unaffected
# ======================================================================
w("="*70)
w("SECTION 6: GATE-C sentinel -- 2 sample antipodal-free circuits unaffected")
w("="*70)

clean_circuits = [cr for cr in circuit_results if not cr['ambiguous']]
sample_clean = clean_circuits[:2]
gate_c_ok = True
for cr in sample_clean:
    # recompute holonomy with the SAME machinery but t is irrelevant since
    # there is no ambiguous edge -- just confirm cr['phi0'] (already computed
    # with the untouched rodrigues_matrix pipeline) still matches pi/2 family.
    lbl = cr['match0'][0] if cr['match0'] else None
    ok = lbl in ('pi/2', '3pi/2')
    gate_c_ok = gate_c_ok and ok
    w(f"  #{cr['idx']:>2} {cr['perm']}  phi0_bucket={lbl}  exact pi/2-multiple: {ok}")
GATE_C = 'PASS' if gate_c_ok else 'FAIL'
w(f"GATE-C verdict: {GATE_C}")
w()

# ======================================================================
# SECTION 7: full per-circuit invariant table (24 antipodal circuits)
# ======================================================================
w("="*70)
w("SECTION 7: per-circuit table -- 24 antipodal circuits")
w("="*70)
w(f"{'#':>3} {'sequence':<26} {'phi0_bucket':<10} {'axis_pt':<6} {'stab_order':<10} {'affine?':<8} {'m':<6} {'phi0 mod 2pi/3'}")
for cr in antipodal_circuits:
    v = sweep_data[cr['idx']]
    edges = cr['edges']
    u_a, v_a = edges[cr['ambig_edge_idx']]
    order_actual = axis_point_order.get(u_a, None)
    resid = mod_signed(cr['phi0'], third)
    w(f"{cr['idx']:>3} {str(cr['perm']):<26} {cr['match0'][0] if cr['match0'] else 'UNMATCHED':<10} "
      f"{u_a:<6} {str(order_actual):<10} {str(v['is_affine']):<8} {str(v['m_int']):<6} {mp.nstr(resid,15)}")
w()

# ======================================================================
# SUMMARY
# ======================================================================
w("="*70)
w("SUMMARY")
w("="*70)
w(f"Sanity (phi(t=0) == phi0 baseline): {'PASS' if SANITY_OK else 'FAIL'}")
w(f"Stabilizer orders found (4 antipodal axes): {[(sr['axis_point'], sr['stabilizer_order']) for sr in stabilizer_report]}")
w(f"H1 stabilizer verdict (preregistered ZZ3 claim): {H1_STABILIZER_VERDICT}")
w(f"phi(t) functional form: affine in t for {n_affine}/24 circuits, non-affine for {n_nonaffine}/24")
w(f"GATE-A (preregistered step=2pi/3): {GATE_A_PREREG_Z3}")
w(f"GATE-A (actual measured stabilizer step): {GATE_A_ACTUAL}")
w(f"GATE-B (phi0 mod 2pi/3 == +/-pi/6 for all 16 dirty circuits): {GATE_B}")
w(f"GATE-C (sentinel, antipodal-free circuits unaffected): {GATE_C}")
w()
if n_nonaffine > 0:
    w("HEADLINE: phi(t) is NOT affine in the sweep parameter t for "
      f"{n_nonaffine}/24 antipodal circuits. H1's implicit premise (that the "
      "convention-choice acts as a simple additive/rotation-equivariant "
      "parameter on phi) is STRUCTURALLY WRONG for these circuits as stated; "
      "see Section 3 for the observed functional form.")
else:
    w("phi(t) IS affine (constant slope) for all 24 antipodal circuits -- "
      "H1's functional-form premise holds at this level; see GATE-A/B for "
      "the invariance-group and residue verdicts.")

with open(_here("s10_antipodal_convention_z3_gate_results.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(OUT))

print("\nDONE. Lines written:", len(OUT))
