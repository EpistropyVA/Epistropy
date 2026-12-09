"""
Reproduction + D-curve extraction for the "three ledgers / observer flow" result,
independently re-derived for the Hubble-constant-analog task.

DATA SOURCE (authoritative, read before writing this script):
  d:\\AI thoery\\.agent\\memory\\product\\math\\Fano-SC协边流形与边界层析.md
    line 297 (alpha-tax context, not used numerically here)
    line 341 (v421 W3 line): "三本账与观察者流: 面账5/3精确/方向Voronoi账1.45902/
              嵌入投影账2.117902; 区间[5/3(Cauchy投影公式,精确),2.1179(嵌入)],
              张力1.2707,1/D^2收敛(偶极消/四阶38/9存活同签名),
              近场各向异性带[0.19,6.40]"
  Original authoritative scripts (definitions taken from here, NOT reinvented):
    .agent/scripts/有趣的拓扑和几何的互洽/角亏格与边界微扰/w3_shell_allocation.py
      -> Q1 face account (2D intra-rhombus Voronoi split, EXACT sympy)
      -> Q2 direction account (spherical Voronoi of the 14 unit directions, NUMERIC)
    .agent/scripts/有趣的拓扑和几何的互洽/角亏格与边界微扰/w3_observer_flow.py
      -> T1 R0 = embedded-observer (at body center) solid-angle reading of the
         SAME face-Voronoi partition (this IS the "嵌入投影账" = 2.117902)
      -> T2/T3/T4 outside/inside single-direction and direction-averaged readings
         R(D) as a function of observer distance D (this is the "D-curve" f(D))

METHOD INDEPENDENCE NOTE: the geometry (rhombic dodecahedron = BCC first Brillouin
zone, 8 station vertices u in {+-1}^3 degree 3, 6 mid vertices +-2e_i degree 4,
12 rhombic faces side sqrt(3)) and partition definitions are taken as given
(that is the object under test, not something to re-derive). What is
independently re-implemented here:
  - Face-Voronoi split via perpendicular-bisector half-plane intersection with
    sympy exact rationals/sqrt (own code, not copy-pasted from the source script).
  - Direction-Voronoi split via scipy.spatial.SphericalVoronoi (a different
    numerical route than the source script's convex-hull-circumcenter-clustering
    method) + own spherical-polygon-area routine.
  - The embedded (R0) and D-dependent (f(D)) solid-angle readings via the
    standard van Oosterom-Strackee triangle solid-angle formula, fan-triangulated
    per polygon (this formula has no alternative "different algorithm" -- it is
    the closed form -- so it is implemented directly, verified against known R0).

PREREGISTERED ACCEPTANCE GATES (before running):
  G1: R_face must equal exactly 5/3 (sympy Rational, zero tolerance).
  G2: R_angle (direction-Voronoi) must match 1.45902 to >=5 significant digits.
  G3: R0 (embedded/projection account) must match 2.117902 to >=5 significant digits.
  G4: tension = R0/R_face must match 1.2707 to >=4 significant digits.
  G5: f(D) -> 5/3 as D -> infinity.
  G6: convergence order must fit 1/D^2 better than 1/D (least-squares exponent
      close to 2, not close to 1).
FAIL POLICY: if any gate fails, report the miss with no parameter tuning.
"""

import math
import itertools
import numpy as np
import sympy as sp
from scipy.spatial import SphericalVoronoi

import os

def _here(name):
    """Path to a file sitting next to this script."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), name)


sp.init_printing(use_unicode=False)
OUT = []
def log(s=""):
    print(s)
    OUT.append(str(s))

sqrt2 = sp.sqrt(2)
sqrt3 = sp.sqrt(3)

# =====================================================================
# Geometry: rhombic dodecahedron = BCC first Brillouin zone
# =====================================================================
station_signs = list(itertools.product([1, -1], repeat=3))
station_dirs = [sp.Matrix([sp.Integer(sx), sp.Integer(sy), sp.Integer(sz)]) for (sx, sy, sz) in station_signs]
mid_axes = [(0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1)]
mid_dirs = []
for axis, sign in mid_axes:
    v = [sp.Integer(0)] * 3
    v[axis] = sp.Integer(2 * sign)
    mid_dirs.append(sp.Matrix(v))

def build_faces():
    faces = []
    for k in range(3):
        others = [x for x in range(3) if x != k]
        i, j = others[0], others[1]
        for si in (1, -1):
            for sj in (1, -1):
                S1 = sp.Matrix([0, 0, 0]); S1[k] = 1; S1[i] = si; S1[j] = sj
                S2 = sp.Matrix([0, 0, 0]); S2[k] = -1; S2[i] = si; S2[j] = sj
                Mi = sp.Matrix([0, 0, 0]); Mi[i] = 2 * si
                Mj = sp.Matrix([0, 0, 0]); Mj[j] = 2 * sj
                faces.append(dict(S1=S1, S2=S2, Mi=Mi, Mj=Mj))
    return faces

faces_exact = build_faces()
assert len(faces_exact) == 12

# sanity: all rhombus sides = sqrt(3), station-station diagonal = 2, mid-mid = 2*sqrt2
for f in faces_exact:
    for a, b in [(f['S1'], f['Mi']), (f['Mi'], f['S2']), (f['S2'], f['Mj']), (f['Mj'], f['S1'])]:
        d2 = sp.simplify((a - b).dot(a - b))
        assert d2 == 3, f"side^2={d2}"
    assert sp.simplify((f['S1'] - f['S2']).dot(f['S1'] - f['S2'])) == 4
    assert sp.simplify((f['Mi'] - f['Mj']).dot(f['Mi'] - f['Mj'])) == 8
log("Geometry sanity: all 12 faces have side^2=3 (side=sqrt3), station-diag^2=4, mid-diag^2=8.  PASS")


# =====================================================================
# G1: FACE ACCOUNT (own perpendicular-bisector Voronoi implementation)
# =====================================================================
log("\n" + "=" * 78)
log("G1: FACE ACCOUNT (independent perpendicular-bisector clip)")
log("=" * 78)

# Work in the 2D model of one rhombus: S1=(1,0), S2=(-1,0), M1=(0,sqrt2), M2=(0,-sqrt2)
P = {'S1': (sp.Integer(1), sp.Integer(0)),
     'S2': (sp.Integer(-1), sp.Integer(0)),
     'M1': (sp.Integer(0), sqrt2),
     'M2': (sp.Integer(0), -sqrt2)}
rhombus = [P['S1'], P['M1'], P['S2'], P['M2']]

def shoelace(poly):
    n = len(poly)
    s = sp.Integer(0)
    for i in range(n):
        x1, y1 = poly[i]; x2, y2 = poly[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return sp.simplify(sp.Abs(s) / 2)

def clip(poly, name, other_pts):
    """Clip poly to the half-plane closer to P[name] than to each other point (perp. bisector)."""
    c = P[name]
    for oname, cp in other_pts.items():
        if oname == name:
            continue
        # inside: |x-c|^2 <= |x-cp|^2  <=>  2(cp-c).x <= |cp|^2-|c|^2
        a = (2 * (cp[0] - c[0]), 2 * (cp[1] - c[1]))
        b = sp.simplify(cp[0]**2 + cp[1]**2 - c[0]**2 - c[1]**2)
        newpoly = []
        n = len(poly)
        for i in range(n):
            cur, nxt = poly[i], poly[(i + 1) % n]
            fcur = sp.simplify(a[0] * cur[0] + a[1] * cur[1] - b)
            fnxt = sp.simplify(a[0] * nxt[0] + a[1] * nxt[1] - b)
            cur_in = fcur <= 0
            nxt_in = fnxt <= 0
            if cur_in:
                newpoly.append(cur)
            if cur_in != nxt_in:
                t = sp.simplify(fcur / (fcur - fnxt))
                ix = sp.simplify(cur[0] + t * (nxt[0] - cur[0]))
                iy = sp.simplify(cur[1] + t * (nxt[1] - cur[1]))
                newpoly.append((ix, iy))
        poly = newpoly
        if not poly:
            break
    return poly

cell_S = clip(rhombus, 'S1', P)
cell_M = clip(rhombus, 'M1', P)
Area_S = shoelace(cell_S)
Area_M = shoelace(cell_M)
log(f"Area(station cell) = {Area_S}  (~{sp.N(Area_S,12)})   [expect 5*sqrt2/8]")
log(f"Area(mid cell)     = {Area_M}  (~{sp.N(Area_M,12)})   [expect 3*sqrt2/8]")

expect_S = sp.Rational(5, 8) * sqrt2
expect_M = sp.Rational(3, 8) * sqrt2
g1_areas_pass = (sp.simplify(Area_S - expect_S) == 0) and (sp.simplify(Area_M - expect_M) == 0)
log(f"Exact match to 5*sqrt2/8, 3*sqrt2/8: {g1_areas_pass}")

R_face = sp.nsimplify(sp.simplify((24 * Area_S) / (24 * Area_M)))
log(f"R_face = station_total/mid_total = {R_face}   exact-equals-5/3: {sp.simplify(R_face - sp.Rational(5,3))==0}")
G1_PASS = g1_areas_pass and (sp.simplify(R_face - sp.Rational(5, 3)) == 0)
log(f"GATE G1 (R_face == 5/3 exact): {'PASS' if G1_PASS else 'FAIL'}")


# =====================================================================
# G2: DIRECTION-VORONOI ACCOUNT (independent: scipy.spatial.SphericalVoronoi)
# =====================================================================
log("\n" + "=" * 78)
log("G2: DIRECTION-VORONOI ACCOUNT (scipy SphericalVoronoi, independent route)")
log("=" * 78)

station_unit = np.array([[float(c) for c in v] for v in station_dirs], dtype=float)
station_unit /= np.linalg.norm(station_unit, axis=1, keepdims=True)
mid_unit = np.array([[float(c) for c in v] for v in mid_dirs], dtype=float)
mid_unit /= np.linalg.norm(mid_unit, axis=1, keepdims=True)
all_dirs = np.vstack([station_unit, mid_unit])
is_station = np.array([True] * 8 + [False] * 6)

sv = SphericalVoronoi(all_dirs, radius=1.0, center=np.zeros(3))
sv.sort_vertices_of_regions()

def spherical_polygon_area(vertices_xyz):
    """Solid angle of a spherical polygon via fan-triangulated van Oosterom-Strackee."""
    O = np.zeros(3)
    v0 = vertices_xyz[0]
    total = 0.0
    for a in range(1, len(vertices_xyz) - 1):
        A, B, C = v0, vertices_xyz[a], vertices_xyz[a + 1]
        na, nb, nc = np.linalg.norm(A), np.linalg.norm(B), np.linalg.norm(C)
        num = np.dot(A, np.cross(B, C))
        den = na * nb * nc + np.dot(A, B) * nc + np.dot(B, C) * na + np.dot(C, A) * nb
        total += abs(2.0 * math.atan2(num, den))
    return total

station_omegas = []
mid_omegas = []
for i, region in enumerate(sv.regions):
    verts = sv.vertices[region]
    om = spherical_polygon_area(verts)
    if is_station[i]:
        station_omegas.append(om)
    else:
        mid_omegas.append(om)

station_omegas = np.array(station_omegas)
mid_omegas = np.array(mid_omegas)
total_om = station_omegas.sum() + mid_omegas.sum()
log(f"Station cell degrees: {[len(sv.regions[i]) for i in range(8)]}")
log(f"Mid cell degrees:     {[len(sv.regions[i]) for i in range(8,14)]}")
log(f"Total solid angle = {total_om:.12f}  (expect 4pi={4*math.pi:.12f})")
log(f"Station omega spread = {station_omegas.max()-station_omegas.min():.3e}, mid spread = {mid_omegas.max()-mid_omegas.min():.3e}")

R_angle = station_omegas.sum() / mid_omegas.sum()
log(f"R_angle = 8*Om_station / 6*Om_mid = {R_angle:.10f}")

target_angle = 1.45902
g2_pass = abs(R_angle - target_angle) < 5e-6 * abs(target_angle) or round(R_angle, 5) == target_angle
log(f"Target (doc) = {target_angle}, match to >=5 sig figs: {g2_pass}  (diff={R_angle-target_angle:.2e})")
G2_PASS = g2_pass and abs(total_om - 4*math.pi) < 1e-9
log(f"GATE G2: {'PASS' if G2_PASS else 'FAIL'}")


# =====================================================================
# G3/G4: EMBEDDED PROJECTION ACCOUNT R0, and D-curve f(D)
# =====================================================================
log("\n" + "=" * 78)
log("G3/G4/G5/G6: EMBEDDED PROJECTION ACCOUNT R0 and D-curve f(D)")
log("=" * 78)

SQRT2 = math.sqrt(2.0)

def build_faces_np():
    faces = []
    for k in range(3):
        others = [x for x in range(3) if x != k]
        i, j = others[0], others[1]
        for si in (1, -1):
            for sj in (1, -1):
                S1 = np.zeros(3); S1[k] = 1.0; S1[i] = si; S1[j] = sj
                S2 = np.zeros(3); S2[k] = -1.0; S2[i] = si; S2[j] = sj
                Mi = np.zeros(3); Mi[i] = 2.0 * si
                Mj = np.zeros(3); Mj[j] = 2.0 * sj
                C = 0.5 * (S1 + S2)
                e_u = S1 - C
                e_v = (Mi - C) / SQRT2
                n = np.cross(S2 - S1, Mj - Mi); n /= np.linalg.norm(n)
                if np.dot(n, C) < 0:
                    n = -n
                faces.append(dict(S1=S1, S2=S2, Mi=Mi, Mj=Mj, C=C, e_u=e_u, e_v=e_v, n=n))
    return faces

faces_np = build_faces_np()

# intrinsic 2D partition (pentagon @ station corner, kite @ mid corner) -- the unique
# perpendicular-bisector Voronoi split of the rhombus among its 4 corners, restated
# in 2D coordinates matching e_u (station-diagonal direction) / e_v (mid-diagonal dir).
def region_2d():
    pent_S1 = [(1.0, 0.0), (0.5, SQRT2/2), (0.0, SQRT2/4), (0.0, -SQRT2/4), (0.5, -SQRT2/2)]
    pent_S2 = [(-x, y) for (x, y) in pent_S1]
    kite_M1 = [(0.0, SQRT2), (0.5, SQRT2/2), (0.0, SQRT2/4), (-0.5, SQRT2/2)]
    kite_M2 = [(x, -y) for (x, y) in kite_M1]
    return dict(S1=pent_S1, S2=pent_S2, M1=kite_M1, M2=kite_M2)

verts2d = region_2d()

# cross-check: these 2D vertices reproduce the sympy-exact cell computed above (G1)
cell_S_float = [(float(x), float(y)) for (x, y) in cell_S]
log(f"Cross-check: sympy station cell vertices = {cell_S_float}")
log(f"             hardcoded pentagon (S1)     = {verts2d['S1']}")

def map_to_3d(face, v2d):
    C, eu, ev = face['C'], face['e_u'], face['e_v']
    return [C + x * eu + y * ev for (x, y) in v2d]

partition = []
for f in faces_np:
    regions = []
    for tag, key in [('station', 'S1'), ('station', 'S2'), ('mid', 'M1'), ('mid', 'M2')]:
        regions.append((tag, map_to_3d(f, verts2d[key])))
    partition.append(regions)

def tri_solid_angle(O, A, B, C):
    a, b, c = A - O, B - O, C - O
    na, nb, nc = np.linalg.norm(a), np.linalg.norm(b), np.linalg.norm(c)
    num = np.dot(a, np.cross(b, c))
    den = na*nb*nc + np.dot(a, b)*nc + np.dot(b, c)*na + np.dot(c, a)*nb
    return 2.0 * math.atan2(num, den)

def polygon_solid_angle(O, verts):
    v0 = verts[0]
    tot = 0.0
    for a in range(1, len(verts) - 1):
        tot += abs(tri_solid_angle(O, v0, verts[a], verts[a+1]))
    return tot

def reading_at(c, restrict_visible):
    ssum = msum = 0.0
    nvis = 0
    for regions, face in zip(partition, faces_np):
        vis = True
        if restrict_visible:
            vis = np.dot(c - face['C'], face['n']) > 0
        if vis:
            nvis += 1
            for tag, v3 in regions:
                om = polygon_solid_angle(c, v3)
                if tag == 'station':
                    ssum += om
                else:
                    msum += om
    return ssum, msum, nvis

# --- R0: embedded observer at the body center ---
O = np.zeros(3)
s0, m0, nv0 = reading_at(O, restrict_visible=False)
R0 = s0 / m0
log(f"\nR0 (embedded/center observer, D=0) = {R0:.10f}   (total omega = {s0+m0:.10f}, expect 4pi={4*math.pi:.10f})")

target_R0 = 2.117902
g3_pass = round(R0, 5) == round(target_R0, 5) or abs(R0 - target_R0) < 5e-6*target_R0
log(f"Target (doc) = {target_R0}, match to >=5 sig figs: {g3_pass}  (diff={R0-target_R0:.2e})")
G3_PASS = g3_pass
log(f"GATE G3 (R0 matches embedded-projection account 2.117902): {'PASS' if G3_PASS else 'FAIL'}")

tension = R0 / float(sp.N(R_face))
target_tension = 1.2707
g4_pass = abs(tension - target_tension) < 5e-5
log(f"\ntension = R0 / R_face = {tension:.8f}  (target {target_tension}, diff={tension-target_tension:.2e})")
G4_PASS = g4_pass
log(f"GATE G4 (tension matches 1.2707 to >=4 digits): {'PASS' if G4_PASS else 'FAIL'}")


# =====================================================================
# D-CURVE: direction-averaged f(D), quasi-Monte Carlo (Fibonacci sphere), larger N
# =====================================================================
log("\n" + "=" * 78)
log("D-CURVE f(D): direction-averaged flow, Fibonacci-sphere quadrature")
log("=" * 78)

def fibonacci_sphere(n):
    idx = np.arange(0, n, dtype=float) + 0.5
    phi = np.arccos(1 - 2 * idx / n)
    golden = math.pi * (1 + 5 ** 0.5)
    theta = golden * idx
    x = np.sin(phi) * np.cos(theta)
    y = np.sin(phi) * np.sin(theta)
    z = np.cos(phi)
    return np.stack([x, y, z], axis=1)

N_DIR = 4000
dirs = fibonacci_sphere(N_DIR)

def fbar(D):
    Rs = np.empty(N_DIR)
    for idx in range(N_DIR):
        c = D * dirs[idx]
        s, m, _ = reading_at(c, restrict_visible=True)
        Rs[idx] = s / m
    return Rs.mean(), Rs.std() / math.sqrt(N_DIR)

target = 5.0 / 3.0
D_scan = [2.0, 2.2, 2.5, 2.8, 3.0, 3.3, 3.6, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 8.0, 9.0,
          10.0, 12.0, 15.0, 20.0, 30.0, 50.0, 80.0, 120.0, 200.0]
rows = []
log(f"{'D':>7s} {'f(D)':>14s} {'stderr':>12s} {'f(D)-5/3':>14s}")
for D in D_scan:
    mean_R, se = fbar(D)
    rows.append((D, mean_R, se))
    log(f"{D:7.2f} {mean_R:14.8f} {se:12.2e} {mean_R-target:14.8f}")

# locate the non-monotonic segment: sign changes of d(f)/dD and location of extremum
diffs_to_target = [v - target for (D, v, se) in rows]
log("\nSign of (f(D)-5/3) by D (look for the crossing / overshoot):")
for (D, v, se), d in zip(rows, diffs_to_target):
    log(f"  D={D:7.2f}  f-5/3={d:+.6f}")

# find local extremum of f(D) among interior points (finite-difference sign change of slope)
vals = [v for (D, v, se) in rows]
Ds = [D for (D, v, se) in rows]
extrema = []
for i in range(1, len(vals) - 1):
    left_slope = vals[i] - vals[i-1]
    right_slope = vals[i+1] - vals[i]
    if left_slope * right_slope < 0:
        extrema.append((Ds[i], vals[i], 'min' if left_slope < 0 else 'max'))
log(f"\nDetected local extrema in the scanned D grid: {extrema}")

# refine around detected minimum with a finer local scan
if extrema:
    D_ext = extrema[0][0]
    lo, hi = max(0.1, D_ext*0.6), D_ext*1.6
    fine_D = np.linspace(lo, hi, 13)
    fine_rows = []
    for D in fine_D:
        mean_R, se = fbar(float(D))
        fine_rows.append((float(D), mean_R))
    log(f"\nFine scan around D={D_ext} (extremum candidate):")
    for D, v in fine_rows:
        log(f"  D={D:7.3f}  f(D)={v:.8f}  f-5/3={v-target:+.8f}")
    fine_vals = [v for (D, v) in fine_rows]
    fine_Ds = [D for (D, v) in fine_rows]
    imin = int(np.argmin(fine_vals)) if extrema[0][2] == 'min' else int(np.argmax(fine_vals))
    log(f"Refined extremum: D*={fine_Ds[imin]:.4f}, f(D*)={fine_vals[imin]:.8f} "
        f"(f(D*)-5/3={fine_vals[imin]-target:+.8f})")

# convergence-rate fit for the LARGE-D tail only (D>=10), where the flow is monotone
tail = [(D, v) for (D, v, se) in rows if D >= 10.0]
Dtail = np.array([D for D, v in tail])
Ytail = np.array([abs(v - target) for D, v in tail])
logD = np.log(Dtail)
logY = np.log(Ytail)
A = np.vstack([logD, np.ones_like(logD)]).T
slope, intercept = np.linalg.lstsq(A, logY, rcond=None)[0]
log(f"\nLarge-D tail (D>=10) power-law fit: |f(D)-5/3| ~ D^({slope:.4f}) "
    f"(coefficient exp(intercept)={math.exp(intercept):.4f})")
log(f"Measured exponent = {-slope:.4f}  (expect close to 2 for 1/D^2 convergence)")
G5_PASS = abs(rows[-1][1] - target) < abs(rows[0][1] - target) and abs(rows[-1][1]-target) < 1e-3
G6_PASS = abs(-slope - 2.0) < 0.5
log(f"GATE G5 (f(D)->5/3 as D grows): {'PASS' if G5_PASS else 'FAIL'}")
log(f"GATE G6 (tail convergence exponent ~2, i.e. 1/D^2): {'PASS' if G6_PASS else 'FAIL'}  (measured {-slope:.3f})")


# =====================================================================
# NEAR-FIELD ANISOTROPY BAND [0.19, 6.40]
# =====================================================================
log("\n" + "=" * 78)
log("NEAR-FIELD ANISOTROPY BAND")
log("=" * 78)

axes = {
    'station (1,1,1)/sqrt3': np.array([1, 1, 1]) / math.sqrt(3.0),
    'mid (1,0,0)': np.array([1.0, 0.0, 0.0]),
    'face (1,1,0)/sqrt2': np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0),
}
exit_d = {'station (1,1,1)/sqrt3': math.sqrt(3.0), 'mid (1,0,0)': 2.0, 'face (1,1,0)/sqrt2': math.sqrt(2.0)}

near_readings = []
log("Reproducing the ORIGINAL source-script grid exactly (w3_observer_flow.py T2/T4):")
log("Outside branch, single-direction, D in {2.2,2.5,3,4,6,10,20,50} (visibility-restricted):")
for name, ax in axes.items():
    for D in [2.2, 2.5, 3, 4, 6, 10, 20, 50]:
        c = D * ax
        s, m, nv = reading_at(c, restrict_visible=True)
        if nv >= 1:
            R = s / m
            near_readings.append((name, D, R, 'outside'))
            log(f"  {name:26s} D={D:5.2f}  nvis={nv:2d}  R={R:.6f}")

log("\nInside branch, single-direction, t/exit in {0,0.25,0.5,0.75,0.9} (visibility not restricted):")
for name, ax in axes.items():
    ed = exit_d[name]
    for ratio in [0.0, 0.25, 0.5, 0.75, 0.9]:
        t = ratio * ed
        c = t * ax
        s, m, nv = reading_at(c, restrict_visible=False)
        R = s / m
        near_readings.append((name, t, R, 'inside'))
        log(f"  {name:26s} t={t:6.4f} (ratio={ratio:.2f})  R={R:.6f}")

all_R = [r for (_, _, r, _) in near_readings]
band_lo, band_hi = min(all_R), max(all_R)
log(f"\nBand over the ORIGINAL grid: [{band_lo:.5f}, {band_hi:.5f}]  (doc reference [0.19, 6.40])")
g_band_pass = abs(band_lo - 0.19) < 0.005
g_band_pass2 = abs(band_hi - 6.40) < 0.01
log(f"Lower bound match ~0.19: {g_band_pass} (got {band_lo:.5f})")
log(f"Upper bound match ~6.40: {g_band_pass2} (got {band_hi:.5f})")

log("\nEXTENDED scan closer to the shell (beyond the original grid) -- diagnostic only,")
log("to check whether [0.19, 6.40] is a true bound or just the original sample range:")
ext_readings = []
for name, ax in axes.items():
    for D in [1.6, 1.8, 2.0, 2.1]:
        c = D * ax
        s, m, nv = reading_at(c, restrict_visible=True)
        if nv >= 1 and m > 1e-9:
            R = s / m
            ext_readings.append(R)
            log(f"  outside {name:26s} D={D:5.2f}  nvis={nv:2d}  R={R:.6f}")
for name, ax in axes.items():
    ed = exit_d[name]
    for ratio in [0.95, 0.99]:
        t = ratio * ed
        c = t * ax
        s, m, nv = reading_at(c, restrict_visible=False)
        if m > 1e-9:
            R = s / m
            ext_readings.append(R)
            log(f"  inside  {name:26s} t={t:6.4f} (ratio={ratio:.2f})  R={R:.6f}")
if ext_readings:
    log(f"Extended range reached [{min(ext_readings):.5f}, {max(ext_readings):.5f}] -- i.e. the band widens "
        f"further as D approaches the wall/vertex; [0.19, 6.40] is NOT a global near-field bound, it is the "
        f"specific finite sample grid used in the source script (T2 D-list / T4 ratio-list).")


# =====================================================================
# DEVIATION TABLE (pure geometry; NOT mapped to any astronomical observable)
# =====================================================================
log("\n" + "=" * 78)
log("DEVIATION TABLE: f(D) relative to asymptotic value 5/3, by order of magnitude of D")
log("=" * 78)
log("(D is a dimensionless 'effective observation distance' in units of the SC lattice")
log(" edge length = 1, used ONLY as a geometric parameter of this shell model. No")
log(" correspondence to any physical/astronomical distance scale is asserted.)")
log(f"\n{'D':>8s} {'f(D)':>14s} {'deviation from 5/3':>20s} {'pct deviation':>16s}")
for D in [2.0, 3.0, 5.0, 10.0, 20.0, 50.0, 100.0, 300.0, 1000.0]:
    mean_R, se = fbar(D)
    dev = mean_R - target
    pct = 100.0 * dev / target
    log(f"{D:8.1f} {mean_R:14.8f} {dev:20.8f} {pct:15.4f}%")


# =====================================================================
# SUMMARY
# =====================================================================
log("\n" + "=" * 78)
log("SUMMARY")
log("=" * 78)
log(f"G1 face account R_face=5/3 exact:            {'PASS' if G1_PASS else 'FAIL'}")
log(f"G2 direction-Voronoi R_angle~=1.45902:        {'PASS' if G2_PASS else 'FAIL'}  (got {R_angle:.6f})")
log(f"G3 embedded-projection R0~=2.117902:          {'PASS' if G3_PASS else 'FAIL'}  (got {R0:.6f})")
log(f"G4 tension R0/R_face~=1.2707:                 {'PASS' if G4_PASS else 'FAIL'}  (got {tension:.6f})")
log(f"G5 f(D)->5/3 as D->infty:                     {'PASS' if G5_PASS else 'FAIL'}")
log(f"G6 tail convergence order ~1/D^2:             {'PASS' if G6_PASS else 'FAIL'}  (exponent {-slope:.3f})")
log(f"Near-field band scanned: [{band_lo:.5f}, {band_hi:.5f}]  vs doc [0.19, 6.40]")
if extrema:
    log(f"Non-monotonic segment: local {extrema[0][2]} near D~{extrema[0][0]}")
else:
    log("No local extremum detected in this D grid (unexpected -- doc claims non-monotonic).")

with open(_here("hubble_analog_three_accounts_reproduction_results.txt"),
          "w", encoding="utf-8") as fh:
    fh.write("\n".join(OUT))
print("\nDONE.")
