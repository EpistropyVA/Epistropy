"""
W3 shell allocation: split the rhombic-dodecahedron shell between the 8 "station"
vertices (BCC-8 coordination, u in {+-1}^3, degree 3) and the 6 "mid" vertices
(SC-6 coordination, m in {+-2}e_i, degree 4).

Q1: intra-face (2D) Euclidean Voronoi split of each rhombic face's area between
    its two station corners and two mid corners.
Q2: spherical Voronoi split of the full solid angle (4 pi) as seen from the
    common center, between the 8 station directions and 6 mid directions.
Q3: summary table + ratio comparison.

All exact quantities computed with sympy. Floats are display-only or explicitly
flagged NUMERIC.
"""

import sys
import itertools
import numpy as np
import sympy as sp
from scipy.spatial import ConvexHull

sp.init_printing(use_unicode=False)

OUT = []
def log(s=""):
    print(s)
    OUT.append(str(s))

sqrt2 = sp.sqrt(2)
sqrt3 = sp.sqrt(3)


# =====================================================================
# Q1: Face account (intra-face Euclidean Voronoi)
# =====================================================================
log("="*78)
log("Q1: FACE ACCOUNT (intra-face Euclidean Voronoi)")
log("="*78)

S1 = (sp.Integer(1), sp.Integer(0))
S2 = (sp.Integer(-1), sp.Integer(0))
M1 = (sp.Integer(0), sqrt2)
M2 = (sp.Integer(0), -sqrt2)

def dist(a, b):
    return sp.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2)

side_S1M1 = sp.simplify(dist(S1, M1))
side_M1S2 = sp.simplify(dist(M1, S2))
side_S2M2 = sp.simplify(dist(S2, M2))
side_M2S1 = sp.simplify(dist(M2, S1))
log(f"Side lengths: S1M1={side_S1M1}, M1S2={side_M1S2}, S2M2={side_S2M2}, M2S1={side_M2S1}")
side_gate_pass = all(sp.simplify(s - sqrt3) == 0 for s in [side_S1M1, side_M1S2, side_S2M2, side_M2S1])
log(f"All sides = sqrt(3): {side_gate_pass}")

def shoelace_area(poly):
    n = len(poly)
    s = sp.Integer(0)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i+1) % n]
        s += x1*y2 - x2*y1
    return sp.simplify(sp.Rational(1, 2) * sp.Abs(s))

rhombus_poly = [S1, M1, S2, M2]
rhombus_area = shoelace_area(rhombus_poly)
log(f"Rhombus area (shoelace, S1-M1-S2-M2 order) = {sp.simplify(rhombus_area)}  (expected 2*sqrt(2))")

# ---- Voronoi clip of rhombus among its 4 corners (Sutherland-Hodgman, exact) ----
corners = {"S1": S1, "S2": S2, "M1": M1, "M2": M2}

def sign_concrete(expr):
    expr = sp.nsimplify(sp.simplify(expr))
    if expr.is_zero:
        return 0
    if expr.is_positive:
        return 1
    if expr.is_negative:
        return -1
    # fallback numeric
    val = sp.N(expr, 50)
    if abs(val) < sp.Float(10)**-30:
        return 0
    return 1 if val > 0 else -1

def clip_half_plane(poly, a, b):
    """Keep points x with a.x <= b (a=(ax,ay), b scalar). Exact sympy."""
    if not poly:
        return []
    n = len(poly)
    out = []
    for i in range(n):
        cur = poly[i]
        nxt = poly[(i+1) % n]
        cur_val = sp.simplify(a[0]*cur[0] + a[1]*cur[1] - b)
        nxt_val = sp.simplify(a[0]*nxt[0] + a[1]*nxt[1] - b)
        cur_in = sign_concrete(cur_val) <= 0
        nxt_in = sign_concrete(nxt_val) <= 0
        if cur_in and nxt_in:
            out.append(nxt)
        elif cur_in and not nxt_in:
            denom = a[0]*(nxt[0]-cur[0]) + a[1]*(nxt[1]-cur[1])
            t = sp.simplify(-cur_val / denom)
            ix = sp.simplify(cur[0] + t*(nxt[0]-cur[0]))
            iy = sp.simplify(cur[1] + t*(nxt[1]-cur[1]))
            out.append((ix, iy))
        elif (not cur_in) and nxt_in:
            denom = a[0]*(nxt[0]-cur[0]) + a[1]*(nxt[1]-cur[1])
            t = sp.simplify(-cur_val / denom)
            ix = sp.simplify(cur[0] + t*(nxt[0]-cur[0]))
            iy = sp.simplify(cur[1] + t*(nxt[1]-cur[1]))
            out.append((ix, iy))
            out.append(nxt)
        # else: neither in -> add nothing
    return out

def voronoi_cell(poly, corners, name):
    c = corners[name]
    cell = list(poly)
    for other_name, cprime in corners.items():
        if other_name == name:
            continue
        # keep points with |x-c|^2 <= |x-cprime|^2
        # -2 c.x + |c|^2 <= -2 cprime.x + |cprime|^2
        # 2(cprime - c).x <= |cprime|^2 - |c|^2
        a = (2*(cprime[0]-c[0]), 2*(cprime[1]-c[1]))
        b = sp.simplify(cprime[0]**2 + cprime[1]**2 - c[0]**2 - c[1]**2)
        cell = clip_half_plane(cell, a, b)
        if not cell:
            break
    return cell

cells = {}
areas = {}
for name in corners:
    cell = voronoi_cell(rhombus_poly, corners, name)
    cell = [(sp.simplify(x), sp.simplify(y)) for (x, y) in cell]
    cells[name] = cell
    areas[name] = shoelace_area(cell) if len(cell) >= 3 else sp.Integer(0)
    log(f"Cell[{name}]: vertices = {cell}")
    log(f"  Area[{name}] = {areas[name]}  (~{sp.N(areas[name],12)})")

Area_S = sp.simplify(areas["S1"])
Area_S2chk = sp.simplify(areas["S2"])
Area_M = sp.simplify(areas["M1"])
Area_M2chk = sp.simplify(areas["M2"])
log(f"\nArea(S1) = {Area_S}, Area(S2) = {Area_S2chk}  equal: {sp.simplify(Area_S-Area_S2chk)==0}")
log(f"Area(M1) = {Area_M}, Area(M2) = {Area_M2chk}  equal: {sp.simplify(Area_M-Area_M2chk)==0}")

sum_check = sp.simplify(2*Area_S + 2*Area_M - 2*sqrt2)
gate1_pass = (sum_check == 0) and sign_concrete(Area_S) > 0 and sign_concrete(Area_M) > 0
log(f"\nGate check: 2*Area(S)+2*Area(M) - 2*sqrt(2) = {sum_check}")
log(f"Area(S) > 0: {sign_concrete(Area_S) > 0}, Area(M) > 0: {sign_concrete(Area_M) > 0}")
log(f"GATE Q1a: {'PASS' if gate1_pass else 'FAIL — ' + str(sum_check)}")

# Totals over the whole shell: 12 rhombi, each contributes 2 S-corner regions + 2 M-corner regions
station_total = sp.simplify(12*2*Area_S)
mid_total = sp.simplify(12*2*Area_M)
total_shell_face = sp.simplify(station_total + mid_total)
expected_total = sp.simplify(24*sqrt2)
log(f"\nStation-class total area = 24*Area(S) = {station_total}  (~{sp.N(station_total,12)})")
log(f"Mid-class total area     = 24*Area(M) = {mid_total}  (~{sp.N(mid_total,12)})")
log(f"Sum = {total_shell_face}  vs total surface 24*sqrt(2) = {expected_total}  match: {sp.simplify(total_shell_face-expected_total)==0}")

R_face = sp.simplify(station_total / mid_total)
log(f"\nR_face = station_total / mid_total = {R_face}  = {sp.nsimplify(R_face)}  (~{sp.N(R_face,12)})")

per_station = sp.simplify(station_total/8)
per_mid = sp.simplify(mid_total/6)
log(f"Per-vertex share: station_total/8 = {per_station} (~{sp.N(per_station,12)}), mid_total/6 = {per_mid} (~{sp.N(per_mid,12)})")

gate_q1_final = gate1_pass and (sp.simplify(total_shell_face-expected_total)==0)
log(f"\nGATE Q1: {'PASS' if gate_q1_final else 'FAIL'}")


# =====================================================================
# Q2: Angle account (spherical Voronoi from the observation origin)
# =====================================================================
log("\n" + "="*78)
log("Q2: ANGLE ACCOUNT (spherical Voronoi from origin)")
log("="*78)

# --- exact unit direction vectors ---
station_signs = list(itertools.product([1, -1], repeat=3))
station_dirs_exact = [sp.Matrix([sp.Integer(sx), sp.Integer(sy), sp.Integer(sz)])/sqrt3
                      for (sx, sy, sz) in station_signs]
mid_axes = [(0,1),(0,-1),(1,1),(1,-1),(2,1),(2,-1)]
mid_dirs_exact = []
for axis, sign in mid_axes:
    v = [sp.Integer(0), sp.Integer(0), sp.Integer(0)]
    v[axis] = sp.Integer(sign)
    mid_dirs_exact.append(sp.Matrix(v))

all_dirs_exact = station_dirs_exact + mid_dirs_exact  # 14 points, index 0..7 stations, 8..13 mids
labels = [f"S{i}" for i in range(8)] + [f"M{i}" for i in range(6)]
is_station = [True]*8 + [False]*6

all_dirs_float = np.array([[float(c) for c in v] for v in all_dirs_exact])

log(f"14 exact unit directions defined (8 stations + 6 mids).")
for i, v in enumerate(all_dirs_exact):
    nrm = sp.simplify(v.dot(v))
    assert nrm == 1, f"not unit: {labels[i]} norm^2={nrm}"
log("All 14 direction vectors verified |v|^2 = 1 exactly.")

# --- 3D convex hull of the 14 unit vectors -> spherical Delaunay triangulation ---
hull = ConvexHull(all_dirs_float)
simplices = hull.simplices
log(f"\nConvexHull produced {len(simplices)} triangular facets (expect 24 for V=14 spherical triangulation).")

# For each triangle, compute exact circumcenter direction p with p.a=p.b=p.c, |p|=1,
# via p ∝ (a-b) x (b-c), sign chosen so p.(a+b+c) > 0.
def exact_circumcenter(a, b, c):
    d1 = a - b
    d2 = b - c
    cross = sp.Matrix([
        d1[1]*d2[2] - d1[2]*d2[1],
        d1[2]*d2[0] - d1[0]*d2[2],
        d1[0]*d2[1] - d1[1]*d2[0],
    ])
    cross = sp.simplify(cross)
    nrm2 = sp.simplify((cross.T*cross)[0,0])
    if nrm2 == 0:
        return None
    p = cross / sp.sqrt(nrm2)
    p = sp.simplify(p)
    centroid_dot = sp.simplify((p.T*(a+b+c))[0,0])
    if sign_concrete(centroid_dot) < 0:
        p = -p
    return sp.simplify(p)

circumcenters_exact = []
circumcenters_float = []
tri_labels = []
for tri in simplices:
    i, j, k = tri
    a, b, c = all_dirs_exact[i], all_dirs_exact[j], all_dirs_exact[k]
    p = exact_circumcenter(a, b, c)
    circumcenters_exact.append(p)
    circumcenters_float.append(np.array([float(x) for x in p]))
    tri_labels.append(tuple(sorted((labels[i], labels[j], labels[k]))))

circumcenters_float = np.array(circumcenters_float)

# --- cluster near-identical circumcenters (handles cocircular-quadruple degeneracy) ---
TOL = 1e-6
cluster_of = [-1]*len(simplices)
cluster_reps = []  # list of (float_vec, exact_vec, [triangle indices])
for t in range(len(simplices)):
    v = circumcenters_float[t]
    found = -1
    for ci, (cv, _, _) in enumerate(cluster_reps):
        if np.linalg.norm(v - cv) < TOL:
            found = ci
            break
    if found == -1:
        cluster_reps.append([v, circumcenters_exact[t], [t]])
        cluster_of[t] = len(cluster_reps) - 1
    else:
        cluster_reps[found][2].append(t)
        cluster_of[t] = found

log(f"Distinct Voronoi-vertex clusters found: {len(cluster_reps)} (from {len(simplices)} hull triangles).")
deg_count = {}
for cv, ce, tris in cluster_reps:
    d = len(tris)
    deg_count[d] = deg_count.get(d, 0) + 1
log(f"Cluster multiplicities (how many qhull triangles merge per true Voronoi vertex): {deg_count}")

# --- build, for every generator point, its ordered ring of Voronoi-vertex clusters ---
point_to_clusters = {i: set() for i in range(14)}
for t, tri in enumerate(simplices):
    cid = cluster_of[t]
    for idx in tri:
        point_to_clusters[idx].add(cid)

def order_ring(center_vec, cluster_ids):
    center = center_vec / np.linalg.norm(center_vec)
    # build local tangent basis
    tmp = np.array([1.0,0,0]) if abs(center[0]) < 0.9 else np.array([0,1.0,0])
    e1 = tmp - np.dot(tmp, center)*center
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(center, e1)
    angs = []
    for cid in cluster_ids:
        v = cluster_reps[cid][0]
        vp = v - np.dot(v, center)*center
        ang = np.arctan2(np.dot(vp, e2), np.dot(vp, e1))
        angs.append((ang, cid))
    angs.sort()
    return [cid for (_, cid) in angs]

cell_rings = {}
degrees = {}
for i in range(14):
    cids = list(point_to_clusters[i])
    ring = order_ring(all_dirs_float[i], cids)
    cell_rings[i] = ring
    degrees[i] = len(ring)

station_degs = set(degrees[i] for i in range(8))
mid_degs = set(degrees[i] for i in range(8, 14))
log(f"Station cell degrees (should be single value across all 8): {station_degs}")
log(f"Mid cell degrees (should be single value across all 6): {mid_degs}")
symmetry_ok = (len(station_degs) == 1) and (len(mid_degs) == 1)
log(f"Symmetry check (uniform degree within each class): {symmetry_ok}")

# --- spherical excess / solid angle for a spherical polygon given ordered unit-vector vertices ---
def spherical_excess_solid_angle(vertex_exact_list):
    """vertex_exact_list: ordered list of exact unit vectors (sympy Matrix). Returns
    (exact_expr, numeric_50digit) for the solid angle via sum(interior angles) - (n-2)*pi."""
    n = len(vertex_exact_list)
    interior_angle_exprs = []
    interior_angle_numeric = []
    for idx in range(n):
        vprev = vertex_exact_list[(idx-1) % n]
        vcur = vertex_exact_list[idx]
        vnext = vertex_exact_list[(idx+1) % n]
        # side lengths (angles) of the small spherical triangle vprev,vcur,vnext
        cos_a = sp.simplify((vprev.T*vnext)[0,0])   # opposite side (prev-next)
        cos_b = sp.simplify((vcur.T*vnext)[0,0])    # side cur-next
        cos_c = sp.simplify((vcur.T*vprev)[0,0])    # side cur-prev
        a_ang = sp.acos(cos_a)
        b_ang = sp.acos(cos_b)
        c_ang = sp.acos(cos_c)
        a_n = sp.N(a_ang, 50)
        b_n = sp.N(b_ang, 50)
        c_n = sp.N(c_ang, 50)
        cos_A = (sp.cos(a_n) - sp.cos(b_n)*sp.cos(c_n)) / (sp.sin(b_n)*sp.sin(c_n))
        cos_A = sp.N(cos_A, 50)
        # clamp for numerical safety
        if cos_A > 1:
            cos_A = sp.Float(1, 50)
        if cos_A < -1:
            cos_A = sp.Float(-1, 50)
        A_ang = sp.acos(cos_A)
        interior_angle_numeric.append(sp.N(A_ang, 50))
        interior_angle_exprs.append((cos_a, cos_b, cos_c))
    angle_sum_numeric = sum(interior_angle_numeric, sp.Float(0,50))
    solid_angle_numeric = sp.N(angle_sum_numeric - (n-2)*sp.pi, 50)
    return interior_angle_exprs, interior_angle_numeric, solid_angle_numeric

# compute for one representative station cell and one representative mid cell
station_rep = 0
mid_rep = 8

def build_vertex_list(point_idx):
    ring = cell_rings[point_idx]
    return [cluster_reps[cid][1] for cid in ring]  # exact sympy vectors

station_vertex_list = build_vertex_list(station_rep)
mid_vertex_list = build_vertex_list(mid_rep)

log(f"\nStation cell (S0) ring degree = {len(station_vertex_list)}")
for v in station_vertex_list:
    log(f"  vertex = {v.T}")
log(f"Mid cell (M0) ring degree = {len(mid_vertex_list)}")
for v in mid_vertex_list:
    log(f"  vertex = {v.T}")

_, _, Omega_station_num = spherical_excess_solid_angle(station_vertex_list)
_, _, Omega_mid_num = spherical_excess_solid_angle(mid_vertex_list)
log(f"\nOmega_station (numeric, 50 digits) = {Omega_station_num}")
log(f"Omega_mid (numeric, 50 digits)     = {Omega_mid_num}")
log("NUMERIC: closed-form simplification of these spherical-excess sums (combinations of "
    "acos of algebraic sqrt(2)/sqrt(3) expressions) was not obtained in elementary form; "
    "reporting high-precision numeric values flagged NUMERIC.")

# verify all station cells / mid cells give the same value (spot check a second one of each)
station_rep2 = 3
mid_rep2 = 11
sv2 = build_vertex_list(station_rep2)
mv2 = build_vertex_list(mid_rep2)
_, _, Om_s2 = spherical_excess_solid_angle(sv2)
_, _, Om_m2 = spherical_excess_solid_angle(mv2)
log(f"Spot-check second station cell (S3) Omega = {Om_s2}  (diff from S0: {sp.N(Om_s2-Omega_station_num,10)})")
log(f"Spot-check second mid cell (M3) Omega     = {Om_m2}  (diff from M0: {sp.N(Om_m2-Omega_mid_num,10)})")
uniform_ok = (abs(sp.N(Om_s2-Omega_station_num,30)) < sp.Float(10)**-25) and \
             (abs(sp.N(Om_m2-Omega_mid_num,30)) < sp.Float(10)**-25)
log(f"Uniformity across class (all-equal by symmetry) verified to 25+ digits: {uniform_ok}")

# total solid angle check
total_solid_angle = sp.N(8*Omega_station_num + 6*Omega_mid_num, 40)
four_pi = sp.N(4*sp.pi, 40)
diff_total = sp.N(total_solid_angle - four_pi, 40)
log(f"\n8*Omega_station + 6*Omega_mid = {total_solid_angle}")
log(f"4*pi                          = {four_pi}")
log(f"Difference                     = {diff_total}")
gate2_total_pass = abs(diff_total) < sp.Float(10)**-30
log(f"GATE Q2 (8*Om_s + 6*Om_m = 4*pi, to 30+ digits): {'PASS' if gate2_total_pass else 'FAIL — diff=' + str(diff_total)}")

gate2_pos_pass = (Omega_station_num > 0) and (Omega_mid_num > 0)
gate_q2_final = gate2_total_pass and gate2_pos_pass and symmetry_ok and uniform_ok
log(f"GATE Q2: {'PASS' if gate_q2_final else 'FAIL'}")

R_angle = sp.N((8*Omega_station_num) / (6*Omega_mid_num), 30)
log(f"\nR_angle = 8*Omega_station / (6*Omega_mid) = {R_angle}   [NUMERIC]")

per_station_angle = sp.N(8*Omega_station_num/8, 30)  # = Omega_station itself
per_mid_angle = sp.N(6*Omega_mid_num/6, 30)  # = Omega_mid itself
log(f"Per-vertex solid angle share: station = {Omega_station_num}, mid = {Omega_mid_num}  [NUMERIC]")


# =====================================================================
# Q3: Summary
# =====================================================================
log("\n" + "="*78)
log("Q3: SUMMARY")
log("="*78)

log(f"\n{'':25s} {'Face account (EXACT)':35s} {'Angle account (NUMERIC, 30d)':35s}")
log(f"{'Station-class total':25s} {str(station_total):35s} {str(sp.N(8*Omega_station_num,30)):35s}")
log(f"{'Mid-class total':25s} {str(mid_total):35s} {str(sp.N(6*Omega_mid_num,30)):35s}")
log(f"{'Per-vertex (station)':25s} {str(per_station):35s} {str(sp.N(Omega_station_num,30)):35s}")
log(f"{'Per-vertex (mid)':25s} {str(per_mid):35s} {str(sp.N(Omega_mid_num,30)):35s}")
log(f"{'Ratio R = station/mid tot':25s} {str(R_face):35s} {str(R_angle):35s}")

R_face_num = sp.N(R_face, 12)
R_angle_num = sp.N(R_angle, 12)
dev_face = sp.N(R_face - 1, 12)
dev_angle = sp.N(R_angle - 1, 12)
log(f"\nR_face  exact = {sp.nsimplify(R_face)}   numeric(12) = {R_face_num}   deviation from 1 = {dev_face}")
log(f"R_angle NUMERIC numeric(12) = {R_angle_num}   deviation from 1 = {dev_angle}")

ordering_face = "stations favored (more area)" if R_face > 1 else ("mids favored (more area)" if R_face < 1 else "exactly equal")
ordering_angle = "stations favored (more solid angle)" if R_angle > 1 else ("mids favored (more solid angle)" if R_angle < 1 else "exactly equal")
log(f"\nFace account ordering:  {ordering_face}")
log(f"Angle account ordering: {ordering_angle}")
if (R_face > 1) != (R_angle > 1):
    log("*** The two accounts DISAGREE in ordering (one favors stations, the other mids). ***")
elif R_face == 1 or R_angle == 1:
    log("*** At least one account gives exact parity (ratio = 1). ***")
else:
    log("The two accounts AGREE in ordering (both favor the same class).")

log("\n" + "="*78)
log("SUMMARY BLOCK")
log("="*78)
log(f"R_face  (exact)   = {sp.nsimplify(R_face)}")
log(f"R_face  (12-digit)= {sp.N(R_face,12)}")
log(f"R_angle (NUMERIC, no closed form obtained)")
log(f"R_angle (12-digit)= {sp.N(R_angle,12)}")
log(f"Q1 GATE: {'PASS' if gate_q1_final else 'FAIL'}")
log(f"Q2 GATE: {'PASS' if gate_q2_final else 'FAIL'}")

with open(r"d:\AI thoery\.agent\scripts\有趣的拓扑和几何的互洽\角亏格与边界微扰\w3_shell_allocation_results.txt",
          "w", encoding="utf-8") as f:
    f.write("\n".join(OUT))

print("\nDONE. Results written.")
