"""
W^2 same-layer e7<->e7 handshake check on the pseudo-tetrahedron construction.
Source: d:\\AI thoery\\.agent\\memory\\product\\math\\Fano-SC协边鞍形流形 W².md
        §4.3.4 (lines ~278-331), §4.5a (lines ~344-395).

PREREGISTERED PREDICTIONS (fixed BEFORE running, all sympy exact arithmetic):

P1 (sentinel, pipeline invalid if any sub-check fails):
   - pairwise cos(T_odd = {e1,e2,e4,e7}) = -1/3 on S^2
   - T_even midpoint z = -1/sqrt(3)
   - face-center z = +1/3
   - azimuth coincidence: e3/f4=30deg, e5/f2=150deg, e6/f1=270deg
   - T_even u {e7} tetrahedron distortion: base/side = sqrt(2), factor 1/sqrt(2)
   - exact symmetry group of the 7-point set {T_odd u T_even} (as linear
     orthogonal maps drawn from the 48 signed-permutation matrices of the
     ambient cube frame -- disclosed restriction, see RULES) has order 6 (C3v)

P2 (antipodal/dual identification):
   - antipodal map A(x) = -x sends each T_odd vertex to the doc's face-center
     slot; in particular -e7 = (0,0,-1) = the virtual/(000) slot, exactly.

P3 (two-copy completion hypothesis):
   copy2# := A(copy1#).
   (a) e7(2#) = A(e7) coincides exactly with virtual point of 1#, and vice versa
   (b) T_odd(1#) u T_odd(2#) (8 points) forms an exact cube on S^2
       (two dual regular tetrahedra)
   (c) symmetry group of the 8-point set, restricted to the same 48
       signed-permutation matrices, has order 48 (full Oh) -- i.e. pairing
       restores 6 -> 48 (factor 8)

P4 (2D vs 3D handshake difference, quantified):
   (a) Fano incidence: lines through e7 = 3, points on those lines other than
       e7 = 6 (mediator count) -- report both numbers
   (b) 3D contact: || e7(2#) - virtual(1#) || = 0 exactly
   (c) 4 x 90deg = 360deg exact angle identity (NOT a claim of SC emergence
       beyond this identity)

P5 (mediation vs contact):
   spherical arc length of 2D mediated route e7 -> e_x -> -e_x -> -e7
   (great-circle arcs, exact cos values) vs 3D contact (0), for e_x ranging
   over the 6 Fano-mediators. Report exact symbolic value only.

RULES: all assertions exact (sympy Rational/sqrt/acos, no floats in the
verdict path -- floats only for human-readable display). NEGATIVE-as-is: a
FAIL's exact residual is reported, not hidden. Symmetry-group search is
restricted to the 48 signed-permutation matrices of the cube's coordinate
frame (permutations of axes x sign flips) plus whatever subset of those
survives as an S^2-orthogonal automorphism of the point set; this is a
disclosed restriction, not a full O(3) search.
"""

from sympy import (Rational, sqrt, simplify, acos, pi, atan2, nsimplify,
                    Matrix, N, S, Eq, trigsimp, symbols)
import itertools

out_lines = []
def log(s=""):
    out_lines.append(str(s))
    print(s)

def exact_eq(a, b):
    return simplify(a - b) == 0

def pt_eq(p, q):
    return all(exact_eq(a, b) for a, b in zip(p, q))

def vec_sub(p, q):
    return tuple(a - b for a, b in zip(p, q))

def vec_neg(p):
    return tuple(-a for a in p)

def dot(p, q):
    return simplify(sum(a * b for a, b in zip(p, q)))

def norm2(p):
    return simplify(dot(p, p))

def apply_mat(M, p):
    v = Matrix(p)
    r = M * v
    return tuple(simplify(r[i]) for i in range(3))

sqrt2, sqrt3, sqrt6 = sqrt(2), sqrt(3), sqrt(6)

# ---------------------------------------------------------------------
# §4.5a S^2 coordinate table (R=1), exact, as documented
# ---------------------------------------------------------------------
S2 = {
    'e7': (S(0), S(0), S(1)),
    'e1': (S(0), 2*sqrt2/3, -Rational(1, 3)),
    'e2': (sqrt6/3, -sqrt2/3, -Rational(1, 3)),
    'e4': (-sqrt6/3, -sqrt2/3, -Rational(1, 3)),
    'e3': (sqrt2/2, sqrt6/6, -sqrt3/3),
    'e5': (-sqrt2/2, sqrt6/6, -sqrt3/3),
    'e6': (S(0), -sqrt6/3, -sqrt3/3),
    '000': (S(0), S(0), S(-1)),
}
FaceCenters = {
    'f4': (sqrt6/3, sqrt2/3, Rational(1, 3)),
    'f2': (-sqrt6/3, sqrt2/3, Rational(1, 3)),
    'f1': (S(0), -2*sqrt2/3, Rational(1, 3)),
    'f7': (S(0), S(0), S(-1)),
}
T_odd = ['e1', 'e2', 'e4', 'e7']
T_even = ['e3', 'e5', 'e6']

# Raw F2^3 cube-frame coordinates (0/1 per bit), used for the distortion
# check and as the ambient frame for the signed-permutation symmetry search.
Cube = {
    'e1': (1, 0, 0), 'e2': (0, 1, 0), 'e4': (0, 0, 1), 'e7': (1, 1, 1),
    'e3': (1, 1, 0), 'e5': (1, 0, 1), 'e6': (0, 1, 1), '000': (0, 0, 0),
}

log("=" * 70)
log("P1 -- SENTINEL: rebuild §4.5a table, verify established facts")
log("=" * 70)

p1_pass = True

# 1a. unit norm for every S^2 point
log("\n[1a] all S^2 coordinates have norm 1")
for name, p in list(S2.items()):
    n2 = norm2(p)
    ok = exact_eq(n2, 1)
    p1_pass &= ok
    log(f"   {name}: |p|^2 = {n2}  -> {'PASS' if ok else 'FAIL'}")

# 1b. pairwise cos(T_odd) = -1/3
log("\n[1b] pairwise cos(T_odd = {e1,e2,e4,e7}) = -1/3")
for a, b in itertools.combinations(T_odd, 2):
    c = dot(S2[a], S2[b])
    ok = exact_eq(c, Rational(-1, 3))
    p1_pass &= ok
    log(f"   cos({a},{b}) = {c}  -> {'PASS' if ok else 'FAIL'}")

# 1c. T_even midpoint z = -1/sqrt(3)
log("\n[1c] T_even z-coordinate = -1/sqrt(3)")
for a in T_even:
    z = S2[a][2]
    ok = exact_eq(z, -1/sqrt3)
    p1_pass &= ok
    log(f"   z({a}) = {z}  ==  -1/sqrt(3) = {simplify(-1/sqrt3)}  -> {'PASS' if ok else 'FAIL'}")

# 1d. face-center z = +1/3 (side faces), f7 z = -1
log("\n[1d] face-center z = +1/3 (f1,f2,f4), f7 z = -1")
for name in ['f1', 'f2', 'f4']:
    z = FaceCenters[name][2]
    ok = exact_eq(z, Rational(1, 3))
    p1_pass &= ok
    log(f"   z({name}) = {z}  -> {'PASS' if ok else 'FAIL'}")
ok = exact_eq(FaceCenters['f7'][2], -1)
p1_pass &= ok
log(f"   z(f7) = {FaceCenters['f7'][2]}  -> {'PASS' if ok else 'FAIL'}")

# 1e. azimuth coincidence: reference tan(30deg) = 1/sqrt(3) = sqrt3/3
log("\n[1e] azimuth coincidence (co-axial pairs): 30/150/270 deg")
tan30 = sqrt3/3

def azimuth_check(name, p, expect_deg):
    x, y = p[0], p[1]
    if expect_deg in (30, 150):
        ratio = simplify(y/x) if x != 0 else None
        if expect_deg == 30:
            ok = (x != 0) and exact_eq(ratio, tan30) and (N(x) > 0) and (N(y) > 0)
        else:  # 150
            ok = (x != 0) and exact_eq(ratio, -tan30) and (N(x) < 0) and (N(y) > 0)
    elif expect_deg == 270:
        ok = exact_eq(x, 0) and (N(y) < 0)
    else:
        ok = False
    return ok

pairs = [('e3', S2['e3'], 30, 'f4', FaceCenters['f4'], 30),
         ('e5', S2['e5'], 150, 'f2', FaceCenters['f2'], 150),
         ('e6', S2['e6'], 270, 'f1', FaceCenters['f1'], 270)]
for mn, mp, mdeg, fn, fp, fdeg in pairs:
    ok_m = azimuth_check(mn, mp, mdeg)
    ok_f = azimuth_check(fn, fp, fdeg)
    p1_pass &= ok_m and ok_f
    log(f"   {mn} @ {mdeg}deg: {'PASS' if ok_m else 'FAIL'}   "
        f"{fn} @ {fdeg}deg: {'PASS' if ok_f else 'FAIL'}   (co-axial pair)")

# 1f. distortion: T_even u {e7} tetrahedron in cube frame, base/side = sqrt2
log("\n[1f] T_even u {e7} tetrahedron distortion (cube frame): base/side = sqrt(2)")
base_edges = [(a, b) for a, b in itertools.combinations(T_even, 2)]
side_edges = [(a, 'e7') for a in T_even]
base_d2 = [sum((Cube[a][i]-Cube[b][i])**2 for i in range(3)) for a, b in base_edges]
side_d2 = [sum((Cube[a][i]-Cube[b][i])**2 for i in range(3)) for a, b in side_edges]
ok_base = all(d == 2 for d in base_d2)
ok_side = all(d == 1 for d in side_d2)
p1_pass &= ok_base and ok_side
ratio = sqrt(Rational(max(base_d2), max(side_d2)))
log(f"   base edge^2 values: {base_d2}  -> {'PASS' if ok_base else 'FAIL'} (all =2)")
log(f"   side edge^2 values: {side_d2}  -> {'PASS' if ok_side else 'FAIL'} (all =1)")
log(f"   base/side length ratio = {ratio}  (distortion factor = {simplify(1/ratio)})")
p1_pass &= exact_eq(ratio, sqrt2)

# 1g. exact symmetry group of the 7-point set {T_odd u T_even}.
#
# DISCLOSED METHOD CHANGE: a first attempt applied the 48 signed-permutation
# matrices of the axis-aligned ({0,1}^3, "face-up") cube frame directly to
# the S^2 coordinates and got |group|=2, not 6. Diagnosis: the §4.5a S^2
# embedding is a "corner-up" cube (body diagonal e7-to-(000) aligned with
# the z-axis), NOT the axis-aligned frame the signed-permutation matrices
# were built for -- e7=(1,1,1)/sqrt(3) in the axis-aligned frame does not
# equal e7=(0,0,1) in the S^2 frame, so applying those specific matrices to
# S^2 coordinates tests the wrong frame and silently undercounts symmetries.
# This is reported as-is (a real negative result for that method), and the
# check is redone with a frame-independent method below: the automorphism
# group of the exact pairwise-squared-distance matrix, which for a point
# set spanning affine 3-space equals its rigid (orthogonal, about the
# centroid) symmetry group. One nontrivial automorphism is additionally
# spot-verified to be realizable as an exact orthogonal linear map.

def dist2_matrix(names, pts):
    n = len(names)
    D = [[S(0)]*n for _ in range(n)]
    for i in range(n):
        for j in range(i+1, n):
            d2 = simplify(sum((a-b)**2 for a, b in zip(pts[i], pts[j])))
            D[i][j] = D[j][i] = d2
    return D

def label_matrix(D):
    n = len(D)
    reps = []  # list of representative exact values
    L = [[0]*n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i == j:
                L[i][j] = -1
                continue
            v = D[i][j]
            found = None
            for idx, r in enumerate(reps):
                if exact_eq(v, r):
                    found = idx
                    break
            if found is None:
                reps.append(v)
                found = len(reps) - 1
            L[i][j] = found
    return L, reps

def distance_automorphism_group(names, pts):
    n = len(names)
    D = dist2_matrix(names, pts)
    L, reps = label_matrix(D)
    autos = []
    for perm in itertools.permutations(range(n)):
        ok = True
        for i in range(n):
            for j in range(i+1, n):
                if L[i][j] != L[perm[i]][perm[j]]:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            autos.append(perm)
    return autos, reps

def spot_check_orthogonal(names, pts, perm):
    """Solve the linear map from 3 affinely-independent centered points to
    their permuted images and verify it is exactly orthogonal (R^T R = I)."""
    n = len(pts)
    cx = simplify(sum(p[0] for p in pts) / n)
    cy = simplify(sum(p[1] for p in pts) / n)
    cz = simplify(sum(p[2] for p in pts) / n)
    centroid = (cx, cy, cz)
    cpts = [vec_sub(p, centroid) for p in pts]
    # pick 3 affinely independent centered points
    idxs = None
    for combo in itertools.combinations(range(n), 3):
        M = Matrix([list(cpts[k]) for k in combo]).T
        if simplify(M.det()) != 0:
            idxs = combo
            break
    if idxs is None:
        return None, None
    Vsrc = Matrix([list(cpts[k]) for k in idxs]).T
    Vtgt = Matrix([list(cpts[perm[k]]) for k in idxs]).T
    R = simplify(Vtgt * Vsrc.inv())
    RtR = simplify(R.T * R)
    is_orth = (simplify(RtR - Matrix.eye(3)) == Matrix.zeros(3, 3))
    return R, is_orth

log("\n[1g] symmetry group of 7-point set {T_odd u T_even}, S^2 frame")
log("     (frame-independent: pairwise-squared-distance automorphism group)")

seven_names = T_odd + T_even
seven_vals = [S2[k] for k in seven_names]

autos7, reps7 = distance_automorphism_group(seven_names, seven_vals)
log(f"   distinct exact squared-distance classes: {len(reps7)}")
log(f"   |Aut(distance matrix)| = {len(autos7)}  (expect 6, C3v)")
ok = (len(autos7) == 6)
p1_pass &= ok
log(f"   -> {'PASS' if ok else 'FAIL'}")

nontrivial7 = next((p for p in autos7 if p != tuple(range(len(seven_names)))), None)
if nontrivial7 is not None:
    R7, isorth7 = spot_check_orthogonal(seven_names, seven_vals, nontrivial7)
    log(f"   spot-check: one nontrivial automorphism realized as linear map, "
        f"orthogonal (R^T R = I) exactly: {'YES' if isorth7 else 'NO'}")
    p1_pass &= bool(isorth7)

log(f"\nP1 OVERALL: {'PASS' if p1_pass else 'FAIL'}")

# ---------------------------------------------------------------------
log("\n" + "=" * 70)
log("P2 -- antipodal/dual identification")
log("=" * 70)

p2_pass = True
antipodal_targets = {'e1': 'f1', 'e2': 'f2', 'e4': 'f4', 'e7': 'f7'}
for src, tgt in antipodal_targets.items():
    A = vec_neg(S2[src])
    target = FaceCenters[tgt]
    ok = pt_eq(A, target)
    p2_pass &= ok
    log(f"   -{src} = {A}")
    log(f"   {tgt}  = {target}   -> {'PASS' if ok else 'FAIL'}")

ok = pt_eq(vec_neg(S2['e7']), S2['000'])
p2_pass &= ok
log(f"\n   -e7 = {vec_neg(S2['e7'])} == (000) slot = {S2['000']}  -> {'PASS' if ok else 'FAIL'}")

log(f"\nP2 OVERALL: {'PASS' if p2_pass else 'FAIL'}")

# ---------------------------------------------------------------------
log("\n" + "=" * 70)
log("P3 -- two-copy completion hypothesis")
log("=" * 70)

p3_pass = True

copy1 = {k: S2[k] for k in T_odd}
copy2 = {k: vec_neg(v) for k, v in copy1.items()}  # A(copy1)

log("\n[3a] mutual absence/presence: e7(2#) <-> virtual(1#)")
e7_2 = copy2['e7']
virt_1 = S2['000']
ok_a1 = pt_eq(e7_2, virt_1)
p3_pass &= ok_a1
log(f"   e7(2#) = A(e7) = {e7_2}")
log(f"   virtual(1#)     = {virt_1}   -> {'PASS' if ok_a1 else 'FAIL'}")
# vice versa: e7(1#) coincides with virtual(2#) = A(virtual(1#)) since virtual = -e7
virt_2 = vec_neg(virt_1)
ok_a2 = pt_eq(S2['e7'], virt_2)
p3_pass &= ok_a2
log(f"   e7(1#) = {S2['e7']}")
log(f"   virtual(2#) = A(virtual(1#)) = {virt_2}   -> {'PASS' if ok_a2 else 'FAIL'}")

log("\n[3b] T_odd(1#) u T_odd(2#) = 8 points forming an exact cube on S^2")
eight = list(copy1.values()) + list(copy2.values())
d2_set = set()
for p, q in itertools.combinations(eight, 2):
    d2 = simplify(sum((a-b)**2 for a, b in zip(p, q)))
    d2_set.add(nsimplify(d2))
log(f"   distinct squared pairwise distances present: {sorted(d2_set, key=lambda x: N(x))}")
# a genuine cube (edge s) inscribed in radius-1 sphere has squared distances
# {edge^2, face-diag^2, space-diag^2} = s^2 * {1, 2, 3}; on unit sphere
# space-diag = 2 (diameter), so s^2 = 4/3, expected set {4/3, 8/3, 4}
expected = {nsimplify(Rational(4, 3)), nsimplify(Rational(8, 3)), nsimplify(4)}
ok_cube = (d2_set == expected)
p3_pass &= ok_cube
log(f"   expected cube ratio set {{s^2,2s^2,3s^2}} with s^2=4/3: {sorted(expected, key=lambda x: N(x))}")
log(f"   -> {'PASS' if ok_cube else 'FAIL'}")

log("\n[3c] symmetry group of the 8-point set (same distance-automorphism method as 1g)")
eight_names = ['e1#1', 'e2#1', 'e4#1', 'e7#1', 'e1#2', 'e2#2', 'e4#2', 'e7#2']
autos8, reps8 = distance_automorphism_group(eight_names, eight)
log(f"   distinct exact squared-distance classes: {len(reps8)}")
log(f"   |Aut(distance matrix)| = {len(autos8)}  (expect 48, full Oh)")
ok_48 = (len(autos8) == 48)
p3_pass &= ok_48
log(f"   restoration factor vs 7-point group: {len(autos8)}/{len(autos7)} = "
    f"{Rational(len(autos8), len(autos7)) if len(autos7) else 'undef'}")
log(f"   -> {'PASS' if ok_48 else 'FAIL'}")

nontrivial8 = next((p for p in autos8 if p != tuple(range(len(eight_names)))), None)
if nontrivial8 is not None:
    R8, isorth8 = spot_check_orthogonal(eight_names, eight, nontrivial8)
    log(f"   spot-check: one nontrivial automorphism realized as linear map, "
        f"orthogonal (R^T R = I) exactly: {'YES' if isorth8 else 'NO'}")
    p3_pass &= bool(isorth8)

log(f"\nP3 OVERALL: {'PASS' if p3_pass else 'FAIL'}")

# ---------------------------------------------------------------------
log("\n" + "=" * 70)
log("P4 -- 2D vs 3D handshake difference, quantified")
log("=" * 70)

p4_pass = True

log("\n[4a] Fano incidence: lines through e7, mediator point count")
fano_pts = [p for p in itertools.product([0, 1], repeat=3) if p != (0, 0, 0)]

def xor(a, b):
    return tuple(x ^ y for x, y in zip(a, b))

lines = set()
for a, b in itertools.combinations(fano_pts, 2):
    c = xor(a, b)
    if c != (0, 0, 0) and c != a and c != b:
        lines.add(frozenset([a, b, c]))
log(f"   total Fano lines found: {len(lines)} (expect 7)")
p4_pass &= (len(lines) == 7)

e7pt = (1, 1, 1)
lines_through_e7 = [ln for ln in lines if e7pt in ln]
mediators = set()
for ln in lines_through_e7:
    mediators |= (ln - {e7pt})
log(f"   lines through e7: {len(lines_through_e7)} (expect 3)")
log(f"   mediator points (union of those lines minus e7): {len(mediators)} (expect 6)")
ok_43 = (len(lines_through_e7) == 3) and (len(mediators) == 6)
p4_pass &= ok_43
log(f"   -> {'PASS' if ok_43 else 'FAIL'}  [report: 3 lines, 6 mediator-point choices]")

log("\n[4b] 3D contact: || e7(2#) - virtual(1#) || = 0 exactly")
diff = vec_sub(e7_2, virt_1)
dist2 = simplify(sum(x**2 for x in diff))
ok_contact = exact_eq(dist2, 0)
p4_pass &= ok_contact
log(f"   e7(2#) - virtual(1#) = {diff},  |.|^2 = {dist2}  -> {'PASS' if ok_contact else 'FAIL'}")

log("\n[4c] interface angle bookkeeping: 4 x 90deg = 360deg (exact identity only)")
lhs = 4 * (pi/2)
rhs = 2*pi
ok_angle = exact_eq(lhs, rhs)
p4_pass &= ok_angle
log(f"   4*(pi/2) = {lhs}  ==  2*pi = {rhs}  -> {'PASS' if ok_angle else 'FAIL'}")
log("   (reported as an exact angle identity only -- NOT a claim of SC emergence)")

log(f"\nP4 OVERALL: {'PASS' if p4_pass else 'FAIL'}")

# ---------------------------------------------------------------------
log("\n" + "=" * 70)
log("P5 -- mediation vs contact: exact arc-length comparison")
log("=" * 70)

# route: e7 -> e_x -> -e_x -> -e7, great-circle arcs on unit sphere
# arc(e7,e_x) = arccos(cos(e7,e_x));  arc(e_x,-e_x) = arccos(-1) = pi
# arc(-e_x,-e7) = arccos(cos(e_x,e7))  (antipodal map preserves angles)
log("\nmediator e_x in {e1,e2,e4} (base vertices), cos(e7,e_x) = -1/3:")
cos_base = Rational(-1, 3)
arc_base_leg = acos(cos_base)
total_base = simplify(2*arc_base_leg + pi)
log(f"   arc(e7,e_x) = arccos(-1/3) = {arc_base_leg}  (~{float(arc_base_leg):.6f} rad)")
log(f"   arc(e_x,-e_x) = pi")
log(f"   total mediated route = 2*arccos(-1/3) + pi = {total_base}  (~{float(total_base):.6f} rad)")

log("\nmediator e_x in {e3,e5,e6} (base-edge midpoints), cos(e7,e_x) = -1/sqrt(3):")
cos_mid = -1/sqrt3
arc_mid_leg = acos(cos_mid)
total_mid = simplify(2*arc_mid_leg + pi)
log(f"   arc(e7,e_x) = arccos(-1/sqrt(3)) = {arc_mid_leg}  (~{float(arc_mid_leg):.6f} rad)")
log(f"   total mediated route = 2*arccos(-1/sqrt(3)) + pi = {total_mid}  (~{float(total_mid):.6f} rad)")

log("\n3D contact route length: 0 (exact, from P4b)")

log("\nNOTE on requested basis {arccos(-1/3), arccos(1/3), pi}:")
log("   the base-vertex leg lands exactly on arccos(-1/3) as requested.")
log("   the midpoint leg is arccos(-1/sqrt(3)), which is NOT expressible via")
log("   arccos(-1/3)/arccos(1/3)/pi by any elementary identity found here")
log("   (cos^2 = 1/3 vs 1/9 are algebraically unrelated surds) -- reported")
log("   as-is rather than forced into the suggested basis.")

log("\nVALUE ONLY -- no physics/SC-emergence claim attached to P5.")

# ---------------------------------------------------------------------
log("\n" + "=" * 70)
log("SUMMARY")
log("=" * 70)
log(f"P1 (sentinel):                {'PASS' if p1_pass else 'FAIL'}")
log(f"P2 (antipodal identification): {'PASS' if p2_pass else 'FAIL'}")
log(f"P3 (two-copy completion):      {'PASS' if p3_pass else 'FAIL'}")
log(f"P4 (2D vs 3D handshake):       {'PASS' if p4_pass else 'FAIL'}")
log("P5 (mediation vs contact):      reported (exact values, no pass/fail gate)")

with open("w2_virtual_point_handshake_check_results.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(out_lines))
