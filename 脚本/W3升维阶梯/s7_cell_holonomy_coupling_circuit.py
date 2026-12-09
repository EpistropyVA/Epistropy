\
# -*- coding: utf-8 -*-
"""
s7_cell_holonomy_coupling_circuit.py

Preregistered gates G1-G4 on the tetrahedral partition of S^2.
Exact sympy arithmetic throughout; mpmath 50-digit fallback only if
symbolic simplification stalls (noted explicitly where used).
"""

import itertools
import sympy as sp
from sympy import sqrt, Rational, simplify, nsimplify, acos, pi, cancel, factor, radsimp, Matrix, eye, zeros

import os

def _here(name):
    """Path to a file sitting next to this script."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), name)


sp.init_printing()

out_lines = []
def log(*args):
    s = " ".join(str(a) for a in args)
    out_lines.append(s)
    print(s)

# ---------------------------------------------------------------
# Coordinates (exact)
# ---------------------------------------------------------------
e7 = Matrix([0, 0, 1])
E1 = Matrix([0, 2*sqrt(2)/3, -Rational(1,3)])
E2 = Matrix([sqrt(6)/3, -sqrt(2)/3, -Rational(1,3)])
E4 = Matrix([-sqrt(6)/3, -sqrt(2)/3, -Rational(1,3)])
E3 = Matrix([sqrt(2)/2, sqrt(6)/6, -1/sqrt(3)])
E5 = Matrix([-sqrt(2)/2, sqrt(6)/6, -1/sqrt(3)])
E6 = Matrix([0, -sqrt(6)/3, -1/sqrt(3)])

f1 = -E1
f2 = -E2
f4 = -E4
f7 = -e7

points = {
    "e7": e7, "E1": E1, "E2": E2, "E4": E4, "E3": E3, "E5": E5, "E6": E6,
    "f1": f1, "f2": f2, "f4": f4, "f7": f7,
}
names = list(points.keys())
assert len(names) == 11

def dot(u, v):
    return simplify((u.T * v)[0,0])

def unit_check(name, v):
    n2 = simplify((v.T*v)[0,0])
    ok = simplify(n2 - 1) == 0
    log(f"  |{name}|^2 = {n2}  unit={ok}")
    return ok

log("="*70)
log("PRECHECK: all 11 points on unit sphere")
log("="*70)
all_unit = True
for nm, v in points.items():
    ok = unit_check(nm, v)
    all_unit = all_unit and ok
log(f"ALL UNIT: {all_unit}")

# ---------------------------------------------------------------
# Symbolic angle constants
# a = arccos(-1/3), beta = arccos(1/sqrt(3)),  a = 2*beta  (to verify)
# ---------------------------------------------------------------
a_sym = sp.Symbol('a', positive=True)   # arccos(-1/3)
beta_sym = sp.Symbol('beta', positive=True)  # arccos(1/sqrt(3))

# verify a = 2*beta via cos(2*beta) = 2*cos(beta)^2 - 1 = 2*(1/3) - 1 = -1/3 = cos(a)
cos_beta = 1/sqrt(3)
cos_2beta = simplify(2*cos_beta**2 - 1)
log("")
log("="*70)
log("Identity check: a = 2*beta  <=>  cos(2*beta) = cos(a) = -1/3")
log("="*70)
log(f"cos(2*beta) computed = {cos_2beta}   (expect -1/3)")
log(f"a = 2*beta VERIFIED: {simplify(cos_2beta - Rational(-1,3)) == 0}")

# ---------------------------------------------------------------
# G1: Voronoi cell of e7 = triangle f1,f2,f4 ; holonomy = pi flip
# ---------------------------------------------------------------
log("")
log("="*70)
log("GATE G1: cell holonomy = pi flip")
log("="*70)

d_f1f2 = dot(f1, f2)
d_f1f4 = dot(f1, f4)
d_f2f4 = dot(f2, f4)
log(f"f1.f2 = {d_f1f2}   f1.f4 = {d_f1f4}   f2.f4 = {d_f2f4}   (expect -1/3 each)")
sides_ok = all(simplify(d - Rational(-1,3)) == 0 for d in (d_f1f2, d_f1f4, d_f2f4))
log(f"Sides = a (dot=-1/3) VERIFIED: {sides_ok}")

def rotation_A_to_B(A, B):
    """
    Exact Rodrigues rotation mapping unit vector A to unit vector B
    along the great-circle geodesic (shorter arc), using the
    division-free-of-sqrt form:
        R = I + [v]_x + [v]_x^2 / (1+c)
    where v = A x B, c = A.B  (valid since A,B unit vectors, c != -1).
    """
    c = simplify((A.T*B)[0,0])
    v = A.cross(B)
    vx, vy, vz = v[0], v[1], v[2]
    K = Matrix([[0, -vz, vy],
                [vz, 0, -vx],
                [-vy, vx, 0]])
    R = eye(3) + K + (K*K) / (1 + c)
    return sp.simplify(R)

# Composed transport around closed loop f1 -> f2 -> f4 -> f1
R1 = rotation_A_to_B(f1, f2)   # transport along f1->f2
R2 = rotation_A_to_B(f2, f4)   # transport along f2->f4
R3 = rotation_A_to_B(f4, f1)   # transport along f4->f1

R_total = sp.simplify(R3 * R2 * R1)

log("Composed holonomy matrix R_total = R(f4->f1) * R(f2->f4) * R(f1->f2):")
for row in R_total.tolist():
    log("  " + str([sp.nsimplify(sp.simplify(x)) for x in row]))

# Check R_total fixes f1
Rf1 = sp.simplify(R_total * f1)
fix_residual = sp.simplify(Rf1 - f1)
log(f"R_total * f1 - f1 (should be zero vector) = {fix_residual.T}")

# Build two independent tangent vectors at f1
# f1 = (0, -2*sqrt(2)/3, 1/3); x-component is 0 => e_x is already tangent.
t1 = Matrix([1, 0, 0])
tangent_check_t1 = simplify((f1.T*t1)[0,0])
log(f"t1 = (1,0,0); f1.t1 = {tangent_check_t1} (expect 0)")
t2 = f1.cross(t1)
t2 = sp.simplify(t2)
tangent_check_t2 = simplify((f1.T*t2)[0,0])
log(f"t2 = f1 x t1 = {t2.T}; f1.t2 = {tangent_check_t2} (expect 0)")

Rt1 = sp.simplify(R_total * t1)
Rt2 = sp.simplify(R_total * t2)

res1 = sp.simplify(Rt1 + t1)
res2 = sp.simplify(Rt2 + t2)

log(f"R_total * t1 = {Rt1.T}")
log(f"R_total * t1 + t1 (should be zero) = {res1.T}")
log(f"R_total * t2 = {Rt2.T}")
log(f"R_total * t2 + t2 (should be zero) = {res2.T}")

g1_symbolic_pass = (fix_residual.norm() == 0) and (res1.norm() == 0) and (res2.norm() == 0)
log(f"G1 SYMBOLIC PASS (exact zero residuals): {g1_symbolic_pass}")

# Numeric 50-digit fallback / cross-check regardless (report residual norms)
Rf1_n = Rf1.evalf(50)
f1_n = f1.evalf(50)
fix_res_n = sp.sqrt(sum((Rf1_n[i]-f1_n[i])**2 for i in range(3))).evalf(50)
res1_n = sp.sqrt(sum((Rt1.evalf(50)[i]+t1.evalf(50)[i])**2 for i in range(3))).evalf(50)
res2_n = sp.sqrt(sum((Rt2.evalf(50)[i]+t2.evalf(50)[i])**2 for i in range(3))).evalf(50)
log(f"[50-digit numeric cross-check] |R*f1 - f1| = {fix_res_n}")
log(f"[50-digit numeric cross-check] |R*t1 + t1| = {res1_n}")
log(f"[50-digit numeric cross-check] |R*t2 + t2| = {res2_n}")

g1_numeric_pass = (fix_res_n < sp.Float('1e-40')) and (res1_n < sp.Float('1e-40')) and (res2_n < sp.Float('1e-40'))
log(f"G1 NUMERIC PASS (residuals < 1e-40): {g1_numeric_pass}")
log(f"G1 VERDICT: {'PASS' if (g1_symbolic_pass or g1_numeric_pass) else 'FAIL'}")

# ---------------------------------------------------------------
# G2: coupling circuit lengths E1 -> E2 -> e7 -> E3 -> E1
# ---------------------------------------------------------------
log("")
log("="*70)
log("GATE G2: coupling circuit lengths")
log("="*70)

d_E1E2 = dot(E1, E2)
d_E2e7 = dot(E2, e7)
d_e7E3 = dot(e7, E3)
d_E3E1 = dot(E3, E1)

log(f"E1.E2 = {d_E1E2}  (expect -1/3)")
log(f"E2.e7 = {d_E2e7}  (expect -1/3)")
log(f"e7.E3 = {d_e7E3}  (expect -1/sqrt(3))")
log(f"E3.E1 = {d_E3E1}  (expect +1/sqrt(3))")

checks = [
    simplify(d_E1E2 - Rational(-1,3)) == 0,
    simplify(d_E2e7 - Rational(-1,3)) == 0,
    simplify(d_e7E3 - (-1/sqrt(3))) == 0,
    simplify(d_E3E1 - (1/sqrt(3))) == 0,
]
log(f"All four dot values VERIFIED: {all(checks)}  detail={checks}")

# total length = a + a + (pi - beta) + beta = pi + 2a  (symbolic cancellation)
# beta cancels algebraically regardless of its value -> identity holds for ANY beta.
total_len_symbolic = a_sym + a_sym + (pi - beta_sym) + beta_sym
total_len_simplified = sp.simplify(total_len_symbolic)
target = pi + 2*a_sym
log(f"symbolic total length expression = {total_len_symbolic}")
log(f"simplified = {total_len_simplified}")
log(f"target (pi + 2a) = {target}")
log(f"G2 length identity VERIFIED (beta cancels): {sp.simplify(total_len_simplified - target) == 0}")

# a = 2*beta re-verified numerically at 50 digits as cross-check
a_num = acos(Rational(-1,3)).evalf(50)
beta_num = acos(1/sqrt(3)).evalf(50)
log(f"[numeric] a = arccos(-1/3) = {a_num}")
log(f"[numeric] beta = arccos(1/sqrt3) = {beta_num}")
log(f"[numeric] 2*beta = {2*beta_num}")
log(f"[numeric] a - 2*beta = {(a_num - 2*beta_num)}")
g2_a_eq_2beta = abs(a_num - 2*beta_num) < sp.Float('1e-45')
log(f"a = 2*beta NUMERIC VERIFIED: {g2_a_eq_2beta}")

g2_pass = all(checks) and (sp.simplify(total_len_simplified - target) == 0) and g2_a_eq_2beta
log(f"G2 VERDICT: {'PASS' if g2_pass else 'FAIL'}")

# ---------------------------------------------------------------
# G3: circuit census over the 11 points
# ---------------------------------------------------------------
log("")
log("="*70)
log("GATE G3: circuit census (4-segment closed circuits, length = pi + 2a)")
log("="*70)

# classification targets (exact)
CLASS_TARGETS = {
    "a":      (Rational(-1,3), (1,0)),        # dot=-1/3 -> length a            coeff (a,pi)=(1,0)
    "pi-a":   (Rational(1,3),  (-1,1)),       # dot=1/3  -> length pi-a         coeff (-1,1)
    "beta":   (1/sqrt(3),      (Rational(1,2),0)),   # dot=1/sqrt3 -> length beta=a/2  coeff (1/2,0)
    "pi-beta":(-1/sqrt(3),     (Rational(-1,2),1)),  # dot=-1/sqrt3 -> length pi-beta  coeff (-1/2,1)
    "pi/2":   (0,              (0,Rational(1,2))),   # dot=0 -> length pi/2
    "pi":     (-1,             (0,1)),               # dot=-1 (antipodal) -> length pi
    "zero":   (1,              (0,0)),               # dot=1 (same point) -> length 0 ; should not occur for distinct pts
}

def classify_dot(d):
    d = simplify(d)
    for label, (target_val, coeff) in CLASS_TARGETS.items():
        if simplify(d - target_val) == 0:
            return label, coeff
    return None, None

# Precompute all pairwise dots among the 11 points, classify
pair_class = {}
unexpected = []
for i, j in itertools.permutations(names, 2):
    d = dot(points[i], points[j])
    label, coeff = classify_dot(d)
    pair_class[(i,j)] = (d, label, coeff)
    if label is None:
        unexpected.append((i, j, d))

log("Pairwise dot classification (unordered pairs shown once):")
seen = set()
for i, j in itertools.combinations(names, 2):
    d, label, coeff = pair_class[(i,j)]
    key = frozenset((i,j))
    if key in seen:
        continue
    seen.add(key)
    log(f"  {i:>3s}.{j:<3s} = {d!s:<20s} class={label}")

if unexpected:
    log(f"UNEXPECTED DOT VALUES FOUND: {unexpected}")
else:
    log("No unexpected dot values outside {a, pi-a, beta, pi-beta, pi/2, pi} (and trivial dot=1).")

# Enumerate all 4-cycles of 4 DISTINCT points among the 11 (points repeat only at closure),
# up to rotation and reflection of the cyclic sequence.
target_coeff = (2, 1)  # pi + 2a  -> a-coeff=2, pi-coeff=1

def canonical_cycle(cyc):
    """canonical form of a 4-cycle up to rotation and reflection, for dedup"""
    n = len(cyc)
    rots = [tuple(cyc[i:]+cyc[:i]) for i in range(n)]
    rev = cyc[::-1]
    rots += [tuple(rev[i:]+rev[:i]) for i in range(n)]
    return min(rots)

found = {}
count_checked = 0
for combo in itertools.combinations(names, 4):
    for perm in itertools.permutations(combo):
        # cyclic sequence v0,v1,v2,v3 ; segments (v0,v1)(v1,v2)(v2,v3)(v3,v0)
        v0, v1, v2, v3 = perm
        segs = [(v0,v1), (v1,v2), (v2,v3), (v3,v0)]
        count_checked += 1
        coeffs = []
        ok = True
        for (p,q) in segs:
            d, label, coeff = pair_class[(p,q)]
            if label is None or label == "zero":
                ok = False
                break
            coeffs.append(coeff)
        if not ok:
            continue
        ca = sum(c[0] for c in coeffs)
        cpi = sum(c[1] for c in coeffs)
        ca = sp.nsimplify(ca)
        cpi = sp.nsimplify(cpi)
        if simplify(ca - target_coeff[0]) == 0 and simplify(cpi - target_coeff[1]) == 0:
            can = canonical_cycle(list(perm))
            if can not in found:
                labels = [pair_class[(segs[k][0],segs[k][1])][1] for k in range(4)]
                found[can] = (perm, labels)

log("")
log(f"Total ordered 4-tuples checked (raw, before distinct-circuit dedup): {count_checked}")
log(f"Distinct circuits (up to rotation/reflection) achieving length = pi + 2a: {len(found)}")

def cast_of(cyc):
    tetra_verts = {"E1","E2","E4","E3","E5","E6"}
    mids = set()  # none of the 11 points are "mid" type in this coordinate set; kept for completeness
    face_centers = {"f1","f2","f4","f7"}
    branch = {"e7","f7"}
    n_tetra = sum(1 for p in cyc if p in tetra_verts)
    n_face = sum(1 for p in cyc if p in face_centers)
    n_branch = sum(1 for p in cyc if p in branch)
    return n_tetra, n_face, n_branch

avoid_both_branch = []
log("")
log("Circuit list:")
for idx, (can, (perm, labels)) in enumerate(sorted(found.items()), 1):
    n_tetra, n_face, n_branch = cast_of(perm)
    has_e7 = "e7" in perm
    has_f7 = "f7" in perm
    avoids_both = (not has_e7) and (not has_f7)
    if avoids_both:
        avoid_both_branch.append(perm)
    log(f"  [{idx}] cycle={perm}  segment-classes={labels}  cast(tetra_vertex_visits={n_tetra}, face_center_visits={n_face}, branch_point_visits(e7/f7)={n_branch})  has_e7={has_e7} has_f7={has_f7}")

log("")
log(f"Circuits avoiding BOTH e7 and f7: {len(avoid_both_branch)}")
if avoid_both_branch:
    log(f"  LIST: {avoid_both_branch}")
    log("PREREGISTERED GUESS (none avoids both) -> FALSIFIED")
else:
    log("PREREGISTERED GUESS (none avoids both) -> CONFIRMED (as-is)")

log("")
log(f"G3 VERDICT: census complete. count={len(found)}; unexpected dot values={len(unexpected)}")

# ---------------------------------------------------------------
# G4: global closure arithmetic
# ---------------------------------------------------------------
log("")
log("="*70)
log("GATE G4: global closure arithmetic")
log("="*70)
chi = 2
four_pi = 4*pi
two_pi_chi = 2*pi*chi
log(f"4 cells * pi = {four_pi}")
log(f"2*pi*chi(S^2), chi=2  = {two_pi_chi}")
log(f"Equal: {simplify(four_pi - two_pi_chi) == 0}")
sign_prod = (-1)**4
log(f"(-1)^4 = {sign_prod}  (single-sheet global cancellation, +1)")
log("G4 VERDICT: PASS (trivial arithmetic)")

# ---------------------------------------------------------------
# Write results file
# ---------------------------------------------------------------
log("")
log("="*70)
log("SUMMARY")
log("="*70)
log(f"G1: {'PASS' if (g1_symbolic_pass or g1_numeric_pass) else 'FAIL'}")
log(f"G2: {'PASS' if g2_pass else 'FAIL'}")
log(f"G3: census done, {len(found)} circuits found, "
    f"{'NONE avoids both branch points (confirmed)' if not avoid_both_branch else str(len(avoid_both_branch))+' circuits avoid both (guess falsified)'}, "
    f"unexpected dot values: {len(unexpected)}")
log(f"G4: PASS")

with open(_here("s7_cell_holonomy_coupling_circuit_results.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(out_lines))

print("\n\nDONE. Results written.")
