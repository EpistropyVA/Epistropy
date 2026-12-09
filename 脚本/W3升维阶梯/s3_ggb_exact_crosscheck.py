# -*- coding: utf-8 -*-
"""
Exact symbolic cross-check of GeoGebra construction coordinates.
All arithmetic via sympy Rational/sqrt — no floating point.
"""
from sympy import (Rational, sqrt, simplify, nsimplify, Matrix, factorint,
                    S, Abs, together, radsimp, symbols)

out_lines = []
def log(*args):
    line = " ".join(str(a) for a in args)
    out_lines.append(line)

R = Rational

# ---------- INPUT DATA ----------
e7 = Matrix([0, 0, 1])
E1 = Matrix([0, 2*sqrt(2)/3, -R(1,3)])
E2 = Matrix([sqrt(6)/3, -sqrt(2)/3, -R(1,3)])
E4 = Matrix([-sqrt(6)/3, -sqrt(2)/3, -R(1,3)])
E3 = Matrix([sqrt(2)/2, sqrt(6)/6, -1/sqrt(3)])
E5 = Matrix([-sqrt(2)/2, sqrt(6)/6, -1/sqrt(3)])
E6 = Matrix([0, -sqrt(6)/3, -1/sqrt(3)])
E7 = Matrix([0, -sqrt(6)/3, -1/sqrt(3)])  # duplicate of E6

F_e7 = Matrix([0, 0, 0])
F_e1 = Matrix([0, 1, 0])
F_e2 = Matrix([sqrt(3)/2, -R(1,2), 0])
F_e4 = Matrix([-sqrt(3)/2, -R(1,2), 0])
F_e3 = Matrix([sqrt(3)/4, R(1,4), 0])
F_e5 = Matrix([-sqrt(3)/4, R(1,4), 0])
F_e6 = Matrix([0, -R(1,2), 0])

pts = {
    "e7": e7, "E1": E1, "E2": E2, "E4": E4, "E3": E3, "E5": E5, "E6": E6,
}
flat = {
    "F_e7": F_e7, "F_e1": F_e1, "F_e2": F_e2, "F_e4": F_e4,
    "F_e3": F_e3, "F_e5": F_e5, "F_e6": F_e6,
}

def sq(v):
    return simplify(v.dot(v))

def dot(a, b):
    return simplify(a.dot(b))

def dist2(a, b):
    return simplify((a-b).dot(a-b))

log("="*70)
log("GATE 1: sphere membership |v|^2 = 1 exactly")
log("="*70)
g1_pass = True
for name, v in pts.items():
    val = sq(v)
    ok = simplify(val - 1) == 0
    g1_pass = g1_pass and ok
    log(f"  |{name}|^2 = {val}   -> {'PASS' if ok else 'FAIL'}")
log(f"G1 OVERALL: {'PASS' if g1_pass else 'FAIL'}")

log("")
log("="*70)
log("GATE 2: e7 dot products with base trio / mid trio")
log("="*70)
expected_base = -R(1,3)
expected_mid = -1/sqrt(3)
g2_pass = True
for name in ["E1", "E2", "E4"]:
    v = dot(e7, pts[name])
    ok = simplify(v - expected_base) == 0
    g2_pass = g2_pass and ok
    log(f"  e7.{name} = {v}  (expect -1/3)  -> {'PASS' if ok else 'FAIL'}")
for name in ["E3", "E5", "E6"]:
    v = dot(e7, pts[name])
    ok = simplify(v - expected_mid) == 0
    g2_pass = g2_pass and ok
    log(f"  e7.{name} = {v}  (expect -1/sqrt(3))  -> {'PASS' if ok else 'FAIL'}")
log(f"G2 (e7 rows) OVERALL: {'PASS' if g2_pass else 'FAIL'}")

log("")
log("-- Full 7x7 exact Gram matrix (order: e7,E1,E2,E4,E3,E5,E6) --")
order = ["e7", "E1", "E2", "E4", "E3", "E5", "E6"]
gram = {}
for i, ni in enumerate(order):
    row = []
    for j, nj in enumerate(order):
        v = dot(pts[ni], pts[nj])
        gram[(ni, nj)] = v
        row.append(str(v))
    log(f"  {ni:4s}: " + "  ".join(f"{x:>12s}" for x in row))

log("")
log("-- 21 pairwise dot products (i<j), classified by exact value --")
from itertools import combinations
value_census = {}
pair_list = []
for a, b in combinations(order, 2):
    v = gram[(a, b)]
    pair_list.append((a, b, v))
    key = str(v)
    value_census.setdefault(key, []).append((a, b))

for a, b, v in pair_list:
    log(f"  {a}-{b}: {v}")

log("")
log("-- Census of distinct dot values with multiplicities --")
for key, pairs in value_census.items():
    log(f"  value = {key:20s}  multiplicity = {len(pairs)}   pairs = {pairs}")

log("")
log("="*70)
log("GATE 3: two-circle structure (base trio, mid trio)")
log("="*70)
# base trio at z=-1/3
base_names = ["E1", "E2", "E4"]
mid_names = ["E3", "E5", "E6"]

for label, names in [("base", base_names), ("mid", mid_names)]:
    zs = [pts[n][2] for n in names]
    z_common = zs[0]
    z_ok = all(simplify(z - z_common) == 0 for z in zs)
    log(f"  {label} trio z-values: {zs}  same-z: {z_ok}")
    # radius^2 relative to axis z (center (0,0,z))
    r2s = []
    for n in names:
        v = pts[n]
        r2 = simplify(v[0]**2 + v[1]**2)
        r2s.append(r2)
    log(f"  {label} trio radius^2 (from axis) values: {r2s}")
    # side lengths (equilateral check)
    sides = []
    for a, b in combinations(names, 2):
        d2 = dist2(pts[a], pts[b])
        sides.append((a, b, d2))
    log(f"  {label} trio side-length^2: {sides}")
    equal = all(simplify(sides[0][2] - s[2]) == 0 for s in sides)
    log(f"  {label} trio equilateral: {equal}")

expected_base_r2 = R(8,9)
expected_mid_r2 = R(2,3)
base_r2_actual = simplify(pts["E1"][0]**2 + pts["E1"][1]**2)
mid_r2_actual = simplify(pts["E3"][0]**2 + pts["E3"][1]**2)
log(f"  base radius^2 = {base_r2_actual}  expect 8/9  -> {'PASS' if simplify(base_r2_actual-expected_base_r2)==0 else 'FAIL'}")
log(f"  mid radius^2 = {mid_r2_actual}  expect 2/3  -> {'PASS' if simplify(mid_r2_actual-expected_mid_r2)==0 else 'FAIL'}")
log(f"  base z = {pts['E1'][2]}  expect -1/3")
log(f"  mid z = {pts['E3'][2]}  expect -1/sqrt(3)")

log("")
log("="*70)
log("GATE 4: chain / tiling")
log("="*70)
e7_lower = e7 - Matrix([0,0,1])
log(f"  e7prime = e7 - (0,0,1) = {list(e7_lower)}  -> {'PASS (origin)' if e7_lower == Matrix([0,0,0]) else 'FAIL'}")

# sphere s2: center (0,0,1), radius 1. Does it pass through origin?
center_s2 = Matrix([0,0,1])
dist2_origin_center = dist2(Matrix([0,0,0]), center_s2)
log(f"  |origin - center_s2|^2 = {dist2_origin_center}  expect 1  -> {'PASS' if simplify(dist2_origin_center-1)==0 else 'FAIL'}")

# intersection circle of two unit spheres centered (0,0,0) and (0,0,1)
# sphere1: x^2+y^2+z^2=1 ; sphere2: x^2+y^2+(z-1)^2=1
# subtract: z^2 - (z-1)^2 = 0 -> 2z-1=0 -> z=1/2
z_int = symbols('z_int')
z_sol = R(1,2)
log(f"  intersection circle z = 1/2 (solved from sphere subtraction)")
r2_int = simplify(1 - z_sol**2)
log(f"  intersection circle radius^2 = 1 - (1/2)^2 = {r2_int}  expect 3/4")

known_constants = {
    "1/3": R(1,3), "1/sqrt(3)": 1/sqrt(3), "2sqrt2/3": 2*sqrt(2)/3,
    "sqrt6/3": sqrt(6)/3, "1/2": R(1,2), "8/9": R(8,9), "2/3": R(2,3)
}
log("  checking z=1/2 and r^2=3/4 against known constant set:")
for label, val in [("z=1/2", z_sol), ("r^2=3/4", r2_int)]:
    matches = [k for k, kv in known_constants.items() if simplify(val - kv) == 0]
    log(f"    {label}: matches = {matches if matches else 'NONE'}")

log("")
log("="*70)
log("GATE 5: coincidence census of all constructible circles")
log("="*70)

def circle_params(names, pt_source, label):
    """Return (axis, center, radius^2, plane_z_or_None) for 3 points assumed
    to share z (axis = z-axis through centroid-like computed center)."""
    p1, p2, p3 = [pt_source[n] for n in names]
    z1, z2, z3 = p1[2], p2[2], p3[2]
    same_z = simplify(z1-z2) == 0 and simplify(z1-z3) == 0
    if not same_z:
        return None
    z = z1
    # since points are images of a 3-fold symmetric set about z-axis in this
    # construction, axis = z-axis, center = (0,0,z)
    center = Matrix([0,0,z])
    r2 = simplify((p1[0]-center[0])**2 + (p1[1]-center[1])**2)
    # verify all 3 equidistant from (0,0,z)
    r2b = simplify((p2[0])**2+(p2[1])**2)
    r2c = simplify((p3[0])**2+(p3[1])**2)
    consistent = simplify(r2-r2b)==0 and simplify(r2-r2c)==0
    return {"label": label, "axis": "z-axis (0,0,t)", "center": center,
            "r2": r2, "z": z, "consistent": consistent}

circles = []
circles.append(circle_params(["F_e3","F_e5","F_e6"], flat, "flat_mid (F_e3,F_e5,F_e6)"))
circles.append(circle_params(["F_e1","F_e2","F_e4"], flat, "flat_base (F_e1,F_e2,F_e4)"))
circles.append(circle_params(["E1","E2","E4"], pts, "curved_base (E1,E2,E4)"))
circles.append(circle_params(["E3","E5","E6"], pts, "curved_mid (E3,E5,E6)"))

# shifted copies (z - 1)
def shift_circle(c, label):
    c2 = dict(c)
    c2["label"] = label
    c2["center"] = c["center"] - Matrix([0,0,1])
    c2["z"] = simplify(c["z"] - 1)
    return c2

circles.append(shift_circle(circles[2], "curved_base_shifted (z-1)"))
circles.append(shift_circle(circles[3], "curved_mid_shifted (z-1)"))

# sphere-sphere intersection circle
circles.append({"label": "sphere_sphere_intersection", "axis": "z-axis (0,0,t)",
                 "center": Matrix([0,0,z_sol]), "r2": r2_int, "z": z_sol, "consistent": True})

log("-- Circle table (axis, center, radius^2, plane z) --")
for c in circles:
    log(f"  {c['label']:35s}  center={list(c['center'])}  r2={c['r2']}  z={c['z']}  consistent={c['consistent']}")

log("")
log("-- Pairwise relations (coincide / congruent / concentric-axis) --")
for i in range(len(circles)):
    for j in range(i+1, len(circles)):
        a, b = circles[i], circles[j]
        same_center = (a["center"] - b["center"]) == Matrix([0,0,0])
        same_r2 = simplify(a["r2"] - b["r2"]) == 0
        coincide = same_center and same_r2
        congruent_diff_pos = same_r2 and not same_center
        concentric = True  # all circles here share z-axis by construction
        rel = []
        if coincide: rel.append("COINCIDE")
        if congruent_diff_pos: rel.append("CONGRUENT(diff plane)")
        if concentric: rel.append("CONCENTRIC-AXIS")
        log(f"  {a['label']} <-> {b['label']}: {rel}")

log("")
log("="*70)
log("GATE 6: projection collapse (drop z) + ratio chain")
log("="*70)
base_r2_proj = base_r2_actual  # 8/9, projection just drops z, r2 in xy unaffected
mid_r2_proj = mid_r2_actual    # 2/3
log(f"  curved base trio projected r^2 = {base_r2_proj} (expect 8/9)")
log(f"  curved mid trio projected r^2 = {mid_r2_proj} (expect 2/3)")

flat_fano_r2_outer = simplify(F_e1[0]**2 + F_e1[1]**2)  # should be 1
flat_fano_r2_inner = simplify(F_e3[0]**2 + F_e3[1]**2)  # should be 1/4
log(f"  flat Fano outer trio r^2 = {flat_fano_r2_outer} (radius 1)")
log(f"  flat Fano inner trio r^2 = {flat_fano_r2_inner} (radius 1/2 => r^2=1/4)")

match_base = simplify(base_r2_proj - flat_fano_r2_outer)==0 or simplify(base_r2_proj-flat_fano_r2_inner)==0
match_mid = simplify(mid_r2_proj - flat_fano_r2_outer)==0 or simplify(mid_r2_proj-flat_fano_r2_inner)==0
log(f"  base projected coincides with a flat Fano circle: {match_base} (expect False)")
log(f"  mid projected coincides with a flat Fano circle: {match_mid} (expect False)")

log("")
log("-- Ratio chain of all four radii^2: 1 : 8/9 : 2/3 : 1/4 --")
radii2 = [S(1), R(8,9), R(2,3), R(1,4)]
labels4 = ["flat_outer(r^2=1)", "curved_base(r^2=8/9)", "curved_mid(r^2=2/3)", "flat_inner(r^2=1/4)"]
for i in range(len(radii2)):
    for j in range(i+1, len(radii2)):
        ratio = simplify(radii2[i]/radii2[j])
        num, den = ratio.as_numer_denom()
        fn = factorint(int(num)) if num.is_Integer else num
        fd = factorint(int(den)) if den.is_Integer else den
        log(f"  {labels4[i]} / {labels4[j]} = {ratio}   numerator_factors={fn}  denom_factors={fd}")

log("")
log("="*70)
log("GATE 7: mid-plane surface / central projection check")
log("="*70)
# flat triangle vertices at height z=-1/sqrt(3) (i.e. take xy of F-like corners
# but per problem statement: (sqrt2/2, sqrt6/6), (-sqrt2/2, sqrt6/6), (0,-sqrt6/3) at height -1/sqrt(3)
corners_xy = {
    "c3": (sqrt(2)/2, sqrt(6)/6),
    "c5": (-sqrt(2)/2, sqrt(6)/6),
    "c6": (0, -sqrt(6)/3),
}
h = -1/sqrt(3)
target = {"c3": E3, "c5": E5, "c6": E6}
for name, (fx, fy) in corners_xy.items():
    fz = h
    fn = sqrt(simplify(fx**2 + fy**2 + fz**2))
    fn_simpl = simplify(fn)
    projected = Matrix([simplify(fx/fn_simpl), simplify(fy/fn_simpl), simplify(fz/fn_simpl)])
    matches = simplify(projected - target[name]) == Matrix([0,0,0])
    log(f"  corner {name}: raw=({fx},{fy},{fz})  fn={fn_simpl}  projected={list(projected)}")
    log(f"    matches {name}-target ({list(target[name])}): {matches}")
    log(f"    fn at corner = 1 exactly: {simplify(fn_simpl - 1) == 0}")

log("")
log("="*70)
log("SUMMARY")
log("="*70)
log(f"G1 sphere membership: {'PASS' if g1_pass else 'FAIL'}")
log(f"G2 e7 dot products: {'PASS' if g2_pass else 'FAIL'}")
log("G3 two-circle structure: see detail above (radii/equilateral checks)")
log("G4 chain/tiling: see detail above")
log("G5 coincidence census: see table above")
log("G6 projection collapse: see ratios above")
log("G7 mid-plane surface: see detail above")

with open(__file__.rsplit("s3_ggb_exact_crosscheck.py",1)[0] + "s3_ggb_exact_crosscheck_results.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(out_lines))

print("DONE - wrote results file")
