"""
Preregistered gate check: dimension-ladder recursion for regular simplex
partitions of spheres. All arithmetic exact via sympy (Rational / sqrt).

Gates G1-G5 as specified. Results written to
s1_ladder_recursion_check_results.txt in this same folder.
"""

import sympy as sp
from sympy import Rational, sqrt, simplify, symbols, pi, nsimplify, S
from itertools import combinations

lines = []

def log(s=""):
    print(s)
    lines.append(str(s))


# ---------------------------------------------------------------------------
# G1: regular simplex ladder
# ---------------------------------------------------------------------------
# Construction: for n = 1,2,3,4, take the n+2 standard basis vectors of
# R^{n+2}, subtract the centroid c = (1/(n+2)) * sum(e_i). The resulting
# n+2 vectors lie in the hyperplane {x : sum(x)=0}, which is an n+1
# dimensional subspace of R^{n+2} (isometrically embedded — pairwise dot
# products computed in the ambient R^{n+2} coordinates equal the dot
# products in the restricted n+1-dim subspace, since the embedding is an
# isometry onto that subspace). Normalize each vector to unit length and
# check pairwise cosine.

log("=== G1: simplex ladder — pairwise cos exactly -1/(n+1) ===")
g1_pass = True
for n in [1, 2, 3, 4]:
    m = n + 2  # number of vertices, ambient dimension used for embedding
    # e_i as sympy Matrix column vectors in R^m
    basis = [sp.Matrix([1 if i == j else 0 for i in range(m)]) for j in range(m)]
    centroid = sum(basis, sp.zeros(m, 1)) * Rational(1, m)
    raw = [b - centroid for b in basis]  # unnormalized vertex vectors, length n+2
    # norm^2 of each raw vector (should be (n+1)/(n+2) exactly)
    norm2 = simplify((raw[0].T * raw[0])[0, 0])
    expected_norm2 = Rational(n + 1, n + 2)
    norm2_ok = simplify(norm2 - expected_norm2) == 0
    unit_vecs = [v / sqrt(norm2) for v in raw]

    all_ok = True
    sample_dots = []
    for i, j in combinations(range(m), 2):
        dot = simplify((unit_vecs[i].T * unit_vecs[j])[0, 0])
        expected = Rational(-1, n + 1)
        ok = simplify(dot - expected) == 0
        all_ok = all_ok and ok
        if len(sample_dots) < 1:
            sample_dots.append(dot)

    status = "PASS" if all_ok and norm2_ok else "FAIL"
    g1_pass = g1_pass and all_ok and norm2_ok
    log(f"n={n}: vertices={m}, ambient_dim_used={m} (subspace dim n+1={n+1}), "
        f"raw_norm2={norm2} (expected {expected_norm2}), "
        f"sample_pairwise_cos={sample_dots[0] if sample_dots else 'NA'} "
        f"(expected {Rational(-1, n+1)}) -> {status}")

log(f"G1 OVERALL: {'PASS' if g1_pass else 'FAIL'}")
log("")


# ---------------------------------------------------------------------------
# G2: angle formula cos alpha = c/(1+c), c = -1/(n+1)
# ---------------------------------------------------------------------------
log("=== G2: spherical angle at vertex A among 3 simplex vertices ===")
g2_pass = True
g2_expected = {2: Rational(-1, 2), 3: Rational(-1, 3), 4: Rational(-1, 4)}
for n in [2, 3, 4]:
    m = n + 2
    basis = [sp.Matrix([1 if i == j else 0 for i in range(m)]) for j in range(m)]
    centroid = sum(basis, sp.zeros(m, 1)) * Rational(1, m)
    raw = [b - centroid for b in basis]
    norm2 = simplify((raw[0].T * raw[0])[0, 0])
    unit_vecs = [v / sqrt(norm2) for v in raw]

    A, B, C = unit_vecs[0], unit_vecs[1], unit_vecs[2]
    AB = simplify((A.T * B)[0, 0])
    AC = simplify((A.T * C)[0, 0])
    u = B - AB * A
    w = C - AC * A
    u_dot_w = simplify((u.T * w)[0, 0])
    u_norm = sqrt(simplify((u.T * u)[0, 0]))
    w_norm = sqrt(simplify((w.T * w)[0, 0]))
    cos_alpha = simplify(u_dot_w / (u_norm * w_norm))

    c = Rational(-1, n + 1)
    formula_val = simplify(c / (1 + c))
    expected = g2_expected[n]

    ok_formula = simplify(cos_alpha - formula_val) == 0
    ok_expected = simplify(cos_alpha - expected) == 0
    ok = ok_formula and ok_expected
    g2_pass = g2_pass and ok

    status = "PASS" if ok else "FAIL"
    log(f"n={n}: cos_alpha={cos_alpha}, formula c/(1+c)={formula_val}, "
        f"expected={expected} -> {status}")

log(f"G2 OVERALL: {'PASS' if g2_pass else 'FAIL'}")
log("")


# ---------------------------------------------------------------------------
# G3: Mobius recursion, symbolic n
# ---------------------------------------------------------------------------
log("=== G3: Mobius recursion c(n) = -1/(n+1), map x/(1-x) sends -1/n -> -1/(n+1) ===")
n_sym = symbols('n', positive=True, integer=True)

expr1 = simplify(
    (Rational(-1, 1) / (n_sym + 1)) / (1 + (Rational(-1, 1) / (n_sym + 1)))
    - (Rational(-1, 1) / n_sym)
)
g3a_pass = (expr1 == 0)
log(f"(a) simplify( c(n)/(1+c(n)) - (-1/n) ) = {expr1} -> {'PASS' if g3a_pass else 'FAIL'}")

x = Rational(-1, 1) / n_sym  # x = -1/n
mobius = x / (1 - x)
expr2 = simplify(mobius - (Rational(-1, 1) / (n_sym + 1)))
g3b_pass = (expr2 == 0)
log(f"(b) simplify( x/(1-x) at x=-1/n  -  (-1/(n+1)) ) = {expr2} -> {'PASS' if g3b_pass else 'FAIL'}")

g3_pass = g3a_pass and g3b_pass
log(f"G3 OVERALL: {'PASS' if g3_pass else 'FAIL'}")
log("")


# ---------------------------------------------------------------------------
# G4: S^2 closure
# ---------------------------------------------------------------------------
log("=== G4: S^2 closure, alpha = 2*pi/3 exactly ===")
alpha = Rational(2, 3) * pi
E = simplify(3 * alpha - pi)
g4a_pass = simplify(E - pi) == 0
g4b_pass = simplify(4 * E - 4 * pi) == 0
g4_pass = g4a_pass and g4b_pass
log(f"alpha = {alpha}")
log(f"E = 3*alpha - pi = {E}, expected pi -> {'PASS' if g4a_pass else 'FAIL'}")
log(f"4*E = {simplify(4*E)}, expected 4*pi -> {'PASS' if g4b_pass else 'FAIL'}")
log(f"G4 OVERALL: {'PASS' if g4_pass else 'FAIL'}")
log("")


# ---------------------------------------------------------------------------
# G5: cube {+-1}^3, 8=4x2, dual tetrahedra, exhaustive
# ---------------------------------------------------------------------------
log("=== G5: cube vertices {+-1}^3, body diagonals, octants, dual tetrahedra ===")

verts = []
for x_ in [1, -1]:
    for y_ in [1, -1]:
        for z_ in [1, -1]:
            verts.append((x_, y_, z_))
assert len(verts) == 8

# (a) body-diagonal directions: pair v with -v
pairs = set()
used = set()
for v in verts:
    if v in used:
        continue
    negv = tuple(-c for c in v)
    assert negv in verts
    pairs.add(frozenset([v, negv]))
    used.add(v)
    used.add(negv)
g5a_pass = (len(pairs) == 4)
log(f"(a) number of antipodal body-diagonal pairs = {len(pairs)} -> "
    f"{'PASS' if g5a_pass else 'FAIL'}")

# (b) each of 8 open octants contains exactly one vertex
octant_signs = set()
for v in verts:
    signs = tuple(1 if c > 0 else -1 for c in v)  # all coords are +-1, never 0
    octant_signs.add(signs)
g5b_pass = (len(octant_signs) == 8)
log(f"(b) distinct octant sign-patterns occupied = {len(octant_signs)} (of 8) -> "
    f"{'PASS' if g5b_pass else 'FAIL'}")

# (c) EXHAUSTIVE over all C(8,4)=70 four-subsets: regular tetrahedron iff
# all 6 pairwise squared distances equal.
def sq_dist(p, q):
    return sum((a - b) ** 2 for a, b in zip(p, q))

regular_subsets = []
all_subsets = list(combinations(verts, 4))
assert len(all_subsets) == 70
for subset in all_subsets:
    dists = [sq_dist(a, b) for a, b in combinations(subset, 2)]
    if len(set(dists)) == 1:
        regular_subsets.append(subset)

log(f"(c) total 4-subsets checked = {len(all_subsets)} (expected 70)")
log(f"(c) regular-tetrahedron subsets found = {len(regular_subsets)} (expected 2)")

def parity_of(v):
    # number of -1 coordinates, mod 2
    return sum(1 for c in v if c == -1) % 2

parity_classes_found = []
for subset in regular_subsets:
    parities = set(parity_of(v) for v in subset)
    log(f"    subset={subset}, parities={parities}, sq_dist(each pair)={sq_dist(subset[0], subset[1])}")
    parity_classes_found.append(parities)

g5c_count_pass = (len(regular_subsets) == 2)
g5c_parity_pass = False
if len(regular_subsets) == 2:
    # each subset should be pure-parity (all same parity within subset),
    # and the two subsets should be the even class and the odd class
    p0 = parity_classes_found[0]
    p1 = parity_classes_found[1]
    each_pure = (len(p0) == 1) and (len(p1) == 1)
    complementary = each_pure and (p0 != p1)
    g5c_parity_pass = each_pure and complementary

g5c_pass = g5c_count_pass and g5c_parity_pass
log(f"(c) count==2 -> {'PASS' if g5c_count_pass else 'FAIL'}; "
    f"parity structure (pure even / pure odd, complementary) -> "
    f"{'PASS' if g5c_parity_pass else 'FAIL'}")

g5_pass = g5a_pass and g5b_pass and g5c_pass
log(f"G5 OVERALL: {'PASS' if g5_pass else 'FAIL'}")
log("")

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
log("=== SUMMARY ===")
log(f"G1 (simplex ladder pairwise cos): {'PASS' if g1_pass else 'FAIL'}")
log(f"G2 (angle formula cos a = c/(1+c)): {'PASS' if g2_pass else 'FAIL'}")
log(f"G3 (Mobius recursion, symbolic n): {'PASS' if g3_pass else 'FAIL'}")
log(f"G4 (S^2 closure): {'PASS' if g4_pass else 'FAIL'}")
log(f"G5 (8=4x2 and dual tetrahedra, exhaustive C(8,4)=70): {'PASS' if g5_pass else 'FAIL'}")

out_path = ("d:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/W3升维阶梯/"
            "s1_ladder_recursion_check_results.txt")
with open(out_path, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
    f.write("\n")

print(f"\nResults written to: {out_path}")
