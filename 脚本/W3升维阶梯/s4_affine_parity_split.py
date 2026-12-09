"""
s4_affine_parity_split.py

Preregistered gates (exact integer arithmetic, no floats):

G1 (parity homomorphism): wt(a^b) == wt(a)+wt(b) mod 2 for ALL 64 pairs.
G2 (translation split): T_even = {000,110,101,011} closed under xor, Klein V4;
    T_odd = {100,010,001,111} is the nontrivial coset; odd^odd=even, odd^even=odd
    exhaustively; exact set-equality check on T_odd.
G3 (point-group parity preservation): reduce all 48 Oh signed-permutation matrices
    mod 2 -> permutation matrices (S3 images with multiplicity); verify every
    reduced matrix preserves parity(v) for all v in F2^3 (48x8 cases); report
    kernel size of reduction Oh -> S3 (expect 8).
G4 (no linear swap, affine supplies): T_even/T_odd sizes 3 vs 4 already forbid
    wholesale swap; pointwise checks: no reduced point-group element changes any
    vector's parity (subsumed by G3); every odd translation changes every
    vector's parity (8x4=32 cases); every even translation preserves every
    vector's parity (8x4 cases).
G5 (Fano origin-exclusion): for each t in F2^3, translated Fano plane with origin
    t: point set F2^3 \\ {t}, lines = {(a^t,b^t,c^t)} for standard Fano lines
    {a,b,c} with a^b^c=0, none zero. Verify: 7 points, 7 lines, each line 3
    points, each point on 3 lines, any two lines meet in exactly one point, and
    origin t is NOT among the 7 points. All 8 origins.

Results written to s4_affine_parity_split_results.txt (UTF-8) from Python.
"""

import itertools
from itertools import combinations, permutations, product

import os

def _here(name):
    """Path to a file sitting next to this script."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), name)


out_lines = []

def log(s=""):
    out_lines.append(str(s))

# -----------------------------
# Basic F2^3 setup
# -----------------------------
F2_3 = list(range(8))  # represent vectors as ints 0..7, bits = coordinates

def wt(v):
    return bin(v).count("1")

def xor(a, b):
    return a ^ b

def parity(v):
    return wt(v) % 2

log("=" * 70)
log("G1: parity homomorphism wt(a^b) == wt(a)+wt(b) mod 2, all 64 pairs")
log("=" * 70)

g1_pass = True
g1_fail_list = []
count_checked = 0
for a, b in product(F2_3, F2_3):
    count_checked += 1
    lhs = parity(xor(a, b))
    rhs = (wt(a) + wt(b)) % 2
    if lhs != rhs:
        g1_pass = False
        g1_fail_list.append((a, b, lhs, rhs))

log(f"pairs checked: {count_checked} (expect 64)")
log(f"G1 verdict: {'PASS' if g1_pass else 'FAIL'}")
if not g1_pass:
    log(f"failures: {g1_fail_list}")
log()

# -----------------------------
# G2: translation split
# -----------------------------
log("=" * 70)
log("G2: translation split into T_even (Klein V4) and T_odd (nontrivial coset)")
log("=" * 70)

T_even = [0b110, 0b101, 0b011, 0b000]  # 110,101,011,000
T_odd = [0b100, 0b010, 0b001, 0b111]   # 100,010,001,111

def fmt3(v):
    return format(v, "03b")

log(f"T_even (as declared) = {[fmt3(v) for v in T_even]}")
log(f"T_odd  (as declared) = {[fmt3(v) for v in T_odd]}")

# verify parities match labels
even_parity_ok = all(parity(v) == 0 for v in T_even)
odd_parity_ok = all(parity(v) == 1 for v in T_odd)
log(f"All T_even elements have parity 0: {even_parity_ok}")
log(f"All T_odd elements have parity 1: {odd_parity_ok}")

# verify T_even is closed under xor (subgroup)
closed = True
closure_fails = []
for x, y in product(T_even, T_even):
    r = xor(x, y)
    if r not in T_even:
        closed = False
        closure_fails.append((fmt3(x), fmt3(y), fmt3(r)))
log(f"T_even closed under xor: {closed}")
if closure_fails:
    log(f"closure failures: {closure_fails}")

# verify Klein V4 structure: identity present, every non-identity element order 2
has_identity = 0 in T_even
order2_ok = True
order_fails = []
for v in T_even:
    if v == 0:
        continue
    if xor(v, v) != 0:
        order2_ok = False
        order_fails.append(fmt3(v))
log(f"Identity (000) present in T_even: {has_identity}")
log(f"Every non-identity element of T_even has order 2 (v^v=0): {order2_ok}")
if order_fails:
    log(f"order-2 failures: {order_fails}")

is_klein_v4 = closed and has_identity and order2_ok and len(set(T_even)) == 4
log(f"T_even isomorphic to Klein V4: {is_klein_v4}")
log()

# odd^odd = even, odd^even = odd, exhaustive
oo_pass = True
oo_fail = []
for x, y in product(T_odd, T_odd):
    r = xor(x, y)
    if r not in T_even:
        oo_pass = False
        oo_fail.append((fmt3(x), fmt3(y), fmt3(r)))

oe_pass = True
oe_fail = []
for x, y in product(T_odd, T_even):
    r = xor(x, y)
    if r not in T_odd:
        oe_pass = False
        oe_fail.append((fmt3(x), fmt3(y), fmt3(r)))

log(f"odd^odd = even exhaustive check (16 pairs): {'PASS' if oo_pass else 'FAIL'}")
if oo_fail:
    log(f"failures: {oo_fail}")
log(f"odd^even = odd exhaustive check (16 pairs): {'PASS' if oe_pass else 'FAIL'}")
if oe_fail:
    log(f"failures: {oe_fail}")

# exact set equality check: T_odd as vertex set == {100,010,001,111}
declared_T_odd_set = {0b100, 0b010, 0b001, 0b111}
set_equality = set(T_odd) == declared_T_odd_set
log(f"T_odd set equality to {{100,010,001,111}}: {set_equality}")

g2_pass = (even_parity_ok and odd_parity_ok and closed and is_klein_v4
           and oo_pass and oe_pass and set_equality)
log(f"G2 verdict: {'PASS' if g2_pass else 'FAIL'}")
log()

# -----------------------------
# G3: point-group parity preservation
# -----------------------------
log("=" * 70)
log("G3: Oh (48 signed permutation matrices) mod 2 preserves parity")
log("=" * 70)

# Build all 48 signed permutation 3x3 matrices: permutations of {0,1,2} (6)
# times sign choices (+-1)^3 (8) = 48.
def mat_apply(M, v_bits):
    # v_bits: tuple of 3 ints (0/1) representing the vector's coordinates
    # apply matrix M (3x3, entries in {-1,0,1}) -> result coordinates mod 2
    res = []
    for row in M:
        s = 0
        for coeff, comp in zip(row, v_bits):
            s += coeff * comp
        res.append(s % 2)  # mod 2 reduction: -1 == 1 mod 2, so sign irrelevant mod2
    return tuple(res)

def int_to_bits(v):
    return ((v >> 2) & 1, (v >> 1) & 1, v & 1)

def bits_to_int(bits):
    return (bits[0] << 2) | (bits[1] << 1) | bits[2]

oh_matrices = []
for perm in permutations([0, 1, 2]):
    for signs in product([1, -1], repeat=3):
        M = [[0, 0, 0] for _ in range(3)]
        for i in range(3):
            M[i][perm[i]] = signs[i]
        oh_matrices.append(tuple(tuple(r) for r in M))

log(f"Total Oh matrices constructed: {len(oh_matrices)} (expect 48)")

# reduce mod 2: since entries are -1,0,1 and mod2(-1)=1, mod2(1)=1, mod2(0)=0,
# every reduced matrix mod 2 is just the underlying permutation matrix (abs value).
reduced_matrices = []
for M in oh_matrices:
    Mred = tuple(tuple(abs(x) % 2 for x in row) for row in M)
    reduced_matrices.append(Mred)

# distinct reduced matrices = images in S3 (as permutation matrices), expect 6 distinct
distinct_reduced = set(reduced_matrices)
log(f"Distinct reduced (mod 2) matrices: {len(distinct_reduced)} (expect 6, = |S3|)")

# kernel size: matrices M such that reduced(M) == identity permutation matrix
identity_perm_matrix = tuple(tuple(1 if i == j else 0 for j in range(3)) for i in range(3))
kernel = [M for M, Mred in zip(oh_matrices, reduced_matrices) if Mred == identity_perm_matrix]
log(f"Kernel size of Oh -> S3 reduction: {len(kernel)} (expect 8)")

# verify parity(Av) = parity(v) for all 48 matrices x 8 vectors = 384 cases
g3_pass = True
g3_fail = []
checked = 0
for M in oh_matrices:
    Mred = tuple(tuple(abs(x) % 2 for x in row) for row in M)
    for v in F2_3:
        checked += 1
        vb = int_to_bits(v)
        Av_bits = mat_apply(Mred, vb)
        Av = bits_to_int(Av_bits)
        if parity(Av) != parity(v):
            g3_pass = False
            g3_fail.append((M, fmt3(v), fmt3(Av)))

log(f"Total (matrix, vector) cases checked: {checked} (expect 384)")
log(f"G3 parity-preservation verdict: {'PASS' if g3_pass else 'FAIL'}")
if g3_fail:
    log(f"failures (showing up to 5): {g3_fail[:5]}")
log()

# -----------------------------
# G4: no linear swap, affine supplies parity change
# -----------------------------
log("=" * 70)
log("G4: no linear (point-group) swap of parity classes; affine (translation) supplies it")
log("=" * 70)

size_T_odd = len(T_odd)
size_T_even_nonzero = len([v for v in T_even if v != 0])  # 3 nonzero even elements
log(f"|T_odd| = {size_T_odd}, |T_even \\ {{0}}| = {size_T_even_nonzero} "
    f"-> sizes differ ({size_T_odd} != {size_T_even_nonzero}), wholesale swap already forbidden by counting")

# pointwise: no reduced point-group element changes any vector's parity (= G3 result)
g4_no_swap = g3_pass
log(f"No reduced point-group element changes any vector's parity (subsumed by G3): {g4_no_swap}")

# every odd translation changes every vector's parity: 8x4 = 32 cases
odd_change_pass = True
odd_change_fail = []
for t in T_odd:
    for v in F2_3:
        vt = xor(v, t)
        if parity(vt) == parity(v):
            odd_change_pass = False
            odd_change_fail.append((fmt3(t), fmt3(v)))
log(f"Every odd translation changes every vector's parity (32 cases): "
    f"{'PASS' if odd_change_pass else 'FAIL'}")
if odd_change_fail:
    log(f"failures: {odd_change_fail}")

# every even translation preserves every vector's parity: 8x4 = 32 cases
even_preserve_pass = True
even_preserve_fail = []
for t in T_even:
    for v in F2_3:
        vt = xor(v, t)
        if parity(vt) != parity(v):
            even_preserve_pass = False
            even_preserve_fail.append((fmt3(t), fmt3(v)))
log(f"Every even translation preserves every vector's parity (32 cases): "
    f"{'PASS' if even_preserve_pass else 'FAIL'}")
if even_preserve_fail:
    log(f"failures: {even_preserve_fail}")

g4_pass = g4_no_swap and odd_change_pass and even_preserve_pass
log(f"G4 verdict: {'PASS' if g4_pass else 'FAIL'}")
log()

# -----------------------------
# G5: Fano origin-exclusion
# -----------------------------
log("=" * 70)
log("G5: Fano origin-exclusion for all 8 translated Fano planes")
log("=" * 70)

# Standard Fano lines: {a,b,c} subset of F2^3\{0}, a^b^c=0, none zero, a<b<c distinct.
nonzero = [v for v in F2_3 if v != 0]
standard_lines = []
seen = set()
for a, b, c in combinations(nonzero, 3):
    if xor(xor(a, b), c) == 0:
        line = frozenset([a, b, c])
        if line not in seen:
            seen.add(line)
            standard_lines.append(line)

log(f"Standard Fano lines found: {len(standard_lines)} (expect 7)")
log(f"Lines: {[sorted(fmt3(x) for x in l) for l in standard_lines]}")

g5_pass = True
g5_report = []

for t in F2_3:
    # point set: F2^3 \ {t}
    points = [v for v in F2_3 if v != t]
    # translated lines: for standard line {a,b,c}, translated = {a^t,b^t,c^t}
    trans_lines = [frozenset(xor(x, t) for x in line) for line in standard_lines]

    issues = []

    # check 7 points, 7 lines
    if len(points) != 7:
        issues.append(f"point count {len(points)} != 7")
    if len(trans_lines) != 7:
        issues.append(f"line count {len(trans_lines)} != 7")

    # each line has exactly 3 points, all within point set
    for line in trans_lines:
        if len(line) != 3:
            issues.append(f"line {sorted(fmt3(x) for x in line)} does not have 3 points")
        if not line.issubset(set(points)):
            issues.append(f"line {sorted(fmt3(x) for x in line)} not subset of points")

    # origin t not among the 7 points (trivially true since points = F2^3\{t}),
    # but also check origin not in any line (translated lines should not contain t
    # since a^t, b^t, c^t = t would require a=0 etc., but a,b,c are nonzero in
    # standard lines... verify explicitly)
    origin_excluded_from_points = t not in points
    origin_in_any_line = any(t in line for line in trans_lines)

    if not origin_excluded_from_points:
        issues.append("origin t found among the 7 points (should be excluded)")

    # each point lies on exactly 3 lines
    point_line_count = {p: 0 for p in points}
    for line in trans_lines:
        for p in line:
            if p in point_line_count:
                point_line_count[p] += 1
    bad_point_counts = {fmt3(p): c for p, c in point_line_count.items() if c != 3}
    if bad_point_counts:
        issues.append(f"points not on exactly 3 lines: {bad_point_counts}")

    # any two lines meet in exactly one point
    pair_issues = []
    for l1, l2 in combinations(trans_lines, 2):
        inter = l1 & l2
        if len(inter) != 1:
            pair_issues.append((sorted(fmt3(x) for x in l1),
                                 sorted(fmt3(x) for x in l2), len(inter)))
    if pair_issues:
        issues.append(f"line-pair intersection failures: {pair_issues}")

    ok = len(issues) == 0
    if not ok:
        g5_pass = False

    g5_report.append({
        "origin_t": fmt3(t),
        "ok": ok,
        "origin_excluded_from_points": origin_excluded_from_points,
        "origin_in_any_line": origin_in_any_line,
        "issues": issues,
    })

for rep in g5_report:
    log(f"origin t={rep['origin_t']}: valid Fano plane = {rep['ok']}, "
        f"origin excluded from points = {rep['origin_excluded_from_points']}, "
        f"origin appears in some translated line = {rep['origin_in_any_line']}")
    if rep["issues"]:
        log(f"  issues: {rep['issues']}")

log(f"G5 verdict (all 8 origins valid Fano planes with origin excluded): "
    f"{'PASS' if g5_pass else 'FAIL'}")
log()

# -----------------------------
# Final verdict table
# -----------------------------
log("=" * 70)
log("FINAL VERDICT TABLE")
log("=" * 70)
log(f"G1 (parity homomorphism, 64 pairs):          {'PASS' if g1_pass else 'FAIL'}")
log(f"G2 (translation split, Klein V4 + coset):    {'PASS' if g2_pass else 'FAIL'}")
log(f"G3 (point-group parity preservation, 384):   {'PASS' if g3_pass else 'FAIL'}")
log(f"    kernel size of Oh -> S3: {len(kernel)} (expect 8)")
log(f"G4 (no linear swap, affine supplies change): {'PASS' if g4_pass else 'FAIL'}")
log(f"G5 (Fano origin-exclusion, 8 origins):       {'PASS' if g5_pass else 'FAIL'}")
log()
all_pass = g1_pass and g2_pass and g3_pass and g4_pass and g5_pass
log(f"ALL GATES: {'PASS' if all_pass else 'MIXED/FAIL — see above as-is'}")

result_text = "\n".join(out_lines)
print(result_text)

out_path = _here("s4_affine_parity_split_results.txt")
with open(out_path, "w", encoding="utf-8") as f:
    f.write(result_text)
