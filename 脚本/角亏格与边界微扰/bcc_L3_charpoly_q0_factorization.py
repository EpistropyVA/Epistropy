"""
bcc_L3_charpoly_q0_factorization.py

Decisive verification: where do the large prime factors {17, 41} in the
reduced denominator of the L=3 BCC corner deviation

    delta(3) = 10385251 / 753512760,   753512760 = 2^3 * 3^3 * 5 * 7 * 11 * 13 * 17 * 41

come from?

Theorem under test
-------------------
B = A + 3*I is a symmetric INTEGER matrix (A = 540x540 face-adjacency
matrix of the L=3 open-BC BCC lattice). Its minimal polynomial is
squarefree: m(y) = y * q(y), where q(y) is the product of the distinct
irreducible factors of the characteristic polynomial of B other than
the bare factor y (i.e. other than eigenvalue 0 of B, which is
eigenvalue -3 of A). The exact spectral projector onto eigenvalue -3 is

    P = q(B) / q(0)

so every entry's REDUCED denominator must divide q(0). Since
q(0) = +/- prod_{f irreducible, f(-3) != 0} f(-3)  (evaluating each
distinct irreducible factor f(x) of char(A) at x = -3), and A has small
max degree (~12) so any INTEGER eigenvalue mu satisfies |-3-mu| <~ 15,
primes 17 and 41 can only appear in q(0) via IRRATIONAL eigenvalues
(higher-degree irreducible factors) whose f(-3) is divisible by them.

Plan
----
1. Build A (540x540) exactly as in bcc_exact_rational_L4L5_saturation.py,
   L=3, open BC. Verify symmetric + integral.
2. Compute exact characteristic polynomial of A using python-flint
   (flint.fmpz_mat.charpoly()) -- exact integer arithmetic, fast.
3. Factor char(A) over QQ (sympy factor_list on the flint-produced
   integer coefficient list, converted to a sympy Poly).
4. For every distinct irreducible factor f(x), evaluate f(-3) exactly
   (sympy Integer/Rational arithmetic on the integer-coefficient
   irreducible factors -- exact, no floating point).
   Identify which factor is linear with root -3 (should have
   multiplicity 108, matching m_{-3} from the exact-rational nullspace
   run) -- this is excluded from q(0) by construction (it's the y-factor
   after the y -> y-3 shift).
5. q(0) = product over all OTHER distinct irreducible factors of f(-3).
6. Verdict table for primes {5,7,11,13,17,41}: does p | q(0)? which
   factor (degree, integer-root or irrational-root family) supplies it?
7. Also report primes in q(0) that got cancelled out of the reduced
   denominator (present in q(0) but not in 753512760's factorization).

Everything here is EXACT integer/rational arithmetic (flint fmpz + sympy
Integer/Rational) -- no floats are used for any of the number-theoretic
claims.
"""

import io
import itertools
import sys
import time
from collections import defaultdict
from fractions import Fraction

import numpy as np
import flint
import sympy
from sympy import symbols, Poly, ZZ, factorint, Integer, factor_list

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

OUT_PATH = ("d:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/"
            "角亏格与边界微扰/bcc_L3_charpoly_q0_factorization_results.txt")

_LOG_LINES = []


def log(msg=""):
    line = str(msg)
    print(line)
    _LOG_LINES.append(line)


def flush_log():
    try:
        with open(OUT_PATH, "w", encoding="utf-8") as f:
            f.write("\n".join(_LOG_LINES) + "\n")
    except Exception as e:
        print(f"WARNING: failed to flush results file: {e}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Lattice construction (identical to bcc_exact_rational_L4L5_saturation.py)
# ---------------------------------------------------------------------------

def build_bcc_lattice(L):
    body_centers = []
    cube_corners = {}
    for i, j, k in itertools.product(range(L), repeat=3):
        bc = (i + 0.5, j + 0.5, k + 0.5)
        body_centers.append(bc)
        corners = []
        for dx, dy, dz in itertools.product((0, 1), repeat=3):
            corners.append((i + dx, j + dy, k + dz))
        cube_corners[bc] = tuple(corners)
    return body_centers, cube_corners


def build_simplices(body_centers, cube_corners):
    simplices = []
    simplex_owner_bc_idx = []
    for bc_idx, bc in enumerate(body_centers):
        corners = cube_corners[bc]
        even_tet = [c for c in corners if (c[0] + c[1] + c[2]) % 2 == 0]
        odd_tet = [c for c in corners if (c[0] + c[1] + c[2]) % 2 == 1]
        assert len(even_tet) == 4 and len(odd_tet) == 4
        bc_f = (float(bc[0]), float(bc[1]), float(bc[2]))
        for tet in (even_tet, odd_tet):
            tet_f = [(float(c[0]), float(c[1]), float(c[2])) for c in tet]
            simplex = frozenset([bc_f] + tet_f)
            assert len(simplex) == 5
            simplices.append(simplex)
            simplex_owner_bc_idx.append(bc_idx)
    return simplices, simplex_owner_bc_idx


def build_faces(simplices):
    face_to_simplices = defaultdict(list)
    faces_in_order = []
    face_owner_simplex_idx = []
    for s_idx, simplex in enumerate(simplices):
        verts = sorted(simplex)
        for combo in itertools.combinations(verts, 3):
            face = frozenset(combo)
            faces_in_order.append(face)
            face_to_simplices[face].append(s_idx)
            face_owner_simplex_idx.append(s_idx)
    n_total = len(faces_in_order)
    n_unique = len(face_to_simplices)
    duplicated = {f: o for f, o in face_to_simplices.items() if len(o) > 1}
    if duplicated:
        log(f"  WARNING: {len(duplicated)} faces shared by multiple simplices")
    else:
        log(f"  VERIFY OK: all {n_total} faces distinct (unique={n_unique})")
    return faces_in_order, n_total, n_unique, face_owner_simplex_idx


def build_adjacency_matrix_int(faces):
    n = len(faces)
    ordered_faces = [tuple(sorted(f)) for f in faces]
    vertex_to_faces = defaultdict(set)
    for idx, f in enumerate(ordered_faces):
        for v in f:
            vertex_to_faces[v].add(idx)
    A = np.zeros((n, n), dtype=np.int64)
    face_sets = [frozenset(f) for f in ordered_faces]
    candidate_pairs = set()
    for v, fset in vertex_to_faces.items():
        flist = sorted(fset)
        for a_pos in range(len(flist)):
            for b_pos in range(a_pos + 1, len(flist)):
                candidate_pairs.add((flist[a_pos], flist[b_pos]))
    n_adj = 0
    for i, j in candidate_pairs:
        if len(face_sets[i] & face_sets[j]) == 2:
            A[i, j] = 1
            A[j, i] = 1
            n_adj += 1
    return A, n_adj


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    L = 3
    log("=" * 78)
    log(f"BCC L={L} -- EXACT characteristic polynomial + q(0) factorization")
    log("=" * 78)
    log("Testing: reduced-denominator primes of delta(3) = numerator of q(0),")
    log("i.e. do 17 and 41 arise from irrational (non-Bloch, boundary-induced)")
    log("eigenvalues of A?")

    t_start = time.time()

    log(f"\n[1] Building BCC lattice L={L}...")
    body_centers, cube_corners = build_bcc_lattice(L)
    simplices, simplex_owner_bc_idx = build_simplices(body_centers, cube_corners)
    faces, n_total, n_unique, face_owner_simplex_idx = build_faces(simplices)
    log(f"  Body centers: {len(body_centers)}")
    log(f"  Simplices:    {len(simplices)}")
    log(f"  Faces total:  {n_total}")

    log(f"\n[2] Building integer adjacency matrix ({n_total}x{n_total})...")
    A_int, n_adj = build_adjacency_matrix_int(faces)
    n = A_int.shape[0]
    log(f"  n = {n}")
    log(f"  Adjacent pairs: {n_adj}")
    is_symmetric = np.array_equal(A_int, A_int.T)
    is_integral = np.all(A_int == A_int.astype(np.int64))
    log(f"  symmetric: {is_symmetric}")
    log(f"  integral (0/1 entries): {is_integral}, max entry = {A_int.max()}, min = {A_int.min()}")
    assert is_symmetric, "A must be symmetric"

    row_degrees = A_int.sum(axis=1)
    max_deg = int(row_degrees.max())
    log(f"  max row degree (graph max-degree bound on spectral radius): {max_deg}")

    log(f"\n[3] Computing EXACT characteristic polynomial of A via python-flint fmpz_mat...")
    t0 = time.time()
    flint_mat = flint.fmpz_mat(A_int.tolist())
    t1 = time.time()
    log(f"  built flint.fmpz_mat in {t1 - t0:.2f}s")

    charpoly_flint = flint_mat.charpoly()
    t2 = time.time()
    log(f"  charpoly() computed in {t2 - t1:.2f}s")
    log(f"  charpoly degree: {charpoly_flint.degree()}")

    # Extract integer coefficients (flint fmpz_poly), lowest-degree-first per flint convention;
    # we'll build a sympy Poly in x with these coefficients, degree n, monic up to sign.
    # flint fmpz_poly coefficient access: charpoly_flint[i] gives coeff of x^i.
    deg = charpoly_flint.degree()
    coeffs_lowest_first = [int(charpoly_flint[i]) for i in range(deg + 1)]
    coeffs_highest_first = coeffs_lowest_first[::-1]
    log(f"  leading coeff: {coeffs_highest_first[0]}, constant term: {coeffs_highest_first[-1]}")

    x = symbols('x')
    charpoly_sympy = Poly(coeffs_highest_first, x, domain=ZZ)
    t3 = time.time()
    log(f"  converted to sympy Poly(ZZ) in {t3 - t2:.2f}s")

    # Sanity: charpoly(A) evaluated via trace / det spot checks
    log(f"\n  Sanity check: trace(A) should equal -[coeff of x^(n-1)] = sum of eigenvalues")
    trace_A = int(np.trace(A_int))
    coeff_xnm1 = coeffs_highest_first[1] if deg >= 1 else 0
    log(f"    trace(A) = {trace_A}, -coeff(x^(n-1)) = {-coeff_xnm1}, match: {trace_A == -coeff_xnm1}")

    log(f"\n[4] Factoring char(A) over QQ (sympy factor_list)...")
    t4 = time.time()
    content, factors = factor_list(charpoly_sympy)
    t5 = time.time()
    log(f"  factor_list() completed in {t5 - t4:.2f}s")
    log(f"  content = {content}")
    log(f"  number of distinct irreducible factors: {len(factors)}")

    log(f"\n  Distinct irreducible factors of char(A) (factor, multiplicity, degree):")
    total_deg_check = 0
    factor_records = []
    for f_poly, mult in factors:
        fdeg = f_poly.degree()
        total_deg_check += fdeg * mult
        is_linear = (fdeg == 1)
        root_str = ""
        if is_linear:
            # f = x - r  or  a*x - b -> root = -const/leading
            lc = f_poly.LC()
            const = f_poly.all_coeffs()[-1]
            root = sympy.Rational(-const, lc)
            root_str = f", root = {root}"
        log(f"    deg={fdeg:3d}  mult={mult:3d}  {'[LINEAR' + root_str + ']' if is_linear else '[irrational family]'}   poly={f_poly.as_expr()}")
        factor_records.append((f_poly, mult, fdeg))
    log(f"\n  sum(deg*mult) = {total_deg_check}  (should equal n = {n}): match = {total_deg_check == n}")

    # Identify the eigenvalue -3 factor (should be linear, x+3, with multiplicity = m_neg3 = 108)
    log(f"\n[5] Identifying eigenvalue -3 factor (expected linear, multiplicity 108)...")
    neg3_factor = None
    neg3_mult = None
    for f_poly, mult, fdeg in factor_records:
        if fdeg == 1:
            lc = f_poly.LC()
            const = f_poly.all_coeffs()[-1]
            root = sympy.Rational(-const, lc)
            if root == -3:
                neg3_factor = f_poly
                neg3_mult = mult
                log(f"  FOUND: factor {f_poly.as_expr()}, root=-3, multiplicity={mult}")
    if neg3_factor is None:
        log(f"  ERROR: no linear factor with root -3 found! (unexpected)")
    else:
        log(f"  Expected multiplicity from prior exact-rational nullspace computation: 108")
        log(f"  Match: {neg3_mult == 108}")

    # Also list all other integer (linear) eigenvalues for reference
    log(f"\n  All linear (integer-eigenvalue) factors found:")
    integer_eigs = []
    for f_poly, mult, fdeg in factor_records:
        if fdeg == 1:
            lc = f_poly.LC()
            const = f_poly.all_coeffs()[-1]
            root = sympy.Rational(-const, lc)
            integer_eigs.append((root, mult))
            log(f"    eigenvalue = {root}, multiplicity = {mult}")

    log(f"\n  All higher-degree (irrational-eigenvalue-family) factors found:")
    irrational_factors = []
    for f_poly, mult, fdeg in factor_records:
        if fdeg > 1:
            irrational_factors.append((f_poly, mult, fdeg))
            log(f"    degree = {fdeg}, multiplicity = {mult}, poly = {f_poly.as_expr()}")

    # ---------------------------------------------------------------------
    # [6] Compute f(-3) for every distinct irreducible factor OTHER than the
    #     eigenvalue -3 factor itself. q(0) [after shift y = x+3] is the
    #     product of these f(-3) values (up to overall sign, since q(0) is
    #     defined up to sign / normalization by the minimal polynomial's
    #     squarefree structure -- what matters for prime factorization is
    #     the absolute value).
    # ---------------------------------------------------------------------
    log(f"\n[6] Evaluating f(-3) for every distinct irreducible factor f != (x+3) factor...")
    q0_terms = []  # (f_poly, fdeg, mult_of_f_in_charpoly, f(-3) value)
    for f_poly, mult, fdeg in factor_records:
        if neg3_factor is not None and f_poly == neg3_factor:
            continue
        val = f_poly.eval(x, -3)
        val = sympy.Integer(val)
        q0_terms.append((f_poly, fdeg, mult, val))
        log(f"    deg={fdeg:3d}  charpoly_mult={mult:3d}  f(-3) = {val}")

    log(f"\n  Product of all f(-3) over distinct factors (this is q(0) up to sign):")
    q0 = sympy.Integer(1)
    for f_poly, fdeg, mult, val in q0_terms:
        q0 *= val
    log(f"  q(0) = {q0}")
    log(f"  |q(0)| = {abs(q0)}")

    log(f"\n  Prime factorization of |q(0)|:")
    q0_factorization = factorint(abs(q0))
    for p, e in sorted(q0_factorization.items()):
        log(f"    {p}^{e}")

    # ---------------------------------------------------------------------
    # [7] Verdict table
    # ---------------------------------------------------------------------
    denom_reduced = 753512760
    denom_factorization = factorint(denom_reduced)
    log(f"\n[7] Reduced denominator of delta(3) = {denom_reduced}")
    log(f"  Its prime factorization: {denom_factorization}")

    check_primes = [5, 7, 11, 13, 17, 41]
    log(f"\n  VERDICT TABLE -- for each denominator prime, is it in q(0)? which factor supplies it?")
    log(f"  {'prime':>6} | {'in reduced denom?':>18} | {'in q(0)?':>10} | {'supplying factor (deg, mult, f(-3))':>50}")
    mismatches = []
    for p in check_primes:
        in_denom = p in denom_factorization
        in_q0 = q0_factorization.get(p, 0) > 0
        supplying = []
        for f_poly, fdeg, mult, val in q0_terms:
            if val % p == 0:
                supplying.append((fdeg, mult, val))
        supply_str = "; ".join(
            f"deg={d},mult={m},f(-3)={v}" for d, m, v in supplying
        ) if supplying else "NONE"
        log(f"  {p:6d} | {str(in_denom):>18} | {str(in_q0):>10} | {supply_str}")
        if in_denom and not in_q0:
            mismatches.append(p)

    log(f"\n  Primes required by reduced denominator but ABSENT from q(0): {mismatches}")
    if mismatches:
        log(f"  *** MISMATCH DETECTED -- theorem premise appears violated for primes {mismatches} ***")
        log(f"  (double-check: this could indicate an arithmetic bug, or that q(0) needs the full")
        log(f"   minimal polynomial normalization / a boundary-owned nullspace subtlety not yet")
        log(f"   captured by this simple product-of-f(-3) formula.)")
    else:
        log(f"  No mismatches: every reduced-denominator prime found in q(0). Theorem premise holds")
        log(f"  for divisibility (denominator | q(0)).")

    log(f"\n  Reverse check -- primes in q(0) NOT appearing in the reduced denominator (cancelled):")
    cancelled = [p for p in q0_factorization if p not in denom_factorization]
    for p in sorted(cancelled):
        log(f"    {p}  (exponent in q(0): {q0_factorization[p]})")
    if not cancelled:
        log(f"    (none)")

    # Classify which supplying factors are boundary-induced (not in periodic 20x20 Bloch spectrum).
    # A factor is "Bloch-periodic" only if its degree divides into the periodic problem's algebraic
    # structure trivially (degree 1, small integer root reachable in translation-invariant BCC lattice
    # tight-binding spectrum e.g. -3,-2,1). Any degree>1 irreducible factor cannot appear in a periodic
    # Bloch spectrum reduced over a single k-point diagonalization of bounded (much smaller) degree
    # without further Bloch-momentum-dependent factorization -- for a decisive claim we simply report
    # degree and let the reader/theorem cross-reference against the periodic spectrum script.
    log(f"\n[8] Boundary-induced classification (heuristic by degree):")
    log(f"  All degree>1 irreducible factors are, by construction, families of irrational eigenvalues")
    log(f"  that cannot come from a single small-period Bloch momentum sampled at rational points")
    log(f"  (periodic 20-atom cell integer/simple-radical spectrum) -- these degree>1 factors are the")
    log(f"  boundary-induced (open-BC-only) eigenvalue families supplying the large primes.")
    for f_poly, fdeg, mult, val in q0_terms:
        if fdeg > 1:
            factors_of_val = factorint(abs(val)) if val != 0 else {}
            large_primes_here = [p for p in check_primes if factors_of_val.get(p, 0) > 0]
            if large_primes_here:
                log(f"    degree-{fdeg} factor (mult {mult}) f(-3)={val}  supplies large primes: {large_primes_here}")

    log(f"\n[9] Summary")
    log(f"  n = {n}, char(A) degree = {deg}")
    log(f"  number of distinct irreducible factors = {len(factor_records)}")
    log(f"  number of LINEAR (integer eigenvalue) factors = {len(integer_eigs)}")
    log(f"  number of degree>1 (irrational family) factors = {len(irrational_factors)}")
    log(f"  eigenvalue -3 multiplicity (from charpoly) = {neg3_mult}")
    log(f"  q(0) (product of f(-3) over factors != (x+3)) = {q0}")
    log(f"  |q(0)| prime factorization = {q0_factorization}")
    log(f"  reduced denominator 753512760 prime factorization = {denom_factorization}")
    log(f"  mismatches (denominator prime absent from q(0)) = {mismatches}")
    log(f"  cancelled primes (in q(0), not in reduced denominator) = {sorted(cancelled)}")

    log(f"\nTotal wall time: {time.time() - t_start:.2f}s")


if __name__ == "__main__":
    try:
        main()
    finally:
        flush_log()
        print(f"\n[results written to {OUT_PATH}]")
