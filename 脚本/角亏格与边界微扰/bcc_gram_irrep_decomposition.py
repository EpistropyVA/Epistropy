"""
bcc_gram_irrep_decomposition.py

Exact-integer / exact-rational verification of the S3 Gram-matrix structure
of the six path operators P_sigma = T_sigma(1) T_sigma(2) T_sigma(3),
sigma in S3 acting on (x,y,z), built from the BCC 20x20 hopping blocks
T_x,T_y,T_z,T0.

Reused WITHOUT modification (no reinvention of the model):
  - bcc_diagonal_channel_composition.py's transfer-block construction,
    itself built on ref.build_T_matrices() from bcc_image_method_test.py
    (7 real-space hopping blocks: self + 6 axial dirs, 20x20 face-adjacency
    blocks on the BC lattice).
  - The multiset_permutations() enumerator and letter_mat convention.

All Gram-matrix entries, irrep eigenvalues, A1/D1 norms, and eigenvalue
multiplicities are computed with EXACT arithmetic:
  - matrix products / Frobenius inner products: numpy object-dtype arrays
    holding Python arbitrary-precision ints (no float rounding).
  - eigen-structure of A1^T A1 and D1^T D1: sympy exact rational linear
    algebra (Matrix.charpoly / Matrix.eigenvals / exact rank), not float SVD.
  - float64 is used ONLY for a cross-check comment, never for a reported
    "exact" value; every float use is labeled as such.

Results written to bcc_gram_irrep_decomposition_results.txt (same dir).
"""

import io
import importlib.util
import itertools
import sys
import time

import numpy as np
import sympy as sp

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE_DIR = ("d:/AI thoery/.agent/scripts/"
            "有趣的拓扑和几何的互洽/角亏格与边界微扰")
PREV_PATH = BASE_DIR + "/bcc_diagonal_channel_composition.py"
REF_PATH = BASE_DIR + "/bcc_image_method_test.py"
OUT_PATH = BASE_DIR + "/bcc_gram_irrep_decomposition_results.txt"

_LOG_LINES = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG_LINES.append(line)


# ---------------------------------------------------------------------------
# Load the previously-verified construction as a module (no reinvention).
# Loading bcc_diagonal_channel_composition.py (which itself loads
# bcc_image_method_test.py) gives us to_exact_int, norm2, inner, is_zero,
# multiset_permutations, and the raw ref.build_T_matrices() output, all
# reused verbatim.
# ---------------------------------------------------------------------------
_spec_prev = importlib.util.spec_from_file_location(
    "bcc_diagonal_channel_composition", PREV_PATH)
prevmod = importlib.util.module_from_spec(_spec_prev)
_spec_prev.loader.exec_module(prevmod)  # module __name__ != "__main__" -> prevmod.main() does NOT run

to_exact_int = prevmod.to_exact_int
norm2 = prevmod.norm2
inner = prevmod.inner
is_zero = prevmod.is_zero
multiset_permutations = prevmod.multiset_permutations
ref = prevmod.ref  # the underlying bcc_image_method_test module


# ---------------------------------------------------------------------------
# S3 permutation-group bookkeeping (needed for the left-invariance / class
# test in Task 1, and for sgn(sigma) in Task 3).
# A permutation sigma in S3 is represented, exactly as in the previous
# script's `perms3 = itertools.permutations(['x','y','z'])`, by the tuple
# of letter-INDICES (x->0,y->1,z->2) giving sigma's image order, i.e.
# sigma(k) = p[k] for k=0,1,2 (0-indexed positions 1,2,3).
# ---------------------------------------------------------------------------
LETTER_IDX = {'x': 0, 'y': 1, 'z': 2}
IDX_LETTER = {0: 'x', 1: 'y', 2: 'z'}


def perm_from_letters(letters):
    """('y','x','z') -> (1,0,2)."""
    return tuple(LETTER_IDX[c] for c in letters)


def perm_inverse(p):
    inv = [0, 0, 0]
    for i, v in enumerate(p):
        inv[v] = i
    return tuple(inv)


def perm_compose(a, b):
    """(a*b)(k) = a(b(k))."""
    return tuple(a[b[k]] for k in range(3))


def perm_sign(p):
    """+1 for even permutation, -1 for odd (transposition)."""
    # count inversions
    inv = 0
    for i in range(3):
        for j in range(i + 1, 3):
            if p[i] > p[j]:
                inv += 1
    return 1 if inv % 2 == 0 else -1


def perm_class(p):
    """Conjugacy class label in S3: 'e' (identity), 't' (transposition,
    a 2-cycle), 'c' (3-cycle)."""
    if p == (0, 1, 2):
        return 'e'
    # count fixed points
    fixed = sum(1 for i in range(3) if p[i] == i)
    if fixed == 1:
        return 't'  # exactly one fixed point -> a transposition of the other two
    else:
        return 'c'  # 3-cycle (no fixed points)


# ---------------------------------------------------------------------------
# sympy exact eigen-structure helper (rank-based multiplicity extraction;
# avoids relying on full symbolic root-finding of a 20-degree polynomial
# unless it factors cleanly).
# ---------------------------------------------------------------------------

def to_sympy_matrix(M_obj):
    """M_obj: numpy object-dtype array of Python ints -> sympy exact Matrix."""
    return sp.Matrix(M_obj.tolist())


def exact_eigen_report(M_sym, candidate_eigs, label, log_fn):
    """Given a sympy exact (rational-entried) symmetric PSD matrix and a
    list of candidate eigenvalues to test, report exact multiplicities via
    rank-nullity: mult(lambda) = n - rank(M - lambda*I) (valid because a
    real symmetric matrix is always diagonalizable, so algebraic =
    geometric multiplicity). Also attempts the full exact characteristic
    polynomial factorization for a complete, uncontested account."""
    n = M_sym.shape[0]
    log_fn(f"\n  -- exact eigen-structure of {label} ({n}x{n}) --")
    total_accounted = 0
    mult_table = []
    for lam in candidate_eigs:
        shifted = M_sym - sp.eye(n) * lam
        r = shifted.rank()
        mult = n - r
        mult_table.append((lam, mult))
        total_accounted += mult
        log_fn(f"    lambda = {lam:>6}: rank(M-lambda*I) = {r:>2}  ->  multiplicity = {mult}")
    log_fn(f"    Sum of candidate multiplicities = {total_accounted} (matrix dimension = {n})")
    residual = n - total_accounted
    if residual > 0:
        log_fn(f"    UNACCOUNTED dimension = {residual} -- candidate eigenvalue list is INCOMPLETE; "
               f"computing full exact characteristic polynomial to find the rest.")
    # Full exact characteristic polynomial + factorization, for a complete
    # uncontested record (also serves as a cross-check on the rank-based
    # multiplicities above).
    t0 = time.time()
    x = sp.symbols('lambda_x')
    charpoly = M_sym.charpoly(x)
    factored = sp.factor(charpoly.as_expr())
    elapsed = time.time() - t0
    log_fn(f"    Exact characteristic polynomial factorization (elapsed {elapsed:.2f}s):")
    log_fn(f"      det({label} - lambda*I) = {factored}")
    return mult_table, factored


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    t_start = time.time()
    log("=" * 78)
    log("BCC S3 path-operator Gram matrix: exact irrep decomposition,")
    log("volume-form (A1) and diagonal-channel (D1) spectral pinning,")
    log("and 6-step-walk midpoint-fracture quantification")
    log("Reuses T_x,T_y,T_z,T0 verbatim from bcc_diagonal_channel_composition.py")
    log("(itself built on bcc_image_method_test.py). No model reinvention.")
    log("=" * 78)

    T = ref.build_T_matrices()
    Tx = to_exact_int(T[(1, 0, 0)])
    Ty = to_exact_int(T[(0, 1, 0)])
    Tz = to_exact_int(T[(0, 0, 1)])
    T0 = to_exact_int(T[(0, 0, 0)])
    letter_mat = {'x': Tx, 'y': Ty, 'z': Tz}
    log("\n[Setup] Loaded T_x,T_y,T_z,T0 as exact-integer 20x20 blocks "
        "(object dtype, Python big-int arithmetic), reused verbatim.")

    # Six path operators P_sigma, sigma in S3, indexed by the letter-order
    # tuple (matches perms3 convention in the previous script).
    perms3 = list(itertools.permutations(['x', 'y', 'z']))  # 6 elements
    P = {}
    for letters in perms3:
        p = perm_from_letters(letters)
        M = letter_mat[letters[0]] @ letter_mat[letters[1]] @ letter_mat[letters[2]]
        P[p] = M
    perm_list = list(P.keys())  # canonical ordering of the 6 group elements
    log(f"\n  6 path operators P_sigma built for sigma in S3 "
        f"(orderings: {[''.join(l) for l in perms3]})")

    # ==========================================================================
    # Task 1: exact Gram matrix + left-invariance / conjugacy-class test
    # ==========================================================================
    log("\n" + "=" * 78)
    log("[Task 1] Exact 6x6 Gram matrix G_{sigma,tau} = Tr(P_sigma^T P_tau)")
    log("=" * 78)

    G = {}
    for s in perm_list:
        for t in perm_list:
            G[(s, t)] = inner(P[s], P[t])  # exact integer Frobenius inner product

    # print full 6x6 table
    header = "        " + " ".join(f"{''.join(IDX_LETTER[i] for i in t):>6}" for t in perm_list)
    log("\n  Full Gram matrix (rows=sigma, cols=tau, entry=Tr(P_sigma^T P_tau)):")
    log("  " + header)
    for s in perm_list:
        row = " ".join(f"{G[(s,t)]:>6d}" for t in perm_list)
        log(f"  {''.join(IDX_LETTER[i] for i in s):>6}  {row}")

    diag_vals = sorted(set(G[(s, s)] for s in perm_list))
    diag_ok = (len(diag_vals) == 1 and diag_vals[0] == 18)
    log(f"\n  Diagonal entries (all sigma): {[G[(s,s)] for s in perm_list]}")
    log(f"  All diagonal entries == 18? {diag_ok}")

    # Left-invariance test: does G_{sigma,tau} depend only on sigma^{-1} tau
    # (equivalently, only on the conjugacy CLASS of sigma^{-1} tau, since
    # right-translation-invariant matrices built from a class function are
    # automatically constant on classes -- but we test the finer, stronger
    # claim first: constant on each GROUP ELEMENT h = sigma^{-1} tau, not
    # merely each class).
    log(f"\n  [Left-invariance test] value of G_(sigma,tau) grouped by h := sigma^-1 * tau")
    by_h = {}
    for s in perm_list:
        s_inv = perm_inverse(s)
        for t in perm_list:
            h = perm_compose(s_inv, t)
            by_h.setdefault(h, set()).add(G[(s, t)])

    left_invariant_by_element = all(len(vals) == 1 for vals in by_h.values())
    log(f"  Constant on each of the 6 group elements h=sigma^-1*tau? {left_invariant_by_element}")
    for h in sorted(by_h.keys()):
        vals = by_h[h]
        letters_h = ''.join(IDX_LETTER[i] for i in h)
        log(f"    h={letters_h:<4} (class={perm_class(h)}): values seen = {sorted(vals)}"
            f"{'  [CONSTANT]' if len(vals)==1 else '  [NOT CONSTANT -- FAIL]'}")

    # Constant on conjugacy CLASSES of h (weaker, still the claim to verify):
    by_class = {'e': set(), 't': set(), 'c': set()}
    for h, vals in by_h.items():
        by_class[perm_class(h)] |= vals
    left_invariant_by_class = all(len(v) == 1 for v in by_class.values())
    log(f"\n  Constant on each conjugacy CLASS of h? {left_invariant_by_class}")

    if left_invariant_by_class:
        g_e = next(iter(by_class['e']))
        a = next(iter(by_class['t']))
        b = next(iter(by_class['c']))
        log(f"    g(e)  [identity class, 1 elt]         = {g_e}")
        log(f"    a := g(transposition) [3 elts]        = {a}")
        log(f"    b := g(3-cycle)        [2 elts]        = {b}")
    else:
        log(f"    class values NOT constant -- reporting raw sets: {by_class}")
        g_e = g_e_val = None
        a = None
        b = None
        # fall back: cannot proceed with the a,b-parametrized analysis below
        log("\n  ABORTING irrep-parametrized analysis (Tasks 2-3a use a,b) since "
            "left-invariance-by-class FAILED -- reporting this as a NEGATIVE result.")

    # Constraint check: 3a + 2b = 18 (forced by ||D1||^2 = 216, see below,
    # IF left-invariance holds; this is an independent cross-check, not
    # assumed).
    D1 = None
    for s in perm_list:
        D1 = P[s].copy() if D1 is None else D1 + P[s]
    nD1_2 = norm2(D1)
    log(f"\n  ||D1||^2 = ||sum_sigma P_sigma||^2 = {nD1_2}  (independent check, should be 216 per prior script)")

    if left_invariant_by_class:
        constraint_lhs = 3 * a + 2 * b
        constraint_ok = (constraint_lhs == 18)
        log(f"\n  Constraint check: 3a + 2b = 3*{a} + 2*{b} = {constraint_lhs}  "
            f"(should equal g(e)={g_e}: {'PASS' if constraint_lhs == g_e else 'FAIL'})")
        # Also cross-check against ||D1||^2 = 6*(g_e + 3a + 2b) [row-sum identity]
        predicted_D1sq = 6 * (g_e + 3 * a + 2 * b)
        log(f"  Cross-check via ||D1||^2 = 6*(g(e)+3a+2b) = 6*{g_e + 3*a + 2*b} = {predicted_D1sq}  "
            f"(actual ||D1||^2={nD1_2}: {'PASS' if predicted_D1sq == nD1_2 else 'FAIL'})")

    # ==========================================================================
    # Task 2: irrep spectral decomposition of G
    # ==========================================================================
    log("\n" + "=" * 78)
    log("[Task 2] S3 irrep spectral decomposition of G "
        "(triv dim1, sign dim1, std dim2 -> regular rep = triv+sign+2*std)")
    log("=" * 78)

    if not left_invariant_by_class:
        log("\n  SKIPPED: left-invariance-by-class failed in Task 1; irrep formula "
            "(which assumes G is a class-function convolution operator) does not apply "
            "as derived. Reporting this negative result instead of forcing the formula.")
    else:
        lam_triv = g_e + 3 * a + 2 * b
        lam_sign = g_e - 3 * a + 2 * b
        lam_std = g_e - b  # derived below from character-table formula (a-coefficient is 0)

        log(f"\n  Character table of S3 (classes: e[x1], transposition[x3], 3-cycle[x2]):")
        log(f"    chi_triv: 1, 1, 1")
        log(f"    chi_sign: 1, -1, 1")
        log(f"    chi_std : 2, 0, -1")
        log(f"\n  lambda_rho = (1/chi_rho(e)) * [ g(e)*1*chi_rho(e) + 3*a*chi_rho(t) + 2*b*chi_rho(c) ]")
        log(f"\n    lambda_triv = g(e) + 3a + 2b = {g_e} + 3*{a} + 2*{b} = {lam_triv}")
        log(f"    lambda_sign = g(e) - 3a + 2b = {g_e} - 3*{a} + 2*{b} = {lam_sign}")
        log(f"    lambda_std  = (1/2)*(2*g(e) + 0*3a - 1*2b) = g(e) - b = {g_e} - {b} = {lam_std}")
        log(f"      (note: the 3a term carries coefficient chi_std(t)=0, so 'a' does NOT enter "
            f"lambda_std -- this is what the exact character-table formula gives, reported as-is)")

        trace_check = lam_triv + lam_sign + 4 * lam_std
        trace_ok = (trace_check == 108)
        log(f"\n  Trace check: lambda_triv + lambda_sign + 4*lambda_std = "
            f"{lam_triv} + {lam_sign} + 4*{lam_std} = {trace_check}  "
            f"(should equal Tr(G) = 6*18 = 108: {'PASS' if trace_ok else 'FAIL'})")
        # direct trace of G as an independent cross-check
        trG = sum(G[(s, s)] for s in perm_list)
        log(f"  Direct Tr(G) (sum of diagonal entries) = {trG}  "
            f"({'matches 108' if trG == 108 else 'DOES NOT MATCH 108'})")

    # ==========================================================================
    # Task 3: volume form A1 and diagonal-channel D1 spectral pinning
    # ==========================================================================
    log("\n" + "=" * 78)
    log("[Task 3] Volume form A1 = sum sgn(sigma) P_sigma; D1 spectral pin")
    log("=" * 78)

    A1 = None
    for s in perm_list:
        c = perm_sign(s)
        term = c * P[s]
        A1 = term.copy() if A1 is None else A1 + term
    nA1_2 = norm2(A1)
    log(f"\n  ||A1||^2 (exact integer) = {nA1_2}")

    if left_invariant_by_class:
        predicted_A1sq = 6 * lam_sign
        log(f"  Predicted ||A1||^2 = 6*lambda_sign = 6*{lam_sign} = {predicted_A1sq}  "
            f"({'PASS' if predicted_A1sq == nA1_2 else 'FAIL'})")

    if nA1_2 == 0:
        log("\n  A1 == 0 identically: the volume form is DEGENERATE "
            "(the 6 path operators cancel completely in the antisymmetric/sign channel).")
    else:
        log(f"\n  A1 is nonzero. Computing exact rank and singular-value spectrum "
            f"of A1 via A1^T A1 (sympy exact rational eigen-structure, NOT float SVD).")
        A1_sp = to_sympy_matrix(A1)
        A1TA1 = A1_sp.T * A1_sp
        rank_A1 = A1_sp.rank()
        log(f"    exact rank(A1) = {rank_A1}")
        trace_A1TA1 = A1TA1.trace()
        log(f"    Tr(A1^T A1) = {trace_A1TA1}  (should equal ||A1||^2 = {nA1_2}: "
            f"{'PASS' if trace_A1TA1 == nA1_2 else 'FAIL'})")
        # candidate singular-value-squared spectrum: unknown a priori here,
        # so just factor the exact characteristic polynomial fully.
        _, A1_factored = exact_eigen_report(
            A1TA1, candidate_eigs=[0], label="A1^T A1", log_fn=log)

    log(f"\n  --- D1^T D1 exact spectral pin (target: singular values {{10,10,2,2,2,2}}, "
        f"i.e. eigenvalues {{100,100,4,4,4,4}} + zeros) ---")
    D1_sp = to_sympy_matrix(D1)
    D1TD1 = D1_sp.T * D1_sp
    trace_D1TD1 = D1TD1.trace()
    log(f"    Tr(D1^T D1) = {trace_D1TD1}  (should equal ||D1||^2 = {nD1_2}: "
        f"{'PASS' if trace_D1TD1 == nD1_2 else 'FAIL'})")
    mult_table_D1, D1_factored = exact_eigen_report(
        D1TD1, candidate_eigs=[100, 4, 0], label="D1^T D1", log_fn=log)
    pinned = (mult_table_D1 == [(100, 2), (4, 4), (0, 14)])
    log(f"\n  Target multiplicities {{100:2, 4:4, 0:14}} exactly matched? "
        f"{'PASS' if pinned else 'FAIL -- see table above'}")

    # ==========================================================================
    # Task 4: 6-step-walk midpoint-fracture quantification
    # ==========================================================================
    log("\n" + "=" * 78)
    log("[Task 4] 6-step walk (xxyyzz) to (2,2,2): midpoint-fracture decomposition")
    log("=" * 78)

    def multiset_walk_sum(counts):
        """Exact-integer sum over all distinct letter orderings of `counts`
        of the full matrix product, using early T_i^2=0 zero-pruning (same
        method as the previous script)."""
        total_letters = sum(counts.values())
        W = np.zeros((20, 20), dtype=object)
        n_seen = 0
        n_zero = 0
        n_nonzero = 0
        for seq in multiset_permutations(counts):
            n_seen += 1
            M = None
            zeroed = False
            for ltr in seq:
                Tm = letter_mat[ltr]
                M = Tm.copy() if M is None else (M @ Tm)
                if is_zero(M):
                    zeroed = True
                    break
            if zeroed or M is None or is_zero(M):
                n_zero += 1
            else:
                n_nonzero += 1
                W = W + M
        return W, n_seen, n_zero, n_nonzero

    t0 = time.time()
    W6, n_seen, n_zero, n_nonzero = multiset_walk_sum({'x': 2, 'y': 2, 'z': 2})
    log(f"\n  Enumerated all distinct orderings of xxyyzz (multinomial coeff 90): "
        f"seen={n_seen}, zero={n_zero}, nonzero={n_nonzero}  "
        f"(elapsed {time.time()-t0:.2f}s)")

    D1_sq = D1 @ D1  # matrix product: exactly the 36 "staged" walks whose
                      # 3-step midpoint is (1,1,1) (first 3 steps = a
                      # permutation of xyz, last 3 steps = a permutation of xyz)
    remainder = W6 - D1_sq

    nW6_2 = norm2(W6)
    nD1sq_2 = norm2(D1_sq)
    nRem_2 = norm2(remainder)
    cross = inner(D1_sq, remainder)

    log(f"\n  ||D1^2||^2 (matrix product D1@D1, midpoint forced to (1,1,1))   = {nD1sq_2}")
    log(f"  ||W6 - D1^2||^2 (remaining paths, midpoint NOT (1,1,1))         = {nRem_2}")
    log(f"  ||W6||^2 (full 90-ordering 6-step walk sum)                     = {nW6_2}")
    log(f"  Tr((D1^2)^T (W6-D1^2)) (exact cross term)                       = {cross}")

    identity_check = nD1sq_2 + nRem_2 + 2 * cross
    log(f"\n  Consistency identity: ||D1^2||^2 + ||W6-D1^2||^2 + 2*cross = "
        f"{nD1sq_2} + {nRem_2} + 2*{cross} = {identity_check}  "
        f"(should equal ||W6||^2={nW6_2}: {'PASS' if identity_check == nW6_2 else 'FAIL'})")

    if nW6_2 != 0:
        ratio_D1sq = (nD1sq_2 / nW6_2) ** 0.5  # amplitude ratio -> irrational in general, float ok (labeled)
        share_D1sq = nD1sq_2 / nW6_2
        share_rem = nRem_2 / nW6_2
        share_cross = 2 * cross / nW6_2
        log(f"\n  Survived amplitude ratio ||D1^2|| / ||W6|| (float64, labeled non-exact) = {ratio_D1sq:.10f}")
        log(f"  Squared-norm component shares of ||W6||^2 (exact rationals, decimal shown):")
        log(f"    D1^2 (diagonal-midpoint) share      = {nD1sq_2}/{nW6_2} = {share_D1sq:.10f}")
        log(f"    remainder (off-diagonal-midpoint) share = {nRem_2}/{nW6_2} = {share_rem:.10f}")
        log(f"    cross-term share (2*cross/||W6||^2)     = {2*cross}/{nW6_2} = {share_cross:.10f}")
    else:
        log("\n  ||W6||^2 == 0 -- cannot form ratio, W6 is degenerate.")

    # 36 vs 90 combinatorial sanity check
    log(f"\n  Combinatorial sanity: D1^2 covers 6*6=36 of the 90 total xxyyzz orderings "
        f"(those whose first-3 AND last-3 steps are each a permutation of {{x,y,z}}); "
        f"remainder covers the other 90-36=54 orderings (midpoint displacement type (2,1,0)).")

    # ==========================================================================
    # Summary tables + single-line conclusion
    # ==========================================================================
    log("\n" + "=" * 78)
    log("[Summary]")
    log("=" * 78)

    log("\n  -- Task 1: Gram matrix invariants --")
    log(f"  diag == 18 for all sigma: {diag_ok}")
    log(f"  left-invariant by group element h: {left_invariant_by_element}")
    log(f"  left-invariant by conjugacy class: {left_invariant_by_class}")
    if left_invariant_by_class:
        log(f"  g(e)={g_e}, a={a}, b={b}, 3a+2b == g(e): {constraint_lhs == g_e}")

    if left_invariant_by_class:
        log("\n  -- Task 2: irrep eigenvalues --")
        log(f"  lambda_triv = {lam_triv}")
        log(f"  lambda_sign = {lam_sign}")
        log(f"  lambda_std  = {lam_std}  (x4, i.e. 2 copies of the 2-dim std rep)")
        log(f"  trace check (triv+sign+4*std == 108): {trace_ok}")

    log("\n  -- Task 3: A1 / D1 spectral pins --")
    log(f"  ||A1||^2 = {nA1_2}" +
        (f"  (== 6*lambda_sign = {predicted_A1sq}: {predicted_A1sq==nA1_2})" if left_invariant_by_class else ""))
    log(f"  D1^T D1 exact eigenvalue multiplicities: {mult_table_D1}  "
        f"(target {{100:2,4:4,0:14}}: {'MATCH' if pinned else 'MISMATCH'})")

    log("\n  -- Task 4: midpoint-fracture decomposition --")
    log(f"  ||D1^2||^2={nD1sq_2}, ||W6-D1^2||^2={nRem_2}, ||W6||^2={nW6_2}, cross={cross}")
    if nW6_2:
        log(f"  survived amplitude ratio ||D1^2||/||W6|| = {ratio_D1sq:.6f}, "
            f"squared-norm share = {share_D1sq:.6f}")

    conclusion_parts = [
        f"Gram diag=18:{diag_ok}",
        f"left-invariant-by-class:{left_invariant_by_class}",
    ]
    if left_invariant_by_class:
        conclusion_parts.append(f"3a+2b=g(e):{constraint_lhs==g_e}")
        conclusion_parts.append(f"trace(triv+sign+4std=108):{trace_ok}")
        conclusion_parts.append(f"||A1||^2=6*lambda_sign:{predicted_A1sq==nA1_2}")
    conclusion_parts.append(f"D1^TD1 spectrum{{100:2,4:4,0:14}}:{pinned}")
    conclusion_parts.append(f"W6 identity closes:{identity_check==nW6_2}")
    conclusion = "CONCLUSION: " + " | ".join(conclusion_parts)
    log(f"\n{conclusion}")

    log(f"\n  Total elapsed: {time.time()-t_start:.1f}s")
    log("\n=== DONE ===")

    _finish(
        diag_ok=diag_ok,
        left_invariant_by_class=left_invariant_by_class,
        pinned=pinned,
        identity_check_ok=(identity_check == nW6_2),
        nD1sq_2=nD1sq_2, nRem_2=nRem_2, nW6_2=nW6_2,
        ratio=(ratio_D1sq if nW6_2 else float('nan')),
    )


def _finish(**kw):
    try:
        with open(OUT_PATH, "w", encoding="utf-8") as f:
            f.write("\n".join(_LOG_LINES) + "\n")
        print(f"\n[results written to {OUT_PATH}]")
    except Exception as e:
        print(f"WARNING: failed to write results file: {e}", file=sys.stderr)

    print("\n--- 3-line summary ---")
    print(f"1) Gram matrix: diag==18 {kw.get('diag_ok')}, "
          f"left-invariant-by-class {kw.get('left_invariant_by_class')}.")
    print(f"2) D1^T D1 exact eigenvalue spectrum matches target {{100:2,4:4,0:14}}: "
          f"{kw.get('pinned')}.")
    print(f"3) 6-step walk fracture: ||D1^2||^2={kw.get('nD1sq_2')}, "
          f"||W6-D1^2||^2={kw.get('nRem_2')}, ||W6||^2={kw.get('nW6_2')}, "
          f"survived ratio={kw.get('ratio'):.6f}, identity closes: {kw.get('identity_check_ok')}.")


if __name__ == "__main__":
    main()
