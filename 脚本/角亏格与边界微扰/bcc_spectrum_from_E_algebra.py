"""
bcc_spectrum_from_E_algebra.py

Derive the diagonal-channel spectrum of D1^T D1 --
    {100 (mult 2), 4 (mult 4), 0 (mult 14)}
-- from the small endpoint-operator algebra {E_ab}, a<>b in {x,y,z},
instead of from a direct 20x20 characteristic-polynomial factorization
of D1 itself (which was already done in bcc_gram_irrep_decomposition.py
and is used here ONLY as an independent cross-check, not as the
derivation).

Background (see task pre-registration):
  - D1 = sum_{sigma in S3} T_sigma(x) T_sigma(y) T_sigma(z), the sum of
    all 6 length-3 walks using each of x,y,z exactly once (verbatim
    construction from bcc_diagonal_channel_composition.py).
  - Endpoint law (bcc_endpoint_law_blind_test.py, CONFIRMED): for paths
    of a fixed length/multiset class, Tr(Q_w^T Q_w') = 18*(1/3)^m,
    m = first-letter-mismatch + last-letter-mismatch. Cauchy-Schwarz
    equality case of this law implies every nonzero Q_w of a fixed
    class is determined up to (first letter, last letter) alone --
    i.e. at most 9 operators E_ab (a,b in {x,y,z}).

Reused WITHOUT modification:
  - bcc_diagonal_channel_composition.py: to_exact_int, norm2, inner,
    is_zero, multiset_permutations, and ref.build_T_matrices() (T_x,
    T_y, T_z 20x20 exact-integer hopping blocks).

Exact arithmetic throughout: numpy object-dtype int arrays for path
operators / Frobenius products, sympy exact rational Matrix for Gram
eigen-structure and the final rank-nullity cross-check. No floats
anywhere in this script.

Pre-registered steps (S1-S4), acceptance gate, NEGATIVE-as-is:
  S1: construct the E_ab operators, verify within-(first,last)-class
      proportionality exactly, count distinct nonzero E_ab.
  S2: exact 6x6 Gram matrix G of the E_ab set + its exact
      eigen-decomposition.
  S3: express D1 in the E_ab basis (exact rational coefficients);
      derive the spectrum of D1^T D1 from (coefficients, G) and a
      generator-level moment tensor -- NOT from a fresh 20x20
      characteristic-polynomial factorization of D1 itself.
  S4: acceptance gate against lambda^14 (lambda-100)^2 (lambda-4)^4.

Results written to bcc_spectrum_from_E_algebra_results.txt (same dir).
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
OUT_PATH = BASE_DIR + "/bcc_spectrum_from_E_algebra_results.txt"

_LOG_LINES = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG_LINES.append(line)


# ---------------------------------------------------------------------------
# Load the previously-verified construction as a module (no reinvention).
# ---------------------------------------------------------------------------
_spec_prev = importlib.util.spec_from_file_location(
    "bcc_diagonal_channel_composition", PREV_PATH)
prevmod = importlib.util.module_from_spec(_spec_prev)
_spec_prev.loader.exec_module(prevmod)  # __name__ != "__main__" -> prevmod.main() does NOT run

to_exact_int = prevmod.to_exact_int
norm2 = prevmod.norm2
inner = prevmod.inner
is_zero = prevmod.is_zero
ref = prevmod.ref


def seq_str(seq):
    return ''.join(seq)


def to_sympy_matrix(M_obj):
    return sp.Matrix(M_obj.tolist())


def exact_eigen_crosscheck(M_sym, candidate_eigs, label, log_fn):
    """Rank-nullity multiplicity extraction + full charpoly factorization,
    used here ONLY as an independent cross-check of the moment-derived
    spectrum (S3), not as the derivation itself."""
    n = M_sym.shape[0]
    log_fn(f"\n  -- [cross-check only] exact eigen-structure of {label} ({n}x{n}) --")
    mult_table = []
    total_accounted = 0
    for lam in candidate_eigs:
        r = (M_sym - sp.eye(n) * lam).rank()
        mult = n - r
        mult_table.append((lam, mult))
        total_accounted += mult
        log_fn(f"    lambda = {lam:>6}: rank(M-lambda*I) = {r:>2}  ->  multiplicity = {mult}")
    log_fn(f"    Sum of candidate multiplicities = {total_accounted} (dimension = {n})")
    x = sp.symbols('lambda_x')
    charpoly = M_sym.charpoly(x)
    factored = sp.factor(charpoly.as_expr())
    log_fn(f"    det({label} - lambda*I) = {factored}")
    return mult_table, factored


def main():
    t_start = time.time()
    log("=" * 78)
    log("BCC D1^T D1 diagonal-channel spectrum, DERIVED from the endpoint-")
    log("operator algebra {E_ab} (a<>b in {x,y,z}), not from a fresh 20x20")
    log("characteristic-polynomial factorization of D1 itself.")
    log("Reuses T_x,T_y,T_z verbatim from bcc_diagonal_channel_composition.py.")
    log("=" * 78)

    T = ref.build_T_matrices()
    Tx = to_exact_int(T[(1, 0, 0)])
    Ty = to_exact_int(T[(0, 1, 0)])
    Tz = to_exact_int(T[(0, 0, 1)])
    letter_mat = {'x': Tx, 'y': Ty, 'z': Tz}
    log("\n[Setup] Loaded T_x,T_y,T_z as exact-integer 20x20 blocks, reused verbatim.")

    # =========================================================================
    # S1: construct the E_ab endpoint operators for the ell=3, {x,y,z}-once
    # multiset class (the class D1 is built from), group by (first,last),
    # verify within-group proportionality exactly, count distinct nonzero.
    # =========================================================================
    log("\n" + "=" * 78)
    log("[S1] Endpoint operators E_ab for the (x,y,z)-once, ell=3 class")
    log("=" * 78)

    perms3 = list(itertools.permutations(['x', 'y', 'z']))  # 6 distinct orderings
    Q = {}
    for w in perms3:
        M = letter_mat[w[0]] @ letter_mat[w[1]] @ letter_mat[w[2]]
        Q[w] = M
    n_nonzero_paths = sum(1 for w in perms3 if not is_zero(Q[w]))
    log(f"\n  6 distinct orderings of {{x,y,z}} enumerated (all letters distinct -> "
        f"T_i^2=0 selection rule never triggers within this class).")
    log(f"  Nonzero path operators: {n_nonzero_paths}/6 "
        f"({'all nonzero, as expected' if n_nonzero_paths == 6 else 'UNEXPECTED -- some vanish'})")
    assert n_nonzero_paths == 6, "unexpected vanishing path in the (x,y,z)-once class"

    groups = {}
    for w in perms3:
        key = (w[0], w[-1])
        groups.setdefault(key, []).append(w)

    log(f"\n  Grouping by (first,last) -- {len(groups)} distinct (first,last) keys "
        f"among the 6 nonzero paths:")
    for key in sorted(groups.keys()):
        ws = groups[key]
        log(f"    ({key[0]},{key[1]}): {[seq_str(w) for w in ws]}  (group size {len(ws)})")

    all_singleton = all(len(ws) == 1 for ws in groups.values())
    log(f"\n  All (first,last) groups singleton (trivially proportional -- unique "
        f"representative, exact equality with itself)? {all_singleton}")

    # Generic proportionality check (would matter if any group had size > 1;
    # here it degenerates to the trivial size-1 case, reported honestly
    # rather than skipped, per the pre-registered instruction).
    proportionality_report = []
    for key, ws in groups.items():
        if len(ws) == 1:
            proportionality_report.append((key, "size-1 (trivially exact, no ratio to check)"))
        else:
            base = Q[ws[0]]
            base_nz = base[base != 0]
            ok_all = True
            ratios = []
            for w2 in ws[1:]:
                other = Q[w2]
                # exact rational scalar check on the support of base
                if not np.array_equal((base == 0), (other == 0)):
                    ok_all = False
                    ratios.append("support mismatch")
                    continue
                idx = np.nonzero(base)
                r_num = other[idx][0]
                r_den = base[idx][0]
                scaled = base * r_num  # base * r_num should equal other * r_den elementwise
                exact = np.array_equal(scaled, other * r_den)
                ratios.append(f"{r_num}/{r_den}" if exact else "NOT PROPORTIONAL")
                ok_all = ok_all and exact
            proportionality_report.append((key, f"ratios={ratios}, all_exact_proportional={ok_all}"))
    for key, msg in proportionality_report:
        log(f"    proportionality[{key}]: {msg}")

    E = {key: Q[ws[0]] for key, ws in groups.items()}
    keys = sorted(E.keys())  # canonical ordering, e.g. [('x','y'),('x','z'),...]
    log(f"\n  Distinct nonzero E_ab count: {len(E)}  (pre-registered prediction: 6)")
    s1_pass = (len(E) == 6) and all_singleton
    log(f"  S1 verdict: {'PASS' if s1_pass else 'FAIL'} "
        f"({'6 distinct nonzero endpoint operators, each singleton-exact' if s1_pass else 'see detail above'})")

    possible_pairs = [(a, b) for a in 'xyz' for b in 'xyz']
    missing = [p for p in possible_pairs if p not in E]
    log(f"\n  Of the 9 possible (a,b) pairs, {9 - len(missing)} are realized (nonzero) "
        f"and {len(missing)} are absent from THIS class: {missing}")
    log(f"  (Absent pairs are exactly the diagonal a=b cases -- impossible here since "
        f"the multiset {{x,y,z}} used once each forces first!=last always. A different, "
        f"longer multiset class would be needed to populate E_aa; not attempted here, "
        f"reported as scope limitation, not a failure.)")

    # =========================================================================
    # S2: exact 6x6 Gram matrix G of the E_ab set + exact eigen-decomposition.
    # =========================================================================
    log("\n" + "=" * 78)
    log("[S2] Exact 6x6 Gram matrix G_{(ab),(cd)} = Tr(E_ab^T E_cd) + eigen-decomposition")
    log("=" * 78)

    G_int = [[inner(E[keys[i]], E[keys[j]]) for j in range(6)] for i in range(6)]
    log(f"\n  Gram matrix (rows/cols ordered {keys}):")
    header = "        " + " ".join(f"{k[0]}{k[1]:>4}" for k in keys)
    log("  " + header)
    for i in range(6):
        row = " ".join(f"{G_int[i][j]:>5d}" for j in range(6))
        log(f"  {keys[i][0]}{keys[i][1]:>4}  {row}")

    G_sp = sp.Matrix(G_int)
    trace_G = G_sp.trace()
    log(f"\n  Tr(G) = {trace_G}  (should equal 6*18=108, since each E_ab has ||E_ab||^2=18: "
        f"{'PASS' if trace_G == 108 else 'FAIL'})")

    x = sp.symbols('lambda_x')
    charpoly_G = sp.factor(G_sp.charpoly(x).as_expr())
    eigs_G = G_sp.eigenvals()  # exact, with multiplicities
    log(f"\n  Exact characteristic polynomial of G: det(G - lambda*I) = {charpoly_G}")
    log(f"  Exact eigenvalues of G (value: algebraic multiplicity): "
        f"{ {str(k): v for k, v in eigs_G.items()} }")
    trace_from_eigs = sum(sp.nsimplify(k) * v for k, v in eigs_G.items())
    log(f"  Sum of eigenvalues (cross-check vs Tr(G)={trace_G}): {trace_from_eigs}  "
        f"({'PASS' if trace_from_eigs == trace_G else 'FAIL'})")

    # =========================================================================
    # S3: express D1 in the E_ab basis; derive spectrum of D1^T D1 from
    # (coefficients, G) plus a generator-level 4-index moment tensor --
    # explicitly NOT from a fresh 20x20 charpoly factorization of D1.
    # =========================================================================
    log("\n" + "=" * 78)
    log("[S3] D1 in the E_ab basis; spectrum of D1^T D1 from E-algebra moments")
    log("=" * 78)

    D1_from_paths = None
    for w in perms3:
        D1_from_paths = Q[w].copy() if D1_from_paths is None else D1_from_paths + Q[w]
    D1_from_E = None
    for k in keys:
        D1_from_E = E[k].copy() if D1_from_E is None else D1_from_E + E[k]
    D1_match = np.array_equal(D1_from_paths, D1_from_E)
    log(f"\n  D1 (direct sum over 6 path orderings) == D1 (sum over 6 E_ab, coeff 1 each)? "
        f"{D1_match}  (both are literally the same 6-term sum by construction)")

    coeffs = {k: 1 for k in keys}
    log(f"  Coefficients of D1 in the E_ab basis: c_ab = 1 for all 6 keys "
        f"(exact linear-system solve is trivial here: D1 is BY DEFINITION the "
        f"unweighted sum of the 6 E_ab, so c is forced, not fit).")

    D1 = D1_from_E
    nD1_2 = norm2(D1)
    log(f"\n  ||D1||^2 (direct Frobenius norm^2, exact int) = {nD1_2}  (expected 216)")

    # --- Quantity recoverable purely from (coefficients, G): the trace (1st moment). ---
    c_vec = sp.Matrix([1] * 6)
    trace1_from_cG = (c_vec.T * G_sp * c_vec)[0, 0]
    log(f"\n  [purely from (c,G), NO 20x20 access] Tr(D1^T D1) = c^T G c = {trace1_from_cG}  "
        f"(matches ||D1||^2={nD1_2}: {'PASS' if trace1_from_cG == nD1_2 else 'FAIL'})")
    log(f"  Scope note: (c,G) alone -- i.e. only pairwise Frobenius inner products of the "
        f"6 generators -- determines Tr(D1^T D1) (the FIRST moment / sum of all 20 "
        f"eigenvalues) exactly, but does NOT by itself determine the full eigenvalue "
        f"multiplicities. The Gram matrix is a metric on the 6-dim span of the E_ab as "
        f"VECTORS under the Frobenius inner product; D1^T D1's eigenstructure is a "
        f"property of D1 as an OPERATOR (its singular values), which requires operator-"
        f"level data (matrix products of the E_ab, not just their pairwise traces).")

    # --- Extend to operator-level generator data: pairwise products E_i^T E_j
    # (still built ONLY from the 6 generators -- 36 matrix products of 20x20
    # blocks, not a re-derivation via the 216/1680-path multiset enumeration).
    log(f"\n  [operator-level E-algebra data] Building the 36 generator products "
        f"P_(i,j) := E_i^T @ E_j (i,j in the 6 keys) -- still derived purely from "
        f"the 6 generator matrices, not from re-summing raw paths.")
    P = {}
    for i in range(6):
        for j in range(6):
            P[(i, j)] = E[keys[i]].T @ E[keys[j]]
            # sanity: Tr(P_(i,j)) must equal G[i,j] exactly
            assert int(np.sum(np.diag(P[(i, j)]))) == G_int[i][j], \
                f"Tr(E_i^T E_j) mismatch with G[{i},{j}]"
    log(f"  Sanity: Tr(P_(i,j)) == G[i,j] for all 36 pairs -- verified by assertion (no failure raised).")

    D1TD1_from_generators = np.zeros((20, 20), dtype=object)
    for i in range(6):
        for j in range(6):
            D1TD1_from_generators = D1TD1_from_generators + P[(i, j)]
    D1TD1_direct = D1.T @ D1
    reconstruction_match = np.array_equal(D1TD1_from_generators, D1TD1_direct)
    log(f"\n  D1^T D1 reconstructed as sum_(i,j) P_(i,j) (36 terms, all from the 6 "
        f"generators) == D1^T D1 computed directly from D1 itself? {reconstruction_match}")
    assert reconstruction_match, "generator-level reconstruction of D1^T D1 does not match direct computation"

    trace1_direct = int(np.sum(np.diag(D1TD1_from_generators)))
    log(f"  Tr(D1^T D1) via generator reconstruction = {trace1_direct}  "
        f"(matches c^T G c = {trace1_from_cG}: {'PASS' if trace1_direct == trace1_from_cG else 'FAIL'})")

    # --- 2nd moment Tr((D1^T D1)^2) via the SAME generator-level data only:
    # Tr(P_(i,j) @ P_(k,l)) = inner(P_(i,j), P_(k,l).T)  (Frobenius trick,
    # avoids forming (D1^T D1)^2 as one big 20x20 product from scratch --
    # though for a 20x20 matrix this is a minor efficiency point; the
    # substantive point is that ALL inputs are the 6 generator matrices).
    log(f"\n  [operator-level E-algebra data, cont'd] 2nd moment Tr((D1^T D1)^2) "
        f"via the 6^4=1296 generator-level terms Tr(P_(i,j) P_(k,l)) = "
        f"<P_(i,j), P_(k,l)^T>_F, coefficients all 1 (from c):")
    t_mom2 = time.time()
    trace2 = 0
    for i in range(6):
        for j in range(6):
            Pij = P[(i, j)]
            for k in range(6):
                for l in range(6):
                    Pkl_T = P[(k, l)].T
                    trace2 += inner(Pij, Pkl_T)
    trace2 = int(trace2)
    elapsed_mom2 = time.time() - t_mom2
    log(f"    Tr((D1^T D1)^2) [from 1296 generator-level terms] = {trace2}  "
        f"(elapsed {elapsed_mom2:.2f}s)")
    trace2_direct = int(np.sum(np.diag(D1TD1_direct @ D1TD1_direct)))
    log(f"    Cross-check via direct (D1^T D1)^2 trace = {trace2_direct}  "
        f"(matches: {'PASS' if trace2 == trace2_direct else 'FAIL'})")

    # --- Solve for multiplicities from (trace1, trace2, total dimension=20)
    # under the 3-distinct-eigenvalue ansatz {100, 4, 0} -- this is the
    # actual "spectrum derivation" step: 3 linear equations in 3 unknowns,
    # using ONLY generator-level moments, no 20x20 charpoly factorization.
    log(f"\n  [S3 derivation] Solve for multiplicities m100, m4, m0 under the "
        f"3-eigenvalue ansatz {{100, 4, 0}} using ONLY:")
    log(f"    (i)   dimension:           m100 + m4 + m0 = 20")
    log(f"    (ii)  Tr(D1^T D1) = 216:   100*m100 + 4*m4 + 0*m0 = {trace1_direct}")
    log(f"    (iii) Tr((D1^TD1)^2):      10000*m100 + 16*m4 + 0*m0 = {trace2}")
    m100, m4, m0 = sp.symbols('m100 m4 m0')
    sol = sp.solve([
        sp.Eq(m100 + m4 + m0, 20),
        sp.Eq(100 * m100 + 4 * m4, trace1_direct),
        sp.Eq(10000 * m100 + 16 * m4, trace2),
    ], [m100, m4, m0], dict=True)
    log(f"    Exact solution: {sol}")

    derived_mults = None
    if sol:
        s = sol[0]
        derived_mults = {100: int(s[m100]), 4: int(s[m4]), 0: int(s[m0])}
    s3_pass = (derived_mults == {100: 2, 4: 4, 0: 14})
    log(f"    Derived multiplicities: {derived_mults}")
    log(f"    S3 verdict (derived spectrum {{100:2,4:4,0:14}} via generator-level moments, "
        f"NOT via 20x20 charpoly factorization): {'PASS' if s3_pass else 'FAIL'}")
    log(f"    CAVEAT (addressed in S3b below): this solve is ANSWER-AWARE -- the "
        f"eigenvalue VALUES {{100,4,0}} were assumed as a pre-registered ansatz and "
        f"only the multiplicities were derived. S3b closes this gap.")

    # =========================================================================
    # S3b: ANSATZ-FREE derivation -- eigenvalue VALUES and multiplicities both
    # derived from generator-level data alone. Two independent routes:
    #   (b1) minimal-polynomial identity: test M^3 - s*M^2 + p*M = 0 for exact
    #        rationals s,p SOLVED FROM the generator data (two independent
    #        matrix entries), then verified on ALL 400 entries. If it holds,
    #        the eigenvalue set of M is contained in {0} U roots(x^2-sx+p),
    #        and 0 is an actual eigenvalue because rank(M) <= rank(D1) <= 6
    #        < 20 (D1 is a sum of 6 generators).
    #   (b2) pure moment route: from exact Tr(M), Tr(M^2), Tr(M^3), Tr(M^4)
    #        (all from the generator-reconstructed M; no charpoly, no path
    #        re-enumeration), solve the nonlinear system for
    #        (lambda_a, lambda_b, m_a, m_b) under ONLY the assumption
    #        "at most 3 distinct eigenvalues, one of them 0".
    # M := D1TD1_from_generators throughout (the 36-term generator sum; powers
    # of M are algebraically identical to the multi-index expansions
    # sum Tr(P_(i1,j1)...P_(ik,jk)) -- verified explicitly for k=2 above via
    # the 1296-term expansion -- so M^k IS generator-level data).
    # =========================================================================
    log("\n" + "=" * 78)
    log("[S3b] Ansatz-free: eigenvalue VALUES + multiplicities from generator data")
    log("=" * 78)

    M = D1TD1_from_generators  # exact int object array, built from the 36 P_(i,j)
    M2 = M @ M
    M3 = M2 @ M
    M4 = M3 @ M
    t1 = int(np.sum(np.diag(M)))
    t2 = int(np.sum(np.diag(M2)))
    t3 = int(np.sum(np.diag(M3)))
    t4 = int(np.sum(np.diag(M4)))
    log(f"\n  Exact moments of M = D1^T D1 (generator-reconstructed; no charpoly, "
        f"no path re-enumeration):")
    log(f"    Tr(M)   = {t1}")
    log(f"    Tr(M^2) = {t2}   (matches 1296-term generator expansion above: "
        f"{'PASS' if t2 == trace2 else 'FAIL'})")
    log(f"    Tr(M^3) = {t3}")
    log(f"    Tr(M^4) = {t4}")

    # rank bound -> 0 is an eigenvalue (exact rank, NOT a charpoly computation)
    rank_M = to_sympy_matrix(M).rank()
    log(f"\n  Exact rank(M) = {rank_M}  (<= 6 forced by D1 = sum of 6 generators; "
        f"rank < 20 -> 0 IS an eigenvalue, multiplicity {20 - rank_M})")

    # ---- (b1) minimal-polynomial identity route ----
    log(f"\n  -- (b1) minimal-polynomial identity M^3 - s*M^2 + p*M = 0 --")
    # Solve for s,p from the generator data itself: two matrix positions
    # giving an invertible exact 2x2 system  M3[rc] = s*M2[rc] - p*M[rc].
    s_sym, p_sym = sp.symbols('s p')
    positions = []
    for r in range(20):
        for c in range(20):
            cand = (int(M2[r, c]), int(M[r, c]), int(M3[r, c]))
            if cand[0] == 0 and cand[1] == 0:
                continue
            if not positions:
                positions.append((r, c, cand))
            else:
                prev = positions[0][2]
                det2 = prev[0] * (-cand[1]) - (-prev[1]) * cand[0]
                if det2 != 0:
                    positions.append((r, c, cand))
            if len(positions) >= 2:
                break
        if len(positions) >= 2:
            break

    sp_solution = None
    if len(positions) == 2:
        eqs = [sp.Eq(m3v, s_sym * m2v - p_sym * m1v)
               for (_, _, (m2v, m1v, m3v)) in positions]
        sol_sp = sp.solve(eqs, [s_sym, p_sym], dict=True)
        log(f"    Entries used to solve (row,col): {[(r, c) for r, c, _ in positions]}")
        log(f"    Exact solve of the 2x2 system: {sol_sp}")
        if sol_sp:
            sp_solution = (sp.Rational(sol_sp[0][s_sym]), sp.Rational(sol_sp[0][p_sym]))
    else:
        log(f"    Could not find two independent entries -- reported as-is (NEGATIVE).")

    minpoly_holds = False
    eig_set_from_minpoly = None
    if sp_solution is not None:
        s_fr, p_fr = sp_solution
        den = sp.ilcm(s_fr.q, p_fr.q)
        sN, pN = int(s_fr * den), int(p_fr * den)
        residual = int(den) * M3 - sN * M2 + pN * M  # exact object-int
        minpoly_holds = not np.any(residual)
        log(f"    Verify {int(den)}*M^3 - {sN}*M^2 + {pN}*M == 0 on ALL 400 entries "
            f"(exact int): {'HOLDS' if minpoly_holds else 'FAILS'}")
        if minpoly_holds:
            lam = sp.symbols('lam')
            quad_roots = sp.solve(sp.Eq(lam ** 2 - s_fr * lam + p_fr, 0), lam)
            eig_set_from_minpoly = sorted(quad_roots)
            log(f"    => M is annihilated by x*(x^2 - {s_fr}*x + {p_fr})")
            log(f"    => eigenvalue set of M is contained in "
                f"{{0, {eig_set_from_minpoly[0]}, {eig_set_from_minpoly[1]}}}")
            log(f"    0 confirmed actual by rank(M)={rank_M} < 20; both roots confirmed "
                f"actual below via strictly positive derived multiplicities.")
        else:
            nz = np.nonzero(residual)
            log(f"    NEGATIVE: identity fails at {len(nz[0])} entries -- degree-3 "
                f"annihilating polynomial x(x^2-sx+p) with these s,p does NOT hold. "
                f"First failing entry: ({nz[0][0]},{nz[1][0]}), "
                f"residual={residual[nz[0][0], nz[1][0]]}")

    minpoly_mults = None
    b1_pass = False
    if minpoly_holds and eig_set_from_minpoly is not None:
        la, lb = eig_set_from_minpoly
        ma, mb, m0b = sp.symbols('ma mb m0b')
        solm = sp.solve([
            sp.Eq(ma + mb + m0b, 20),
            sp.Eq(la * ma + lb * mb, t1),
            sp.Eq(la ** 2 * ma + lb ** 2 * mb, t2),
        ], [ma, mb, m0b], dict=True)
        log(f"    Multiplicity solve (dim + t1 + t2; eigenvalues now DERIVED, not "
            f"assumed): {solm}")
        if solm:
            sm = solm[0]
            all_nonneg_int = all(v.is_integer and v >= 0 for v in sm.values())
            both_pos = sm[ma] > 0 and sm[mb] > 0
            # t3, t4 were NOT used in this solve -> genuine independent
            # over-determination checks
            t3_check = (la ** 3 * sm[ma] + lb ** 3 * sm[mb] == t3)
            t4_check = (la ** 4 * sm[ma] + lb ** 4 * sm[mb] == t4)
            log(f"    All multiplicities nonnegative integers: {all_nonneg_int}; "
                f"both nonzero-eig mults > 0 (roots actually occur): {both_pos}")
            log(f"    Independent over-determination vs UNUSED moments: "
                f"t3 {'PASS' if t3_check else 'FAIL'}, t4 {'PASS' if t4_check else 'FAIL'}")
            if all_nonneg_int and both_pos and t3_check and t4_check:
                minpoly_mults = {int(la): int(sm[ma]), int(lb): int(sm[mb]),
                                 0: int(sm[m0b])}
                b1_pass = True
    log(f"    (b1) ansatz-free spectrum: {minpoly_mults}  "
        f"[{'PASS' if b1_pass else 'FAIL / NEGATIVE (see above)'}]")

    # ---- (b2) pure moment route ----
    log(f"\n  -- (b2) pure moment route: solve (lambda_a, lambda_b, m_a, m_b) from "
        f"t1..t4 under ONLY 'at most 3 distinct eigenvalues, one of them 0' --")
    la_s, lb_s, ma_s, mb_s = sp.symbols('la lb ma mb', positive=True)
    system = [
        sp.Eq(la_s * ma_s + lb_s * mb_s, t1),
        sp.Eq(la_s ** 2 * ma_s + lb_s ** 2 * mb_s, t2),
        sp.Eq(la_s ** 3 * ma_s + lb_s ** 3 * mb_s, t3),
        sp.Eq(la_s ** 4 * ma_s + lb_s ** 4 * mb_s, t4),
    ]
    sol_b2 = sp.solve(system, [la_s, lb_s, ma_s, mb_s], dict=True)
    log(f"    sympy exact solutions (positivity enforced; solutions come in "
        f"(a<->b) exchange pairs): {sol_b2}")
    b2_spectra = set()
    for sb in sol_b2:
        if all(k in sb for k in (la_s, lb_s, ma_s, mb_s)):
            b2_spectra.add(frozenset([(sb[la_s], sb[ma_s]), (sb[lb_s], sb[mb_s])]))
    b2_unique = (len(b2_spectra) == 1)
    b2_mults = None
    if b2_unique:
        pair = next(iter(b2_spectra))
        ints_ok = all(lv.is_integer and mv.is_integer and mv > 0 for lv, mv in pair)
        d = {int(lv): int(mv) for lv, mv in pair}
        d[0] = 20 - sum(d.values())
        b2_mults = d
        log(f"    Unique solution up to exchange symmetry: {b2_mults} "
            f"(m0 = 20 - m_a - m_b; eigenvalues/mults all positive integers: {ints_ok})")
    else:
        log(f"    NEGATIVE / ambiguous: {len(b2_spectra)} distinct solution sets -- "
            f"moments t1..t4 alone do not pin a unique spectrum under this assumption.")
    b2_pass = b2_unique and b2_mults is not None and \
        all(v >= 0 for v in b2_mults.values())
    log(f"    (b2) ansatz-free spectrum: {b2_mults}  "
        f"[{'PASS' if b2_pass else 'FAIL / NEGATIVE'}]")

    routes_agree = bool(b1_pass and b2_pass and minpoly_mults == b2_mults)
    log(f"\n  (b1) and (b2) agree exactly: {routes_agree}")
    s3b_pass = b1_pass and b2_pass and routes_agree
    log(f"  S3b verdict (eigenvalue VALUES + multiplicities, no eigenvalue ansatz, "
        f"no charpoly, no path re-enumeration): {'PASS' if s3b_pass else 'FAIL / NEGATIVE'}")
    s3b_mults = minpoly_mults if b1_pass else b2_mults

    # =========================================================================
    # S4: acceptance gate -- independent cross-check via direct rank-nullity /
    # charpoly of D1^T D1 (this is the ONLY place a fresh 20x20 exact
    # eigen-structure computation is used, purely as an independent
    # verification of the S3 moment-derived result, not as the derivation).
    # =========================================================================
    log("\n" + "=" * 78)
    log("[S4] Acceptance gate: independent cross-check + final verdict")
    log("=" * 78)

    D1TD1_sp = to_sympy_matrix(D1TD1_direct)
    mult_table, factored = exact_eigen_crosscheck(
        D1TD1_sp, candidate_eigs=[100, 4, 0], label="D1^T D1 (cross-check)", log_fn=log)
    crosscheck_pass = (mult_table == [(100, 2), (4, 4), (0, 14)])
    log(f"\n  Independent direct cross-check multiplicities: {mult_table}  "
        f"(target {{100:2,4:4,0:14}}: {'PASS' if crosscheck_pass else 'FAIL'})")
    log(f"  Exact characteristic polynomial (cross-check): det(D1^TD1 - lambda*I) = {factored}")
    target_factored = sp.factor(x ** 14 * (x - 100) ** 2 * (x - 4) ** 4)
    charpoly_match = sp.simplify(factored - target_factored) == 0
    log(f"  Matches target lambda^14(lambda-100)^2(lambda-4)^4 exactly: "
        f"{'PASS' if charpoly_match else 'FAIL'}")

    s3b_matches_crosscheck = (s3b_mults == {100: 2, 4: 4, 0: 14})
    log(f"\n  S3b ansatz-free spectrum matches independent cross-check: "
        f"{'PASS' if s3b_matches_crosscheck else 'FAIL'}")

    overall_pass = (s1_pass and s3_pass and s3b_pass and s3b_matches_crosscheck
                    and crosscheck_pass and charpoly_match)
    log(f"\n  OVERALL ACCEPTANCE GATE: {'PASS' if overall_pass else 'FAIL'}")
    if not overall_pass:
        log(f"  Breakdown -- S1(operator count/proportionality): {'PASS' if s1_pass else 'FAIL'}, "
            f"S3(ansatz multiplicity solve): {'PASS' if s3_pass else 'FAIL'}, "
            f"S3b(ansatz-free values+mults): {'PASS' if s3b_pass else 'FAIL'}, "
            f"S3b==crosscheck: {'PASS' if s3b_matches_crosscheck else 'FAIL'}, "
            f"cross-check: {'PASS' if crosscheck_pass else 'FAIL'}, "
            f"charpoly match: {'PASS' if charpoly_match else 'FAIL'}")

    # =========================================================================
    # Summary
    # =========================================================================
    log("\n" + "=" * 78)
    log("[Summary]")
    log("=" * 78)
    log(f"\n  E-algebra multiplication table (Gram G, 6x6, exact integers), keys={keys}:")
    for i in range(6):
        row = " ".join(f"{G_int[i][j]:>5d}" for j in range(6))
        log(f"    {keys[i][0]}{keys[i][1]}: {row}")
    log(f"\n  Distinct nonzero E_ab: {len(E)} (pred. 6) -- S1: {'PASS' if s1_pass else 'FAIL'}")
    log(f"  Gram exact eigenvalues: {[str(k) for k in eigs_G.keys()]} with mults {list(eigs_G.values())}")
    log(f"  Moments (all generator-level, exact): t1={t1}, t2={t2}, t3={t3}, t4={t4}")
    log(f"  S3  (ansatz {{100,4,0}}, mults only): {derived_mults}")
    log(f"  S3b (ansatz-free, b1 minpoly route):  {minpoly_mults}  "
        f"[minpoly identity holds: {minpoly_holds}, rank(M)={rank_M}]")
    log(f"  S3b (ansatz-free, b2 moment route):   {b2_mults}  [routes agree: {routes_agree}]")
    log(f"  Cross-check (direct 20x20 rank-nullity/charpoly): {mult_table}")
    log(f"  OVERALL: {'PASS' if overall_pass else 'FAIL'}")

    conclusion = (
        f"CONCLUSION: S1_distinct_E_ab=6:{s1_pass} | "
        f"S3_ansatz_mult_solve:{s3_pass} | "
        f"S3b_ansatz_free_values+mults:{s3b_pass} | "
        f"S4_crosscheck_charpoly_match:{charpoly_match} | "
        f"OVERALL:{'PASS' if overall_pass else 'FAIL'}"
    )
    log(f"\n{conclusion}")

    log(f"\n  Total elapsed: {time.time()-t_start:.1f}s")
    log("\n=== DONE ===")

    _finish(
        s1_pass=s1_pass, s3_pass=s3_pass, crosscheck_pass=crosscheck_pass,
        charpoly_match=charpoly_match, overall_pass=overall_pass,
        derived_mults=derived_mults, mult_table=mult_table,
        s3b_pass=s3b_pass, s3b_mults=s3b_mults,
        minpoly_holds=minpoly_holds, moments=(t1, t2, t3, t4),
    )


def _finish(**kw):
    try:
        with open(OUT_PATH, "w", encoding="utf-8") as f:
            f.write("\n".join(_LOG_LINES) + "\n")
        print(f"\n[results written to {OUT_PATH}]")
    except Exception as e:
        print(f"WARNING: failed to write results file: {e}", file=sys.stderr)

    print("\n--- 5-line summary ---")
    print(f"1) S1: {6} distinct nonzero E_ab operators found, each the unique "
          f"(singleton-group) representative of its (first,last) class: "
          f"{'PASS' if kw.get('s1_pass') else 'FAIL'}.")
    print(f"2) S2: exact 6x6 Gram matrix G of the E_ab computed with exact "
          f"rational eigen-decomposition (see results file).")
    print(f"3) S3/S3b: moments t1..t4 = {kw.get('moments')}; ansatz-free derivation "
          f"(minpoly identity holds: {kw.get('minpoly_holds')}; moment solve) gives "
          f"eigenvalue VALUES + mults = {kw.get('s3b_mults')} "
          f"({'PASS' if kw.get('s3b_pass') else 'FAIL'}); "
          f"answer-aware S3 mult-only solve also {'PASS' if kw.get('s3_pass') else 'FAIL'}.")
    print(f"4) S4: independent direct cross-check (rank-nullity + charpoly) "
          f"gives {kw.get('mult_table')}, matching target lambda^14(lambda-100)^2(lambda-4)^4: "
          f"{'PASS' if kw.get('charpoly_match') else 'FAIL'}.")
    print(f"5) OVERALL ACCEPTANCE GATE: {'PASS' if kw.get('overall_pass') else 'FAIL'}.")


if __name__ == "__main__":
    main()
