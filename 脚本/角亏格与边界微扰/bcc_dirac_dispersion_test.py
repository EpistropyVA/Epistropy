"""
bcc_dirac_dispersion_test.py

Bloch-dispersion (Dirac-type quadratic band structure) test on the 20-face
BCC transfer algebra. Reuses ref.build_T_matrices() and to_exact_int()
verbatim from bcc_diagonal_channel_composition.py (which itself reuses the
verified construction from bcc_image_method_test.py). No reimplementation
of the hopping-block construction.

Task (single, pre-registered):
  H(k) = T0 + sum_i (T_i e^{i k_i} + T_i^T e^{-i k_i}), i in {x,y,z}.
  S1. Exact spectrum of H(0) (sympy, exact rational/algebraic).
  S2. Exact degenerate 2nd-order perturbation theory along k = k*e_x:
        H(k) = H0 + i*k*Vx - (k^2/2)*Wx + O(k^3),  Vx = Tx-Tx^T, Wx = Tx+Tx^T.
      For each distinct eigenvalue E of H0 with orthogonal projector P:
        A_j = -[P Vx (E-H0)^+ Vx P] - (1/2)[P Wx P]     (derived sign, see note)
      a_n = eigenvalues of A_j restricted to the eigenspace (via generalized
      eigenproblem in the eigenvector basis, exact rational arithmetic).
  S3. mpmath 50-digit numeric cross-check at k=0.001,0.002 (centered 2nd
      difference to kill any odd-order term), plus isotropy check along e_y.
  S4. Pre-registered acceptance gate: flat bands, Dirac product 2*E*a_n
      common-value test (report AS-IS, no tuning), rational coincidences.

Sign-convention note (stated BEFORE running, per task instructions):
  Standard degenerate 2nd-order PT (Sakurai convention) for
  H(k) = H0 + k*H1 + k^2*H2 with H1 = i*Vx (Hermitian, since Vx real
  antisymmetric) and H2 = -Wx/2 gives, for the restriction to eigenspace j:
      A_j = P H1 (E_j-H0)^+ H1 P + P H2 P
          = P (i Vx) G_j (i Vx) P + P H2 P     [G_j = (E_j-H0)^+ restricted]
          = i^2 * P Vx G_j Vx P + P H2 P
          = - P Vx G_j Vx P - (1/2) P Wx P.
  This has an EXTRA MINUS SIGN relative to the naive formula the task
  statement wrote out ("Heff = P V (E-H0)^+ V P - (1/2) P W P", i.e. positive
  first term). Both sign choices are computed below and checked against the
  S3 numeric fit; whichever one matches numerics is reported as validated,
  and the mismatch is reported honestly (not hidden).

Results written to bcc_dirac_dispersion_test_results.txt (same dir).
"""

import io
import importlib.util
import sys
import time

import sympy as sp
import mpmath as mp

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE_DIR = ("d:/AI thoery/.agent/scripts/"
            "有趣的拓扑和几何的互洽/角亏格与边界微扰")
REF_PATH = BASE_DIR + "/bcc_diagonal_channel_composition.py"
OUT_PATH = BASE_DIR + "/bcc_dirac_dispersion_test_results.txt"

_LOG_LINES = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG_LINES.append(line)


# ---------------------------------------------------------------------------
# Load the verified reference module (reuse to_exact_int + ref.build_T_matrices
# verbatim; no reimplementation).
# ---------------------------------------------------------------------------
_spec = importlib.util.spec_from_file_location("bcc_diagonal_channel_composition", REF_PATH)
refmod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(refmod)  # module __name__ != "__main__", refmod.main() does NOT run

to_exact_int = refmod.to_exact_int
ref = refmod.ref  # inner reference module (bcc_image_method_test), already loaded by refmod

KNOWN_RATIONALS = [sp.Rational(58, 21), sp.Rational(-2, 3), sp.Rational(15, 7), sp.Rational(-5, 3)]


def obj_to_sympy_matrix(M_obj):
    """Convert a numpy object-dtype exact-int matrix (from to_exact_int) into
    a sympy exact-integer Matrix."""
    rows = M_obj.shape[0]
    cols = M_obj.shape[1]
    return sp.Matrix(rows, cols, lambda i, j: sp.Integer(int(M_obj[i, j])))


def main():
    t_start = time.time()
    log("=" * 78)
    log("BCC Bloch dispersion test: H(k) = T0 + sum_i (T_i e^{ik_i} + T_i^T e^{-ik_i})")
    log("Exact sympy for S1/S2, mpmath(50 digits) numeric cross-check for S3.")
    log("=" * 78)

    T = ref.build_T_matrices()
    Tx_o = to_exact_int(T[(1, 0, 0)])
    Ty_o = to_exact_int(T[(0, 1, 0)])
    Tz_o = to_exact_int(T[(0, 0, 1)])
    T0_o = to_exact_int(T[(0, 0, 0)])

    Tx = obj_to_sympy_matrix(Tx_o)
    Ty = obj_to_sympy_matrix(Ty_o)
    Tz = obj_to_sympy_matrix(Tz_o)
    T0 = sp.Matrix(obj_to_sympy_matrix(T0_o))

    n = Tx.shape[0]
    log(f"\n[Setup] Loaded T0,Tx,Ty,Tz as exact sympy {n}x{n} integer matrices "
        f"(reused verbatim from ref.build_T_matrices() via bcc_diagonal_channel_composition.to_exact_int).")

    # sanity checks on known exact facts (T_{-i}=T_i^T, T_i^2=0, T_i T_i^T T_i = 9 T_i)
    facts_ok = True
    for name, Ti in (("x", Tx), ("y", Ty), ("z", Tz)):
        z1 = (Ti * Ti) == sp.zeros(n, n)
        z2 = (Ti * Ti.T * Ti) == 9 * Ti
        facts_ok = facts_ok and z1 and z2
        log(f"  known-fact check T_{name}^2=0: {z1} ; T_{name} T_{name}^T T_{name} = 9 T_{name}: {z2}")
    log(f"  All known exact facts verified: {facts_ok}")

    H0 = T0 + (Tx + Tx.T) + (Ty + Ty.T) + (Tz + Tz.T)
    is_sym = (H0 == H0.T)
    log(f"\n  H0 = T0 + sum_i (T_i+T_i^T) built. Symmetric (exact integer matrix): {is_sym}")

    Vx = Tx - Tx.T
    Wx = Tx + Tx.T
    Vy = Ty - Ty.T
    Wy = Ty + Ty.T
    log(f"  Vx antisymmetric: {Vx == -Vx.T} ; Wx symmetric: {Wx == Wx.T}")

    # ------------------------------------------------------------
    # S1: exact spectrum of H0
    # ------------------------------------------------------------
    log("\n" + "=" * 78)
    log("[S1] Exact spectrum of H(0)")
    log("=" * 78)

    t0 = time.time()
    eigd = H0.eigenvals()  # dict: eigenvalue(sympy expr, exact) -> multiplicity
    log(f"  eigenvals() elapsed: {time.time()-t0:.2f}s")

    all_rational = all(e.is_rational for e in eigd.keys())
    log(f"  All eigenvalues rational: {all_rational}")

    mult_sum = sum(eigd.values())
    log(f"  Distinct eigenvalues: {len(eigd)} ; multiplicity sum: {mult_sum} (should be {n}: {mult_sum == n})")

    log(f"\n  {'eigenvalue (exact)':>22} | {'multiplicity':>12}")
    for e in sorted(eigd.keys(), key=lambda x: sp.N(x)):
        log(f"  {str(e):>22} | {eigd[e]:>12}")

    # ------------------------------------------------------------
    # Build exact orthogonal projectors P_j for each distinct eigenvalue,
    # via P = V (V^T V)^{-1} V^T with V = nullspace basis of (H0 - e I).
    # ------------------------------------------------------------
    log("\n  Building exact orthogonal projectors P_j via nullspace(H0 - e*I)...")
    t0 = time.time()
    eig_list = sorted(eigd.keys(), key=lambda x: sp.N(x))
    proj = {}
    basis = {}
    for e in eig_list:
        NS = (H0 - e * sp.eye(n)).nullspace()
        mult = len(NS)
        assert mult == eigd[e], f"nullspace dim {mult} != eigenvals() multiplicity {eigd[e]} for e={e}"
        V = sp.Matrix.hstack(*NS)  # n x mult
        G = V.T * V  # mult x mult Gram matrix, exact rational, invertible
        P = V * G.inv() * V.T
        basis[e] = V
        proj[e] = P
    log(f"  Projector construction elapsed: {time.time()-t0:.2f}s")

    sumP = sp.zeros(n, n)
    for e in eig_list:
        sumP += proj[e]
    check_sumP = (sumP == sp.eye(n))
    log(f"  sum_j P_j == Identity (exact): {check_sumP}")

    sumEP = sp.zeros(n, n)
    for e in eig_list:
        sumEP += e * proj[e]
    check_H0recon = (sp.simplify(sumEP - H0) == sp.zeros(n, n))
    log(f"  sum_j E_j*P_j == H0 (exact spectral reconstruction): {check_H0recon}")

    # ------------------------------------------------------------
    # S2: exact 2nd-order degenerate PT coefficients along e_x
    # ------------------------------------------------------------
    log("\n" + "=" * 78)
    log("[S2] Exact degenerate 2nd-order PT quadratic coefficients a_n (k along e_x)")
    log("=" * 78)
    log("\n  Sign convention (see module docstring): derived formula uses")
    log("    A_j = -[P_j Vx G_j Vx P_j] - (1/2)[P_j Wx P_j],  G_j = sum_{k!=j} P_k/(E_j-E_k)")
    log("  Naive task-literal formula (opposite sign on first term) also computed for comparison:")
    log("    A_j' = +[P_j Vx G_j Vx P_j] - (1/2)[P_j Wx P_j]")

    t0 = time.time()
    results_s2 = {}  # e -> list of (a_n_derived, a_n_naive) sympy exact
    for e in eig_list:
        V = basis[e]
        mult = V.shape[1]
        Gj = sp.zeros(n, n)
        for k in eig_list:
            if k == e:
                continue
            Gj += proj[k] / (e - k)
        # B_j = V^T Vx Gj Vx V  (mult x mult), C_j = V^T V (Gram, already have as G above but recompute)
        Bj = V.T * Vx * Gj * Vx * V
        Cj = V.T * V
        Wj = V.T * Wx * V
        Cj_inv = Cj.inv()
        A_derived = Cj_inv * (-Bj - sp.Rational(1, 2) * Wj)
        A_naive = Cj_inv * (Bj - sp.Rational(1, 2) * Wj)
        a_derived = list(A_derived.eigenvals().items())  # (value, mult) pairs (may not be symmetric matrix form but real eigenvalues expected)
        a_naive = list(A_naive.eigenvals().items())
        results_s2[e] = {
            "mult": mult,
            "a_derived": a_derived,
            "a_naive": a_naive,
        }
        log(f"\n  E = {e}  (multiplicity {mult})")
        log(f"    a_n (derived, -sign)  : {a_derived}")
        log(f"    a_n (naive, +sign)    : {a_naive}")
    log(f"\n  S2 elapsed: {time.time()-t0:.2f}s")

    # ------------------------------------------------------------
    # S3: mpmath 50-digit numeric cross-check
    # ------------------------------------------------------------
    log("\n" + "=" * 78)
    log("[S3] Numeric cross-check (mpmath, 50 digits), centered 2nd difference")
    log("=" * 78)

    mp.mp.dps = 50

    def sympy_mat_to_mp(M):
        rows, cols = M.shape
        A = mp.matrix(rows, cols)
        for i in range(rows):
            for j in range(cols):
                A[i, j] = mp.mpf(int(M[i, j]))
        return A

    H0_mp = sympy_mat_to_mp(H0)
    Vx_mp = sympy_mat_to_mp(Vx)
    Wx_mp = sympy_mat_to_mp(Wx)
    Vy_mp = sympy_mat_to_mp(Vy)
    Wy_mp = sympy_mat_to_mp(Wy)

    def build_Hk(k_val, V_mp, W_mp):
        kk = mp.mpf(k_val)
        Hk = mp.matrix(n, n)
        for i in range(n):
            for j in range(n):
                Hk[i, j] = mp.mpc(H0_mp[i, j] - (kk * kk / 2) * W_mp[i, j], kk * V_mp[i, j])
        return Hk

    def eig_sorted(Hmat):
        E, _ = mp.eig(Hmat)
        Er = sorted([mp.re(x) for x in E])
        return Er

    E0_num = eig_sorted(H0_mp)
    log(f"  H0 numeric eigenvalues (sorted, 50-digit, showing 12 digits): "
        f"{[mp.nstr(x, 12) for x in E0_num]}")

    # baseline groups from exact eigd, sorted ascending with multiplicity expanded
    baseline_expanded = []
    for e in eig_list:
        for _ in range(eigd[e]):
            baseline_expanded.append(e)
    baseline_expanded_num = [mp.mpf(sp.nsimplify(x)) if not isinstance(x, (int, float)) else mp.mpf(x)
                              for x in [sp.N(v, 50) for v in baseline_expanded]]
    baseline_expanded_num = sorted(baseline_expanded_num)

    match_tol = mp.mpf('1e-30')
    max_dev = max(abs(a - b) for a, b in zip(E0_num, baseline_expanded_num))
    log(f"  Max |numeric E0 - exact E0| over sorted list = {mp.nstr(max_dev, 10)} "
        f"(sanity: should be ~0, exact-vs-numeric agreement)")

    def compute_numeric_a(axis_V_mp, axis_W_mp, k_val):
        Hk_plus = build_Hk(k_val, axis_V_mp, axis_W_mp)
        Hk_minus = build_Hk(-k_val, axis_V_mp, axis_W_mp)
        Ep = eig_sorted(Hk_plus)
        Em = eig_sorted(Hk_minus)
        kk = mp.mpf(k_val)
        a_num = []
        for i in range(n):
            a_i = (Ep[i] + Em[i] - 2 * E0_num[i]) / (kk * kk)
            a_num.append(a_i)
        return a_num

    log("\n  --- k along e_x, centered 2nd difference a_n = (E(k)+E(-k)-2E(0))/k^2 ---")
    a_num_k1 = compute_numeric_a(Vx_mp, Wx_mp, mp.mpf('0.001'))
    a_num_k2 = compute_numeric_a(Vx_mp, Wx_mp, mp.mpf('0.002'))

    # group by baseline eigenvalue (sorted order matches E0_num order which matches baseline_expanded_num order)
    # build group boundaries from eig_list multiplicities in ascending numeric order
    eig_list_sorted_by_num = sorted(eig_list, key=lambda x: sp.N(x))
    idx = 0
    group_bounds = []  # (e, start, end)
    for e in eig_list_sorted_by_num:
        m = eigd[e]
        group_bounds.append((e, idx, idx + m))
        idx += m

    log(f"\n  {'E(0) exact':>14} | {'mult':>4} | {'a_n (k=0.001) [sorted]':>40} | {'a_n (k=0.002) [sorted]':>40} | agree>=6dig")
    convergence_all_ok = True
    numeric_a_by_e = {}
    for e, s, en in group_bounds:
        seg1 = sorted(a_num_k1[s:en])
        seg2 = sorted(a_num_k2[s:en])
        agree = all(abs(x - y) < mp.mpf('1e-6') * (abs(x) + 1) for x, y in zip(seg1, seg2))
        convergence_all_ok = convergence_all_ok and agree
        numeric_a_by_e[e] = seg1
        seg1_s = [mp.nstr(v, 10) for v in seg1]
        seg2_s = [mp.nstr(v, 10) for v in seg2]
        log(f"  {str(e):>14} | {en-s:>4} | {str(seg1_s):>40} | {str(seg2_s):>40} | {agree}")

    log(f"\n  S3 k1-vs-k2 convergence (all bands agree to >=6 digits): {convergence_all_ok}")

    # compare numeric a_n (k->0 extrapolated, use k1 result as best) to S2 exact derived/naive
    log("\n  --- S2 (exact) vs S3 (numeric, e_x) comparison, per eigenvalue group ---")
    sign_match_derived = True
    sign_match_naive = True
    for e, s, en in group_bounds:
        num_seg = numeric_a_by_e[e]
        derived_vals = sorted([sp.N(v, 30) for v, m in results_s2[e]["a_derived"] for _ in range(m)])
        naive_vals = sorted([sp.N(v, 30) for v, m in results_s2[e]["a_naive"] for _ in range(m)])
        derived_mp = [mp.mpf(str(v)) for v in derived_vals]
        naive_mp = [mp.mpf(str(v)) for v in naive_vals]
        dev_derived = max((abs(a - b) for a, b in zip(num_seg, derived_mp)), default=mp.mpf(0))
        dev_naive = max((abs(a - b) for a, b in zip(num_seg, naive_mp)), default=mp.mpf(0))
        ok_derived = dev_derived < mp.mpf('1e-6')
        ok_naive = dev_naive < mp.mpf('1e-6')
        sign_match_derived = sign_match_derived and ok_derived
        sign_match_naive = sign_match_naive and ok_naive
        log(f"  E={e}: numeric={[mp.nstr(v,10) for v in num_seg]}  "
            f"derived={[mp.nstr(v,10) for v in derived_mp]} (match={ok_derived})  "
            f"naive={[mp.nstr(v,10) for v in naive_mp]} (match={ok_naive})")

    log(f"\n  VERDICT: derived-sign formula matches numerics on ALL bands: {sign_match_derived}")
    log(f"  VERDICT: naive-sign formula matches numerics on ALL bands: {sign_match_naive}")
    if sign_match_derived and not sign_match_naive:
        chosen = "derived"
    elif sign_match_naive and not sign_match_derived:
        chosen = "naive"
    elif sign_match_derived and sign_match_naive:
        chosen = "both (degenerate: coefficients are all zero or formulas coincide)"
    else:
        chosen = "NEITHER -- reported as-is, no forcing"
    log(f"  Sign convention selected by numeric cross-check: {chosen}")

    a_final = {}
    if sign_match_derived:
        for e in eig_list:
            a_final[e] = sorted([sp.N(v, 30) for v, m in results_s2[e]["a_derived"] for _ in range(m)])
        final_label = "derived"
    elif sign_match_naive:
        for e in eig_list:
            a_final[e] = sorted([sp.N(v, 30) for v, m in results_s2[e]["a_naive"] for _ in range(m)])
        final_label = "naive"
    else:
        for e, s, en in group_bounds:
            a_final[e] = numeric_a_by_e[e]  # fall back to numeric-only, flagged
        final_label = "numeric-fallback (neither exact formula matched)"

    # isotropy check along e_y for 3 sample bands
    log("\n  --- Isotropy check: k along e_y for 3 sample bands ---")
    sample_es = [eig_list_sorted_by_num[0], eig_list_sorted_by_num[len(eig_list_sorted_by_num)//2],
                 eig_list_sorted_by_num[-1]]
    E0_num_y = eig_sorted(H0_mp)  # same H0
    a_num_y_k1 = compute_numeric_a(Vy_mp, Wy_mp, mp.mpf('0.001'))
    isotropy_ok_all = True
    for e in sample_es:
        for (ee, s, en) in group_bounds:
            if ee == e:
                seg_x = numeric_a_by_e[e]
                seg_y = sorted(a_num_y_k1[s:en])
                dev = max((abs(a - b) for a, b in zip(seg_x, seg_y)), default=mp.mpf(0))
                ok = dev < mp.mpf('1e-5')
                isotropy_ok_all = isotropy_ok_all and ok
                log(f"  E={e}: a_n(e_x)={[mp.nstr(v,8) for v in seg_x]}  "
                    f"a_n(e_y)={[mp.nstr(v,8) for v in seg_y]}  isotropic={ok}")
    log(f"\n  Isotropy verdict (e_x vs e_y, sample bands): {isotropy_ok_all}")

    # ------------------------------------------------------------
    # S4: pre-registered acceptance gate
    # ------------------------------------------------------------
    log("\n" + "=" * 78)
    log("[S4] Pre-registered acceptance gate")
    log("=" * 78)

    log("\n  (a) Flat bands (a_n exactly 0, using selected sign convention '%s'):" % final_label)
    flat_bands = []
    for e in eig_list_sorted_by_num:
        vals = a_final[e]
        for v in vals:
            is_flat = (sp.nsimplify(v) == 0) if final_label != "numeric-fallback (neither exact formula matched)" else (abs(v) < mp.mpf('1e-8'))
            if is_flat:
                flat_bands.append(e)
    log(f"    Eigenvalues with at least one exactly-flat (a_n=0) branch: {flat_bands}")

    log("\n  (b) Dirac test: product 2*E_n(0)*a_n for every band with E!=0 and a_n!=0")
    dirac_table = []
    for e in eig_list_sorted_by_num:
        if e == 0:
            continue
        vals = a_final[e]
        for v in vals:
            if final_label != "numeric-fallback (neither exact formula matched)":
                vv = sp.nsimplify(v)
                if vv == 0:
                    continue
                prod = sp.nsimplify(2 * e * vv)
                dirac_table.append((e, vv, prod))
            else:
                if abs(v) < mp.mpf('1e-8'):
                    continue
                prod = 2 * e * v
                dirac_table.append((e, v, prod))

    log(f"\n  {'E_n(0)':>14} | {'a_n':>16} | {'2*E*a_n':>16}")
    for e, a, p in dirac_table:
        log(f"  {str(e):>14} | {str(a):>16} | {str(p):>16}")

    if dirac_table:
        products = [p for _, _, p in dirac_table]
        if final_label != "numeric-fallback (neither exact formula matched)":
            common = len(set(products)) == 1
        else:
            common = max(abs(p - products[0]) for p in products) < mp.mpf('1e-6') * (abs(products[0]) + 1)
        log(f"\n  All products equal (single common c^2)?: {common}")
        if common:
            log(f"    c^2 = {products[0]}")
        else:
            log("    Products differ -- NEGATIVE result on the Dirac/Feynman-checkerboard hypothesis, reported as-is.")
    else:
        log("\n  No bands with both E!=0 and a_n!=0 -- Dirac test vacuous.")
        common = None

    log("\n  (c) Observation only: rational coincidences with {58/21, -2/3, 15/7, -5/3}")
    coincidences = []
    for e in eig_list_sorted_by_num:
        if e.is_rational:
            for kr in KNOWN_RATIONALS:
                if sp.simplify(e - kr) == 0:
                    coincidences.append((e, kr))
    if coincidences:
        for e, kr in coincidences:
            log(f"    H0 eigenvalue {e} == known per-sector value {kr}")
    else:
        log("    No exact coincidences found between H(0) eigenvalues and the listed per-sector values.")

    # ------------------------------------------------------------
    # Final 5-line summary
    # ------------------------------------------------------------
    log("\n" + "=" * 78)
    log("[5-line summary]")
    log("=" * 78)
    spectrum_str = ", ".join(f"{e}(x{eigd[e]})" for e in eig_list_sorted_by_num)
    log(f"1) S1 exact spectrum of H(0): {spectrum_str}")
    coeff_str = "; ".join(f"E={e}: a_n={a_final[e]}" for e in eig_list_sorted_by_num)
    log(f"2) S2 coefficient table (sign convention: {final_label}): {coeff_str}")
    log(f"3) S3 cross-check: k1-vs-k2 convergence={convergence_all_ok}, "
        f"sign match derived={sign_match_derived}, sign match naive={sign_match_naive}, "
        f"isotropy(e_x vs e_y)={isotropy_ok_all}")
    if dirac_table:
        log(f"4) S4b Dirac verdict: common c^2 across all nonzero-mass bands = {common} "
            f"| table: {[(str(e), str(a), str(p)) for e,a,p in dirac_table]}")
    else:
        log("4) S4b Dirac verdict: vacuous (no qualifying bands)")
    log(f"5) S4c observations: {coincidences if coincidences else 'none'}")

    log(f"\n  Total elapsed: {time.time()-t_start:.1f}s")
    log("\n=== DONE ===")

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(_LOG_LINES) + "\n")
    print(f"\n[results written to {OUT_PATH}]")


if __name__ == "__main__":
    main()
