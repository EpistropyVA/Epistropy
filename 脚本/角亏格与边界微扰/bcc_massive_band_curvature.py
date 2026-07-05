"""
bcc_massive_band_curvature.py

Exact quadratic band curvatures at k=0 for the massive (non-Dirac,
non-flat) dispersive bands of the 20-face BCC transfer algebra Bloch
Hamiltonian H(k) = T0 + sum_i (T_i e^{i k_i} + T_i^T e^{-i k_i}).

Reuses ref.build_T_matrices() and to_exact_int() verbatim (via the same
importlib loading pattern as bcc_dirac_dispersion_test.py -> ultimately
bcc_diagonal_channel_composition.py -> bcc_image_method_test.py). The
H(0) exact spectrum and sign convention (derived formula, numerically
validated in bcc_dirac_dispersion_test.py) are reused as established facts:

  charpoly(H0) = (x-3)(x+1)^5(x+3)^6(x^2-14x+21)(x^2-2x-7)^3
  eigenvalues: -3(x6), -1(x5), 3(x1), 1+2*sqrt(2)(x3), 1-2*sqrt(2)(x3),
               7+2*sqrt(7)(x1), 7-2*sqrt(7)(x1)
  Flat (a=0) bands: all 6 at E=-3; two of three at each of 1+-2*sqrt(2);
  three of five at E=-1 (Dirac point, excluded here -- handled elsewhere).

Task (pre-registered, single run):
  For each MASSIVE dispersive band:
    E0 in {3, 7+2*sqrt(7), 7-2*sqrt(7)}          (nondegenerate, mult 1)
    E0 in {1+2*sqrt(2), 1-2*sqrt(2)}              (mult 3; ONE of the three
                                                    is dispersive, other two
                                                    are the known flat ones)
  compute E(u) = E0 + a*|u|^2 + O(u^4) along u in {(100),(110),(111)}
  SEPARATELY (no isotropy assumed a priori).

Sign convention / PT formula (reused verbatim from bcc_dirac_dispersion_test.py,
already validated against numerics there):
  H(k) = H0 + i*k*V_u - (k^2/2)*W_u + O(k^3), with for a UNIT direction
  u=(ux,uy,uz):  V_u = ux*Vx+uy*Vy+uz*Vz,  W_u = ux^2*Wx+uy^2*Wy+uz^2*Wz
  (cross terms u_i*u_j, i!=j, do NOT appear at this order: e^{i k u_i} is a
  per-axis power series in k*u_i separately, T0/T_i/T_i^T couple only to
  their own axis).
  For eigenspace j with projector P_j, basis V (n x mult):
    G_j = sum_{k!=j} P_k/(E_j-E_k)
    B_j = V^T V_u G_j V_u V ,  W_j = V^T W_u V ,  C_j = V^T V
    A_j = C_j^{-1} * ( -B_j - (1/2) W_j )         [validated "derived" sign]
    a_n = eigenvalues of A_j  (mult of them; for mult=1 this is the standard
    non-degenerate 2nd-order PT scalar).

[PRE-REGISTERED GATES -- written BEFORE running]
  G1: a is isotropic (same along (100),(110),(111)) for every massive band.
      Predicted: YES (weak prior from earlier e_x-vs-e_y check).
  G2: each exact a is a rational combination in the band's own field
      (Q for E=3; Q(sqrt(7)) for 7+-2*sqrt(7); Q(sqrt(2)) for 1+-2*sqrt(2)).
      Predicted: YES.
  G3: denominators appearing in exact a belong to the {3,7,21} family.
      No strong prediction -- report finding as-is.

[COMPUTE PATH -- mandatory, per instructions: a prior fully-symbolic run
on this system stalled >100min]
  Stage A (numeric): float64 spectrum at |u|=1e-3,2e-3 per direction,
    centered 2nd difference + Richardson extrapolation (index-matched via
    sorted-spectrum group segments, same pattern as bcc_dirac_dispersion_test.py S3).
  Stage B (exact upgrade): sympy exact projectors (built ONCE, in a
    worker subprocess with a hard 300s timeout so a stall can actually be
    killed), then per band/direction exact 2nd-order PT via A_j above
    (each submission also has a 300s hard timeout). NEGATIVE/timeout
    reported as-is with the Stage-A numeric value and its digit count;
    no massaging.

Results written incrementally (flushed) to
bcc_massive_band_curvature_results.txt (same dir).
"""

import io
import os
import sys
import time
import importlib.util
import concurrent.futures as cf

import numpy as np
import sympy as sp

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf_8"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

BASE_DIR = ("d:/AI thoery/.agent/scripts/"
            "有趣的拓扑和几何的互洽/角亏格与边界微扰")
REF_PATH = BASE_DIR + "/bcc_diagonal_channel_composition.py"
OUT_PATH = BASE_DIR + "/bcc_massive_band_curvature_results.txt"

TIMEOUT_SEC = 300  # 5 min hard timeout per exact sympy stage (per task rules)

# fresh file at start
with open(OUT_PATH, "w", encoding="utf-8") as _f:
    _f.write("")

_LOG_LINES = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG_LINES.append(line)
    with open(OUT_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()


# ---------------------------------------------------------------------------
# Matrix construction: reused verbatim (same pattern as bcc_dirac_dispersion_test.py)
# ---------------------------------------------------------------------------
def build_matrices():
    spec = importlib.util.spec_from_file_location("bcc_diagonal_channel_composition", REF_PATH)
    refmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(refmod)  # module __name__ != "__main__" -> refmod.main() does not run
    to_exact_int = refmod.to_exact_int
    ref = refmod.ref

    T = ref.build_T_matrices()

    def conv(M_obj_input):
        obj = to_exact_int(M_obj_input)
        rows, cols = obj.shape
        return sp.Matrix(rows, cols, lambda i, j: sp.Integer(int(obj[i, j])))

    Tx = conv(T[(1, 0, 0)])
    Ty = conv(T[(0, 1, 0)])
    Tz = conv(T[(0, 0, 1)])
    T0 = conv(T[(0, 0, 0)])

    H0 = T0 + (Tx + Tx.T) + (Ty + Ty.T) + (Tz + Tz.T)
    Vx, Wx = Tx - Tx.T, Tx + Tx.T
    Vy, Wy = Ty - Ty.T, Ty + Ty.T
    Vz, Wz = Tz - Tz.T, Tz + Tz.T
    return H0, Vx, Vy, Vz, Wx, Wy, Wz


# ---------------------------------------------------------------------------
# Worker functions (module-level -> picklable for ProcessPoolExecutor)
# ---------------------------------------------------------------------------
def _worker_build_projectors(H0, eig_list_exprs):
    n = H0.shape[0]
    proj = {}
    basis = {}
    for e in eig_list_exprs:
        NS = (H0 - e * sp.eye(n)).nullspace()
        V = sp.Matrix.hstack(*NS)
        G = V.T * V
        P = V * G.inv() * V.T
        proj[e] = P
        basis[e] = V
    return proj, basis


def _worker_exact_a(H0, Vu, Wu, e_target, eig_list_exprs, proj, basis):
    n = H0.shape[0]
    V = basis[e_target]
    mult = V.shape[1]
    Gj = sp.zeros(n, n)
    for k in eig_list_exprs:
        if k == e_target:
            continue
        Gj += proj[k] / (e_target - k)
    Bj = V.T * Vu * Gj * Vu * V
    Cj = V.T * V
    Wj = V.T * Wu * V
    A = sp.simplify(Cj.inv() * (-Bj - sp.Rational(1, 2) * Wj))
    evals = list(A.eigenvals().items())
    evals = [(sp.simplify(v), m) for v, m in evals]
    return evals


def submit_with_timeout(executor, fn, args, timeout=TIMEOUT_SEC):
    fut = executor.submit(fn, *args)
    try:
        return True, fut.result(timeout=timeout), None
    except cf.TimeoutError:
        fut.cancel()
        return False, None, "TIMEOUT>%ds" % timeout
    except Exception as ex:  # noqa
        return False, None, "EXC:%r" % ex


# ---------------------------------------------------------------------------
# Stage A: numeric float64 curvature via centered 2nd diff + Richardson
# ---------------------------------------------------------------------------
def to_float_matrix(M):
    rows, cols = M.shape
    A = np.zeros((rows, cols), dtype=float)
    for i in range(rows):
        for j in range(cols):
            A[i, j] = float(M[i, j])
    return A


def numeric_a_all_bands(H0f, Vuf, Wuf, k):
    n = H0f.shape[0]
    Hk_p = H0f.astype(complex) + 1j * k * Vuf - (k * k / 2.0) * Wuf
    Hk_m = H0f.astype(complex) - 1j * k * Vuf - (k * k / 2.0) * Wuf
    Ep = np.linalg.eigvalsh(Hk_p)
    Em = np.linalg.eigvalsh(Hk_m)
    E0n = np.linalg.eigvalsh(H0f.astype(complex))
    a_all = (Ep + Em - 2.0 * E0n) / (k * k)
    return E0n, a_all


def match_group(E0n, target_float, mult, tol=1e-6):
    idxs = [i for i, v in enumerate(E0n) if abs(v - target_float) < tol]
    if len(idxs) != mult:
        # widen tolerance a bit if needed
        tol2 = tol * 100
        idxs = [i for i, v in enumerate(E0n) if abs(v - target_float) < tol2]
    return idxs


def main():
    t_start = time.time()
    log("=" * 78)
    log("bcc_massive_band_curvature.py -- exact quadratic curvatures a at k=0")
    log("Directions (100),(110),(111); nondeg bands {3,7+-2sqrt7} + dispersive")
    log("member of each {1+-2sqrt2} triple. Dirac point E=-1 excluded (separate).")
    log("=" * 78)

    log("\n[PRE-REGISTERED GATES]")
    log("  G1 (predict YES): a isotropic across (100)/(110)/(111) for every massive band.")
    log("  G2 (predict YES): exact a rational-combination in band's own field (Q, Q(sqrt7), Q(sqrt2)).")
    log("  G3 (no strong prediction): denominators of exact a in {3,7,21} family.")

    log("\n[Setup] Building T matrices via ref.build_T_matrices() (verbatim reuse)...")
    t0 = time.time()
    H0, Vx, Vy, Vz, Wx, Wy, Wz = build_matrices()
    n = H0.shape[0]
    log(f"  Built exact {n}x{n} H0, Vx,Vy,Vz,Wx,Wy,Wz.  elapsed={time.time()-t0:.2f}s")

    # Known exact spectrum (established + verified in bcc_dirac_dispersion_test.py;
    # reused here as an already-verified fact, not re-derived).
    s2, s7 = sp.sqrt(2), sp.sqrt(7)
    EIGS = [sp.Integer(-3), sp.Integer(-1), sp.Integer(3),
            1 + 2 * s2, 1 - 2 * s2, 7 + 2 * s7, 7 - 2 * s7]
    MULTS = {EIGS[0]: 6, EIGS[1]: 5, EIGS[2]: 1, EIGS[3]: 3, EIGS[4]: 3, EIGS[5]: 1, EIGS[6]: 1}
    assert sum(MULTS.values()) == n, "multiplicity sum mismatch vs known spectrum"
    log(f"  Known exact spectrum (reused, verified in bcc_dirac_dispersion_test.py): "
        f"{[(str(e), MULTS[e]) for e in EIGS]}")

    # sanity: verify H0 actually has these eigenvalues numerically (cheap, catches wiring bugs)
    H0f = to_float_matrix(H0)
    E0n_check = np.linalg.eigvalsh(H0f.astype(complex))
    known_float_expanded = sorted(
        [float(e) for e in EIGS for _ in range(MULTS[e])]
    )
    max_dev = max(abs(a - b) for a, b in zip(sorted(E0n_check), known_float_expanded))
    log(f"  Sanity: max|numeric H0 eigenvalue - known exact| = {max_dev:.3e} (should be ~0)")

    # Targets: (label, E0_exact, mult)
    targets = [
        ("E=3", sp.Integer(3), 1),
        ("E=7+2sqrt7", 7 + 2 * s7, 1),
        ("E=7-2sqrt7", 7 - 2 * s7, 1),
        ("E=1+2sqrt2 (dispersive member of triple)", 1 + 2 * s2, 3),
        ("E=1-2sqrt2 (dispersive member of triple)", 1 - 2 * s2, 3),
    ]

    # Directions: exact + float
    directions = {
        "(100)": ((sp.Integer(1), sp.Integer(0), sp.Integer(0)), (1.0, 0.0, 0.0)),
        "(110)": ((1 / sp.sqrt(2), 1 / sp.sqrt(2), sp.Integer(0)),
                  (1.0 / np.sqrt(2), 1.0 / np.sqrt(2), 0.0)),
        "(111)": ((1 / sp.sqrt(3), 1 / sp.sqrt(3), 1 / sp.sqrt(3)),
                  (1.0 / np.sqrt(3), 1.0 / np.sqrt(3), 1.0 / np.sqrt(3))),
    }

    Vxf, Vyf, Vzf = to_float_matrix(Vx), to_float_matrix(Vy), to_float_matrix(Vz)
    Wxf, Wyf, Wzf = to_float_matrix(Wx), to_float_matrix(Wy), to_float_matrix(Wz)

    # -----------------------------------------------------------------
    # Stage A: numeric
    # -----------------------------------------------------------------
    log("\n" + "=" * 78)
    log("[Stage A] Numeric float64 curvature (centered 2nd diff + Richardson)")
    log("=" * 78)

    numeric_results = {}  # (label, dirname) -> list of a values (for the mult indices)
    for dname, (u_exact, u_float) in directions.items():
        ux, uy, uz = u_float
        Vuf = ux * Vxf + uy * Vyf + uz * Vzf
        Wuf = ux * ux * Wxf + uy * uy * Wyf + uz * uz * Wzf

        E0n_1, a1 = numeric_a_all_bands(H0f, Vuf, Wuf, 1e-3)
        E0n_2, a2 = numeric_a_all_bands(H0f, Vuf, Wuf, 2e-3)
        order1 = np.argsort(E0n_1)
        order2 = np.argsort(E0n_2)
        a1s = a1[order1]
        a2s = a2[order2]
        E0n_1s = E0n_1[order1]
        # Richardson extrapolation a = (4*a(k)-a(2k))/3, index-matched via sorted order
        a_rich = (4.0 * a1s - a2s) / 3.0

        for label, E0_exact, mult in targets:
            E0_float = float(sp.N(E0_exact))
            idxs = match_group(E0n_1s, E0_float, mult)
            vals = sorted(a_rich[idxs].tolist())
            numeric_results[(label, dname)] = vals
            log(f"  dir={dname:6s} {label:42s} idxs={idxs} a_richardson={['%.10g'%v for v in vals]}")

    log(f"\n  Stage A elapsed: {time.time()-t_start:.2f}s")

    # identify, for the two triples, which index is the dispersive one per direction
    dispersive_pick = {}
    for label, E0_exact, mult in targets:
        if mult == 3:
            for dname in directions:
                vals = numeric_results[(label, dname)]
                # dispersive = the one with max |a|; other two should be ~0 (flat, known fact)
                arr = np.array(vals)
                i_disp = int(np.argmax(np.abs(arr)))
                dispersive_pick[(label, dname)] = (arr[i_disp], arr)

    log("\n  [Flat-band cross-check within each mult-3 triple, numeric]:")
    for label, E0_exact, mult in targets:
        if mult == 3:
            for dname in directions:
                a_disp, arr = dispersive_pick[(label, dname)]
                flats = sorted(arr)[:-1] if len(arr) == 3 else []
                # pick the two smallest-|a| as "flat"
                order_by_abs = np.argsort(np.abs(arr))
                flat_vals = arr[order_by_abs[:2]]
                disp_val = arr[order_by_abs[2]]
                log(f"    {label} dir={dname}: flat~0 members={['%.3e'%v for v in flat_vals]}, "
                    f"dispersive={disp_val:.10g}")

    # -----------------------------------------------------------------
    # Stage B: exact upgrade
    # -----------------------------------------------------------------
    log("\n" + "=" * 78)
    log("[Stage B] Exact sympy upgrade (subprocess, hard %ds timeout per step)" % TIMEOUT_SEC)
    log("=" * 78)

    exact_available = True
    proj, basis = None, None
    executor = cf.ProcessPoolExecutor(max_workers=1)
    try:
        log("\n  Building exact projectors for all 7 distinct eigenvalues (nullspace, exact)...")
        t0 = time.time()
        ok, result, err = submit_with_timeout(executor, _worker_build_projectors, (H0, EIGS), timeout=TIMEOUT_SEC)
        dt = time.time() - t0
        if ok:
            proj, basis = result
            log(f"  Projector build SUCCEEDED. elapsed={dt:.1f}s")
        else:
            exact_available = False
            log(f"  Projector build FAILED/ABORTED ({err}). elapsed={dt:.1f}s -- "
                f"Stage B skipped entirely; all reported a-values fall back to Stage A numeric.")
    except Exception as ex:
        exact_available = False
        log(f"  Projector build raised exception: {ex!r} -- Stage B skipped, numeric fallback used.")

    exact_results = {}  # (label, dname) -> (status, value_or_None, note)
    if exact_available:
        for label, E0_exact, mult in targets:
            for dname, (u_exact, u_float) in directions.items():
                ux, uy, uz = u_exact
                Vu = ux * Vx + uy * Vy + uz * Vz
                Wu = ux ** 2 * Wx + uy ** 2 * Wy + uz ** 2 * Wz
                t0 = time.time()
                ok, result, err = submit_with_timeout(
                    executor, _worker_exact_a, (H0, Vu, Wu, E0_exact, EIGS, proj, basis),
                    timeout=TIMEOUT_SEC)
                dt = time.time() - t0
                if ok:
                    exact_results[(label, dname)] = ("OK", result, None)
                    log(f"  EXACT {label:42s} dir={dname:6s} elapsed={dt:.1f}s  a_n={result}")
                else:
                    exact_results[(label, dname)] = ("FAIL", None, err)
                    log(f"  EXACT {label:42s} dir={dname:6s} elapsed={dt:.1f}s  FAILED ({err})")
    executor.shutdown(wait=False, cancel_futures=True)

    # -----------------------------------------------------------------
    # Final table: per band, per direction, exact (or numeric fallback with digit count)
    # -----------------------------------------------------------------
    log("\n" + "=" * 78)
    log("[FINAL TABLE] a per band per direction (exact where achieved)")
    log("=" * 78)

    final_a = {}  # (label,dname) -> chosen scalar 'a' (the dispersive one for mult3) + repr string
    for label, E0_exact, mult in targets:
        for dname in directions:
            num_vals = numeric_results[(label, dname)]
            if mult == 1:
                num_scalar = num_vals[0]
            else:
                arr = np.array(num_vals)
                order_by_abs = np.argsort(np.abs(arr))
                num_scalar = arr[order_by_abs[-1]]  # dispersive = largest |a|

            if exact_available and exact_results.get((label, dname), ("FAIL",))[0] == "OK":
                evals = exact_results[(label, dname)][1]
                if mult == 1:
                    # single (value,mult) pair expected
                    exact_scalar = evals[0][0]
                else:
                    # pick the nonzero one (dispersive); flats should simplify to 0
                    nonzero = [v for v, m in evals if sp.simplify(v) != 0]
                    exact_scalar = nonzero[0] if nonzero else evals[0][0]
                a_repr = f"{sp.nsimplify(exact_scalar)}  (exact; numeric check={num_scalar:.8g})"
                final_a[(label, dname)] = ("EXACT", exact_scalar, num_scalar)
            else:
                fail_note = exact_results.get((label, dname), ("N/A", None, "not attempted"))[2]
                a_repr = f"{num_scalar:.10g}  (NUMERIC ONLY, ~10 sig digits; exact step: {fail_note})"
                final_a[(label, dname)] = ("NUMERIC", num_scalar, num_scalar)
            log(f"  {label:42s} dir={dname:6s} a = {a_repr}")

    # -----------------------------------------------------------------
    # Gate verdicts
    # -----------------------------------------------------------------
    log("\n" + "=" * 78)
    log("[GATE VERDICTS]")
    log("=" * 78)

    # G1 isotropy
    log("\n  G1 (predicted YES): isotropy across (100)/(110)/(111)")
    g1_all_ok = True
    for label, E0_exact, mult in targets:
        vals = []
        for dname in directions:
            status, val, numval = final_a[(label, dname)]
            vals.append((dname, val, numval))
        numvals = [nv for _, _, nv in vals]
        spread = max(numvals) - min(numvals)
        rel = spread / (abs(numvals[0]) + 1e-12)
        iso_ok = rel < 1e-4
        g1_all_ok = g1_all_ok and iso_ok
        log(f"    {label:42s}: numeric a per dir = {['%.8g'%v for v in numvals]}  "
            f"spread={spread:.3e}  isotropic={iso_ok}")
    log(f"  G1 VERDICT: {'CONFIRMED' if g1_all_ok else 'REFUTED (anisotropy found)'}")

    # G2 field membership (only meaningful where exact succeeded)
    log("\n  G2 (predicted YES): exact a in band's own field (Q / Q(sqrt7) / Q(sqrt2))")
    field_map = {
        "E=3": "Q",
        "E=7+2sqrt7": "Q(sqrt7)", "E=7-2sqrt7": "Q(sqrt7)",
        "E=1+2sqrt2 (dispersive member of triple)": "Q(sqrt2)",
        "E=1-2sqrt2 (dispersive member of triple)": "Q(sqrt2)",
    }
    any_exact = False
    g2_ok = True
    for label, E0_exact, mult in targets:
        for dname in directions:
            status, val, numval = final_a[(label, dname)]
            if status == "EXACT":
                any_exact = True
                expr = sp.nsimplify(val)
                free_radicals = expr.atoms(sp.sqrt)
                expected_field = field_map[label]
                if expected_field == "Q":
                    ok = len(free_radicals) == 0
                elif expected_field == "Q(sqrt7)":
                    ok = all(r == sp.sqrt(7) for r in free_radicals) if free_radicals else True
                else:
                    ok = all(r == sp.sqrt(2) for r in free_radicals) if free_radicals else True
                g2_ok = g2_ok and ok
                log(f"    {label:42s} dir={dname:6s}: a={expr}  expected_field={expected_field}  in_field={ok}")
    if any_exact:
        log(f"  G2 VERDICT: {'CONFIRMED (on all exact-resolved bands)' if g2_ok else 'REFUTED on at least one band'}")
    else:
        log("  G2 VERDICT: VACUOUS (no exact resolutions achieved -- Stage B did not complete)")

    # G3 denominators
    log("\n  G3 (no strong prediction): denominators in {3,7,21} family")
    denom_findings = []
    for label, E0_exact, mult in targets:
        for dname in directions:
            status, val, numval = final_a[(label, dname)]
            if status == "EXACT":
                expr = sp.nsimplify(val)
                # rationalize: get denominator of the rational part (strip sqrt factors' own coefficients)
                num, den = sp.fraction(sp.together(expr))
                denom_findings.append((label, dname, str(den)))
    if denom_findings:
        for label, dname, den in denom_findings:
            log(f"    {label:42s} dir={dname:6s}: denominator = {den}")
        fam = {"1", "3", "7", "21"}
        all_fam = all(d in fam for _, _, d in denom_findings)
        log(f"  G3 finding: all denominators in {{1,3,7,21}} family: {all_fam} (reported as-is, no prediction)")
    else:
        log("  G3: VACUOUS (no exact resolutions achieved)")

    log(f"\n  Total elapsed: {time.time()-t_start:.1f}s")
    log("\n=== DONE ===")


if __name__ == "__main__":
    main()
