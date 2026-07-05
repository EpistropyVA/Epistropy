"""
bcc_dirac_second_order.py

Second-order degenerate perturbation theory at the E0=-1 (5-fold) Dirac point
of the 20-face BCC transfer algebra, building on bcc_dirac_dispersion_test.py
(first order: Fresnel biaxial cone, one flat branch lam=0 inside the 5-space).

Reuses ref.build_T_matrices() / to_exact_int verbatim via the same
importlib load of bcc_diagonal_channel_composition.py used by
bcc_dirac_dispersion_test.py. No reimplementation of the hopping-block
construction.

H(k) = T0 + sum_i (T_i e^{i k_i} + T_i^T e^{-i k_i}),  i in {x,y,z}, k_i = u_i.

Taylor expansion per axis:
  T_i e^{i u_i} + T_i^T e^{-i u_i}
    = (T_i+T_i^T) + i u_i (T_i-T_i^T) - (u_i^2/2)(T_i+T_i^T) + O(u_i^3)
    = W_i + i u_i V_i - (u_i^2/2) W_i,   V_i = T_i-T_i^T (antisym), W_i = T_i+T_i^T (sym)

First-order operator (Hermitian): V_op(u) = i*(ux*Vx+uy*Vy+uz*Vz)
Second-derivative-of-H(k) operator (literal d^2 H/du_i^2 at u=0): -(ux^2 Wx+uy^2 Wy+uz^2 Wz)

Task-specified effective Hamiltonian on the 5-dim E0=-1 eigenspace (P):
  H_eff(u) = P V_op(u) R V_op(u) P + (1/2) P W_2ndderiv(u) P
    R = Q (E0 - H0)^{-1} Q   (reduced resolvent, Q = 1-P)
  Substituting V_op = i*(u.V) and W_2ndderiv = -(sum u_i^2 W_i):
    H_eff(u) = - P (u.V) R (u.V) P  -  (1/2) sum_i u_i^2 P W_i P
  This is the exact generalization (to arbitrary direction) of the single-axis
  "derived" sign convention that was numerically validated (matched mpmath
  cross-check on ALL bands) in bcc_dirac_dispersion_test.py S3. Stated here
  BEFORE running so no sign-tuning happens after seeing results.

Pre-registered gates (stated before running):
  G1: flat branch (lam=0 at 1st order) acquires nonzero quadratic dispersion
      at 2nd order.  Predicted: YES.
  G2: 2nd-order coefficients belong to the (1/7)Z or (1/21)Z rational family
      (after clearing small integer factors).  Predicted: YES (weak prior).
  G3: along (111) the degenerate-cone sheet merger (two eigenvalues equal)
      persists at 2nd order.  No prediction -- report finding.

Compute path (mandatory, prior full-exact run stalled >100min):
  Stage A: float64 -- (a) closed-form projector/resolvent formula (fast,
           exact algebra, float precision) and (b) independent empirical
           finite-difference of the LITERAL H(k) (with true exp(i k_i)
           phases) at |u|=1e-3,2e-3 along (100),(110),(111), Richardson
           extrapolated. Two independent numeric routes cross-checked.
  Stage B: exact sympy Rational/algebraic upgrade of the closed-form
           coefficients, ONE FIXED DIRECTION AT A TIME (never symbolic in u).
           Each direction's sympy eigenvalue extraction runs in a subprocess
           with a hard wall-clock timeout (multiprocessing); on timeout,
           abort that step and report the float64 value with digit count
           instead (per task rules), never attempted as symbolic u-charpoly.

Results written incrementally (flushed after each stage) to
bcc_dirac_second_order_results.txt (same dir).
"""

import io
import importlib.util
import multiprocessing as mp
import sys
import time

import numpy as np
import sympy as sp

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE_DIR = ("d:/AI thoery/.agent/scripts/"
            "有趣的拓扑和几何的互洽/角亏格与边界微扰")
REF_PATH = BASE_DIR + "/bcc_diagonal_channel_composition.py"
OUT_PATH = BASE_DIR + "/bcc_dirac_second_order_results.txt"

_OUT_FH = open(OUT_PATH, "w", encoding="utf-8")


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _OUT_FH.write(line + "\n")
    _OUT_FH.flush()


def obj_to_sympy_matrix(M_obj):
    rows, cols = M_obj.shape
    return sp.Matrix(rows, cols, lambda i, j: sp.Integer(int(M_obj[i, j])))


def sym_to_np(M):
    return np.array(M.tolist(), dtype=np.float64)


# ---------------------------------------------------------------------------
# Subprocess worker for timeout-guarded exact eigenvalue extraction of a
# small (5x5) matrix with possibly-irrational (radical) sympy entries.
# ---------------------------------------------------------------------------
def _eigenvals_worker(q, Cn, Bn, Wnp):
    try:
        A = Cn.inv() * (-Bn - sp.Rational(1, 2) * Wnp)
        A = sp.simplify(A)
        ev = list(A.eigenvals().items())
        ev_str = [(sp.srepr(v), m) for v, m in ev]
        q.put(("ok", ev_str, sp.srepr(A)))
    except Exception as ex:
        q.put(("err", str(ex), None))


def eigenvals_with_timeout(Cn, Bn, Wnp, timeout_sec):
    q = mp.Queue()
    p = mp.Process(target=_eigenvals_worker, args=(q, Cn, Bn, Wnp))
    p.start()
    p.join(timeout_sec)
    if p.is_alive():
        p.terminate()
        p.join()
        return ("timeout", None, None)
    if not q.empty():
        return q.get()
    return ("err", "process exited with no result", None)


def main():
    t_start = time.time()
    log("=" * 78)
    log("BCC Dirac point: SECOND-ORDER degenerate PT at E0=-1 (5-fold)")
    log("H_eff(u) = P V_op(u) R V_op(u) P + (1/2) P W_2ndderiv(u) P")
    log("         = -P(u.V)R(u.V)P - (1/2) sum_i u_i^2 P W_i P   [see header]")
    log("=" * 78)

    log("\n[Pre-registered gates]")
    log("  G1 (predicted YES): flat branch (lam=0 @1st order) gets nonzero 2nd-order mass")
    log("  G2 (predicted YES, weak prior): coefficients in (1/7)Z or (1/21)Z family")
    log("  G3 (no prediction): along (111), does the 1st-order sheet merger persist at 2nd order?")

    # ------------------------------------------------------------
    # Setup: reuse verbatim construction (import, no reimplementation)
    # ------------------------------------------------------------
    _spec = importlib.util.spec_from_file_location("bcc_diagonal_channel_composition", REF_PATH)
    refmod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(refmod)
    to_exact_int = refmod.to_exact_int
    ref = refmod.ref

    T = ref.build_T_matrices()
    Tx = obj_to_sympy_matrix(to_exact_int(T[(1, 0, 0)]))
    Ty = obj_to_sympy_matrix(to_exact_int(T[(0, 1, 0)]))
    Tz = obj_to_sympy_matrix(to_exact_int(T[(0, 0, 1)]))
    T0 = obj_to_sympy_matrix(to_exact_int(T[(0, 0, 0)]))
    n = Tx.shape[0]

    H0 = T0 + (Tx + Tx.T) + (Ty + Ty.T) + (Tz + Tz.T)
    Vx, Wx = Tx - Tx.T, Tx + Tx.T
    Vy, Wy = Ty - Ty.T, Ty + Ty.T
    Vz, Wz = Tz - Tz.T, Tz + Tz.T

    log(f"\n[Setup] Loaded T0,Tx,Ty,Tz as exact sympy {n}x{n} integer matrices "
        f"(reused verbatim from ref.build_T_matrices() via bcc_diagonal_channel_composition.to_exact_int).")
    log(f"  H0 symmetric: {H0 == H0.T}")

    # ------------------------------------------------------------
    # Stage 0: exact spectrum + exact projectors (same construction as
    # bcc_dirac_dispersion_test.py S1 -- proven fast there for ALL 7 groups)
    # ------------------------------------------------------------
    log("\n" + "=" * 78)
    log("[Stage 0] Exact spectrum + exact orthogonal projectors of H(0)")
    log("=" * 78)
    t0 = time.time()
    eigd = H0.eigenvals()
    log(f"  eigenvals() elapsed: {time.time()-t0:.2f}s ; distinct eigenvalues: {len(eigd)}")
    E0 = sp.Integer(-1)
    assert E0 in eigd and eigd[E0] == 5, f"expected E0=-1 mult 5, got {eigd.get(E0)}"
    log(f"  Confirmed E0=-1 has multiplicity 5 (Dirac point), as established in "
        f"bcc_dirac_dispersion_test_results.txt.")

    t0 = time.time()
    eig_list = sorted(eigd.keys(), key=lambda x: sp.N(x))
    proj, basis = {}, {}
    for e in eig_list:
        NS = (H0 - e * sp.eye(n)).nullspace()
        assert len(NS) == eigd[e]
        V = sp.Matrix.hstack(*NS)
        G = V.T * V
        P = V * G.inv() * V.T
        basis[e] = V
        proj[e] = P
    log(f"  Exact projector construction elapsed: {time.time()-t0:.2f}s")
    sumP = sp.zeros(n, n)
    for e in eig_list:
        sumP += proj[e]
    log(f"  sum_j P_j == Identity (exact): {sumP == sp.eye(n)}")

    B = basis[E0]            # 20x5 exact rational nullspace basis (not orthonormal)
    P5 = proj[E0]             # exact projector onto E0=-1 eigenspace

    # Exact reduced resolvent R = Q(E0-H0)^{-1}Q = sum_{e!=E0} P_e/(E0-e)
    # (identical construction to Gj in bcc_dirac_dispersion_test.py S2, just
    # restricted to the single group e=E0=-1; that construction ran fast
    # there for all 7 groups.)
    t0 = time.time()
    Rmat = sp.zeros(n, n)
    for e in eig_list:
        if e == E0:
            continue
        Rmat += proj[e] / (E0 - e)
    log(f"  Exact reduced resolvent R built, elapsed: {time.time()-t0:.2f}s")
    log(f"  [Stage 0 complete, flushed]  total elapsed so far: {time.time()-t_start:.1f}s")

    # ------------------------------------------------------------
    # Numeric (float64) versions for Stage A -- fast closed-form + independent
    # empirical finite-difference of the LITERAL exponential H(k).
    # ------------------------------------------------------------
    log("\n" + "=" * 78)
    log("[Stage A] float64 numeric: (a) closed-form projector/resolvent formula, "
        "(b) empirical finite-difference of literal H(k)")
    log("=" * 78)

    Tx_np, Ty_np, Tz_np, T0_np = sym_to_np(Tx), sym_to_np(Ty), sym_to_np(Tz), sym_to_np(T0)
    Vx_np, Vy_np, Vz_np = sym_to_np(Vx), sym_to_np(Vy), sym_to_np(Vz)
    Wx_np, Wy_np, Wz_np = sym_to_np(Wx), sym_to_np(Wy), sym_to_np(Wz)
    H0_np = sym_to_np(H0)

    evals0, evecs0 = np.linalg.eigh(H0_np)
    grp_mask = np.abs(evals0 - (-1.0)) < 1e-8
    assert grp_mask.sum() == 5, f"expected 5 numeric eigenvalues near -1, got {grp_mask.sum()}"
    B_num = evecs0[:, grp_mask]   # 20x5 orthonormal (LAPACK orthonormalizes within degenerate block)
    log(f"  Numeric E0=-1 eigenspace: {grp_mask.sum()} vectors, orthonormal check "
        f"max|B^T B - I| = {np.max(np.abs(B_num.T@B_num - np.eye(5))):.2e}")

    # Numeric reduced resolvent acting via full spectral sum over the OTHER 15 states
    other_mask = ~grp_mask
    Em_other = evals0[other_mask]                 # (15,)
    Vm_other = evecs0[:, other_mask]              # 20x15
    inv_gaps = 1.0 / (-1.0 - Em_other)             # (15,)

    def Rmat_apply(M):
        """Compute R @ M @ R-sandwiched form isn't needed; we need
        B^T (u.V) R (u.V) B directly: build via spectral sum."""
        pass

    def A_closed_form(nvec):
        nx, ny, nz = nvec
        Vn_np = nx * Vx_np + ny * Vy_np + nz * Vz_np      # real antisymmetric
        Wn_np = nx**2 * Wx_np + ny**2 * Wy_np + nz**2 * Wz_np  # real symmetric
        VB = Vn_np @ B_num                     # 20x5
        # project VB onto the "other" eigenbasis, apply 1/(E0-Em), project back
        coeff = Vm_other.T @ VB                # 15x5
        RV = Vm_other @ (inv_gaps[:, None] * coeff)   # 20x5  = R @ (Vn_np @ B_num)
        M1 = -(B_num.T @ Vn_np @ RV)           # 5x5, = -B^T Vn R Vn B
        M2 = -0.5 * (B_num.T @ Wn_np @ B_num)  # 5x5
        A = M1 + M2
        A = 0.5 * (A + A.T)   # symmetrize (should already be symmetric to float precision)
        return A

    def richardson(a1, a2):
        # centered 2nd-difference has leading error O(k^2); combine k and 2k
        # results to cancel it: a_true ~= (4*a(k) - a(2k)) / 3
        return (4.0 * a1 - a2) / 3.0

    def literal_Hk_eigs(nvec, k):
        nx, ny, nz = nvec
        Hk = T0_np.astype(complex).copy()
        for Ti_np, ni in ((Tx_np, nx), (Ty_np, ny), (Tz_np, nz)):
            ph = k * ni
            Hk += Ti_np * np.exp(1j * ph) + Ti_np.T * np.exp(-1j * ph)
        herm_err = np.max(np.abs(Hk - Hk.conj().T))
        ev = np.linalg.eigvalsh(Hk) if herm_err < 1e-9 else np.linalg.eigvals(Hk).real
        return np.sort(ev), herm_err

    directions = {
        "(100)": np.array([1.0, 0.0, 0.0]),
        "(110)": np.array([1.0, 1.0, 0.0]) / np.sqrt(2),
        "(111)": np.array([1.0, 1.0, 1.0]) / np.sqrt(3),
    }
    # exact (unnormalized) integer direction vectors for Stage B
    directions_exact = {
        "(100)": (1, 0, 0),
        "(110)": (1, 1, 0),
        "(111)": (1, 1, 1),
    }

    E0_sorted_full = np.sort(evals0)
    idx_near_m1 = np.where(np.abs(E0_sorted_full - (-1.0)) < 1e-8)[0]

    numeric_results = {}
    for dname, nvec in directions.items():
        log(f"\n  --- direction {dname}, n = {nvec} ---")

        # (a) closed-form
        A_cf = A_closed_form(nvec)
        ev_cf = np.sort(np.linalg.eigvalsh(A_cf))
        log(f"    (a) closed-form quadratic coeffs a_n (sorted): {['%.8f'%v for v in ev_cf]}")

        # (b) empirical finite-difference of literal exponential H(k)
        k1, k2 = 1e-3, 2e-3
        Ep1, herr1 = literal_Hk_eigs(nvec, k1)
        Em1, _ = literal_Hk_eigs(nvec, -k1)
        Ep2, herr2 = literal_Hk_eigs(nvec, k2)
        Em2, _ = literal_Hk_eigs(nvec, -k2)
        seg_p1 = Ep1[idx_near_m1]; seg_m1 = Em1[idx_near_m1]
        seg_p2 = Ep2[idx_near_m1]; seg_m2 = Em2[idx_near_m1]
        E0_seg = E0_sorted_full[idx_near_m1]

        a_emp_k1 = np.sort((seg_p1 + seg_m1 - 2 * E0_seg) / k1**2)
        a_emp_k2 = np.sort((seg_p2 + seg_m2 - 2 * E0_seg) / k2**2)
        a_emp_rich = richardson(a_emp_k1, a_emp_k2)

        # odd (linear/group-velocity) part -- identifies the flat branch (should be ~0)
        odd_k1 = np.sort((seg_p1 - seg_m1) / (2 * k1))
        log(f"    hermiticity residual of H(k) at k={k1},{k2}: {herr1:.2e}, {herr2:.2e}")
        log(f"    (b) empirical a_n, k=1e-3 : {['%.8f'%v for v in a_emp_k1]}")
        log(f"    (b) empirical a_n, k=2e-3 : {['%.8f'%v for v in a_emp_k2]}")
        log(f"    (b) Richardson-extrapolated a_n: {['%.8f'%v for v in a_emp_rich]}")
        log(f"    odd (linear) part at k=1e-3 (should be ~0, identifies flat branch): "
            f"{['%.2e'%v for v in odd_k1]}")
        dev_ab = np.max(np.abs(np.sort(a_emp_rich) - np.sort(ev_cf)))
        log(f"    max |empirical(Richardson) - closed_form| = {dev_ab:.3e}  "
            f"({'PASS' if dev_ab < 1e-4 else 'MISMATCH -- reported as-is'})")

        numeric_results[dname] = {
            "A_cf": A_cf, "ev_cf": ev_cf, "a_emp_rich": a_emp_rich,
            "odd_k1": odd_k1, "dev_ab": dev_ab,
        }

    log(f"\n  [Stage A complete, flushed]  total elapsed so far: {time.time()-t_start:.1f}s")

    # ------------------------------------------------------------
    # Gate checks using Stage A numeric evidence
    # ------------------------------------------------------------
    log("\n" + "=" * 78)
    log("[Gate G1] Does the flat branch (lam=0 @1st order) acquire nonzero 2nd-order mass?")
    log("=" * 78)
    g1_report = {}
    for dname, res in numeric_results.items():
        odd = res["odd_k1"]
        flat_idx_candidates = np.where(np.abs(odd) < 1e-4)[0]
        vals = res["ev_cf"]
        flat_masses = vals[flat_idx_candidates] if len(flat_idx_candidates) else np.array([])
        nonzero_flat_mass = bool(len(flat_masses) and np.any(np.abs(flat_masses) > 1e-6))
        g1_report[dname] = (flat_masses, nonzero_flat_mass)
        log(f"  {dname}: flat-branch candidate a_n value(s) = {flat_masses}, "
            f"nonzero 2nd-order mass acquired = {nonzero_flat_mass}")
    g1_pass = all(v[1] for v in g1_report.values() if len(v[0]))
    log(f"\n  G1 VERDICT: {'PASS' if g1_pass else 'FAIL'} (predicted YES)")

    # ------------------------------------------------------------
    # Stage B: exact sympy Rational/algebraic upgrade, ONE direction at a time
    # ------------------------------------------------------------
    log("\n" + "=" * 78)
    log("[Stage B] Exact sympy upgrade per fixed direction (timeout-guarded, no symbolic u)")
    log("=" * 78)

    exact_results = {}
    TIMEOUT_SEC = 150
    for dname, (nx, ny, nz) in directions_exact.items():
        log(f"\n  --- direction {dname} = ({nx},{ny},{nz}) [unnormalized integer vector] ---")
        Vn = nx * Vx + ny * Vy + nz * Vz
        Wn = nx**2 * Wx + ny**2 * Wy + nz**2 * Wz
        t0 = time.time()
        Bn = B.T * Vn * Rmat * Vn * B
        Cn = B.T * B
        Wnp = B.T * Wn * B
        build_t = time.time() - t0
        log(f"    Bn/Cn/Wnp (5x5, exact/algebraic entries) built in {build_t:.2f}s")

        status, payload, A_srepr = eigenvals_with_timeout(Cn, Bn, Wnp, TIMEOUT_SEC)
        if status == "ok":
            ev_pairs = [(sp.sympify(v), m) for v, m in payload]
            ev_flat = sorted([sp.N(v, 30) for v, m in ev_pairs for _ in range(m)])
            log(f"    EXACT eigenvalues (sympy, direction {dname}):")
            for v, m in ev_pairs:
                log(f"      {sp.nsimplify(v)}  (mult {m})  = {sp.N(v,20)}")
            exact_results[dname] = ("exact", ev_pairs, ev_flat)
        else:
            reason = "TIMEOUT (>%.0fs)" % TIMEOUT_SEC if status == "timeout" else f"ERROR: {payload}"
            log(f"    Exact symbolic eigenvalue extraction ABORTED: {reason}")
            log(f"    Falling back to float64 closed-form value (already computed in Stage A) "
                f"with digit count:")
            ev_cf = numeric_results[dname]["ev_cf"]
            for v in sorted(ev_cf):
                log(f"      {v!r}  (float64, ~15-16 significant digits, NOT sympy-verified)")
            exact_results[dname] = ("float64-fallback", None, sorted(ev_cf))

        log(f"    (dir {dname} elapsed: {time.time()-t0:.1f}s)")

    log(f"\n  [Stage B complete, flushed]  total elapsed so far: {time.time()-t_start:.1f}s")

    # ------------------------------------------------------------
    # Gate G2: denominator-7/21 rational family
    # ------------------------------------------------------------
    log("\n" + "=" * 78)
    log("[Gate G2] Do 2nd-order coefficients belong to the (1/7)Z or (1/21)Z family?")
    log("=" * 78)
    g2_hits, g2_total = 0, 0
    for dname, (status, ev_pairs, ev_flat) in exact_results.items():
        for v in ev_flat:
            g2_total += 1
            if status == "exact":
                vv = sp.nsimplify(v, rational=True)
                is_family = vv.is_rational and (sp.Rational(21) * vv).is_integer
                tag = f"{vv} -> 21*val={sp.Rational(21)*vv if vv.is_rational else 'n/a'}"
            else:
                # float64 fallback: test closeness to nearest k/21 or k/7
                near21 = round(float(v) * 21) / 21
                is_family = abs(float(v) - near21) < 1e-6
                tag = f"{v:.8f} ~ {round(float(v)*21)}/21 (diff={abs(float(v)-near21):.2e})"
            if is_family:
                g2_hits += 1
            log(f"  {dname}: {tag}  in-family={is_family}")
    log(f"\n  G2 VERDICT: {g2_hits}/{g2_total} coefficients in (1/21)Z family "
        f"({'PASS' if g2_hits==g2_total else 'PARTIAL/FAIL'}) -- reported as-is, no massaging.")

    # ------------------------------------------------------------
    # Gate G3: (111) sheet-merger persistence
    # ------------------------------------------------------------
    log("\n" + "=" * 78)
    log("[Gate G3] Along (111): does the 1st-order sheet merger persist at 2nd order?")
    log("=" * 78)
    ev111 = np.array(sorted(numeric_results["(111)"]["ev_cf"]))
    log(f"  (111) 2nd-order coefficients (float64, sorted): {['%.8f'%v for v in ev111]}")
    # cluster into groups of near-equal values (tolerance)
    groups = []
    for v in ev111:
        placed = False
        for g in groups:
            if abs(g[0] - v) < 1e-5:
                g.append(v)
                placed = True
                break
        if not placed:
            groups.append([v])
    mult_pattern = sorted([len(g) for g in groups], reverse=True)
    log(f"  Degeneracy pattern found: {mult_pattern} "
        f"(1st-order pattern at (111) was [2,2,1]: two merged +-v branches + 1 flat)")
    merger_persists = (2 in mult_pattern)
    log(f"  G3 FINDING: degenerate pair(s) present at 2nd order = {merger_persists} "
        f"(no prediction was pre-registered; reported as found).")

    # ------------------------------------------------------------
    # Final summary table + 5-line summary
    # ------------------------------------------------------------
    log("\n" + "=" * 78)
    log("[Summary] Quadratic coefficient table (direction x branch)")
    log("=" * 78)
    log(f"\n  {'direction':>10} | {'status':>16} | coefficients (sorted)")
    for dname in directions_exact:
        status, ev_pairs, ev_flat = exact_results[dname]
        vals_str = ", ".join(f"{sp.nsimplify(v)}" if status == "exact" else f"{v:.8f}" for v in ev_flat)
        log(f"  {dname:>10} | {status:>16} | {vals_str}")

    log("\n" + "=" * 78)
    log("[5-line summary]")
    log("=" * 78)
    log(f"1) G1 (flat branch acquires 2nd-order mass): "
        f"{ {d: g1_report[d][1] for d in g1_report} }")
    log(f"2) G2 (7/21-family): {g2_hits}/{g2_total} coefficients matched (1/21)Z")
    log(f"3) G3 ((111) sheet merger at 2nd order): {merger_persists}, "
        f"degeneracy pattern {mult_pattern}")
    log(f"4) Exact-upgrade status per direction: "
        f"{ {d: exact_results[d][0] for d in exact_results} }")
    log(f"5) Stage A/B agreement (empirical exp(H(k)) vs closed-form projector formula): "
        f"{ {d: numeric_results[d]['dev_ab'] for d in numeric_results} }")

    log(f"\n  Total elapsed: {time.time()-t_start:.1f}s")
    log("\n=== DONE ===")
    _OUT_FH.close()


if __name__ == "__main__":
    mp.freeze_support()
    main()
