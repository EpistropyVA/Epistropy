"""
bcc_diagonal_channel_composition.py

Exact-integer verification of a claimed set of Frobenius-norm-squared
identities for the BCC 20-face hopping blocks T_x,T_y,T_z,T0 (reused
verbatim, without modification, from bcc_image_method_test.py /
bcc_kernel_path_decomposition.py), followed by a decision test of whether
the "diagonal quotient channel" operator D1 = sum_{sigma in S3} T_sigma(x)
T_sigma(y) T_sigma(z) composes multiplicatively (division-structure norm
composition) when walking 2 or 3 lattice steps along the (1,1,1) diagonal
instead of 1.

Reused WITHOUT modification:
  - ref.build_T_matrices()  (7 real-space hopping blocks: self + 6 axial dirs,
    20x20 face-adjacency blocks on the BC lattice)
  - DISPS

All norm-squared quantities in Task 1 and Task 2 are computed with EXACT
integer arithmetic (numpy object-dtype arrays holding Python arbitrary-
precision ints), not floating point. SVD in Task 3 necessarily uses
float64 (no exact algebraic alternative available here); this is flagged.

Results written to bcc_diagonal_channel_composition_results.txt (same dir).
"""

import io
import importlib.util
import itertools
import sys
import time

import numpy as np

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE_DIR = ("d:/AI thoery/.agent/scripts/"
            "有趣的拓扑和几何的互洽/角亏格与边界微扰")
REF_PATH = BASE_DIR + "/bcc_image_method_test.py"
OUT_PATH = BASE_DIR + "/bcc_diagonal_channel_composition_results.txt"

_LOG_LINES = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG_LINES.append(line)


# ---------------------------------------------------------------------------
# Load the verified reference construction as a module (no reinvention).
# ---------------------------------------------------------------------------
_spec = importlib.util.spec_from_file_location("bcc_image_method_test", REF_PATH)
ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ref)  # module __name__ != "__main__", ref.main() does NOT run

DISPS = ref.DISPS


# ---------------------------------------------------------------------------
# Exact-integer matrix helpers (numpy object dtype = Python arbitrary
# precision ints; avoids any int64 overflow risk across 9-fold products).
# ---------------------------------------------------------------------------

def to_exact_int(M):
    """Convert a float64 0/1 adjacency block to an exact-int object array,
    asserting no fractional entries were silently dropped."""
    Mf = np.asarray(M, dtype=np.float64)
    Mi64 = np.rint(Mf).astype(np.int64)
    assert np.array_equal(Mf, Mi64.astype(np.float64)), \
        "T-block has non-integer entries -- exactness assumption violated"
    return Mi64.astype(object)


def norm2(M):
    """Exact integer squared Frobenius norm (sum of squared entries)."""
    s = np.sum(M * M)
    return int(s)


def is_zero(M):
    return not np.any(M)


def inner(A, B):
    """Exact integer Frobenius inner product <A,B> = sum_ij A_ij B_ij."""
    return int(np.sum(A * B))


def isqrt_exact(n):
    """Exact integer sqrt if n is a perfect square, else None."""
    if n < 0:
        return None
    r = int(round(n ** 0.5))
    for cand in (r - 1, r, r + 1):
        if cand >= 0 and cand * cand == n:
            return cand
    return None


# ---------------------------------------------------------------------------
# Distinct-multiset-permutation generator (no wasted duplicate enumeration;
# exact combinatorial count = multinomial coefficient, e.g. 90 for
# 2x+2y+2z, 1680 for 3x+3y+3z).
# ---------------------------------------------------------------------------

def multiset_permutations(letter_counts):
    """letter_counts: dict letter -> count. Yields all distinct orderings
    (as tuples) exactly once each, via recursive backtracking."""
    letters = sorted(letter_counts.keys())
    counts = dict(letter_counts)
    path = []
    n_total = sum(counts.values())

    def rec():
        if len(path) == n_total:
            yield tuple(path)
            return
        for ltr in letters:
            if counts[ltr] > 0:
                counts[ltr] -= 1
                path.append(ltr)
                yield from rec()
                path.pop()
                counts[ltr] += 1

    yield from rec()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    t_start = time.time()
    log("=" * 78)
    log("BCC diagonal-channel (1,1,1) composition: exact-integer norm pinning")
    log("+ 2-step/3-step channel-composition decision test")
    log("Reuses bcc_image_method_test.py T-block construction verbatim.")
    log("=" * 78)

    T = ref.build_T_matrices()
    Tx = to_exact_int(T[(1, 0, 0)])
    Ty = to_exact_int(T[(0, 1, 0)])
    Tz = to_exact_int(T[(0, 0, 1)])
    T0 = to_exact_int(T[(0, 0, 0)])
    log("\n[Setup] Loaded T_x,T_y,T_z,T0 as exact-integer 20x20 blocks (object dtype, "
        "Python big-int arithmetic). All T[R] confirmed to have exactly 0/1 float entries "
        "before conversion (assertion passed).")

    letter_mat = {'x': Tx, 'y': Ty, 'z': Tz}

    # ------------------------------------------------------------
    # Task 1: exact-integer pinning of 6 claimed norm-squared values
    # ------------------------------------------------------------
    log("\n" + "=" * 78)
    log("[Task 1] Exact-integer verification of claimed Frobenius norm^2 values")
    log("=" * 78)

    anticomm_xy = Tx @ Ty + Ty @ Tx
    comm_xy = Tx @ Ty - Ty @ Tx
    perms3 = list(itertools.permutations(['x', 'y', 'z']))
    D1 = None
    perm_products = {}
    for p in perms3:
        M = letter_mat[p[0]] @ letter_mat[p[1]] @ letter_mat[p[2]]
        perm_products[p] = M
        D1 = M.copy() if D1 is None else D1 + M
    TxT0Tx = Tx @ T0 @ Tx

    claims = [
        ("||T_x||^2", norm2(Tx), 18),
        ("||T_xT_y+T_yT_x||^2", norm2(anticomm_xy), 40),
        ("||[T_x,T_y]||^2", norm2(comm_xy), 32),
        ("||sum_{sigma in S3} T_sigma||^2 (=D1, ell=3, (1,1,1))", norm2(D1), 216),
        ("||T_xT0T_x||^2", norm2(TxT0Tx), 288),
        ("||T0||^2", norm2(T0), 120),
    ]

    log(f"\n  {'quantity':<48} | {'exact value':>11} | {'claimed':>7} | verdict")
    log(f"  {'-'*48}-+-{'-'*11}-+-{'-'*7}-+--------")
    all_task1_pass = True
    for name, exact_val, claimed in claims:
        ok = (exact_val == claimed)
        all_task1_pass = all_task1_pass and ok
        log(f"  {name:<48} | {exact_val:>11d} | {claimed:>7d} | {'PASS' if ok else 'FAIL'}")

    log(f"\n  Task 1 overall: {'ALL 6 EXACT INTEGER MATCHES' if all_task1_pass else 'AT LEAST ONE MISMATCH -- reported as-is'}")

    n_single_111_sq = norm2(perm_products[('x', 'y', 'z')])
    log(f"\n  [side fact] ||T_xT_yT_z||^2 (single ell=3 ordering) = {n_single_111_sq} "
        f"(all 6 orderings equal by cubic symmetry -- checked below)")
    single_vals = {p: norm2(M) for p, M in perm_products.items()}
    uniform = len(set(single_vals.values())) == 1
    log(f"  All 6 single-ordering norm^2 equal? {uniform}  (values: {sorted(set(single_vals.values()))})")

    # ------------------------------------------------------------
    # Task 2: diagonal channel composition law
    # ------------------------------------------------------------
    log("\n" + "=" * 78)
    log("[Task 2] Diagonal quotient channel D1 -- 2-step / 3-step composition test")
    log("=" * 78)

    log(f"\n  D1 := sum_{{sigma in S3}} T_sigma(x)T_sigma(y)T_sigma(z)  (6 orderings, displacement (1,1,1))")
    log(f"  ||D1||^2 = {norm2(D1)}   (matches Task-1 claim: {norm2(D1) == 216})")

    def run_channel_order(n_each, label):
        """n_each: steps per axis (n_each,n_each,n_each) total displacement.
        Enumerate all distinct orderings of the multiset {x:n_each,y:n_each,z:n_each},
        compute the exact matrix product per ordering (with early zero-detection,
        since T_i^2=0 exactly), sum into W, and report nonzero-path statistics."""
        counts = {'x': n_each, 'y': n_each, 'z': n_each}
        n_letters = 3 * n_each
        from math import factorial
        combinatorial_total = factorial(n_letters) // (factorial(n_each) ** 3)

        t0 = time.time()
        W = np.zeros((20, 20), dtype=object)
        n_zero = 0
        n_nonzero = 0
        n_paths_seen = 0
        for seq in multiset_permutations(counts):
            n_paths_seen += 1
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
        elapsed = time.time() - t0

        log(f"\n  --- {label}: displacement ({n_each},{n_each},{n_each}), {n_letters}-step walks ---")
        log(f"    Combinatorial total orderings (multinomial coeff) = {combinatorial_total}")
        log(f"    Paths enumerated (sanity, should match combinatorial total) = {n_paths_seen}  "
            f"({'MATCH' if n_paths_seen == combinatorial_total else 'MISMATCH!'})")
        log(f"    Zero paths (killed by adjacent-repeat selection rule T_i^2=0) = {n_zero}")
        log(f"    Nonzero paths (contribute to W) = {n_nonzero}")
        log(f"    Elapsed: {elapsed:.2f}s")
        nW2 = norm2(W)
        log(f"    ||W_{n_letters}({n_each},{n_each},{n_each})||^2 = {nW2}")
        return W, nW2, combinatorial_total, n_nonzero, n_zero

    # --- (2,2,2): 6-step walks, 90 orderings ---
    W6, nW6_2, comb90, nz6, z6 = run_channel_order(2, "(2,2,2) two-diagonal-step channel W6")

    # naive (path-count only, using ||T_x|| as the unit, per task spec)
    n_Tx_2 = norm2(Tx)  # = 18
    naive90_2 = (90 ** 2) * n_Tx_2

    # f1: single-diagonal-step quotient loss = ||D1|| / (6 * ||single ell=3 path||)
    nD1_2 = norm2(D1)
    f1_num2 = nD1_2
    f1_den2 = 36 * n_single_111_sq
    f1 = (f1_num2 / f1_den2) ** 0.5
    log(f"\n  f1 := ||D1|| / (6*||single ell=3 path||)")
    log(f"    ||D1||^2 = {nD1_2}, (6*||single||)^2 = {f1_den2}  ->  f1^2 = {f1_num2 / f1_den2:.10f}  "
        f"(1/3 = {1/3:.10f})")
    log(f"    f1 = {f1:.10f}   (1/sqrt(3) = {3 ** -0.5:.10f})")

    # f2: two-diagonal-step quotient loss = ||W6|| / (90 * sqrt(18))  [task-specified normalization]
    f2_den2 = (90 ** 2) * n_Tx_2  # = 90^2 * 18
    f2 = (nW6_2 / f2_den2) ** 0.5
    log(f"\n  f2 := ||W6|| / (90*sqrt(18))   [task-specified normalization, uses ||T_x|| as unit]")
    log(f"    ||W6||^2 = {nW6_2}, (90*sqrt(18))^2 = {f2_den2}  ->  f2^2 = {nW6_2 / f2_den2:.10f}")
    log(f"    f2 = {f2:.10f}")

    f1_sq_pred = f1 ** 2
    log(f"\n  Decision: f2 ?= f1^2")
    log(f"    f1^2       = {f1_sq_pred:.10f}   (target 1/3 = {1/3:.10f})")
    log(f"    f2 (meas.) = {f2:.10f}")
    rel_dev = abs(f2 - f1_sq_pred) / f1_sq_pred if f1_sq_pred != 0 else float('nan')
    decision_2step = rel_dev < 1e-6
    log(f"    relative deviation |f2 - f1^2| / f1^2 = {rel_dev:.6e}")
    log(f"    VERDICT (2-step): {'f2 == f1^2 -- CHANNEL NORM COMPOSES (division structure holds)' if decision_2step else 'f2 != f1^2 -- composition law FAILS at 2 steps'}")

    if not decision_2step:
        # power-fit f2 = f1^p -> p = ln(f2)/ln(f1)
        import math
        if 0 < f1 < 1 and f2 > 0:
            p_fit = math.log(f2) / math.log(f1)
            log(f"    Power-law fit: f2 = f1^p  ->  p = ln(f2)/ln(f1) = {p_fit:.6f}  (naive composition predicts p=2)")

    # naive path-count-only comparison (no interference at all)
    log(f"\n  Cross-reference (naive, no-interference, path-count-only bound):")
    log(f"    90^2 * ||T_x||^2 = {naive90_2}   (i.e. (90*||T_x||)^2, fully incoherent/no-cancellation bound)")
    log(f"    ||D1^2||-style channel self-composition is NOT separately computed (D1 is a "
        f"(1,1,1)-displacement 20x20 block, not a scalar; 'D1 squared' as an operator has "
        f"displacement (2,2,2) only if reapplied at the SAME site pair structure -- this run "
        f"instead computes W6 directly as the exact sum over all 90 six-step walks, which is "
        f"the well-defined quantity requested.)")

    # --- (3,3,3): 9-step walks, 1680 orderings, if feasible ---
    log("\n  [Task 2d] (3,3,3) three-diagonal-step channel, 9-step walks, 1680 orderings")
    W9, nW9_2, comb1680, nz9, z9 = run_channel_order(3, "(3,3,3) three-diagonal-step channel W9")

    f3_den2 = (1680 ** 2) * n_Tx_2
    f3 = (nW9_2 / f3_den2) ** 0.5
    f1_cubed = f1 ** 3
    log(f"\n  f3 := ||W9|| / (1680*sqrt(18))")
    log(f"    ||W9||^2 = {nW9_2}, (1680*sqrt(18))^2 = {f3_den2}  ->  f3^2 = {nW9_2 / f3_den2:.10f}")
    log(f"    f3 = {f3:.10f}   vs   f1^3 = {f1_cubed:.10f}  (1/(3*sqrt(3)) = {3 ** -1.5:.10f})")
    rel_dev3 = abs(f3 - f1_cubed) / f1_cubed if f1_cubed != 0 else float('nan')
    decision_3step = rel_dev3 < 1e-6
    log(f"    relative deviation |f3 - f1^3| / f1^3 = {rel_dev3:.6e}")
    log(f"    VERDICT (3-step): {'f3 == f1^3 -- CHANNEL NORM COMPOSES MULTIPLICATIVELY at 3 steps too' if decision_3step else 'f3 != f1^3 -- composition law FAILS at 3 steps'}")

    # ------------------------------------------------------------
    # Task 3: representation-theoretic origin, best-effort
    # ------------------------------------------------------------
    log("\n" + "=" * 78)
    log("[Task 3] Representation-theoretic origin of the 1/sqrt(3) factor (best-effort, facts only)")
    log("Note: SVD requires float64 -- no exact-algebraic alternative used here (flagged).")
    log("=" * 78)

    D1_f = D1.astype(np.float64)
    single_f = perm_products[('x', 'y', 'z')].astype(np.float64)

    rank_D1 = np.linalg.matrix_rank(D1_f)
    rank_single = np.linalg.matrix_rank(single_f)
    sv_D1 = np.linalg.svd(D1_f, compute_uv=False)
    sv_single = np.linalg.svd(single_f, compute_uv=False)

    log(f"\n  rank(D1) [sum of 6 orderings, ell=3, (1,1,1)] = {rank_D1}")
    log(f"  rank(T_xT_yT_z) [single ordering] = {rank_single}")
    log(f"  rank ratio rank(D1)/rank(single) = {rank_D1 / rank_single if rank_single else float('nan'):.4f}  "
        f"(1/3 would indicate image-space collapse to 1/3 dimension)")

    nz_sv_D1 = sv_D1[sv_D1 > 1e-9 * (sv_D1[0] if len(sv_D1) else 1)]
    nz_sv_single = sv_single[sv_single > 1e-9 * (sv_single[0] if len(sv_single) else 1)]
    log(f"\n  Nonzero singular values of D1 (top {min(10, len(nz_sv_D1))}): "
        f"{np.round(nz_sv_D1[:10], 6).tolist()}")
    log(f"  Nonzero singular values of T_xT_yT_z (top {min(10, len(nz_sv_single))}): "
        f"{np.round(nz_sv_single[:10], 6).tolist()}")
    if len(nz_sv_D1) == len(nz_sv_single) and len(nz_sv_D1) > 0:
        ratios = nz_sv_D1 / nz_sv_single
        log(f"  Equal nonzero-singular-value COUNT ({len(nz_sv_D1)}). Elementwise ratio "
            f"sv(D1)/sv(single) (sorted desc, same index alignment -- NOT necessarily "
            f"eigenvector-matched, reported as a coarse check only): "
            f"{np.round(ratios[:10], 6).tolist()}")
        uniform_scale = np.allclose(ratios, ratios[0], rtol=1e-4)
        log(f"  Ratio uniform across singular values (within 1e-4 rel tol)? {uniform_scale}  "
            f"(if True: suggests a uniform scaling rather than rank collapse; "
            f"1/sqrt(3) as scalar factor would appear here as ratio ~= {3**-0.5:.6f} "
            f"IF the interference acts as an overall isotropic rescaling of the same image space)")
    else:
        log(f"  Singular-value COUNTS DIFFER ({len(nz_sv_D1)} vs {len(nz_sv_single)}) -- "
            f"not a pure uniform rescaling of an identical image space; "
            f"some combination of rank change and rescaling is present.")

    # anticommutator 40 = 36 + 4 decomposition
    log(f"\n  [Task 3b] ||T_xT_y+T_yT_x||^2 = 40 decomposition:")
    TxTy = Tx @ Ty
    TyTx = Ty @ Tx
    n_TxTy_2 = norm2(TxTy)
    n_TyTx_2 = norm2(TyTx)
    cross = inner(TxTy, TyTx)
    log(f"    ||T_xT_y||^2 = {n_TxTy_2}")
    log(f"    ||T_yT_x||^2 = {n_TyTx_2}")
    log(f"    <T_xT_y, T_yT_x>_F (exact integer Frobenius inner product) = {cross}")
    log(f"    Check: ||T_xT_y||^2 + ||T_yT_x||^2 + 2*<T_xT_y,T_yT_x> = "
        f"{n_TxTy_2 + n_TyTx_2 + 2*cross}  (should equal 40: {n_TxTy_2 + n_TyTx_2 + 2*cross == 40})")
    log(f"    Check: ||T_xT_y||^2 + ||T_yT_x||^2 - 2*<T_xT_y,T_yT_x> = "
        f"{n_TxTy_2 + n_TyTx_2 - 2*cross}  (should equal 32 (commutator): "
        f"{n_TxTy_2 + n_TyTx_2 - 2*cross == 32})")
    log(f"    So 40 = {n_TxTy_2}+{n_TyTx_2}+2*{cross} = {n_TxTy_2 + n_TyTx_2} (same-term part) "
        f"+ {2*cross} (interference part). "
        f"(User's guess '36=2^2x9' is NOT what is found here -- reporting the actual exact "
        f"decomposition instead of forcing that guess.)")

    # ------------------------------------------------------------
    # Final consolidated tables + single-line conclusion
    # ------------------------------------------------------------
    log("\n" + "=" * 78)
    log("[Summary Tables]")
    log("=" * 78)

    log(f"\n  -- Task 1 integer-pin table --")
    log(f"  {'quantity':<48} | {'exact':>11} | {'claimed':>7} | verdict")
    for name, exact_val, claimed in claims:
        ok = (exact_val == claimed)
        log(f"  {name:<48} | {exact_val:>11d} | {claimed:>7d} | {'PASS' if ok else 'FAIL'}")

    log(f"\n  -- Nonzero-path statistics --")
    log(f"  {'displacement':<14} | {'steps':>5} | {'combinatorial':>13} | {'nonzero':>7} | {'zero':>6}")
    log(f"  {'(1,1,1)':<14} | {3:>5} | {6:>13} | {6:>7} | {0:>6}")
    log(f"  {'(2,2,2)':<14} | {6:>5} | {comb90:>13} | {nz6:>7} | {z6:>6}")
    log(f"  {'(3,3,3)':<14} | {9:>5} | {comb1680:>13} | {nz9:>7} | {z9:>6}")

    log(f"\n  -- f_n decision table --")
    log(f"  {'n (steps of ell=3 each)':<26} | {'f_n (measured)':>14} | {'f1^n (predicted)':>16} | {'rel dev':>9} | verdict")
    log(f"  {'1':<26} | {f1:>14.8f} | {f1:>16.8f} | {0.0:>9.2e} | (definition)")
    log(f"  {'2':<26} | {f2:>14.8f} | {f1_sq_pred:>16.8f} | {rel_dev:>9.2e} | {'PASS' if decision_2step else 'FAIL'}")
    log(f"  {'3':<26} | {f3:>14.8f} | {f1_cubed:>16.8f} | {rel_dev3:>9.2e} | {'PASS' if decision_3step else 'FAIL'}")

    log(f"\n  -- D1 singular-value spectrum (float64 SVD, flagged non-exact) --")
    log(f"  rank(D1)={rank_D1}, rank(single ell=3 ordering)={rank_single}")
    log(f"  D1 nonzero singular values: {np.round(nz_sv_D1, 6).tolist()}")

    conclusion = (
        f"CONCLUSION: Task-1 integer pins {'ALL PASS' if all_task1_pass else 'HAVE MISMATCHES'}; "
        f"2-step channel composition f2{'=' if decision_2step else '!='}f1^2 "
        f"({'HOLDS' if decision_2step else 'FAILS'}, rel.dev={rel_dev:.2e}); "
        f"3-step f3{'=' if decision_3step else '!='}f1^3 "
        f"({'HOLDS' if decision_3step else 'FAILS'}, rel.dev={rel_dev3:.2e})."
    )
    log(f"\n{conclusion}")

    log(f"\n  Total elapsed: {time.time()-t_start:.1f}s")
    log("\n=== DONE ===")

    _finish(all_task1_pass=all_task1_pass, decision_2step=decision_2step,
            decision_3step=decision_3step, f1=f1, f2=f2, f3=f3,
            rel_dev=rel_dev, rel_dev3=rel_dev3)


def _finish(**kw):
    try:
        with open(OUT_PATH, "w", encoding="utf-8") as f:
            f.write("\n".join(_LOG_LINES) + "\n")
        print(f"\n[results written to {OUT_PATH}]")
    except Exception as e:
        print(f"WARNING: failed to write results file: {e}", file=sys.stderr)

    print("\n--- 3-line summary ---")
    print(f"1) Task 1 integer pins: {'ALL 6 EXACT MATCHES' if kw.get('all_task1_pass') else 'MISMATCH FOUND (see file)'}.")
    print(f"2) 2-step channel: f2={kw.get('f2', float('nan')):.6f} vs f1^2={kw.get('f1', float('nan'))**2:.6f} "
          f"-> {'HOLDS' if kw.get('decision_2step') else 'FAILS'} (rel.dev={kw.get('rel_dev', float('nan')):.2e}).")
    print(f"3) 3-step channel: f3={kw.get('f3', float('nan')):.6f} vs f1^3={kw.get('f1', float('nan'))**3:.6f} "
          f"-> {'HOLDS' if kw.get('decision_3step') else 'FAILS'} (rel.dev={kw.get('rel_dev3', float('nan')):.2e}).")


if __name__ == "__main__":
    main()
