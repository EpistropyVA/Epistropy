"""
bcc_image_method_highprec.py

Decisive high-precision convergence test of the method-of-images corner
prediction from bcc_image_method_test.py.

Original result (48^3 k-grid, naive triple-loop eigh):
    S1 ~ -0.997422, D2 ~ +0.001550, T3 ~ +0.001477
    corner_pred = 3*(1+S1) + 3*D2 + T3 ~ 0.013861
    matches the independently L->infinity extrapolated open-BC corner
    deviation delta_inf = 0.013861472502 (+/- 1e-10) to 6 displayed digits.

This script recomputes S1, D2, T3, and the corner prediction on a
convergence ladder of k-grids (32^3, 48^3, 64^3, 96^3, 128^3 if time
allows), using a VECTORIZED (batched np.linalg.eigh) implementation of
the same bulk flat-band projector kernel, so that each grid size can be
pushed far enough to see 10-digit stabilization.

Method recap (see bcc_image_method_test.py for full derivation):
  - 20-dim local "face" space per BC site, flat band at eigenvalue -3
    (6-fold degenerate) exactly at every k.
  - P_bulk(dR) = (1/N_k^3) * sum_k e^{-ik.dR} Pi_k,  Pi_k = flat-band
    projector at that k (rank 6).
  - S1 = Tr[pi_x^T P_bulk(-1,0,0)]  (average over x,y,z by symmetry)
  - D2 = Tr[pi_xy^T P_bulk(-1,-1,0)] (average over xy,xz,yz)
  - T3 = Tr[pi_xyz^T P_bulk(-1,-1,-1)]
  - corner_pred = 3*(1+S1) + 3*D2 + T3   (uniform/Neumann-like sign
    convention s=+1, which is the convention that matched delta_inf)

Reference: delta_inf = 0.013861472502  (+/- 1e-10, from independent
L->infinity extrapolation of open-BC finite-lattice corner data).

Results (with the digit-stabilization table) written to
bcc_image_method_highprec_results.txt (same directory).
"""

import io
import itertools
import sys
import time

import numpy as np

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

OUT_PATH = ("d:/AI thoery/.agent/scripts/"
            "有趣的拓扑和几何的互洽/角亏格与边界微扰/bcc_image_method_highprec_results.txt")

_LOG_LINES = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG_LINES.append(line)


DELTA_INF = 0.013861472502
DELTA_INF_UNC = 1e-10

# ---------------------------------------------------------------------------
# Local 20-face basis construction (identical to bcc_image_method_test.py)
# ---------------------------------------------------------------------------

def enumerate_simplex_faces(i, j, k):
    bc_v = ('bc', i, j, k)
    corners = []
    for dx, dy, dz in itertools.product((0, 1), repeat=3):
        ox, oy, oz = i + dx, j + dy, k + dz
        corners.append(((ox + oy + oz) % 2, ('c', ox, oy, oz)))
    even = [v for p, v in corners if p == 0]
    odd = [v for p, v in corners if p == 1]
    assert len(even) == 4 and len(odd) == 4
    faces = []
    for tet in (even, odd):
        simplex = [bc_v] + tet
        for combo in itertools.combinations(simplex, 3):
            faces.append(frozenset(combo))
    assert len(faces) == 20
    return faces


def translate_vertex(v, shift):
    si, sj, sk = shift
    if v[0] == 'bc':
        _, i, j, k = v
        return ('bc', i + si, j + sj, k + sk)
    else:
        _, cx, cy, cz = v
        return ('c', cx + si, cy + sj, cz + sk)


def translate_face(face, shift):
    return frozenset(translate_vertex(v, shift) for v in face)


REF_FACES = enumerate_simplex_faces(0, 0, 0)


def bc_faces(i, j, k):
    return [translate_face(f, (i, j, k)) for f in REF_FACES]


def adjacency_block(faces_a, faces_b):
    n, m = len(faces_a), len(faces_b)
    M = np.zeros((n, m))
    for a in range(n):
        for b in range(m):
            if len(faces_a[a] & faces_b[b]) == 2:
                M[a, b] = 1.0
    return M


def reflect_vertex(v, axis):
    if v[0] == 'bc':
        _, i, j, k = v
        coord = [i, j, k]
        coord[axis] = -1 - coord[axis]
        return ('bc', coord[0], coord[1], coord[2])
    else:
        _, cx, cy, cz = v
        coord = [cx, cy, cz]
        coord[axis] = -coord[axis]
        return ('c', coord[0], coord[1], coord[2])


def reflect_face(face, axis):
    return frozenset(reflect_vertex(v, axis) for v in face)


def build_mirror_perm(axis):
    mirror_origin = [0, 0, 0]
    mirror_origin[axis] = -1
    mfaces = bc_faces(*mirror_origin)
    perm = []
    for f in REF_FACES:
        rf = reflect_face(f, axis)
        idx = mfaces.index(rf)
        perm.append(idx)
    assert sorted(perm) == list(range(20)), f"axis {axis}: not a permutation"
    return perm


def compose(perm_outer, perm_inner):
    return [perm_outer[perm_inner[m]] for m in range(20)]


def trace_with_perm(block, perm):
    return sum(block[b, perm[b]] for b in range(20))


DISPS = [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]


def build_T_matrices():
    faces0 = bc_faces(0, 0, 0)
    T = {}
    for R in DISPS:
        facesR = bc_faces(*R)
        T[R] = adjacency_block(faces0, facesR)
    return T


# ---------------------------------------------------------------------------
# Vectorized (batched-eigh) bulk flat-band projector kernel
# ---------------------------------------------------------------------------

def bulk_flat_projector_kernel_fast(T, N_k, ranges_needed):
    """
    Same physics as bcc_image_method_test.bulk_flat_projector_kernel, but
    vectorized: for each fixed kx, build the full (N_k,N_k,20,20) Bloch
    Hamiltonian stack over (ky,kz) and call np.linalg.eigh ONCE (batched)
    instead of looping per k-point in Python. This is algebraically
    identical to the original -- only the computational path differs.
    """
    ks = 2 * np.pi * np.arange(N_k) / N_k
    T0 = T[(0, 0, 0)].astype(complex)
    Tx_p, Tx_m = T[(1, 0, 0)].astype(complex), T[(-1, 0, 0)].astype(complex)
    Ty_p, Ty_m = T[(0, 1, 0)].astype(complex), T[(0, -1, 0)].astype(complex)
    Tz_p, Tz_m = T[(0, 0, 1)].astype(complex), T[(0, 0, -1)].astype(complex)

    ky_grid, kz_grid = np.meshgrid(ks, ks, indexing='ij')  # (N_k, N_k)
    eiy, eiy_m = np.exp(1j * ky_grid), np.exp(-1j * ky_grid)
    eiz, eiz_m = np.exp(1j * kz_grid), np.exp(-1j * kz_grid)

    accum = {dR: np.zeros((20, 20), dtype=complex) for dR in ranges_needed}
    max_flat_dev = 0.0

    for nx in range(N_k):
        kx = ks[nx]
        eix, eix_m = np.exp(1j * kx), np.exp(-1j * kx)

        Hk = (T0[None, None, :, :]
              + eix * Tx_p[None, None, :, :] + eix_m * Tx_m[None, None, :, :]
              + eiy[:, :, None, None] * Ty_p[None, None, :, :]
              + eiy_m[:, :, None, None] * Ty_m[None, None, :, :]
              + eiz[:, :, None, None] * Tz_p[None, None, :, :]
              + eiz_m[:, :, None, None] * Tz_m[None, None, :, :])

        evals, evecs = np.linalg.eigh(Hk)  # batched over (N_k, N_k)

        dev_all = np.abs(evals - (-3.0))              # (N_k,N_k,20)
        order = np.argsort(dev_all, axis=-1)
        flat_idx = order[..., :6]                       # (N_k,N_k,6)

        dev_flat = np.take_along_axis(dev_all, flat_idx, axis=-1)
        slice_max = float(dev_flat.max())
        if slice_max > max_flat_dev:
            max_flat_dev = slice_max

        idx_bcast = np.broadcast_to(flat_idx[..., None, :], evecs.shape[:-1] + (6,))
        V = np.take_along_axis(evecs, idx_bcast, axis=-1)   # (N_k,N_k,20,6)
        Pi_k = np.einsum('...ab,...cb->...ac', V, np.conj(V))  # (N_k,N_k,20,20)

        for dR in ranges_needed:
            kdot = kx * dR[0] + ky_grid * dR[1] + kz_grid * dR[2]
            phase_inv = np.exp(-1j * kdot)                  # (N_k,N_k)
            accum[dR] += np.einsum('ij,ijab->ab', phase_inv, Pi_k)

    n_k_total = N_k ** 3
    for dR in ranges_needed:
        accum[dR] /= n_k_total

    return accum, max_flat_dev


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    log("=" * 88)
    log("BCC image-method corner prediction: high-precision k-grid convergence ladder")
    log("=" * 88)

    t0 = time.time()

    log("\n[Setup] Build 7 bulk hopping blocks T(R) and mirror permutations")
    T = build_T_matrices()
    for R in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]:
        Rm = tuple(-x for x in R)
        dev = np.max(np.abs(T[R] - T[Rm].T))
        log(f"  ||T{R} - T{Rm}^T|| = {dev:.3e} (expect 0, Hermiticity precondition)")

    pix = build_mirror_perm(0)
    piy = build_mirror_perm(1)
    piz = build_mirror_perm(2)
    for name, p in [("x", pix), ("y", piy), ("z", piz)]:
        assert compose(p, p) == list(range(20))
    pixy = compose(pix, piy)
    assert pixy == compose(piy, pix)
    pixz = compose(pix, piz)
    piyz = compose(piy, piz)
    pixyz = compose(pix, piyz)
    assert pixyz == compose(pixy, piz)
    for name, p in [("xy", pixy), ("xz", pixz), ("yz", piyz), ("xyz", pixyz)]:
        assert compose(p, p) == list(range(20))
    log("  All mirror-permutation involution/commutation checks passed.")

    needed_dR = [
        (-1, 0, 0), (0, -1, 0), (0, 0, -1),
        (-1, -1, 0), (-1, 0, -1), (0, -1, -1),
        (-1, -1, -1),
    ]

    grid_sizes = [32, 48, 64, 96, 128]

    log("\n[Convergence ladder] corner_pred = 3*(1+S1) + 3*D2 + T3  (uniform s=+1 convention)")
    log(f"  Reference delta_inf = {DELTA_INF:.12f}  (+/- {DELTA_INF_UNC:.1e})")
    log("")
    header = (f"  {'N_k':>5} | {'S1':>16} | {'D2':>16} | {'T3':>16} | "
              f"{'corner_pred':>16} | {'elapsed(s)':>10}")
    log(header)
    log("  " + "-" * (len(header) - 2))

    results = []

    for N_k in grid_sizes:
        t1 = time.time()
        try:
            P, max_flat_dev = bulk_flat_projector_kernel_fast(T, N_k, needed_dR)
        except MemoryError:
            log(f"  {N_k:>5} | MemoryError -- skipping this grid size")
            continue
        elapsed = time.time() - t1

        S1x = trace_with_perm(np.real(P[(-1, 0, 0)]), pix)
        S1y = trace_with_perm(np.real(P[(0, -1, 0)]), piy)
        S1z = trace_with_perm(np.real(P[(0, 0, -1)]), piz)
        S1 = (S1x + S1y + S1z) / 3.0

        D2xy = trace_with_perm(np.real(P[(-1, -1, 0)]), pixy)
        D2xz = trace_with_perm(np.real(P[(-1, 0, -1)]), pixz)
        D2yz = trace_with_perm(np.real(P[(0, -1, -1)]), piyz)
        D2 = (D2xy + D2xz + D2yz) / 3.0

        T3 = trace_with_perm(np.real(P[(-1, -1, -1)]), pixyz)

        corner_pred = 3.0 * (1.0 + S1) + 3.0 * D2 + T3

        results.append((N_k, S1, D2, T3, corner_pred, max_flat_dev, elapsed))

        log(f"  {N_k:>5} | {S1:16.12f} | {D2:16.12f} | {T3:16.12f} | "
            f"{corner_pred:16.12f} | {elapsed:10.1f}")
        log(f"        (max |flat eigval - (-3)| over this grid = {max_flat_dev:.3e}, "
            f"S1 axis-spread = {max(S1x,S1y,S1z)-min(S1x,S1y,S1z):.3e}, "
            f"D2 axis-spread = {max(D2xy,D2xz,D2yz)-min(D2xy,D2xz,D2yz):.3e})")

        if time.time() - t0 > 480 and N_k < grid_sizes[-1]:
            log(f"\n  [time budget] elapsed {time.time()-t0:.0f}s; stopping ladder after N_k={N_k}"
                f" (skipping remaining larger grids to stay within call timeout)")
            break

    # ------------------------------------------------------------
    # Digit stabilization analysis
    # ------------------------------------------------------------
    log("\n" + "=" * 88)
    log("[Digit-stabilization analysis]")
    log("=" * 88)

    if len(results) >= 2:
        last = results[-1]
        prev = results[-2]
        N_last, corner_last = last[0], last[4]
        N_prev, corner_prev = prev[0], prev[4]
        movement = corner_last - corner_prev
        log(f"  Largest two grids: N_k={N_prev} -> N_k={N_last}")
        log(f"    corner_pred(N_k={N_prev}) = {corner_prev:.12f}")
        log(f"    corner_pred(N_k={N_last}) = {corner_last:.12f}")
        log(f"    movement (last - prev)    = {movement:+.3e}")

        # count stabilized decimal digits between the two largest grids
        s_prev = f"{corner_prev:.12f}"
        s_last = f"{corner_last:.12f}"
        stable_digits = 0
        for c1, c2 in zip(s_prev, s_last):
            if c1 == c2:
                stable_digits += 1
            else:
                break
        log(f"    matching leading characters (incl. '0.') = {stable_digits} "
            f"-> ~{stable_digits-2} stable decimal digits")

        err_bar = abs(movement)
        log(f"\n  Converged value: {corner_last:.12f}  (error bar = last-digit movement = {err_bar:.3e})")

        diff_vs_ref = corner_last - DELTA_INF
        combined_unc = err_bar + DELTA_INF_UNC
        log(f"\n[Comparison to delta_inf]")
        log(f"  delta_inf              = {DELTA_INF:.12f}  (+/- {DELTA_INF_UNC:.1e})")
        log(f"  corner_pred (converged)= {corner_last:.12f}  (+/- {err_bar:.3e})")
        log(f"  difference              = {diff_vs_ref:+.3e}")
        log(f"  combined uncertainty    = {combined_unc:.3e}")

        if abs(diff_vs_ref) <= max(combined_unc * 5, 1e-9):
            verdict = "PASS"
        else:
            verdict = "FAIL"
        log(f"\n  VERDICT: {verdict} "
            f"({'agreement' if verdict=='PASS' else 'discrepancy'} at the "
            f"{abs(diff_vs_ref):.2e} level)")
    else:
        log("  Not enough grid points completed for a stabilization comparison.")

    log(f"\n  Total elapsed: {time.time()-t0:.1f}s")
    log("\n=== DONE ===")


if __name__ == "__main__":
    try:
        main()
    finally:
        try:
            with open(OUT_PATH, "w", encoding="utf-8") as f:
                f.write("\n".join(_LOG_LINES) + "\n")
            print(f"\n[results written to {OUT_PATH}]")
        except Exception as e:
            print(f"WARNING: failed to write results file: {e}", file=sys.stderr)
