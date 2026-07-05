"""
bcc_slab_rod_lemmas_BC.py

LEMMA B (slab test) and LEMMA C (rod test) -- direct flat-band-projector
computations in genuinely OPEN geometry (no method of images used at all),
compared against the image-method predictions from bcc_image_method_highprec.py.

Uses the SAME 20-dim local face space / T(R) hopping-block construction as
bcc_image_method_test.py (no new conventions).

LEMMA B (slab): open in x (W layers, i=0..W-1), periodic in y,z. For each
(ky,kz) on a grid, build the quasi-1D block-tridiagonal Bloch Hamiltonian of
size 20W x 20W (diagonal blocks = T0 + phase-weighted Ty,Tz; off-diagonal
linking blocks = T(1,0,0) / T(-1,0,0) between neighboring x-layers). This is
an honest OPEN lattice in x (no wraparound, no periodicity, no image trick)
-- exact diagonalization directly gives the flat-band projector at the
outermost (i=0) layer, whose trace gives the face-stratum deviation
(deg=5 for an x-open/y,z-periodic BC).

LEMMA C (rod): open in x AND y (WxW cross-section), periodic in z (single
Bloch momentum kz). Build the 20*W*W x 20*W*W open-cross-section Hamiltonian
(diagonal blocks T0 + kz-phase Tz; off-diagonal in-plane links T(+-1,0,0),
T(0,+-1,0) between neighboring (i,j) cells). Outermost corner-of-cross-section
cell (i=j=0) has deg=4 (edge-type BC) -- its projector trace gives the edge
deviation.

Reference predictions (recomputed fresh here at high precision, not trusted
from any prior script's quoted digits):
    S1  = Tr[pi_x^T P_bulk(-1,0,0)]        (average over 3 axes)
    D2  = Tr[pi_xy^T P_bulk(-1,-1,0)]      (average over 3 planes)
    face_pred = 1 + S1
    edge_pred = 2*(1+S1) + D2

Results (with digit-agreement tables) written to
bcc_slab_rod_lemmas_BC_results.txt (same directory).
"""

import io
import itertools
import sys
import time

import numpy as np

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

OUT_PATH = ("d:/AI thoery/.agent/scripts/"
            "有趣的拓扑和几何的互洽/角亏格与边界微扰/bcc_slab_rod_lemmas_BC_results.txt")

_LOG_LINES = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG_LINES.append(line)


def flush_log():
    try:
        with open(OUT_PATH, "w", encoding="utf-8") as f:
            f.write("\n".join(_LOG_LINES) + "\n")
    except Exception as e:
        print(f"WARNING: failed to flush results file: {e}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Local 20-face basis + T(R) hopping blocks (identical to bcc_image_method_test.py)
# ---------------------------------------------------------------------------

def enumerate_simplex_faces(i, j, k):
    bc_v = ('bc', i, j, k)
    corners = []
    for dx, dy, dz in itertools.product((0, 1), repeat=3):
        ox, oy, oz = i + dx, j + dy, k + dz
        corners.append(((ox + oy + oz) % 2, ('c', ox, oy, oz)))
    even = [v for p, v in corners if p == 0]
    odd = [v for p, v in corners if p == 1]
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
    assert sorted(perm) == list(range(20))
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
# Fresh high-precision recompute of S1, D2 (bulk image-trace constants)
# ---------------------------------------------------------------------------

def bulk_flat_projector_kernel_fast(T, N_k, ranges_needed):
    ks = 2 * np.pi * np.arange(N_k) / N_k
    T0 = T[(0, 0, 0)].astype(complex)
    Tx_p, Tx_m = T[(1, 0, 0)].astype(complex), T[(-1, 0, 0)].astype(complex)
    Ty_p, Ty_m = T[(0, 1, 0)].astype(complex), T[(0, -1, 0)].astype(complex)
    Tz_p, Tz_m = T[(0, 0, 1)].astype(complex), T[(0, 0, -1)].astype(complex)

    ky_grid, kz_grid = np.meshgrid(ks, ks, indexing='ij')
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
        evals, evecs = np.linalg.eigh(Hk)
        dev_all = np.abs(evals - (-3.0))
        order = np.argsort(dev_all, axis=-1)
        flat_idx = order[..., :6]
        dev_flat = np.take_along_axis(dev_all, flat_idx, axis=-1)
        slice_max = float(dev_flat.max())
        if slice_max > max_flat_dev:
            max_flat_dev = slice_max
        idx_bcast = np.broadcast_to(flat_idx[..., None, :], evecs.shape[:-1] + (6,))
        V = np.take_along_axis(evecs, idx_bcast, axis=-1)
        Pi_k = np.einsum('...ab,...cb->...ac', V, np.conj(V))
        for dR in ranges_needed:
            kdot = kx * dR[0] + ky_grid * dR[1] + kz_grid * dR[2]
            phase_inv = np.exp(-1j * kdot)
            accum[dR] += np.einsum('ij,ijab->ab', phase_inv, Pi_k)

    n_k_total = N_k ** 3
    for dR in ranges_needed:
        accum[dR] /= n_k_total
    return accum, max_flat_dev


def recompute_S1_D2(T, pix, piy, piz, pixy, pixz, piyz, N_k=96):
    needed_dR = [(-1, 0, 0), (0, -1, 0), (0, 0, -1),
                 (-1, -1, 0), (-1, 0, -1), (0, -1, -1)]
    P, max_flat_dev = bulk_flat_projector_kernel_fast(T, N_k, needed_dR)
    S1x = trace_with_perm(np.real(P[(-1, 0, 0)]), pix)
    S1y = trace_with_perm(np.real(P[(0, -1, 0)]), piy)
    S1z = trace_with_perm(np.real(P[(0, 0, -1)]), piz)
    S1 = (S1x + S1y + S1z) / 3.0
    D2xy = trace_with_perm(np.real(P[(-1, -1, 0)]), pixy)
    D2xz = trace_with_perm(np.real(P[(-1, 0, -1)]), pixz)
    D2yz = trace_with_perm(np.real(P[(0, -1, -1)]), piyz)
    D2 = (D2xy + D2xz + D2yz) / 3.0
    return S1, D2, max_flat_dev


# ---------------------------------------------------------------------------
# LEMMA B: slab (open x, periodic y,z)
# ---------------------------------------------------------------------------

def slab_face_deviation(T, W, grid_n):
    """Open in x (W layers), periodic in y,z with a grid_n x grid_n (ky,kz)
    Bloch-momentum grid. Returns face deviation at outermost (x=0) layer,
    averaged over all (ky,kz)."""
    T0 = T[(0, 0, 0)]
    Tx = T[(1, 0, 0)]      # hopping from layer i to i+1 (Hermitian conj = T(-1,0,0))
    Txm = T[(-1, 0, 0)]
    Ty_p, Ty_m = T[(0, 1, 0)], T[(0, -1, 0)]
    Tz_p, Tz_m = T[(0, 0, 1)], T[(0, 0, -1)]

    assert np.max(np.abs(Tx - Txm.T)) < 1e-12

    ks = 2 * np.pi * np.arange(grid_n) / grid_n
    n = 20 * W
    accum_trace_layer0 = 0.0
    max_flat_dev = 0.0

    for iy in range(grid_n):
        ky = ks[iy]
        Hy = np.exp(1j * ky) * Ty_p + np.exp(-1j * ky) * Ty_m
        for iz in range(grid_n):
            kz = ks[iz]
            Hyz = Hy + np.exp(1j * kz) * Tz_p + np.exp(-1j * kz) * Tz_m
            Hdiag = (T0 + Hyz).astype(complex)  # 20x20, same for every layer

            H = np.zeros((n, n), dtype=complex)
            for layer in range(W):
                r0 = layer * 20
                H[r0:r0 + 20, r0:r0 + 20] = Hdiag
                if layer + 1 < W:
                    r1 = (layer + 1) * 20
                    H[r0:r0 + 20, r1:r1 + 20] = Tx.astype(complex)
                    H[r1:r1 + 20, r0:r0 + 20] = Txm.astype(complex)

            evals, evecs = np.linalg.eigh(H)
            dev = np.abs(evals - (-3.0))
            order = np.argsort(dev)
            flat_idx = order[:6 * W]  # 6 flat states per BC-layer-slice, W layers
            # Actually the flat-band multiplicity for an OPEN slab is not
            # guaranteed to be exactly 6*W (open BC can lift some CLS partially
            # if they are not fully contained) -- so instead select ALL
            # eigenvalues within a tight tolerance band of -3.
            tol = 1e-7
            flat_mask = dev < tol
            n_flat = int(flat_mask.sum())
            flat_idx = np.where(flat_mask)[0]
            if n_flat > 0:
                this_max_dev = float(dev[flat_idx].max())
            else:
                this_max_dev = 0.0
            if this_max_dev > max_flat_dev:
                max_flat_dev = this_max_dev

            V0 = evecs[0:20, flat_idx]  # outermost layer rows, flat eigenvectors
            Pi0 = V0 @ V0.conj().T
            accum_trace_layer0 += np.real(np.trace(Pi0))

    n_k_total = grid_n * grid_n
    proj_mean = accum_trace_layer0 / n_k_total
    dev_face = proj_mean - 5.0
    return dev_face, max_flat_dev, proj_mean


# ---------------------------------------------------------------------------
# LEMMA C: rod (open x,y WxW cross-section, periodic z)
# ---------------------------------------------------------------------------

def rod_edge_deviation(T, W, grid_n):
    """Open in x AND y (WxW cross-section), periodic in z with grid_n kz
    points. Returns edge deviation at outermost corner-of-cross-section cell
    (i=0,j=0), averaged over kz."""
    T0 = T[(0, 0, 0)]
    Tx_p, Tx_m = T[(1, 0, 0)], T[(-1, 0, 0)]
    Ty_p, Ty_m = T[(0, 1, 0)], T[(0, -1, 0)]
    Tz_p, Tz_m = T[(0, 0, 1)], T[(0, 0, -1)]

    ncell = W * W
    n = 20 * ncell

    def cell_idx(i, j):
        return i * W + j

    ks = 2 * np.pi * np.arange(grid_n) / grid_n
    accum_trace_corner = 0.0
    max_flat_dev = 0.0

    for iz in range(grid_n):
        kz = ks[iz]
        Hdiag = (T0 + np.exp(1j * kz) * Tz_p + np.exp(-1j * kz) * Tz_m).astype(complex)

        H = np.zeros((n, n), dtype=complex)
        for i in range(W):
            for j in range(W):
                c0 = cell_idx(i, j)
                r0 = c0 * 20
                H[r0:r0 + 20, r0:r0 + 20] = Hdiag
                if i + 1 < W:
                    c1 = cell_idx(i + 1, j)
                    r1 = c1 * 20
                    H[r0:r0 + 20, r1:r1 + 20] = Tx_p.astype(complex)
                    H[r1:r1 + 20, r0:r0 + 20] = Tx_m.astype(complex)
                if j + 1 < W:
                    c1 = cell_idx(i, j + 1)
                    r1 = c1 * 20
                    H[r0:r0 + 20, r1:r1 + 20] = Ty_p.astype(complex)
                    H[r1:r1 + 20, r0:r0 + 20] = Ty_m.astype(complex)

        evals, evecs = np.linalg.eigh(H)
        dev = np.abs(evals - (-3.0))
        tol = 1e-7
        flat_mask = dev < tol
        flat_idx = np.where(flat_mask)[0]
        if flat_idx.size > 0:
            this_max_dev = float(dev[flat_idx].max())
        else:
            this_max_dev = 0.0
        if this_max_dev > max_flat_dev:
            max_flat_dev = this_max_dev

        r0 = cell_idx(0, 0) * 20
        V0 = evecs[r0:r0 + 20, flat_idx]
        Pi0 = V0 @ V0.conj().T
        accum_trace_corner += np.real(np.trace(Pi0))

    proj_mean = accum_trace_corner / grid_n
    dev_edge = proj_mean - 4.0
    return dev_edge, max_flat_dev, proj_mean


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    log("=" * 92)
    log("LEMMA B (slab) and LEMMA C (rod): direct open-geometry flat-band tests")
    log("(no method of images used in this script -- genuinely open Hamiltonians)")
    log("=" * 92)

    t0 = time.time()

    log("\n[Setup] Build 7 bulk hopping blocks T(R) and mirror permutations")
    T = build_T_matrices()
    pix = build_mirror_perm(0)
    piy = build_mirror_perm(1)
    piz = build_mirror_perm(2)
    pixy = compose(pix, piy)
    pixz = compose(pix, piz)
    piyz = compose(piy, piz)

    log("\n[Reference] Fresh high-precision recompute of S1, D2 (N_k=96 bulk k-grid)")
    S1, D2, max_dev_bulk = recompute_S1_D2(T, pix, piy, piz, pixy, pixz, piyz, N_k=96)
    face_pred = 1.0 + S1
    edge_pred = 2.0 * (1.0 + S1) + D2
    log(f"  S1 = {S1:.12f}")
    log(f"  D2 = {D2:.12f}")
    log(f"  max |flat eigval - (-3)| over bulk k-grid = {max_dev_bulk:.3e}")
    log(f"  face_pred (image formula) = 1 + S1        = {face_pred:.12f}")
    log(f"  edge_pred (image formula) = 2*(1+S1) + D2  = {edge_pred:.12f}")

    # ------------------------------------------------------------
    # LEMMA B: slab
    # ------------------------------------------------------------
    log("\n" + "=" * 92)
    log("LEMMA B: SLAB TEST (open x, periodic y,z)")
    log("=" * 92)

    slab_results = []
    for W in (8, 12, 16):
        for grid_n in (32, 64):
            t1 = time.time()
            dev_face, max_flat_dev, proj_mean = slab_face_deviation(T, W, grid_n)
            elapsed = time.time() - t1
            slab_results.append((W, grid_n, dev_face, max_flat_dev, elapsed))
            log(f"  W={W:>3} grid={grid_n:>3}^2: proj_mean={proj_mean:.12f}  "
                f"dev_face={dev_face:.12f}  max_flat_dev={max_flat_dev:.2e}  "
                f"elapsed={elapsed:.1f}s")
            flush_log()
            if time.time() - t0 > 900:
                log("  [time budget] stopping slab ladder early")
                break
        if time.time() - t0 > 900:
            break

    log(f"\n  Reference (image-method prediction): face_pred = 1+S1 = {face_pred:.12f}")
    log(f"  {'W':>4} | {'grid':>6} | {'dev_face (computed)':>22} | {'diff vs pred':>14} | agree-digits")
    for W, grid_n, dev_face, max_flat_dev, elapsed in slab_results:
        diff = dev_face - face_pred
        s1 = f"{dev_face:.10f}"
        s2 = f"{face_pred:.10f}"
        stable = 0
        for c1, c2 in zip(s1, s2):
            if c1 == c2:
                stable += 1
            else:
                break
        log(f"  {W:>4} | {grid_n:>6} | {dev_face:22.12f} | {diff:+14.3e} | ~{max(stable-2,0)} digits")

    # ------------------------------------------------------------
    # LEMMA C: rod
    # ------------------------------------------------------------
    log("\n" + "=" * 92)
    log("LEMMA C: ROD TEST (open x,y WxW cross-section, periodic z)")
    log("=" * 92)

    rod_results = []
    rod_W_list = (8, 12)
    rod_grid_list = (32, 64, 128)
    for W in rod_W_list:
        for grid_n in rod_grid_list:
            t1 = time.time()
            dev_edge, max_flat_dev, proj_mean = rod_edge_deviation(T, W, grid_n)
            elapsed = time.time() - t1
            rod_results.append((W, grid_n, dev_edge, max_flat_dev, elapsed))
            log(f"  W={W:>3} grid_kz={grid_n:>4}: proj_mean={proj_mean:.12f}  "
                f"dev_edge={dev_edge:.12f}  max_flat_dev={max_flat_dev:.2e}  "
                f"elapsed={elapsed:.1f}s")
            flush_log()
            if time.time() - t0 > 1600:
                log("  [time budget] stopping rod ladder early (W list)")
                break
        if time.time() - t0 > 1600:
            break

    # attempt W=16 only if time remains, with a modest kz grid
    if time.time() - t0 < 1600:
        try:
            W = 16
            grid_n = 32
            t1 = time.time()
            dev_edge, max_flat_dev, proj_mean = rod_edge_deviation(T, W, grid_n)
            elapsed = time.time() - t1
            rod_results.append((W, grid_n, dev_edge, max_flat_dev, elapsed))
            log(f"  W={W:>3} grid_kz={grid_n:>4}: proj_mean={proj_mean:.12f}  "
                f"dev_edge={dev_edge:.12f}  max_flat_dev={max_flat_dev:.2e}  "
                f"elapsed={elapsed:.1f}s (attempted, size={20*W*W})")
            flush_log()
        except Exception as e:
            log(f"  W=16 attempt failed/skipped: {e!r}")

    log(f"\n  Reference (image-method prediction): edge_pred = 2*(1+S1)+D2 = {edge_pred:.12f}")
    log(f"  {'W':>4} | {'grid_kz':>7} | {'dev_edge (computed)':>22} | {'diff vs pred':>14} | agree-digits")
    for W, grid_n, dev_edge, max_flat_dev, elapsed in rod_results:
        diff = dev_edge - edge_pred
        s1 = f"{dev_edge:.10f}"
        s2 = f"{edge_pred:.10f}"
        stable = 0
        for c1, c2 in zip(s1, s2):
            if c1 == c2:
                stable += 1
            else:
                break
        log(f"  {W:>4} | {grid_n:>7} | {dev_edge:22.12f} | {diff:+14.3e} | ~{max(stable-2,0)} digits")

    # ------------------------------------------------------------
    # Verdicts
    # ------------------------------------------------------------
    log("\n" + "=" * 92)
    log("VERDICTS")
    log("=" * 92)

    def verdict_from(results, pred, key_idx=2):
        if not results:
            return "NOT RUN"
        last = results[-1]
        diff = abs(last[key_idx] - pred)
        if diff < 1e-6:
            return f"PASS (best diff={diff:.2e})"
        elif diff < 1e-3:
            return f"PARTIAL (best diff={diff:.2e})"
        else:
            return f"FAIL (best diff={diff:.2e})"

    log(f"  LEMMA B (slab/face): {verdict_from(slab_results, face_pred)}")
    log(f"  LEMMA C (rod/edge):  {verdict_from(rod_results, edge_pred)}")

    log(f"\n  Total elapsed: {time.time()-t0:.1f}s")
    log("\n=== DONE ===")


if __name__ == "__main__":
    try:
        main()
    finally:
        flush_log()
        print(f"\n[results written to {OUT_PATH}]")
