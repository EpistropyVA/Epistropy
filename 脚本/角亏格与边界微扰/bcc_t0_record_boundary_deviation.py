# -*- coding: utf-8 -*-
"""
bcc_t0_record_boundary_deviation.py

WALL-INDUCED DEVIATION OF THE T0-RECORD FRACTION in the BCC flat band --
the boundary-dressed readout collar. First computation of the
"record-weighted delta" object.

Reuses VERBATIM (importlib, no reinvention) the slab construction of
bcc_slab_rod_lemmas_BC.py (20-dim local face space, 7 hopping blocks T(R),
open-x / periodic-(y,z) slab, per-(ky,kz) reduction) and the batched bulk
flat-band projector kernel bulk_flat_projector_kernel_fast (same module).
T0 = 20x20 integer per-cell on-site block T[(0,0,0)] (Tr T0 = 0, T0 = T0^T),
the same object as in bcc_kernel_path_decomposition.py /
t0_bias_provenance_audit.py.

DEFINITIONS (exact, as preregistered):
- Bulk reference:  r_bulk := per-cell T0 weight of the flat band
      = (1/N) Tr(P_torus . T0_block-diag)
      = mean over k of Tr(P_flat(k) T0),
  P_flat(k) = rank-6 projector onto the 6 eigenvalues at -3 of the 20x20
  Bloch H(k). Computed on a 3D k-grid ladder (trapezoid = exact for the
  exponentially convergent smooth integrand; digits from ladder stability).
- Slab, layer-resolved:  r(i) := mean over the (ky,kz) grid of
      Tr( P_open(ky,kz) restricted to the 20-dim block of layer i . T0 ),
  where P_open(ky,kz) = flat-band projector (|E+3| < 1e-7) of the open
  20W x 20W block-tridiagonal slab Hamiltonian. NORMALIZATION: one BC cell
  per layer per (ky,kz) mode, so r(i) -> r_bulk for deep layers with the
  SAME per-cell normalization as the torus definition (no extra factors).
  This is verified explicitly (deep-layer sentinel).
- Face record deviation:  Delta_T0 := sum_{i=0}^{W/2-1} [ r(i) - r_bulk ]
  (half-slab, i.e. per single wall; exponential localization verified by
  the printed layer profile).

PREREGISTERED TASKS:
P1 (sentinel gate): identical pipeline with weight Wmat = I20 instead of T0.
   The documented face value 1+S1 = 0.002578069365 must be reproduced to
   >= 10 digits, W-independent across slab widths W = 8, 12, 16
   (documented in bcc_slab_rod_lemmas_BC_results.txt). With the per-cell
   normalization above the identities are:
       r_I(0) - 5           = 1 + S1        (documented face value)
       sum_{i>=1}[r_I(i)-6] = -(1 + S1)     (equivalent layer-summed form)
       sum_{i>=0}[r_I(i)-6] = -1 exactly    (one killed CLS per wall)
   Gate = the first line (>= 10 digits vs 0.002578069365); the other two are
   reported as pipeline identities. Pipeline invalid if the gate fails --
   fix pipeline, never the definition.
P2: r_bulk on a k-grid ladder (N_k = 24, 32, 48); stable digits reported.
   Method statement: float64 batched eigh; the integrand is analytic in k
   (flat band isolated), so the trapezoid rule converges exponentially and
   the achievable precision is capped by float64 at ~1e-12 -- 20 digits are
   NOT reachable with this pipeline; the honest stable-digit count is
   reported instead (disclosed limitation, NEGATIVE-as-is). Cross-checks:
   (i) identity r_bulk = -18 - 6*Tr(P_bulk(-x) T_x) (flat eigenvalue -3,
   rank 6, axial symmetry); (ii) deep slab layer r(W/2..) vs r_bulk.
   Candidate exact value comparison (report only, no forcing):
   36/5 * (6/20) = 1.08... times ... = 2.16 (from Tr(PT0P)=36/5 rank-6
   bearing projector, t0_bias_provenance_audit.py).
P3: Delta_T0 per single wall at W = 8, 12, 16; (ky,kz) grids 32^2 and 48^2;
   width-independence (localization) to >= 10 stable digits.
P4 (verdicts): preregistered targets
       t1 = 0.035999177
       t2 = t1 * 6/5 = 0.0431990124
   compared against v in { |Delta_T0|, |Delta_T0 / r_bulk|,
   |Delta_T0 / (1+S1)| }  -> 6 comparisons total (look-elsewhere: ~6
   comparisons, disclosed). Gate: HIT if |v/t - 1| <= 1e-3, NEAR if
   <= 3e-2, else MISS. Raw values reported regardless -- the number itself
   is the deliverable even at 0 HIT.
P5 (bonus, time permitting): rod (open x,y; periodic z) quadrant version:
   Delta_T0_quadrant = sum over quadrant cells (i<W/2, j<W/2) of
   [r(i,j) - r_bulk]; additivity check vs 2 * (W/2) * Delta_T0_face,
   cross-term = quadrant - 2*(W/2)*face reported.

RULES: float64 numeric (precision cap disclosed); exact integer facts
(Tr T0 = 0, killed-CLS count) checked exactly; NEGATIVE as-is; no candidate
ratios beyond those listed plus raw values; every normalization disclosed.

Output: bcc_t0_record_boundary_deviation_results.txt (same directory).
"""

import io
import importlib.util
import sys
import time

import numpy as np

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE_DIR = ("d:/AI thoery/.agent/scripts/"
            "有趣的拓扑和几何的互洽/角亏格与边界微扰")
REF_PATH = BASE_DIR + "/bcc_slab_rod_lemmas_BC.py"
OUT_PATH = BASE_DIR + "/bcc_t0_record_boundary_deviation_results.txt"

FACE_DOC = 0.002578069365          # documented 1+S1 (P1 sentinel target)
T1 = 0.035999177                   # preregistered target t1
T2 = T1 * 6.0 / 5.0                # preregistered target t2 = 0.0431990124

_LOG = []
T_START = time.time()
TIME_BUDGET = 520.0                # seconds, keep single run < 600s


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


def flush_log():
    try:
        with open(OUT_PATH, "w", encoding="utf-8") as f:
            f.write("\n".join(_LOG) + "\n")
    except Exception as e:
        print(f"WARNING: failed to flush results: {e}", file=sys.stderr)


def stable_digits(a, b):
    """count matching leading characters of the fixed-12-decimal strings."""
    sa, sb = f"{a:.12f}", f"{b:.12f}"
    n = 0
    for c1, c2 in zip(sa, sb):
        if c1 == c2:
            n += 1
        else:
            break
    return max(n - 2, 0)   # strip '0.' prefix


# ---------------------------------------------------------------------------
# Load verified construction (no reinvention)
# ---------------------------------------------------------------------------
_spec = importlib.util.spec_from_file_location("bcc_slab_rod_lemmas_BC", REF_PATH)
ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ref)

T = ref.build_T_matrices()
T0MAT = T[(0, 0, 0)]
I20 = np.eye(20)

log("=" * 88)
log("bcc_t0_record_boundary_deviation : wall-induced deviation of the T0-record")
log("fraction in the BCC flat band (boundary-dressed readout collar)")
log("=" * 88)
log(f"\n[prep] Tr(T0) = {int(round(np.trace(T0MAT)))} (exact integer, expect 0)")
log(f"[prep] T0 symmetric: {np.array_equal(T0MAT, T0MAT.T)}")
log(f"[prep] preregistered: FACE_DOC={FACE_DOC}, t1={T1}, t2={T2:.10f}")
log("[prep] gates: HIT |v/t-1|<=1e-3, NEAR <=3e-2; ~6 comparisons (disclosed)")


# ---------------------------------------------------------------------------
# P2: bulk reference r_bulk (k-grid ladder) + identity cross-check
# ---------------------------------------------------------------------------
log("\n" + "=" * 88)
log("P2: bulk reference r_bulk = mean_k Tr(P_flat(k) T0)  (per-cell)")
log("=" * 88)
log("method: float64 batched eigh (bulk_flat_projector_kernel_fast, reused);")
log("trapezoid on analytic integrand -> exponential convergence; float64 caps")
log("precision at ~1e-12: >=20 digits NOT reachable, stable digits reported.")

bulk_ladder = []
for N_k in (24, 32, 48):
    t1 = time.time()
    P, maxdev = ref.bulk_flat_projector_kernel_fast(T, N_k, [(0, 0, 0), (-1, 0, 0)])
    rb_I = float(np.real(np.trace(P[(0, 0, 0)] @ I20)))
    rb_T0 = float(np.real(np.trace(P[(0, 0, 0)] @ T0MAT)))
    ax = float(np.real(np.trace(P[(-1, 0, 0)] @ T[(1, 0, 0)])))
    ident = -18.0 - 6.0 * ax
    bulk_ladder.append((N_k, rb_I, rb_T0, ax, ident))
    log(f"  N_k={N_k:>3}: r_bulk(I)={rb_I:.12f}  r_bulk(T0)={rb_T0:.12f}  "
        f"maxflatdev={maxdev:.1e}  [{time.time()-t1:.1f}s]")
    log(f"           identity -18-6*Tr(P_bulk(-x)T_x) = {ident:.12f}  "
        f"(diff vs direct = {ident-rb_T0:+.2e})")
    flush_log()

R_BULK_T0 = bulk_ladder[-1][2]
R_BULK_I = bulk_ladder[-1][1]
sd_bulk = stable_digits(bulk_ladder[-1][2], bulk_ladder[-2][2])
log(f"\n  r_bulk(T0) adopted = {R_BULK_T0:.12f}  "
    f"(~{sd_bulk} digits stable between N_k=32 and 48)")
log(f"  r_bulk(I) adopted  = {R_BULK_I:.12f}  (exact value 6: "
    f"diff = {R_BULK_I-6.0:+.2e})")
cand = (36.0 / 5.0) * (6.0 / 20.0)
log(f"  candidate exact value 36/5*(6/20) = {cand} -- report only: "
    f"|r_bulk(T0)| = {abs(R_BULK_T0):.6f}, no match, not forced.")
log(f"  per-state record fraction r_bulk(T0)/6 = {R_BULK_T0/6.0:.12f} (raw, reported)")


# ---------------------------------------------------------------------------
# Slab pipeline: layer-resolved r(i) for BOTH weights in one diagonalization
# ---------------------------------------------------------------------------
def slab_layer_traces(T, W, grid_n):
    """Open in x (W layers), periodic y,z on grid_n^2 (ky,kz) grid.
    Returns (r_layers_I, r_layers_T0, max_flat_dev, killed_per_mode_ok):
    per-layer, per-(ky,kz)-averaged flat-band weights for Wmat=I and Wmat=T0.
    Normalization: divide by grid_n^2 only (one cell per layer per mode) --
    identical to the bulk per-cell normalization."""
    T0b = T[(0, 0, 0)]
    Tx, Txm = T[(1, 0, 0)], T[(-1, 0, 0)]
    Typ, Tym = T[(0, 1, 0)], T[(0, -1, 0)]
    Tzp, Tzm = T[(0, 0, 1)], T[(0, 0, -1)]
    ks = 2 * np.pi * np.arange(grid_n) / grid_n
    n = 20 * W
    acc_I = np.zeros(W)
    acc_T0 = np.zeros(W)
    max_flat_dev = 0.0
    killed_ok = True
    for iy in range(grid_n):
        Hy = np.exp(1j * ks[iy]) * Typ + np.exp(-1j * ks[iy]) * Tym
        for iz in range(grid_n):
            Hd = (T0b + Hy + np.exp(1j * ks[iz]) * Tzp
                  + np.exp(-1j * ks[iz]) * Tzm).astype(complex)
            H = np.zeros((n, n), dtype=complex)
            for L in range(W):
                r0 = L * 20
                H[r0:r0 + 20, r0:r0 + 20] = Hd
                if L + 1 < W:
                    r1 = r0 + 20
                    H[r0:r0 + 20, r1:r1 + 20] = Tx
                    H[r1:r1 + 20, r0:r0 + 20] = Txm
            evals, evecs = np.linalg.eigh(H)
            dev = np.abs(evals + 3.0)
            flat_idx = np.where(dev < 1e-7)[0]
            if flat_idx.size:
                md = float(dev[flat_idx].max())
                if md > max_flat_dev:
                    max_flat_dev = md
            if flat_idx.size != 6 * W - 2:
                killed_ok = False
            V = evecs[:, flat_idx]                      # (20W, nflat)
            Vl = V.reshape(W, 20, -1)                   # (W, 20, nflat)
            acc_I += np.einsum('lam->l', np.abs(Vl) ** 2)
            acc_T0 += np.real(np.einsum('lam,ab,lbm->l',
                                        np.conj(Vl), T0MAT.astype(complex), Vl))
    nm = grid_n * grid_n
    return acc_I / nm, acc_T0 / nm, max_flat_dev, killed_ok


# ---------------------------------------------------------------------------
# P1 + P3: slab ladder
# ---------------------------------------------------------------------------
log("\n" + "=" * 88)
log("P1 (sentinel, Wmat=I) + P3 (Delta_T0) : slab ladder")
log("=" * 88)
log("normalization: r(i) = per-cell per-(ky,kz)-mode average; half-slab sum")
log("Delta := sum_{i<W/2} [r(i) - r_bulk]  (per single wall).")

slab_rows = []   # (W, grid, face_I, sum_tail_I, sum_half_I, delta_T0, r0_T0, maxdev, killed_ok)
for W in (8, 12, 16):
    for grid_n in (32, 48):
        if time.time() - T_START > TIME_BUDGET * 0.55 and grid_n == 48:
            log(f"  [time budget] skipping W={W} grid=48")
            continue
        t1 = time.time()
        rI, rT0, mdev, killed_ok = slab_layer_traces(T, W, grid_n)
        half = W // 2
        face_I = rI[0] - 5.0
        tail_I = float(np.sum(rI[1:half] - 6.0))
        half_I = float(np.sum(rI[:half] - 6.0))
        delta_T0 = float(np.sum(rT0[:half] - R_BULK_T0))
        slab_rows.append((W, grid_n, face_I, tail_I, half_I, delta_T0,
                          rT0[0], mdev, killed_ok))
        log(f"\n  W={W:>2} grid={grid_n}^2  [{time.time()-t1:.1f}s]  "
            f"maxflatdev={mdev:.1e}  nflat==6W-2 every mode: {killed_ok}")
        log(f"    sentinel r_I(0)-5      = {face_I:.12f}  "
            f"(doc {FACE_DOC}, ~{stable_digits(face_I, FACE_DOC)} digits)")
        log(f"    sum_(i>=1)[r_I(i)-6]   = {tail_I:.12f}  "
            f"(identity -(1+S1) = {-FACE_DOC})")
        log(f"    sum_half [r_I(i)-6]    = {half_I:.12f}  (exact -1, killed CLS)")
        log(f"    deep layer r_T0(W/2-1) = {rT0[half-1]:.12f} vs r_bulk "
            f"{R_BULK_T0:.12f} (diff {rT0[half-1]-R_BULK_T0:+.2e})")
        prof = "  ".join(f"{rT0[i]-R_BULK_T0:+.3e}" for i in range(min(half, 6)))
        log(f"    layer profile r_T0(i)-r_bulk (i=0..): {prof}")
        log(f"    Delta_T0 (per wall)    = {delta_T0:.12f}")
        flush_log()

# P1 verdict
log("\n" + "-" * 88)
gate_ok = all(stable_digits(row[2], FACE_DOC) >= 10 for row in slab_rows)
wvals = sorted({row[0] for row in slab_rows})
log(f"P1 SENTINEL GATE: widths tested {wvals}; "
    f"all reproduce {FACE_DOC} to >=10 digits: {'PASS' if gate_ok else 'FAIL'}")
if not gate_ok:
    log("  PIPELINE INVALID -- T0-weighted numbers below are NOT certified.")

# P3 stability
log("\nP3 width/grid stability of Delta_T0:")
deltas = [row[5] for row in slab_rows]
for row in slab_rows:
    log(f"  W={row[0]:>2} grid={row[1]}^2 : Delta_T0 = {row[5]:.12f}")
d_spread = max(deltas) - min(deltas)
DELTA_T0 = deltas[-1]
sd_delta = min(stable_digits(a, DELTA_T0) for a in deltas)
log(f"  spread = {d_spread:.2e}  ->  ~{sd_delta} stable digits; "
    f"adopted Delta_T0 = {DELTA_T0:.12f}")


# ---------------------------------------------------------------------------
# P4: verdicts against preregistered targets
# ---------------------------------------------------------------------------
log("\n" + "=" * 88)
log("P4: verdicts (6 comparisons total, look-elsewhere disclosed)")
log("=" * 88)


def verdict(v, t):
    q = abs(v / t - 1.0)
    if q <= 1e-3:
        return f"HIT  (|v/t-1|={q:.2e})"
    if q <= 3e-2:
        return f"NEAR (|v/t-1|={q:.2e})"
    return f"MISS (|v/t-1|={q:.2e})"


vals = [
    ("|Delta_T0|", abs(DELTA_T0)),
    ("|Delta_T0 / r_bulk|", abs(DELTA_T0 / R_BULK_T0)),
    ("|Delta_T0 / (1+S1)|", abs(DELTA_T0 / FACE_DOC)),
]
log(f"\n  raw: Delta_T0 = {DELTA_T0:.12f}, r_bulk(T0) = {R_BULK_T0:.12f}, "
    f"1+S1 = {FACE_DOC}")
log(f"\n  {'quantity':>22} | {'value':>16} | {'vs t1=' + format(T1, '.9f'):>28} | "
    f"{'vs t2=' + format(T2, '.10f'):>29}")
log("  " + "-" * 102)
n_hit = n_near = 0
for name, v in vals:
    v1, v2 = verdict(v, T1), verdict(v, T2)
    n_hit += v1.startswith('HIT') + v2.startswith('HIT')
    n_near += v1.startswith('NEAR') + v2.startswith('NEAR')
    log(f"  {name:>22} | {v:16.12f} | {v1:>28} | {v2:>29}")
log(f"\n  totals: {n_hit} HIT, {n_near} NEAR out of 6 comparisons.")
log("  raw values stand as the deliverable regardless of verdicts.")
flush_log()


# ---------------------------------------------------------------------------
# P5 (bonus): rod / double-wall quadrant version
# ---------------------------------------------------------------------------
log("\n" + "=" * 88)
log("P5 (bonus): rod (open x,y; periodic z) quadrant Delta_T0 + additivity")
log("=" * 88)


def rod_cell_traces(T, W, grid_n):
    """Open x,y (WxW cross-section), periodic z. Returns (r_I, r_T0) as
    (W,W) arrays of per-cell per-kz-averaged flat-band weights."""
    T0b = T[(0, 0, 0)]
    Txp, Txm = T[(1, 0, 0)], T[(-1, 0, 0)]
    Typ, Tym = T[(0, 1, 0)], T[(0, -1, 0)]
    Tzp, Tzm = T[(0, 0, 1)], T[(0, 0, -1)]
    ncell = W * W
    n = 20 * ncell
    ks = 2 * np.pi * np.arange(grid_n) / grid_n
    accI = np.zeros(ncell)
    accT = np.zeros(ncell)
    for iz in range(grid_n):
        Hd = (T0b + np.exp(1j * ks[iz]) * Tzp
              + np.exp(-1j * ks[iz]) * Tzm).astype(complex)
        H = np.zeros((n, n), dtype=complex)
        for i in range(W):
            for j in range(W):
                c0 = (i * W + j) * 20
                H[c0:c0 + 20, c0:c0 + 20] = Hd
                if i + 1 < W:
                    c1 = ((i + 1) * W + j) * 20
                    H[c0:c0 + 20, c1:c1 + 20] = Txp
                    H[c1:c1 + 20, c0:c0 + 20] = Txm
                if j + 1 < W:
                    c1 = (i * W + j + 1) * 20
                    H[c0:c0 + 20, c1:c1 + 20] = Typ
                    H[c1:c1 + 20, c0:c0 + 20] = Tym
        evals, evecs = np.linalg.eigh(H)
        flat_idx = np.where(np.abs(evals + 3.0) < 1e-7)[0]
        V = evecs[:, flat_idx].reshape(ncell, 20, -1)
        accI += np.einsum('cam->c', np.abs(V) ** 2)
        accT += np.real(np.einsum('cam,ab,cbm->c',
                                  np.conj(V), T0MAT.astype(complex), V))
    return (accI / grid_n).reshape(W, W), (accT / grid_n).reshape(W, W)


rod_rows = []
for W in (8, 10):
    if time.time() - T_START > TIME_BUDGET * 0.85:
        log(f"  [time budget] skipping rod W={W}")
        continue
    t1 = time.time()
    rI2, rT2 = rod_cell_traces(T, W, 24)
    half = W // 2
    quadT = float(np.sum(rT2[:half, :half] - R_BULK_T0))
    quadI = float(np.sum(rI2[:half, :half] - 6.0))
    face_part = 2.0 * half * DELTA_T0
    cross = quadT - face_part
    rod_rows.append((W, quadT, cross, quadI))
    log(f"  rod W={W} grid_kz=24  [{time.time()-t1:.1f}s]")
    log(f"    quadrant Delta_T0            = {quadT:.12f}")
    log(f"    2*(W/2)*Delta_T0_face        = {face_part:.12f}")
    log(f"    cross-term (edge/corner)     = {cross:.12f}")
    log(f"    (Wmat=I quadrant sum         = {quadI:.12f}, raw)")
    flush_log()

if len(rod_rows) >= 2:
    c1_, c2_ = rod_rows[0][2], rod_rows[1][2]
    log(f"\n  cross-term W-independence: W=8 -> {c1_:.10f}, W=10 -> {c2_:.10f}, "
        f"diff = {c2_-c1_:+.2e}  ->  additivity law "
        f"{'HOLDS (cross-term is a stable edge constant)' if abs(c2_-c1_) < 1e-8 else 'shows drift, reported as-is'}")

log(f"\nTotal elapsed: {time.time()-T_START:.1f}s")
log("\n=== DONE ===")
flush_log()
print(f"\n[results written to {OUT_PATH}]")
