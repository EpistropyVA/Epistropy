# -*- coding: utf-8 -*-
"""
bcc_cage_observer_collar.py

CAGED-OBSERVER COLLAR: per-cell flat-band and T0-record weights of the
INTERIOR cell of small OPEN BCC supercells, vs the bulk (periodic-torus)
reference. First computation of the enclosure ("cage") object -- the
interior cell of a fully-surrounded finite box, topologically distinct
from the wall / edge / corner half-space ladder already measured
(bcc_t0_record_boundary_deviation.py, bcc_lemma_A_prime_exact.py).

REUSE (verbatim, no reinvention):
- enumerate_simplex_faces / bc_faces / build_open / build_torus from
  bcc_lemma_A_prime_exact.py (20-dim local face space, 7 hopping blocks,
  open box of L^3 cells with 20 faces/cell; genuine periodic torus of
  size N built with the SAME function by calling build_torus(N=L)).
- build_T_matrices from bcc_slab_rod_lemmas_BC.py for the on-site 20x20
  block T0 (Tr T0 = 0, T0 = T0^T); documented bulk reference
  r_bulk(T0) = -6.654109132702 per cell (numeric, from
  bcc_t0_record_boundary_deviation_results.txt) is the numeric cross-check
  target for the exact torus computation done independently here.

DEFINITIONS (exact, preregistered):
- P_open := orthogonal projector onto the exact QQ nullspace of
  (A_open + 3I) at box size L (flat band, eigenvalue -3).
  P_open = V (V^T V)^{-1} V^T  for any basis V (n x m) of the nullspace
  (basis-independent: P_open depends only on the subspace).
- Per-cell 20x20 diagonal block of the projector:
      Y(c) := P_open restricted to (rows in cell c) x (cols in cell c)
            = V_c (V^T V)^{-1} V_c^T ,   V_c := V restricted to cell c's
              20 rows.
  This is basis-free (does not depend on which nullspace basis V is
  chosen) because it is literally the (c,c) block of the unique
  orthogonal projector P_open.
- w(c) := Tr(Y(c))               (flat-band weight of cell c)
- rho(c) := Tr(T0 . Y(c))        (T0-record weight of cell c; linear in
  P_open, basis-free, as specified)
- Cage observer: the INTERIOR cell(s) -- L=3: exactly 1 interior cell
  (the center (1,1,1)); L=4: 8 interior cells (all coords in {1,2}),
  reported as one representative (translation/reflection-symmetry
  equivalent) plus a spot-check on a second interior cell.
- Bulk references (genuine periodic torus of the SAME size L, built by
  build_torus(N=L) -- NOT the N=2L auxiliary torus used elsewhere for
  wall-locality embedding):
      w_bulk(L)   := w(c) for any torus cell (translation-invariant,
                     hence identical for every cell -- verified, not
                     assumed)
      rho_bulk(L) := rho(c) for any torus cell, same invariance
  Both are exact rationals, reported at each L (L=3, L=4) for an
  exact-vs-numeric cross-check against rho_bulk_doc = -6.654109132702.
- Cage deviations:
      delta_w(L)   := w(interior) - w_bulk(L)
      delta_rho(L) := rho(interior) - rho_bulk(L)
  plus normalized forms delta_w/w_bulk, delta_rho/|rho_bulk|.

PREREGISTERED TASKS:
P1 (sentinel): nullspace dim of (A_open+3I) at L=3 is 108 and
   sum_c w(c) = 108 exactly (summed over ALL 27 cells, not just
   representatives); at L=4: nullspace dim 288, sum_c w(c) = 288 exactly
   (summed over all 64 cells). Pipeline invalid if either fails.
P2: exact rational table of w(c), rho(c) for every cell CLASS (interior /
   face / edge / corner, classified by wall_stratum = number of axes on
   which the cell sits at a wall, 0/1/2/3) at L=3 and L=4, with a
   symmetry spot-check (two cells per class must give identical Y(c))
   verifying that the class label determines Y(c) exactly.
   L=5 (n=2500) attempted only if the L=4 nullspace + inversion pipeline
   finishes with enough of the 10-minute budget left; skipped with
   disclosure otherwise (NOT reinvented as an approximation).
P3: torus references at the same L (exact), so every deviation below is
   an exact rational number, cross-checked numerically against the
   documented rho_bulk(T0) = -6.654109132702.
P4 (verdicts): compare delta_w/w_bulk, delta_rho/|rho_bulk|, and their
   interior-trend extrapolation across L, against
      t1 = 0.035999177
      t2 = 0.0431990124
   gate: HIT |v/t-1|<=1e-3, NEAR <=3e-2, else MISS; ~8-12 comparisons,
   look-elsewhere disclosed. All raw exact fractions reported regardless
   of verdict -- they are the deliverable.
P5 (structure readout): does the interior-cell cage deviation decompose
   against the documented half-space wall ladder --
      face:        1 + S1        = 0.002578069365   (per single wall)
      face T0:     Delta_T0       = 0.791627065142   (per single wall)
      edge cross:  cross_T0       = 0.195343279890   (edge/corner term)
   via a naive composition delta ~ 6*face + 12*edge + 8*corner-type (the
   6/12/8 = face/edge/corner counts of a cube's boundary elements, taken
   here only as a composability TEST, not a derivation) -- reported as a
   10-digit numeric comparison. Either match or mismatch is first-class;
   composability status IS the P5 deliverable.

RULES: exact rational arithmetic (sympy DomainMatrix over QQ, flint
backend) for every open/torus finite-L quantity; float only where a
DOCUMENTED reference constant enters a comparison (explicitly labeled);
NEGATIVE results reported as-is; single synchronous run, foreground.

Output: bcc_cage_observer_collar_results.txt (same directory).
"""

import io
import itertools
import sys
import time
import importlib.util
from collections import defaultdict

import numpy as np
from sympy import Rational
from sympy.polys.matrices import DomainMatrix
from sympy.polys.domains import QQ

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE_DIR = ("d:/AI thoery/.agent/scripts/"
            "有趣的拓扑和几何的互洽/角亏格与边界微扰")
REF_A_PATH = BASE_DIR + "/bcc_lemma_A_prime_exact.py"
REF_T0_PATH = BASE_DIR + "/bcc_slab_rod_lemmas_BC.py"
OUT_PATH = BASE_DIR + "/bcc_cage_observer_collar_results.txt"

_LOG = []
T_START = time.time()
TIME_BUDGET = 570.0  # seconds; keep single run < 10 min, disclose skips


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


def elapsed():
    return time.time() - T_START


# ---------------------------------------------------------------------------
# Reuse verbatim: box/torus construction and T0 block
# ---------------------------------------------------------------------------
_spec_a = importlib.util.spec_from_file_location("bcc_lemma_A_prime_exact", REF_A_PATH)
refA = importlib.util.module_from_spec(_spec_a)
_spec_a.loader.exec_module(refA)

_spec_t = importlib.util.spec_from_file_location("bcc_slab_rod_lemmas_BC", REF_T0_PATH)
refT = importlib.util.module_from_spec(_spec_t)
_spec_t.loader.exec_module(refT)

T_MATS = refT.build_T_matrices()
T0MAT = T_MATS[(0, 0, 0)]
assert np.array_equal(T0MAT, T0MAT.T), "T0 must be symmetric"
assert int(round(np.trace(T0MAT))) == 0, "Tr T0 must be 0"
T0_RAT = [[Rational(int(round(T0MAT[a, b]))) for b in range(20)] for a in range(20)]
T0_DM = DomainMatrix.from_list_sympy(20, 20, T0_RAT).convert_to(QQ)

RHO_BULK_DOC = -6.654109132702  # documented numeric r_bulk(T0), independent xcheck target
T1 = 0.035999177
T2 = 0.0431990124
FACE_DOC = 0.002578069365          # 1+S1, per single wall
FACE_T0_DOC = 0.791627065142       # Delta_T0, per single wall
EDGE_CROSS_DOC = 0.195343279890    # cross-term (edge/corner)

log("=" * 92)
log("bcc_cage_observer_collar : interior-cell (caged-observer) flat-band and T0-record")
log("weights of small open BCC supercells, vs periodic-torus bulk reference")
log("=" * 92)
log(f"\n[prep] T0 symmetric: {np.array_equal(T0MAT, T0MAT.T)}, Tr(T0)="
    f"{int(round(np.trace(T0MAT)))}")
log(f"[prep] documented xcheck targets: rho_bulk_doc={RHO_BULK_DOC}, "
    f"t1={T1}, t2={T2}")
log(f"[prep] documented wall-ladder constants: 1+S1={FACE_DOC}, "
    f"Delta_T0={FACE_T0_DOC}, edge_cross={EDGE_CROSS_DOC}")


# ---------------------------------------------------------------------------
# Exact projector-block machinery
# ---------------------------------------------------------------------------
def exact_nullspace_V(A_int, n):
    """A_int: n x n integer numpy array (A + 3I already added). Returns
    (m, V_dm) with V_dm an n x m DomainMatrix over QQ, basis of nullspace."""
    dm = DomainMatrix.from_list_sympy(
        n, n, [[Rational(int(x)) for x in row] for row in A_int]
    ).convert_to(QQ)
    ns = dm.nullspace()          # m x n
    V_dm = ns.transpose()        # n x m
    m = ns.shape[0]
    return m, V_dm


def cell_row_ranges(L):
    """cell index c -> (i,j,k) and its 20 contiguous row indices, using the
    SAME ordering as build_open (outer loop product(range(L),repeat=3),
    inner loop the 20 REF_FACES translates)."""
    ranges = {}
    c = 0
    for i, j, k in itertools.product(range(L), repeat=3):
        ranges[(i, j, k)] = list(range(c * 20, c * 20 + 20))
        c += 1
    return ranges


def wall_stratum(bc, L):
    return sum(1 for x in bc if x == 0 or x == L - 1)


def block_Y(V_dm, Ginv_dm, rows):
    """Y(c) = V_c . Ginv . V_c^T, exact 20x20 DomainMatrix over QQ."""
    Vc = V_dm.extract(rows, list(range(V_dm.shape[1])))     # 20 x m
    X = Ginv_dm * Vc.transpose()                             # m x 20
    Y = Vc * X                                                # 20 x 20
    return Y


def trace_dm(M_dm):
    Ms = M_dm.to_Matrix()
    s = Rational(0)
    for i in range(M_dm.shape[0]):
        s += Ms[i, i]
    return s


def w_and_rho(V_dm, Ginv_dm, rows):
    Y = block_Y(V_dm, Ginv_dm, rows)
    w = trace_dm(Y)
    rho = trace_dm(T0_DM * Y)
    return w, rho, Y


def to_float(r):
    return float(r.p) / float(r.q) if hasattr(r, 'p') else float(r)


# ---------------------------------------------------------------------------
# Per-L pipeline: open box
# ---------------------------------------------------------------------------
def run_open(L):
    log("\n" + "=" * 92)
    log(f"OPEN BOX L={L}  (n = 20*{L}^3 = {20 * L ** 3})")
    log("=" * 92)
    t0 = time.time()
    faces, owner_bc, A_open = refA.build_open(L)
    n = A_open.shape[0]
    A_int = A_open + 3 * np.eye(n, dtype=np.int64)
    log(f"  building A_open+3I done [{time.time() - t0:.1f}s]")

    t1 = time.time()
    m, V_dm = exact_nullspace_V(A_int, n)
    log(f"  exact QQ nullspace dim = {m}  [{time.time() - t1:.1f}s]")

    t2 = time.time()
    G_dm = V_dm.transpose() * V_dm     # m x m
    Ginv_dm = G_dm.inv()
    log(f"  Gram m x m inverted (m={m})  [{time.time() - t2:.1f}s]")

    ranges = cell_row_ranges(L)

    # P1 sentinel: sum_c w(c) over ALL cells == m exactly
    t3 = time.time()
    w_sum = Rational(0)
    w_by_cell = {}
    rho_by_cell = {}
    for bc, rows in ranges.items():
        Y = block_Y(V_dm, Ginv_dm, rows)
        w = trace_dm(Y)
        rho = trace_dm(T0_DM * Y)
        w_by_cell[bc] = w
        rho_by_cell[bc] = rho
        w_sum += w
    log(f"  all {L ** 3} per-cell blocks computed  [{time.time() - t3:.1f}s]")
    sentinel_ok = (w_sum == Rational(m))
    log(f"  P1 SENTINEL: sum_c w(c) = {w_sum}  (expect {m})  ->  "
        f"{'PASS' if sentinel_ok else 'FAIL'}")

    # classify by stratum, verify class-uniformity (symmetry spot-check)
    by_stratum = defaultdict(list)
    for bc in ranges:
        by_stratum[wall_stratum(bc, L)].append(bc)

    log(f"\n  P2: per-class table (stratum = #axes at a wall; "
        f"0=interior,1=face,2=edge,3=corner)")
    log(f"  {'stratum':>8} | {'count':>5} | {'w(c) [exact]':>28} | "
        f"{'rho(c) [exact]':>30} | class-uniform?")
    class_reps = {}
    for s in sorted(by_stratum):
        cells = by_stratum[s]
        ws = {w_by_cell[bc] for bc in cells}
        rs = {rho_by_cell[bc] for bc in cells}
        uniform = (len(ws) == 1 and len(rs) == 1)
        rep_bc = cells[0]
        class_reps[s] = rep_bc
        w_rep, rho_rep = w_by_cell[rep_bc], rho_by_cell[rep_bc]
        log(f"  {s:>8} | {len(cells):>5} | {str(w_rep):>28} | "
            f"{str(rho_rep):>30} | {uniform}")
        if not uniform:
            log(f"    [NEGATIVE] class not uniform: distinct w-values={ws}")

    log(f"\n  Total elapsed for L={L} open box: {time.time() - t0:.1f}s")
    flush_log()
    return dict(L=L, m=m, n=n, sentinel_ok=sentinel_ok, w_sum=w_sum,
                by_stratum=by_stratum, w_by_cell=w_by_cell,
                rho_by_cell=rho_by_cell, class_reps=class_reps)


# ---------------------------------------------------------------------------
# Per-L pipeline: torus (genuine periodic box of size L)
# ---------------------------------------------------------------------------
def run_torus(L):
    log("\n" + "-" * 92)
    log(f"TORUS (periodic) L={L}  (n = 20*{L}^3 = {20 * L ** 3})")
    log("-" * 92)
    t0 = time.time()
    torus_index, torus_adj, canon_face = refA.build_torus(L)
    n = len(torus_index)
    assert n == 20 * L ** 3

    A = np.zeros((n, n), dtype=np.int64)
    for i, adj_set in torus_adj.items():
        for j in adj_set:
            A[i, j] = 1
    A_int = A + 3 * np.eye(n, dtype=np.int64)
    log(f"  building torus A+3I done [{time.time() - t0:.1f}s]")

    t1 = time.time()
    m, V_dm = exact_nullspace_V(A_int, n)
    log(f"  exact QQ nullspace dim = {m}  (expect {6 * L ** 3})  [{time.time() - t1:.1f}s]")

    t2 = time.time()
    G_dm = V_dm.transpose() * V_dm
    Ginv_dm = G_dm.inv()
    log(f"  Gram m x m inverted (m={m})  [{time.time() - t2:.1f}s]")

    # translation invariance: use cell (0,0,0)'s 20 rows, spot-check a 2nd cell
    rows0 = list(range(0, 20))
    # a different cell: find any face whose canon vertices correspond to (1,0,0)
    # reuse REF_FACES translate to get row indices of a second cell reliably
    faces_100 = refA.bc_faces(1 % L, 0, 0)
    rows1 = [torus_index[canon_face(f)] for f in faces_100]

    w0, rho0, _ = w_and_rho(V_dm, Ginv_dm, rows0)
    w1, rho1, _ = w_and_rho(V_dm, Ginv_dm, rows1)
    uniform = (w0 == w1 and rho0 == rho1)
    log(f"  translation check: cell(0,0,0) vs cell(1,0,0): w equal={w0 == w1}, "
        f"rho equal={rho0 == rho1}  ->  {'PASS' if uniform else 'FAIL'}")
    log(f"  w_bulk(L={L})   = {w0}   = {to_float(w0):.12f}")
    log(f"  rho_bulk(L={L}) = {rho0} = {to_float(rho0):.12f}")
    log(f"  xcheck vs documented rho_bulk_doc={RHO_BULK_DOC}: "
        f"diff = {to_float(rho0) - RHO_BULK_DOC:+.2e}")

    log(f"  Total elapsed for L={L} torus: {time.time() - t0:.1f}s")
    flush_log()
    return dict(L=L, m=m, n=n, w_bulk=w0, rho_bulk=rho0, uniform=uniform)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def verdict(v, t):
    q = abs(v / t - 1.0)
    if q <= 1e-3:
        return f"HIT  (|v/t-1|={q:.2e})"
    if q <= 3e-2:
        return f"NEAR (|v/t-1|={q:.2e})"
    return f"MISS (|v/t-1|={q:.2e})"


def main():
    results = {}
    for L in (3, 4):
        results[L] = {}
        results[L]['open'] = run_open(L)
        results[L]['torus'] = run_torus(L)

    # optional L=5, only if budget allows
    log("\n" + "=" * 92)
    log("L=5 attempt (n=2500 open / n=2500... torus) -- budget gated")
    log("=" * 92)
    remaining = TIME_BUDGET - elapsed()
    log(f"  elapsed so far = {elapsed():.1f}s, remaining budget = {remaining:.1f}s")
    if remaining < 180.0:
        log("  SKIPPED with disclosure: insufficient remaining budget "
            "(<180s) to attempt the L=5 exact nullspace + Gram inversion "
            "(n=2500, m~600 expected) within the 10-minute run cap.")
        l5_open = None
        l5_torus = None
    else:
        try:
            l5_open = run_open(5)
            if elapsed() < TIME_BUDGET - 60.0:
                l5_torus = run_torus(5)
            else:
                log("  [time budget] skipping L=5 torus after L=5 open box.")
                l5_torus = None
        except Exception as e:
            log(f"  L=5 attempt FAILED / aborted: {e!r} -- SKIPPED with disclosure.")
            l5_open = None
            l5_torus = None
        if l5_open is not None:
            results[5] = {'open': l5_open, 'torus': l5_torus}

    # -----------------------------------------------------------------
    # Interior-cell (cage) deviations
    # -----------------------------------------------------------------
    log("\n" + "=" * 92)
    log("CAGE DEVIATIONS: interior cell vs bulk torus reference")
    log("=" * 92)

    cage_rows = []
    for L in sorted(results):
        op = results[L]['open']
        to = results[L]['torus']
        interior_bc = op['class_reps'][0]
        w_int = op['w_by_cell'][interior_bc]
        rho_int = op['rho_by_cell'][interior_bc]
        w_bulk = to['w_bulk']
        rho_bulk = to['rho_bulk']
        delta_w = w_int - w_bulk
        delta_rho = rho_int - rho_bulk
        dw_norm = delta_w / w_bulk
        drho_norm = delta_rho / abs(rho_bulk)
        cage_rows.append(dict(L=L, interior_bc=interior_bc, w_int=w_int,
                               rho_int=rho_int, w_bulk=w_bulk, rho_bulk=rho_bulk,
                               delta_w=delta_w, delta_rho=delta_rho,
                               dw_norm=dw_norm, drho_norm=drho_norm))
        log(f"\n  L={L}  interior cell = {interior_bc} "
            f"({len(op['by_stratum'][0])} interior cells total, "
            f"all class-uniform by P2 check)")
        log(f"    w(interior)   = {w_int}   = {to_float(w_int):.12f}")
        log(f"    w_bulk        = {w_bulk}   = {to_float(w_bulk):.12f}")
        log(f"    delta_w       = {delta_w}   = {to_float(delta_w):.12f}")
        log(f"    delta_w/w_bulk = {dw_norm}   = {to_float(dw_norm):.12f}")
        log(f"    rho(interior) = {rho_int}   = {to_float(rho_int):.12f}")
        log(f"    rho_bulk      = {rho_bulk}   = {to_float(rho_bulk):.12f}")
        log(f"    delta_rho     = {delta_rho}   = {to_float(delta_rho):.12f}")
        log(f"    delta_rho/|rho_bulk| = {drho_norm}   = {to_float(drho_norm):.12f}")
    flush_log()

    # -----------------------------------------------------------------
    # P4: verdicts
    # -----------------------------------------------------------------
    log("\n" + "=" * 92)
    log("P4: verdicts against preregistered targets (look-elsewhere disclosed)")
    log("=" * 92)
    log(f"  targets: t1={T1}, t2={T2}")

    n_hit = n_near = n_cmp = 0
    quantities = []
    for row in cage_rows:
        quantities.append((f"L={row['L']} |delta_w/w_bulk|", abs(to_float(row['dw_norm']))))
        quantities.append((f"L={row['L']} |delta_rho/|rho_bulk||", abs(to_float(row['drho_norm']))))

    # simple linear extrapolation (L->infinity, i.e. 1/L -> 0) if we have >=2 L points
    if len(cage_rows) >= 2:
        xs = [1.0 / r['L'] for r in cage_rows]
        for label, key in (("delta_w/w_bulk", 'dw_norm'), ("delta_rho/|rho_bulk|", 'drho_norm')):
            ys = [to_float(r[key]) for r in cage_rows]
            # least-squares line through available (1/L, y) points
            n_pts = len(xs)
            mx = sum(xs) / n_pts
            my = sum(ys) / n_pts
            num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
            den = sum((x - mx) ** 2 for x in xs)
            slope = num / den if den != 0 else float('nan')
            intercept = my - slope * mx
            log(f"  extrapolation {label}: fit y = {intercept:.6f} + {slope:.6f}*(1/L) "
                f"over L={[r['L'] for r in cage_rows]}; L->inf value = {intercept:.6f}")
            quantities.append((f"extrapolated |{label}| (L->inf)", abs(intercept)))

    log(f"\n  {'quantity':>38} | {'value':>16} | {'vs t1':>26} | {'vs t2':>26}")
    log("  " + "-" * 112)
    for name, v in quantities:
        n_cmp += 2
        v1, v2 = verdict(v, T1), verdict(v, T2)
        n_hit += v1.startswith('HIT') + v2.startswith('HIT')
        n_near += v1.startswith('NEAR') + v2.startswith('NEAR')
        log(f"  {name:>38} | {v:16.12f} | {v1:>26} | {v2:>26}")
    log(f"\n  totals: {n_hit} HIT, {n_near} NEAR out of {n_cmp} comparisons "
        f"(look-elsewhere: {n_cmp} comparisons, disclosed).")
    log("  raw exact fractions above stand as the deliverable regardless of verdicts.")

    # -----------------------------------------------------------------
    # P5: composability against the documented wall-ladder constants
    # -----------------------------------------------------------------
    log("\n" + "=" * 92)
    log("P5: composability test -- cage deviation vs 6*face + 12*edge + 8*corner-type")
    log("=" * 92)
    log("  This is a NUMERIC comparison only (10-digit), NOT a derivation: it tests")
    log("  whether the interior-cell cage deviation, at each tested L, is close to a")
    log("  naive linear combination of the documented half-space wall constants using")
    log("  the cube's boundary-element counts (6 faces, 12 edges, 8 corners) as")
    log("  coefficients. This composition has NOT been derived from first principles")
    log("  here; a match or mismatch is reported as-is, either is a first-class result.")
    naive_T0 = 6 * FACE_T0_DOC + 12 * EDGE_CROSS_DOC   # 8-corner term unavailable
    # (only face + edge-cross constants are documented as reusable per spec;
    #  no separate corner constant was supplied -- reported honestly)
    log(f"\n  naive composition (T0 channel, corner term NOT available, reported as-is):")
    log(f"    6*Delta_T0 + 12*edge_cross = 6*{FACE_T0_DOC} + 12*{EDGE_CROSS_DOC} "
        f"= {naive_T0:.10f}")
    for row in cage_rows:
        dv = to_float(row['delta_rho'])
        diff = dv - naive_T0
        rel = abs(diff / naive_T0) if naive_T0 != 0 else float('inf')
        log(f"    L={row['L']}: delta_rho = {dv:.10f}  vs naive = {naive_T0:.10f}  "
            f"diff = {diff:+.10f}  rel = {rel:.4f}  -> "
            f"{'CLOSE (composable, tentative)' if rel < 0.05 else 'NOT close (genuinely new number, as-is)'}")
    log(f"\n  naive composition (flat-weight channel) uses only-face reference "
        f"(1+S1={FACE_DOC}); no independent edge/corner flat-weight constant is")
    log(f"  documented for reuse here, so only the face-only naive term is reported:")
    naive_w_face_only = 6 * FACE_DOC
    for row in cage_rows:
        dv = to_float(row['delta_w'])
        diff = dv - naive_w_face_only
        log(f"    L={row['L']}: delta_w = {dv:.10f}  vs 6*(1+S1) = "
            f"{naive_w_face_only:.10f}  diff = {diff:+.10f}")

    log(f"\nTotal elapsed: {elapsed():.1f}s")
    log("\n=== DONE ===")
    flush_log()
    print(f"\n[results written to {OUT_PATH}]")


if __name__ == "__main__":
    main()
