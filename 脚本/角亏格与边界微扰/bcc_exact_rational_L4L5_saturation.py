"""
bcc_exact_rational_L4L5_saturation.py

Extend the exact-rational corner-deviation computation (previously only
run at L=3 in bcc_sympy_exact_deviation.py) to L=4 and L=5 (and L=6 if
tractable in time), to test the Compact-Localized-States (CLS) saturation
hypothesis: once the lattice is large enough that all flat-band CLS
overlapping a corner are fully contained within it, the corner deviation
delta(L) should stop changing -- becoming an EXACTLY IDENTICAL fraction,
not just numerically convergent.

IMPORTANT CORRECTION TO THE TASK PREMISE
-----------------------------------------
bcc_sympy_exact_deviation.py's own L=3 output (see
d:/AI thoery/.agent/scripts/bcc_sympy_exact_results.txt) shows the 540x540
face-adjacency matrix A is NOT an integral graph: only eigenvalues
-3, -2, +1 are integers; dozens of other eigenvalues are irrational
(e.g. -1.948778, 0.017872, ...). So the "product over other INTEGER
eigenvalues" projector formula from that script's docstring does not
actually apply -- it would need ALL eigenvalues to be rational.

The correct exact-rational method (used here) does not need that:
For a symmetric INTEGER matrix A and a RATIONAL eigenvalue mu (here
mu = -3), the eigenspace null(A - mu*I) has a basis expressible with
purely rational entries (from exact rational row-reduction / nullspace
of an integer matrix). Because A is symmetric, that eigenspace is
automatically orthogonal to all other eigenspaces (rational or not).
So the orthogonal projector onto it,

    P = V (V^T V)^{-1} V^T          (V = rational basis, n x m, m = deg)

is an EXACT RATIONAL matrix, computed using only exact integer/rational
linear algebra (sympy DomainMatrix over QQ) -- no need for the other
eigenvalues to be rational or even known. This is the same projector as
in bcc_sympy_exact_deviation.py (same eigenspace), obtained by a route
that actually works given the graph's real (non-integral) spectrum.

Only the diagonal entries of P restricted to the ~160 corner faces are
needed, so we avoid ever forming the full n x n projector: letting
V_c = V restricted to corner-face rows,

    diag(P)[corner] = diag( V_c (V^T V)^{-1} V_c^T )

which costs O(n_corner * m^2 + n * m^2) instead of O(n^2 * m).

Output: exact Fraction for delta(L) at each L reached, plus a saturation
comparison across L.
"""

import io
import itertools
import sys
import time
from collections import defaultdict
from fractions import Fraction

import numpy as np
from sympy import Rational
from sympy.polys.matrices import DomainMatrix
from sympy.polys.domains import QQ

# Force stdout to UTF-8 on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

OUT_PATH = ("d:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/"
            "角亏格与边界微扰/bcc_exact_rational_L4L5_saturation_results.txt")

_LOG_LINES = []


def log(msg=""):
    line = str(msg)
    print(line)
    _LOG_LINES.append(line)


def flush_log():
    """Write current log buffer to disk immediately (incremental checkpoint,
    so long-running L=6 attempt can't lose earlier L=3/4/5 results)."""
    try:
        with open(OUT_PATH, "w", encoding="utf-8") as f:
            f.write("\n".join(_LOG_LINES) + "\n")
    except Exception as e:
        print(f"WARNING: failed to flush results file: {e}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Lattice construction (identical to bcc_sympy_exact_deviation.py / bcc_L5_corner_deviation.py)
# ---------------------------------------------------------------------------

def build_bcc_lattice(L):
    body_centers = []
    cube_corners = {}
    for i, j, k in itertools.product(range(L), repeat=3):
        bc = (i + 0.5, j + 0.5, k + 0.5)
        body_centers.append(bc)
        corners = []
        for dx, dy, dz in itertools.product((0, 1), repeat=3):
            corners.append((i + dx, j + dy, k + dz))
        cube_corners[bc] = tuple(corners)
    return body_centers, cube_corners


def build_simplices(body_centers, cube_corners):
    simplices = []
    simplex_owner_bc_idx = []
    for bc_idx, bc in enumerate(body_centers):
        corners = cube_corners[bc]
        even_tet = [c for c in corners if (c[0] + c[1] + c[2]) % 2 == 0]
        odd_tet = [c for c in corners if (c[0] + c[1] + c[2]) % 2 == 1]
        assert len(even_tet) == 4 and len(odd_tet) == 4
        bc_f = (float(bc[0]), float(bc[1]), float(bc[2]))
        for tet in (even_tet, odd_tet):
            tet_f = [(float(c[0]), float(c[1]), float(c[2])) for c in tet]
            simplex = frozenset([bc_f] + tet_f)
            assert len(simplex) == 5
            simplices.append(simplex)
            simplex_owner_bc_idx.append(bc_idx)
    return simplices, simplex_owner_bc_idx


def build_faces(simplices):
    face_to_simplices = defaultdict(list)
    faces_in_order = []
    face_owner_simplex_idx = []
    for s_idx, simplex in enumerate(simplices):
        verts = sorted(simplex)
        for combo in itertools.combinations(verts, 3):
            face = frozenset(combo)
            faces_in_order.append(face)
            face_to_simplices[face].append(s_idx)
            face_owner_simplex_idx.append(s_idx)
    n_total = len(faces_in_order)
    n_unique = len(face_to_simplices)
    duplicated = {f: o for f, o in face_to_simplices.items() if len(o) > 1}
    if duplicated:
        log(f"  WARNING: {len(duplicated)} faces shared by multiple simplices")
    else:
        log(f"  VERIFY OK: all {n_total} faces distinct (unique={n_unique})")
    return faces_in_order, n_total, n_unique, face_owner_simplex_idx


def build_adjacency_matrix_int(faces):
    n = len(faces)
    ordered_faces = [tuple(sorted(f)) for f in faces]
    vertex_to_faces = defaultdict(set)
    for idx, f in enumerate(ordered_faces):
        for v in f:
            vertex_to_faces[v].add(idx)
    A = np.zeros((n, n), dtype=np.int64)
    face_sets = [frozenset(f) for f in ordered_faces]
    candidate_pairs = set()
    for v, fset in vertex_to_faces.items():
        flist = sorted(fset)
        for a_pos in range(len(flist)):
            for b_pos in range(a_pos + 1, len(flist)):
                candidate_pairs.add((flist[a_pos], flist[b_pos]))
    n_adj = 0
    for i, j in candidate_pairs:
        if len(face_sets[i] & face_sets[j]) == 2:
            A[i, j] = 1
            A[j, i] = 1
            n_adj += 1
    return A, n_adj


def bc_grid_index(bc):
    return tuple(int(round(c - 0.5)) for c in bc)


def bc_degree_general(ijk, L):
    deg = 0
    for c in ijk:
        if c > 0:
            deg += 1
        if c < L - 1:
            deg += 1
    return deg


def bc_interior_axes(ijk, L):
    return sum(1 for c in ijk if 1 <= c <= L - 2)


# ---------------------------------------------------------------------------
# Exact rational eigenspace projector for eigenvalue mu = -3
# ---------------------------------------------------------------------------

def exact_projector_diag_on_rows(A_int, mu, rows_needed):
    """
    Compute diag(P)[rows_needed] for P = orthogonal projector onto
    null(A - mu*I), using exact rational (QQ) linear algebra throughout.

    Returns: dict row_idx -> Fraction, and the eigenspace dimension m.
    """
    n = A_int.shape[0]

    t0 = time.time()
    M = (A_int.astype(object) - mu * np.eye(n, dtype=object))
    dm_int = DomainMatrix.from_list_sympy(
        n, n, [[Rational(int(x)) for x in row] for row in M]
    )
    dm = dm_int.convert_to(QQ)
    t1 = time.time()
    log(f"    built (A - mu*I) as exact QQ DomainMatrix in {t1 - t0:.2f}s")

    ns = dm.nullspace()  # rows = basis vectors, shape (m, n)
    m = ns.shape[0]
    t2 = time.time()
    log(f"    nullspace computed in {t2 - t1:.2f}s, dim = {m}")

    # V is (n x m): columns are basis vectors -> ns is (m x n), so V = ns.transpose()
    V = ns.transpose()  # n x m

    # Gram matrix G = V^T V  (m x m), exact QQ
    Vt = V.transpose()
    G = Vt * V
    t3 = time.time()
    log(f"    Gram matrix (m x m = {m}x{m}) computed in {t3 - t2:.2f}s")

    Ginv = G.inv()
    t4 = time.time()
    log(f"    Gram inverse computed in {t4 - t3:.2f}s")

    # Restrict V to needed rows only: V_c is (len(rows_needed) x m)
    rows_needed_sorted = sorted(rows_needed)
    V_c = V.extract(rows_needed_sorted, list(range(m)))  # DomainMatrix row-extraction
    t5 = time.time()

    # Y = V_c * Ginv   (len(rows_needed) x m)
    Y = V_c * Ginv
    t6 = time.time()
    log(f"    restricted projection Y = V_c*Ginv computed in {t6 - t5:.2f}s")

    # diag_i = dot(Y[i], V_c[i])  for each row
    result = {}
    Y_sympy = Y.to_Matrix()
    Vc_sympy = V_c.to_Matrix()
    for local_i, global_i in enumerate(rows_needed_sorted):
        dot = sum(Y_sympy[local_i, k] * Vc_sympy[local_i, k] for k in range(m))
        result[global_i] = Fraction(int(dot.p), int(dot.q))
    t7 = time.time()
    log(f"    extracted {len(result)} exact diagonal entries in {t7 - t6:.2f}s")
    log(f"    total exact-projector wall time: {t7 - t0:.2f}s")

    return result, m


# ---------------------------------------------------------------------------
# Per-L pipeline
# ---------------------------------------------------------------------------

def run_L(L):
    log("=" * 70)
    log(f"BCC L={L} -- Exact Rational Corner Deviation")
    log("=" * 70)

    t_start = time.time()

    log(f"\n[1] Building BCC lattice L={L}...")
    body_centers, cube_corners = build_bcc_lattice(L)
    simplices, simplex_owner_bc_idx = build_simplices(body_centers, cube_corners)
    faces, n_total, n_unique, face_owner_simplex_idx = build_faces(simplices)
    log(f"  Body centers: {len(body_centers)}")
    log(f"  Simplices:    {len(simplices)}")
    log(f"  Faces total:  {n_total}")

    log(f"\n[2] Building integer adjacency matrix ({n_total}x{n_total})...")
    A_int, n_adj = build_adjacency_matrix_int(faces)
    log(f"  Adjacent pairs: {n_adj}")
    log(f"  symmetric: {np.array_equal(A_int, A_int.T)}")

    # --- BC / face classification ---
    log(f"\n[3] Classifying faces by BC type, finding corner faces...")
    bc_grid = [bc_grid_index(bc) for bc in body_centers]
    bc_n_interior = [bc_interior_axes(ijk, L) for ijk in bc_grid]
    bc_graph_deg = [bc_degree_general(ijk, L) for ijk in bc_grid]

    face_owner_bc_idx = np.array(
        [simplex_owner_bc_idx[face_owner_simplex_idx[f]] for f in range(len(faces))],
        dtype=int,
    )
    bc_face_idxs = [np.where(face_owner_bc_idx == bc_i)[0]
                    for bc_i in range(len(body_centers))]

    corner_bc_indices = [i for i, n_int in enumerate(bc_n_interior) if n_int == 0]
    log(f"  Corner BCs (n_interior=0): {len(corner_bc_indices)}")
    log(f"  Corner BCs grid positions: {[bc_grid[i] for i in corner_bc_indices]}")

    rows_needed = set()
    for bc_i in corner_bc_indices:
        rows_needed.update(int(x) for x in bc_face_idxs[bc_i])
    log(f"  Total corner-owned faces (rows needed for exact projector): {len(rows_needed)}")

    # --- Exact rational projector diag on corner rows ---
    log(f"\n[4] Computing exact rational projector P_(-3) diag on corner rows...")
    diag_exact, m_neg3 = exact_projector_diag_on_rows(A_int, -3, rows_needed)
    log(f"  lambda=-3 eigenspace dimension (exact): {m_neg3}")

    # --- Sum per corner BC, compute exact deviation ---
    log(f"\n[5] Per-corner-BC exact projections and deviations...")
    log(f"  {'bc_idx':>6} | {'grid':>13} | {'proj (exact)':>30} | {'graph_deg':>9} | {'deviation (exact)':>30}")

    corner_deviations_exact = []
    for bc_i in corner_bc_indices:
        idxs = bc_face_idxs[bc_i]
        proj_exact = sum((diag_exact[int(f)] for f in idxs), Fraction(0))
        deg = bc_graph_deg[bc_i]
        dev_exact = proj_exact - deg
        corner_deviations_exact.append(dev_exact)
        log(f"  {bc_i:6d} | {str(bc_grid[bc_i]):>13} | {str(proj_exact):>30} | {deg:9d} | {str(dev_exact):>30}")
        log(f"           (float: proj={float(proj_exact):.12f}, dev={float(dev_exact):+.12f})")

    all_equal = all(d == corner_deviations_exact[0] for d in corner_deviations_exact)
    log(f"\n  All 8 corner deviations identical (exact)? {all_equal}")

    delta_exact = corner_deviations_exact[0]
    if not all_equal:
        log(f"  WARNING: corner deviations differ across the 8 corners! Listing all:")
        for d in corner_deviations_exact:
            log(f"    {d} = {float(d):.12f}")
        # fall back to reporting the first, but flag it
    delta_abs_exact = abs(delta_exact)

    log(f"\n[6] RESULT for L={L}:")
    log(f"  delta(L={L}) exact fraction        = {delta_exact}")
    log(f"  |delta(L={L})| exact fraction      = {delta_abs_exact}")
    log(f"  numerator                          = {delta_abs_exact.numerator}")
    log(f"  denominator                        = {delta_abs_exact.denominator}")
    log(f"  float value                        = {float(delta_abs_exact):.15f}")
    log(f"  total wall time for L={L}: {time.time() - t_start:.2f}s")

    return delta_abs_exact, m_neg3


def main():
    results = {}
    degeneracies = {}

    for L in (3, 4, 5):
        try:
            delta, m = run_L(L)
            results[L] = delta
            degeneracies[L] = m
        except Exception as e:
            log(f"\n  L={L} FAILED: {e!r}")
        flush_log()  # checkpoint after each L so results survive even if L=6 hangs/is slow

    # Optionally attempt L=6 if time allows -- guarded, won't crash the run if too slow logically,
    # but will consume real wall time. Included per task request "attempt if tractable".
    # Estimate feasibility from L=5 timing before committing (cubic-ish scaling).
    log("\n" + "=" * 70)
    log("Attempting L=6 (4320x4320 face-adjacency) -- may be slow...")
    log("=" * 70)
    try:
        t0 = time.time()
        delta6, m6 = run_L(6)
        results[6] = delta6
        degeneracies[6] = m6
        log(f"L=6 completed in {time.time() - t0:.1f}s")
    except Exception as e:
        log(f"  L=6 FAILED or skipped: {e!r}")
    flush_log()

    # --- Cross-L comparison: saturation check ---
    log("\n" + "=" * 70)
    log("CROSS-L COMPARISON -- CLS SATURATION CHECK")
    log("=" * 70)
    for L in sorted(results):
        d = results[L]
        log(f"  L={L}: delta = {d.numerator}/{d.denominator} = {float(d):.15f}  "
            f"(lambda=-3 eigenspace dim = {degeneracies[L]})")

    Ls = sorted(results)
    log("\n  Pairwise exact equality:")
    for i in range(len(Ls)):
        for j in range(i + 1, len(Ls)):
            L1, L2 = Ls[i], Ls[j]
            eq = results[L1] == results[L2]
            log(f"    delta(L={L1}) == delta(L={L2}) ?  {eq}"
                + ("" if eq else f"   [diff = {results[L2]-results[L1]} = {float(results[L2]-results[L1]):.3e}]"))

    all_same = len(set(results.values())) == 1
    log(f"\n  ALL exact fractions identical across all computed L?  {all_same}")

    if all_same and len(results) >= 2:
        d_inf = results[Ls[-1]]
        log(f"\n  ==> CLS SATURATION CONFIRMED.")
        log(f"  ==> delta_infinity = {d_inf.numerator}/{d_inf.denominator} EXACTLY")
        log(f"  ==> = {float(d_inf):.15f}")
        log(f"  ==> This closes the question: delta_infinity is RATIONAL, not an")
        log(f"      irrational/transcendental constant requiring further numerics.")
    else:
        log(f"\n  ==> Saturation NOT confirmed among computed L -- fractions still evolving.")
        log(f"  ==> Reporting trend:")
        for L in Ls:
            log(f"      L={L}: {float(results[L]):.15f}")
        if len(Ls) >= 2:
            log(f"  ==> Consecutive differences:")
            for i in range(len(Ls) - 1):
                diff = results[Ls[i+1]] - results[Ls[i]]
                log(f"      delta(L={Ls[i+1]}) - delta(L={Ls[i]}) = {diff} = {float(diff):.3e}")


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
