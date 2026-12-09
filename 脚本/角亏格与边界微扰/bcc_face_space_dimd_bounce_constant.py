"""
bcc_face_space_dimd_bounce_constant.py

Generalize the d=3 "body-center face space" construction in
bcc_image_method_test.py to general dimension d, and measure the
bounce constant c(d) defined by T_a T_a^T T_a = c * T_a (exact integer
check), where T_a is the face-adjacency block between the reference
unit cell (0,...,0) and its neighbor at displacement a = +/- e_axis.

Construction (same rule as d=3, read verbatim from
bcc_image_method_test.py::enumerate_simplex_faces / bc_faces /
adjacency_block):
  - unit cell (i_1,...,i_d) has 2^d corners (i_1+dx_1,...,i_d+dx_d),
    dx_k in {0,1}
  - split the 2^d corners into two groups of 2^(d-1) by parity of
    sum(coords) mod 2
  - body-center bc = ('bc', i_1,...,i_d)
  - each group: {bc} union that group's 2^(d-1) corners
    = 2^(d-1)+1 points; take ALL C(2^(d-1)+1, 3) triangles as faces
  - total faces per cell = 2 * C(2^(d-1)+1, 3)
  - adjacency between a face in cell A and a face in cell B:
    they are adjacent iff they share EXACTLY 2 vertices (frozenset
    intersection size == 2) -- this rule is kept verbatim, unchanged
    with d, per task instructions.
  - T_a := adjacency block (faces of cell 0) x (faces of cell at
    displacement a), a ranging over the 2d unit-axis displacements
    +/- e_1 .. +/- e_d.

Step 0 (entry ticket): rebuild d=3 with this general-d code and check
it reproduces EXACTLY (elementwise, integer-exact) the T matrices
built by the original bcc_image_method_test.py functions
(enumerate_simplex_faces / bc_faces / adjacency_block / DISPS).
If this fails, stop and report -- do not proceed to other d.

Step 1: for each d in {2,3,4,5} (5 only if it finishes), build T_a for
a = +e_1 (WLOG by symmetry; other axes checked to agree at d=3),
compute:
  - number of faces per cell
  - rank(T_a)      (via SVD, tolerance-based on float, flagged as such)
  - nonzero singular values of T_a (float, rounded, count + distinct
    values)
  - row-sum / column-sum value sets of T_a (exact integers)
  - whether T_a @ T_a.T @ T_a == c * T_a for some integer c, checked
    EXACTLY over int64 arrays (not "close to"). If yes report c. If
    no, report what it actually is (difference structure, e.g. is it
    a sum of a few distinct matrices, does c vary by row, etc.)

Only construction + measurement is done here. No claims about what
c(d) "means" relative to lattice dimension / axis count / any other
framework quantity -- that is out of scope for this script.

Results written to bcc_face_space_dimd_bounce_constant_results.txt
(same directory, does NOT overwrite any existing file with that name
prior to this script's own runs).
"""

import io
import itertools
import sys
import time

import numpy as np

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

OUT_PATH = ("d:/AI thoery/.agent/scripts/"
            "有趣的拓扑和几何的互洽/角亏格与边界微扰/"
            "bcc_face_space_dimd_bounce_constant_results.txt")

_LOG_LINES = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG_LINES.append(line)


# ---------------------------------------------------------------------------
# General-d local face basis construction (verbatim rule generalization)
# ---------------------------------------------------------------------------

def enumerate_simplex_faces_d(d, coord):
    """2*C(2^(d-1)+1, 3) canonical faces of the BC at grid point `coord`
    (a length-d integer tuple), unbounded integer grid."""
    bc_v = ('bc',) + tuple(coord)
    corners = []
    for delta in itertools.product((0, 1), repeat=d):
        ocoord = tuple(c + dd for c, dd in zip(coord, delta))
        parity = sum(ocoord) % 2
        corners.append((parity, ('c',) + ocoord))
    even = [v for p, v in corners if p == 0]
    odd = [v for p, v in corners if p == 1]
    half = 2 ** (d - 1)
    assert len(even) == half and len(odd) == half, (len(even), len(odd), half)
    faces = []
    for tet in (even, odd):
        simplex = [bc_v] + tet
        for combo in itertools.combinations(simplex, 3):
            faces.append(frozenset(combo))
    from math import comb
    expected = 2 * comb(half + 1, 3)
    assert len(faces) == expected, (len(faces), expected)
    return faces


def translate_vertex_d(v, shift):
    if v[0] == 'bc':
        coord = v[1:]
        newcoord = tuple(c + s for c, s in zip(coord, shift))
        return ('bc',) + newcoord
    else:
        coord = v[1:]
        newcoord = tuple(c + s for c, s in zip(coord, shift))
        return ('c',) + newcoord


def translate_face_d(face, shift):
    return frozenset(translate_vertex_d(v, shift) for v in face)


def bc_faces_d(d, ref_faces, coord):
    return [translate_face_d(f, coord) for f in ref_faces]


def adjacency_block_d(faces_a, faces_b):
    n, m = len(faces_a), len(faces_b)
    M = np.zeros((n, m), dtype=np.int64)
    for a in range(n):
        fa = faces_a[a]
        for b in range(m):
            if len(fa & faces_b[b]) == 2:
                M[a, b] = 1
    return M


def axis_displacements(d):
    disps = []
    for axis in range(d):
        plus = [0] * d
        plus[axis] = 1
        minus = [0] * d
        minus[axis] = -1
        disps.append(tuple(plus))
        disps.append(tuple(minus))
    return disps


def build_T_a(d, axis=0, sign=1):
    zero = tuple([0] * d)
    ref_faces = enumerate_simplex_faces_d(d, zero)
    faces0 = bc_faces_d(d, ref_faces, zero)
    shift = [0] * d
    shift[axis] = sign
    facesA = bc_faces_d(d, ref_faces, tuple(shift))
    return adjacency_block_d(faces0, facesA), ref_faces


# ---------------------------------------------------------------------------
# Step 0: verbatim reproduction check against bcc_image_method_test.py
# ---------------------------------------------------------------------------

def original_d3_T_matrices():
    """Re-derive the ORIGINAL script's construction inline (not imported --
    the original file is not to be modified or executed as a module import
    side effect risk; logic copied verbatim for a byte-for-byte comparison,
    per the task's read-only constraint on that file)."""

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

    DISPS = [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    faces0 = bc_faces(0, 0, 0)
    T = {}
    for R in DISPS:
        facesR = bc_faces(*R)
        T[R] = adjacency_block(faces0, facesR)
    return T


def step0_check():
    log("=" * 78)
    log("[Step 0] Entry ticket: reproduce d=3 exactly with the general-d code")
    log("=" * 78)
    T_orig = original_d3_T_matrices()

    zero3 = (0, 0, 0)
    ref_faces3 = enumerate_simplex_faces_d(3, zero3)
    log(f"  general-d code: len(REF_FACES) for d=3 = {len(ref_faces3)} (expect 20)")

    faces0_gen = bc_faces_d(3, ref_faces3, zero3)

    all_ok = True
    DISPS = [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    for R in DISPS:
        facesR_gen = bc_faces_d(3, ref_faces3, R)
        T_gen = adjacency_block_d(faces0_gen, facesR_gen)
        T_o = T_orig[R].astype(np.int64)
        identical = np.array_equal(T_gen, T_o)
        log(f"  R={R}: general-d T elementwise == original T ? {identical}   "
            f"(shape {T_gen.shape}, nnz gen={int(T_gen.sum())}, nnz orig={int(T_o.sum())})")
        all_ok = all_ok and identical

    log(f"\n  ==> d=3 FULL REPRODUCTION (all 7 T(R) blocks, elementwise int-exact): {all_ok}")
    return all_ok


# ---------------------------------------------------------------------------
# Step 1: measurements per d
# ---------------------------------------------------------------------------

def check_bounce_constant(T):
    """T @ T.T @ T ?= c * T exactly (integer). Returns (is_scalar, c_or_None,
    diagnostic dict)."""
    T = T.astype(np.int64)
    TTT = T @ T.T @ T   # int64 matmul; entries stay exact as long as they
                         # don't overflow int64 (they will not, at these sizes)
    nz = np.nonzero(T)
    diag = {}
    if len(nz[0]) == 0:
        return True, 0, {"note": "T is the zero matrix"}
    # candidate c from first nonzero entry
    i0, j0 = nz[0][0], nz[1][0]
    if TTT[i0, j0] % T[i0, j0] != 0:
        # not even an integer ratio at this entry
        ratios_ok = False
        c_candidate = None
    else:
        c_candidate = int(TTT[i0, j0] // T[i0, j0])
        ratios_ok = True

    if ratios_ok:
        pred = c_candidate * T
        is_scalar = np.array_equal(TTT, pred)
    else:
        is_scalar = False

    if not is_scalar:
        # diagnostics: where TTT is nonzero but T is zero (extra support),
        # and the set of TTT[i,j]/T[i,j] ratios at T's nonzero positions
        extra_support = np.count_nonzero((T == 0) & (TTT != 0))
        ratio_vals = set()
        for i, j in zip(*nz):
            if T[i, j] != 0:
                if TTT[i, j] % T[i, j] == 0:
                    ratio_vals.add(int(TTT[i, j] // T[i, j]))
                else:
                    ratio_vals.add(f"{TTT[i,j]}/{T[i,j]} (non-integer)")
        diag = {
            "extra_support_entries (TTT!=0 where T==0)": int(extra_support),
            "ratio_values_at_T_nonzero_support": sorted(ratio_vals, key=str),
            "TTT_frobenius_sq": int(np.sum(TTT.astype(np.int64) ** 2)),
        }
        return False, c_candidate, diag

    return True, c_candidate, {}


def measure(d, T):
    n = T.shape[0]
    row_sums = sorted(set(int(x) for x in T.sum(axis=1)))
    col_sums = sorted(set(int(x) for x in T.sum(axis=0)))
    rank = int(np.linalg.matrix_rank(T.astype(float)))
    sv = np.linalg.svd(T.astype(float), compute_uv=False)
    tol = max(T.shape) * np.finfo(float).eps * (sv[0] if len(sv) else 1.0)
    nz_sv = sorted([float(round(x, 6)) for x in sv if x > max(tol, 1e-8)], reverse=True)
    distinct_sv = sorted(set(round(x, 4) for x in nz_sv), reverse=True)

    is_scalar, c, diag = check_bounce_constant(T)

    return {
        "d": d,
        "n_faces": n,
        "row_sum_set": row_sums,
        "col_sum_set": col_sums,
        "rank": rank,
        "n_nonzero_sv": len(nz_sv),
        "distinct_nonzero_sv (rounded 4dp)": distinct_sv,
        "TTT_is_scalar_multiple_of_T": is_scalar,
        "c": c,
        "diag": diag,
    }


def main():
    t_start = time.time()
    ok0 = step0_check()
    if not ok0:
        log("\n[ABORT] d=3 reproduction FAILED elementwise -- stopping before")
        log("  proceeding to other dimensions, per task instructions.")
        return

    log("\n" + "=" * 78)
    log("[Step 1] Per-dimension construction + T_a measurements  (a = +e_1)")
    log("=" * 78)

    results = []

    for d in (2, 3, 4, 5):
        log(f"\n--- d = {d} ---")
        t0 = time.time()
        try:
            T, ref_faces = build_T_a(d, axis=0, sign=1)
        except Exception as e:
            log(f"  FAILED to build T_a for d={d}: {e!r}")
            continue
        build_t = time.time() - t0
        log(f"  n_faces (per cell) = {T.shape[0]}  (expect 2*C(2^{d-1}+1,3))")
        log(f"  T_a shape = {T.shape}, build time = {build_t:.2f}s")

        t1 = time.time()
        m = measure(d, T)
        meas_t = time.time() - t1
        log(f"  measurement time (rank+SVD+TTT check) = {meas_t:.2f}s")
        log(f"  rank(T_a) = {m['rank']}")
        log(f"  nonzero singular values (rounded 6dp) = {m['n_nonzero_sv']} of them; "
            f"distinct (4dp) = {m['distinct_nonzero_sv (rounded 4dp)']}")
        log(f"  row-sum set = {m['row_sum_set']}   col-sum set = {m['col_sum_set']}")
        log(f"  T_a T_a^T T_a == c*T_a exactly (int)?  {m['TTT_is_scalar_multiple_of_T']}"
            f"   c = {m['c']}")
        if not m["TTT_is_scalar_multiple_of_T"]:
            log(f"    diagnostic: {m['diag']}")

        m["build_time_s"] = round(build_t, 3)
        m["measure_time_s"] = round(meas_t, 3)
        m["total_time_s"] = round(time.time() - t0, 3)
        results.append(m)

        if time.time() - t0 > 240:
            log(f"  [note] d={d} took {time.time()-t0:.0f}s; stopping the sweep here for d=5+")
            break

    log("\n" + "=" * 78)
    log("[Table] Summary (d, n_faces, rank, distinct nonzero SV, row-sum set, c)")
    log("=" * 78)
    log(f"  {'d':>3} | {'n_faces':>8} | {'rank':>5} | {'distinct SV':>20} | "
        f"{'row-sum set':>12} | {'TTT=c*T':>8} | {'c':>6} | {'build+meas s':>12}")
    for m in results:
        log(f"  {m['d']:>3} | {m['n_faces']:>8} | {m['rank']:>5} | "
            f"{str(m['distinct_nonzero_sv (rounded 4dp)']):>20} | "
            f"{str(m['row_sum_set']):>12} | {str(m['TTT_is_scalar_multiple_of_T']):>8} | "
            f"{str(m['c']):>6} | {m['total_time_s']:>12}")

    log("\n[Reference] d=3 known values (per task): n_faces=20, rank=2, "
        "singular values {3,3}, c=9, row-sum set {0,3}")

    log(f"\n  Total elapsed: {time.time()-t_start:.1f}s")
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
