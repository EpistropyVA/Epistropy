"""
bcc_lemma_A_prime_exact.py

LEMMA A' -- EXACT-ARITHMETIC upgrade of bcc_lemma_A_prime.py.

The mismatch matrix M = A_quot - A_open (integer, 908 nonzero entries at
L=3) was shown to annihilate the open-BC flat band at machine precision
(||M P||_F ~ 2.5e-14). Here we prove it EXACTLY:

  1. V = exact rational basis of null(A_open + 3I) over QQ (sympy
     DomainMatrix nullspace, same code path as
     bcc_exact_rational_L4L5_saturation.py). Dimension must be 108.
  2. Compute M . V in exact rational arithmetic. Verdict: every entry
     exactly 0 (as rationals), or report the largest nonzero and where.

  3. Wall-locality: decompose M = sum over the 7 nontrivial group elements
     g_S of B_S, where B_S[i,j] = A_torus(face_i, g_S . face_j) (the same
     per-element contributions that built A_quot; the identity term equals
     A_open exactly, verified). Check each B_S . V = 0 exactly on its own,
     and report each B_S's support (nnz, rows touched, owning-BC wall
     strata) -- this is the wall-local cancellation structure a general-L
     induction proof needs.
"""

import io
import itertools
import sys
import time
from collections import defaultdict

import numpy as np
from sympy import Rational
from sympy.polys.matrices import DomainMatrix
from sympy.polys.domains import QQ, ZZ

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

OUT_PATH = ("d:/AI thoery/.agent/scripts/"
            "有趣的拓扑和几何的互洽/角亏格与边界微扰/bcc_lemma_A_prime_exact_results.txt")

_LOG_LINES = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG_LINES.append(line)


# ---------------------------------------------------------------------------
# Construction identical to bcc_quotient_lemma_A.py / bcc_lemma_A_prime.py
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


def reflect_vertex_axis(v, axis):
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


def reflect_vertex_multi(v, axes_set):
    for ax in axes_set:
        v = reflect_vertex_axis(v, ax)
    return v


def reflect_face_multi(face, axes_set):
    return frozenset(reflect_vertex_multi(v, axes_set) for v in face)


NONTRIVIAL_SUBSETS = []
for r in (1, 2, 3):
    for combo in itertools.combinations((0, 1, 2), r):
        NONTRIVIAL_SUBSETS.append(combo)
assert len(NONTRIVIAL_SUBSETS) == 7


def build_open(L):
    faces = []
    owner_bc = []
    for i, j, k in itertools.product(range(L), repeat=3):
        for f in bc_faces(i, j, k):
            faces.append(f)
            owner_bc.append((i, j, k))
    n = len(faces)
    vertex_to_faces = defaultdict(list)
    for idx, f in enumerate(faces):
        for v in f:
            vertex_to_faces[v].append(idx)
    A = np.zeros((n, n), dtype=np.int64)
    candidate_pairs = set()
    for v, flist in vertex_to_faces.items():
        for a in range(len(flist)):
            for b in range(a + 1, len(flist)):
                candidate_pairs.add((flist[a], flist[b]))
    for a, b in candidate_pairs:
        if len(faces[a] & faces[b]) == 2:
            A[a, b] = 1
            A[b, a] = 1
    return faces, owner_bc, A


def build_torus(N):
    def canon_vertex(v):
        if v[0] == 'bc':
            _, i, j, k = v
            return ('bc', i % N, j % N, k % N)
        else:
            _, x, y, z = v
            return ('c', x % N, y % N, z % N)

    def canon_face(f):
        return frozenset(canon_vertex(v) for v in f)

    faces = []
    face_index = {}
    for i, j, k in itertools.product(range(N), repeat=3):
        for f in bc_faces(i, j, k):
            cf = canon_face(f)
            if cf not in face_index:
                face_index[cf] = len(faces)
                faces.append(cf)
    assert len(faces) == 20 * N ** 3

    vertex_to_faces = defaultdict(list)
    for idx, f in enumerate(faces):
        for v in f:
            vertex_to_faces[v].append(idx)
    adj = defaultdict(set)
    candidate_pairs = set()
    for v, flist in vertex_to_faces.items():
        for a in range(len(flist)):
            for b in range(a + 1, len(flist)):
                candidate_pairs.add((flist[a], flist[b]))
    for a, b in candidate_pairs:
        if len(faces[a] & faces[b]) == 2:
            adj[a].add(b)
            adj[b].add(a)
    return face_index, adj, canon_face


def wall_stratum(bc, L):
    """Number of axes on which the owning BC sits at a wall (0 or L-1):
    0=bulk, 1=face-wall, 2=edge, 3=corner."""
    return sum(1 for c in bc if c == 0 or c == L - 1)


def main():
    log("=" * 88)
    log("LEMMA A' EXACT: rational-arithmetic proof that M annihilates the flat band, L=3")
    log("=" * 88)
    t0 = time.time()
    L = 3
    N = 2 * L

    log(f"\n[1] Building A_open (L={L}) and per-group-element torus contributions B_S...")
    open_faces, owner_bc, A_open = build_open(L)
    n = A_open.shape[0]
    torus_index, torus_adj, canon_face = build_torus(N)

    open_tidx = [torus_index[canon_face(f)] for f in open_faces]

    # identity-element contribution: A_torus(face_i, face_j) restricted to box
    B_id = np.zeros((n, n), dtype=np.int64)
    for i in range(n):
        adj_set = torus_adj[open_tidx[i]]
        for j in range(n):
            if open_tidx[j] in adj_set:
                B_id[i, j] = 1
    id_matches_open = np.array_equal(B_id, A_open)
    log(f"  identity-element torus term == A_open exactly?  {id_matches_open}")
    assert id_matches_open, "identity term differs from A_open -- torus too small"

    B = {}
    for S in NONTRIVIAL_SUBSETS:
        BS = np.zeros((n, n), dtype=np.int64)
        img_tidx = [torus_index[canon_face(reflect_face_multi(f, S))] for f in open_faces]
        for i in range(n):
            adj_set = torus_adj[open_tidx[i]]
            for j in range(n):
                if img_tidx[j] in adj_set:
                    BS[i, j] = 1
        B[S] = BS

    M = sum(B.values())
    nnz_M = int(np.count_nonzero(M))
    log(f"  M = sum of 7 nontrivial B_S: nnz(M) = {nnz_M} (expect 908), "
        f"range [{M.min()},{M.max()}]")

    log(f"\n[2] Exact QQ nullspace of (A_open + 3I)  [flat band]...")
    t1 = time.time()
    Mat = (A_open.astype(object) + 3 * np.eye(n, dtype=object))
    dm = DomainMatrix.from_list_sympy(
        n, n, [[Rational(int(x)) for x in row] for row in Mat]
    ).convert_to(QQ)
    ns = dm.nullspace()  # rows = basis vectors (m x n)
    m_flat = ns.shape[0]
    log(f"  nullspace dim = {m_flat} (expect 108), computed in {time.time()-t1:.1f}s")
    V = ns.transpose()  # n x m, exact QQ

    log(f"\n[3] Exact product M . V over QQ...")
    t2 = time.time()
    M_dm = DomainMatrix.from_list_sympy(
        n, n, [[Rational(int(x)) for x in row] for row in M]
    ).convert_to(QQ)
    MV = M_dm * V
    is_zero = MV.is_zero_matrix
    log(f"  M.V computed in {time.time()-t2:.1f}s")
    log(f"  M.V == 0 EXACTLY (every entry a rational zero)?  {is_zero}")

    if not is_zero:
        MV_s = MV.to_Matrix()
        worst = (0, 0, Rational(0))
        for i in range(n):
            for jj in range(m_flat):
                val = MV_s[i, jj]
                if val != 0 and abs(val) > abs(worst[2]):
                    worst = (i, jj, val)
        log(f"  LARGEST nonzero entry: MV[{worst[0]},{worst[1]}] = {worst[2]} "
            f"(row owner BC = {owner_bc[worst[0]]})")

    log(f"\n[4] Wall-locality: per-group-element exact check B_S . V = 0 and support")
    log(f"  {'S':>10} | {'nnz':>5} | {'rows touched':>12} | "
        f"{'row strata (wall-count histogram)':>34} | B_S.V==0 exactly")
    all_local_zero = True
    for S in NONTRIVIAL_SUBSETS:
        BS = B[S]
        nnz = int(np.count_nonzero(BS))
        rows = np.unique(np.nonzero(BS)[0])
        strata = defaultdict(int)
        for r in rows:
            strata[wall_stratum(owner_bc[r], L)] += 1
        strata_str = ", ".join(f"w{k}:{v}" for k, v in sorted(strata.items()))
        BS_dm = DomainMatrix.from_list_sympy(
            n, n, [[Rational(int(x)) for x in row] for row in BS]
        ).convert_to(QQ)
        BSV = BS_dm * V
        z = BSV.is_zero_matrix
        if not z:
            all_local_zero = False
        log(f"  {str(S):>10} | {nnz:>5} | {len(rows):>12} | {strata_str:>34} | {z}")

    log(f"\n[5] VERDICT:")
    if is_zero:
        log("  M . V = 0 EXACTLY over QQ -- Lemma A' is EXACT at L=3: the mismatch")
        log("  operator annihilates the flat band identically in integer/rational")
        log("  arithmetic. The image formula's exactness is proven arithmetic, not")
        log("  numerics. PASS")
    else:
        log("  M . V != 0 exactly -- machine-precision result was an artifact. FAIL")
    if all_local_zero:
        log("  WALL-LOCALITY: every per-group-element contribution B_S annihilates V")
        log("  separately (B_S . V = 0 exactly for each of the 7 nontrivial S). The")
        log("  cancellation is wall-local, as a general-L induction proof requires.")
    else:
        log("  WALL-LOCALITY: some individual B_S do NOT annihilate V alone -- only")
        log("  the total sum cancels; the mechanism is cross-wall, not wall-local.")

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
