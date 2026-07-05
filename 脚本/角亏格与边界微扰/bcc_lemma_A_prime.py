"""
bcc_lemma_A_prime.py

LEMMA A' (corrected bridge lemma).

The naive quotient identity (Lemma A part b) FAILED: A_quot = A_open + M with
M having 908 nonzero positive entries at L=3, concentrated at cut-bond image
positions. But Lemmas B and C pass at machine precision, so the mismatch M
must be invisible to the flat band. Verify directly at L=3:

  1. M = A_quot - A_open  (same construction as bcc_quotient_lemma_A.py).
  2. P = flat-band projector of A_open at lambda = -3 (eigh, |ev+3| < 1e-8).
  3. Report ||P M P||_F, ||M P||_F, ||M||_F, ||P||_F at machine precision.

Sharp question: M P = 0 exactly (strongest: open flat states annihilated by
mismatch terms, so they lift directly to the symmetrized system), or only
P M P = 0 (weaker: no flat-band block-diagonal part)? Either at machine
precision is the exact bridge lemma. If neither vanishes, report honestly.
"""

import io
import itertools
import sys
import time
from collections import defaultdict

import numpy as np

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

OUT_PATH = ("d:/AI thoery/.agent/scripts/"
            "有趣的拓扑和几何的互洽/角亏格与边界微扰/bcc_lemma_A_prime_results.txt")

_LOG_LINES = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG_LINES.append(line)


# ---------------------------------------------------------------------------
# Construction identical to bcc_quotient_lemma_A.py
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


ALL_SUBSETS_INCL_EMPTY = [()]
for r in (1, 2, 3):
    for combo in itertools.combinations((0, 1, 2), r):
        ALL_SUBSETS_INCL_EMPTY.append(combo)
assert len(ALL_SUBSETS_INCL_EMPTY) == 8


def build_open_adjacency(L):
    faces = []
    for i, j, k in itertools.product(range(L), repeat=3):
        for f in bc_faces(i, j, k):
            faces.append(f)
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
    return faces, A


def build_periodic_torus(N):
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

    return faces, face_index, adj, canon_face


def build_A_quot(L, N_factor=2):
    open_faces, A_open = build_open_adjacency(L)
    n_open = len(open_faces)
    N = N_factor * L
    torus_faces, torus_index, torus_adj, canon_face = build_periodic_torus(N)

    open_face_to_torus_idx = [torus_index[canon_face(f)] for f in open_faces]
    image_idx_per_face = []
    for f in open_faces:
        row = []
        for S in ALL_SUBSETS_INCL_EMPTY:
            row.append(torus_index[canon_face(reflect_face_multi(f, S))])
        image_idx_per_face.append(row)

    A_quot = np.zeros((n_open, n_open), dtype=np.int64)
    for i in range(n_open):
        adj_set = torus_adj[open_face_to_torus_idx[i]]
        if not adj_set:
            continue
        for j in range(n_open):
            cnt = sum(1 for tj in image_idx_per_face[j] if tj in adj_set)
            if cnt:
                A_quot[i, j] = cnt
    return open_faces, A_open, A_quot


def main():
    log("=" * 88)
    log("LEMMA A': bridge lemma -- is the quotient mismatch M invisible to the flat band?")
    log("=" * 88)
    t0 = time.time()
    L = 3

    log(f"\n[1] Rebuilding A_open and A_quot at L={L} (identical construction to "
        "bcc_quotient_lemma_A.py)...")
    open_faces, A_open, A_quot = build_A_quot(L)
    n = A_open.shape[0]
    M = A_quot - A_open
    nnz_M = int(np.count_nonzero(M))
    log(f"  n = {n}, nnz(A_open) = {int(np.count_nonzero(A_open))}, "
        f"nnz(M) = {nnz_M}  (expect 908)")
    log(f"  M symmetric: {np.array_equal(M, M.T)}")
    log(f"  M entries range: [{M.min()}, {M.max()}]")

    log(f"\n[2] Flat-band projector P of A_open at lambda = -3 (eigh, tol 1e-8)...")
    evals, evecs = np.linalg.eigh(A_open.astype(float))
    flat_mask = np.abs(evals + 3.0) < 1e-8
    m_flat = int(flat_mask.sum())
    max_dev = float(np.abs(evals[flat_mask] + 3.0).max()) if m_flat else float('nan')
    log(f"  flat-band dimension = {m_flat}  (expected 108)")
    log(f"  max |eigval - (-3)| within band = {max_dev:.3e}")
    V = evecs[:, flat_mask]
    P = V @ V.T

    log(f"\n[3] Norms at machine precision:")
    Mf = M.astype(float)
    MP = Mf @ P
    PMP = P @ MP
    norm_M = float(np.linalg.norm(Mf, 'fro'))
    norm_P = float(np.linalg.norm(P, 'fro'))
    norm_MP = float(np.linalg.norm(MP, 'fro'))
    norm_PMP = float(np.linalg.norm(PMP, 'fro'))
    log(f"  ||M||_F    = {norm_M:.15e}")
    log(f"  ||P||_F    = {norm_P:.15e}   (expect sqrt({m_flat}) = {np.sqrt(m_flat):.15e})")
    log(f"  ||M P||_F  = {norm_MP:.15e}")
    log(f"  ||P M P||_F= {norm_PMP:.15e}")
    log(f"  max |(M P)_ij|   = {float(np.abs(MP).max()):.3e}")
    log(f"  max |(P M P)_ij| = {float(np.abs(PMP).max()):.3e}")

    log(f"\n[4] VERDICT:")
    eps_strong = 1e-10 * max(norm_M, 1.0)
    if norm_MP < eps_strong:
        log("  M P = 0 at machine precision -- STRONG form holds: open flat states are")
        log("  annihilated by the mismatch terms, hence lift directly to the symmetrized")
        log("  system. Exact bridge lemma established (strong form). PASS")
        verdict = "M*P = 0 (strong)"
    elif norm_PMP < eps_strong:
        log("  M P != 0 but P M P = 0 at machine precision -- WEAK form holds: mismatch")
        log("  has no flat-band block-diagonal part. Exact bridge lemma established")
        log("  (weak form). PASS")
        verdict = "P*M*P = 0 only (weak)"
    else:
        log("  NEITHER M P nor P M P vanishes at machine precision -- the exactness")
        log("  mechanism is something else. Honest FAIL of this bridge-lemma form.")
        verdict = "neither (FAIL)"
    log(f"\n  verdict = {verdict}")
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
