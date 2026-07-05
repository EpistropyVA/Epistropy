"""
bcc_quotient_lemma_A.py

LEMMA A -- exact integer verification of the "method of images = fixed-point-free
quotient" hypothesis for the BCC open-corner face-adjacency lattice.

Uses EXACTLY the local-face / mirror-permutation construction already
validated in bcc_image_method_test.py / bcc_image_method_highprec.py:
  - vertex tags ('bc', i, j, k) at half-integer physical position (i+.5,...),
    ('c', x, y, z) at integer physical position.
  - reflect_vertex(v, axis): bc coord c -> -1-c ; corner coord c -> -c.
    (mirror plane sits at corner-coordinate 0 / between BC layers -1 and 0,
    i.e. exactly the boundary used to cut open the i,j,k in [0,L-1] octant
    in bcc_exact_rational_L4L5_saturation.py / bcc_L6_corner_deviation.py).
  - 20 local faces per BC = the 20 triangular faces of its two owned
    tetrahedra (10 bc-touching {bc,c,c} + 10 corner-only {c,c,c} per BC,
    5 corner-only unique after accounting the two tets... see enumerate
    below); faces are frozensets of 3 tagged vertices.

Part (a): fixed-point-freeness.
  For every nontrivial element S of Z2^3 (7 elements, S = nonempty subset of
  {x,y,z} axes), and every face in a window of BCs around the mirror
  intersection, check reflect_face_multi(face, S) != face (as a SET/frozenset
  -- this is what "fixed" must mean for a free group action on the face set,
  which is the actual precondition needed for the quotient-graph argument).
  bc-touching faces are argued fixed-point-free analytically (bc always maps
  to a DIFFERENT bc under any nonempty S, and vertex-type tags are preserved,
  so bc can never land on a corner vertex) -- verified computationally too.
  corner-only faces are the nontrivial case (a corner vertex CAN be fixed,
  when its axis-S coordinates are all 0) -- checked exhaustively.

Part (b): exact integer quotient identity.
  Build a periodic BCC face lattice on a torus of size N=2L per axis
  (canonical vertex labels mod N). Build the open-BC (cut) face-adjacency
  for the L^3 octant i,j,k in [0,L-1] directly in the SAME tagged-tuple
  representation (so no basis-alignment ambiguity with the rational-exact
  scripts). Then for every pair of open-lattice faces (rep_i, rep_j),
  compute the symmetrized/quotient prediction
      A_quot[i,j] = sum_{g in Z2^3} A_periodic(rep_i, g . rep_j)
  (g acting on canonical torus vertex labels) and compare EXACTLY
  (integer-by-integer) to the actual A_open[i,j]. Report exact match or the
  precise list of mismatching entries.

Run at L=3 (mandatory) and L=4 (attempted if time allows).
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
            "有趣的拓扑和几何的互洽/角亏格与边界微扰/bcc_quotient_lemma_A_results.txt")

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


def reflect_vertex_axis(v, axis):
    """Single-axis mirror: bc coord c -> -1-c ; corner coord c -> -c."""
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


ALL_NONEMPTY_SUBSETS = []
for r in (1, 2, 3):
    for combo in itertools.combinations((0, 1, 2), r):
        ALL_NONEMPTY_SUBSETS.append(combo)
assert len(ALL_NONEMPTY_SUBSETS) == 7

ALL_SUBSETS_INCL_EMPTY = [()] + ALL_NONEMPTY_SUBSETS
assert len(ALL_SUBSETS_INCL_EMPTY) == 8


# ---------------------------------------------------------------------------
# Part (a): fixed-point-freeness check
# ---------------------------------------------------------------------------

def part_a_fixed_point_freeness(window_radius=2):
    log("=" * 88)
    log("PART (a): fixed-point-freeness of the Z2^3 mirror action on faces")
    log("=" * 88)

    log(f"\nWindow: BC indices i,j,k in [-{window_radius}, {window_radius}] "
        f"({(2*window_radius+1)**3} BCs, {(2*window_radius+1)**3 * 20} faces)")
    log("(fixed faces can only occur near the mirror-plane intersection at "
        "corner-coord=0 on the relevant axes, so this window is generous margin)")

    all_faces = []
    bc_touching_count = 0
    corner_only_count = 0
    rng = range(-window_radius, window_radius + 1)
    for i, j, k in itertools.product(rng, repeat=3):
        for f in bc_faces(i, j, k):
            all_faces.append(f)
            if any(v[0] == 'bc' for v in f):
                bc_touching_count += 1
            else:
                corner_only_count += 1

    log(f"  total faces enumerated: {len(all_faces)} "
        f"(bc-touching={bc_touching_count}, corner-only={corner_only_count})")

    n_fixed_total = 0
    violations = []
    for S in ALL_NONEMPTY_SUBSETS:
        n_fixed_this_S = 0
        for f in all_faces:
            rf = reflect_face_multi(f, S)
            if rf == f:
                n_fixed_this_S += 1
                violations.append((S, f))
        log(f"  S={S}: faces fixed as a set = {n_fixed_this_S}")
        n_fixed_total += n_fixed_this_S

    log(f"\n  TOTAL fixed faces over all 7 nontrivial group elements: {n_fixed_total}")

    # Analytical cross-check: bc-touching faces should NEVER be fixed
    # (bc always maps to a DIFFERENT bc under nonempty S; vertex-type tags
    # preserved so bc can't land on a corner).
    bc_touching_fixed = [v for v in violations if any(vv[0] == 'bc' for vv in v[1])]
    log(f"  Of which bc-touching faces fixed: {len(bc_touching_fixed)} (expect 0)")
    corner_only_fixed = [v for v in violations if v not in bc_touching_fixed]
    log(f"  Of which corner-only faces fixed: {len(corner_only_fixed)} (expect 0)")

    if n_fixed_total == 0:
        log("\n  VERDICT (a): FIXED-POINT-FREE -- confirmed exhaustively in window. PASS")
    else:
        log("\n  VERDICT (a): FIXED POINTS FOUND -- listing up to 20:")
        for S, f in violations[:20]:
            log(f"    S={S}  face={sorted(f)}")
        log("  VERDICT (a): FAIL")

    return n_fixed_total == 0


# ---------------------------------------------------------------------------
# Part (b): exact integer quotient identity
# ---------------------------------------------------------------------------

def build_open_adjacency(L):
    """Cut-open face adjacency for BC octant i,j,k in [0,L-1], tagged-tuple
    representation (same enumerate_simplex_faces/bc_faces basis as the
    image-method scripts). Edges only between faces both present in the box
    (natural hard cut: no edge is added back for a would-be neighbor whose
    owning BC lies outside the box)."""
    faces = []
    face_index = {}
    for i, j, k in itertools.product(range(L), repeat=3):
        for f in bc_faces(i, j, k):
            face_index[f] = len(faces)
            faces.append(f)
    n = len(faces)
    assert n == 20 * L ** 3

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
    """Periodic BCC face lattice on a torus of size N per axis, canonical
    vertex labels mod N. Returns (canon_face_list, index dict, adjacency
    lookup helper via vertex->faces map) so we don't need a dense (20N^3)^2
    matrix (too large for N>=6..8); adjacency is looked up on demand via
    shared-vertex candidate pairs, memoized."""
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
    n = len(faces)
    log(f"    torus N={N}: canonical faces = {n} (expect {20 * N ** 3})")
    assert n == 20 * N ** 3, "canonicalization collided faces unexpectedly -- N too small"

    vertex_to_faces = defaultdict(list)
    for idx, f in enumerate(faces):
        for v in f:
            vertex_to_faces[v].append(idx)

    # Precompute adjacency as a dict-of-sets (sparse), via shared-vertex
    # candidate pairs -- exact same rule as build_open_adjacency.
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


def part_b_quotient_identity(L, N_factor=2):
    log("\n" + "=" * 88)
    log(f"PART (b): exact integer quotient identity at L={L}")
    log("=" * 88)

    t0 = time.time()
    log(f"\n[1] Building open-BC (cut) face adjacency, octant i,j,k in [0,{L-1}]...")
    open_faces, A_open = build_open_adjacency(L)
    n_open = len(open_faces)
    log(f"  n_open = {n_open}, nnz = {int(A_open.sum())}")

    N = N_factor * L
    log(f"\n[2] Building periodic torus face lattice, N={N} per axis "
        f"(={N_factor}*L, per task spec)...")
    torus_faces, torus_index, torus_adj, canon_face = build_periodic_torus(N)
    log(f"  torus faces = {len(torus_faces)}, elapsed so far {time.time()-t0:.1f}s")

    log(f"\n[3] Symmetrizing: A_quot[i,j] = sum over 8 group elements g "
        f"(incl. identity) of A_periodic(canon(face_i), g.canon(face_j))")

    # Map each open-lattice face to its canonical torus index.
    open_face_to_torus_idx = []
    for f in open_faces:
        cf = canon_face(f)
        assert cf in torus_index, "open-lattice face not found in torus -- N too small"
        open_face_to_torus_idx.append(torus_index[cf])

    # For each open face j and each group element S (8 total, incl identity),
    # the image torus-index of face_j under g_S.
    # Precompute: for each open face j, list of 8 torus indices (g.face_j).
    image_idx_per_face = []
    for f in open_faces:
        row = []
        for S in ALL_SUBSETS_INCL_EMPTY:
            gf = reflect_face_multi(f, S)
            cgf = canon_face(gf)
            assert cgf in torus_index, "reflected face not found in torus -- N too small"
            row.append(torus_index[cgf])
        image_idx_per_face.append(row)

    A_quot = np.zeros((n_open, n_open), dtype=np.int64)
    for i in range(n_open):
        ti = open_face_to_torus_idx[i]
        adj_set = torus_adj[ti]
        if not adj_set:
            continue
        for j in range(n_open):
            images_j = image_idx_per_face[j]
            cnt = 0
            for tj in images_j:
                if tj in adj_set:
                    cnt += 1
            if cnt:
                A_quot[i, j] = cnt

    log(f"  A_quot built. elapsed so far {time.time()-t0:.1f}s")

    # ------------------------------------------------------------
    # Exact integer comparison
    # ------------------------------------------------------------
    diff = A_quot - A_open
    n_mismatch = int(np.count_nonzero(diff))
    log(f"\n[4] Exact comparison A_quot vs A_open ({n_open}x{n_open} = {n_open*n_open} entries)")
    log(f"  mismatching entries: {n_mismatch}")

    if n_mismatch == 0:
        log(f"\n  VERDICT (b) at L={L}: EXACT MATCH -- A_quot == A_open, integer-for-integer. PASS")
    else:
        log(f"\n  VERDICT (b) at L={L}: MISMATCH -- {n_mismatch} entries differ. Detail (up to 40):")
        idxs = np.argwhere(diff != 0)
        # classify mismatching rows by the BC's interior-axis stratum (corner/edge/face/bulk)
        def bc_of_face(fidx):
            f = open_faces[fidx]
            # bc vertex(es) -- there should be exactly one bc vertex per face if bc-touching,
            # else the face belongs to whichever BC "owns" it (ambiguous for corner-only faces
            # shared conceptually; use the translate-origin BC recoverable from any vertex parity)
            for v in f:
                if v[0] == 'bc':
                    return v[1:]
            return None

        strat_counts = defaultdict(int)
        shown = 0
        for i, j in idxs:
            bc = bc_of_face(int(i))
            strat_counts[bc] += 1
            if shown < 40:
                log(f"    A_open[{i},{j}]={A_open[i,j]}  A_quot[{i},{j}]={A_quot[i,j]}  "
                    f"(diff={diff[i,j]:+d})  bc(face_i)={bc}")
                shown += 1
        log(f"  mismatch rows grouped by owning-BC grid position (top 15):")
        for bc, cnt in sorted(strat_counts.items(), key=lambda kv: -kv[1])[:15]:
            log(f"    bc={bc}: {cnt} mismatching entries in its rows")

    log(f"\n  total elapsed for L={L}: {time.time()-t0:.1f}s")
    flush_log()
    return n_mismatch == 0


def main():
    log("BCC Lemma A: fixed-point-freeness + exact integer quotient identity")
    log("(formalizing the image-method construction of bcc_image_method_test.py "
        "/ bcc_image_method_highprec.py -- no new conventions introduced)")

    t0 = time.time()

    ok_a = part_a_fixed_point_freeness(window_radius=2)
    flush_log()

    ok_b3 = part_b_quotient_identity(L=3, N_factor=2)
    flush_log()

    ok_b4 = None
    if time.time() - t0 < 400:
        try:
            ok_b4 = part_b_quotient_identity(L=4, N_factor=2)
        except Exception as e:
            log(f"\n  L=4 attempt FAILED/skipped: {e!r}")
    else:
        log("\n[time budget] skipping L=4 (already over budget after L=3)")
    flush_log()

    log("\n" + "=" * 88)
    log("LEMMA A SUMMARY")
    log("=" * 88)
    log(f"  Part (a) fixed-point-freeness: {'PASS' if ok_a else 'FAIL'}")
    log(f"  Part (b) L=3 exact quotient identity: {'PASS' if ok_b3 else 'FAIL'}")
    if ok_b4 is not None:
        log(f"  Part (b) L=4 exact quotient identity: {'PASS' if ok_b4 else 'FAIL'}")
    else:
        log(f"  Part (b) L=4: not attempted / skipped")

    log(f"\n  Total elapsed: {time.time()-t0:.1f}s")
    log("\n=== DONE ===")


if __name__ == "__main__":
    try:
        main()
    finally:
        flush_log()
        print(f"\n[results written to {OUT_PATH}]")
