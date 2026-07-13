"""
bcc_cls_closure_proof.py

Attempt to close the last gap in the single-wall annihilation proof
(bcc_single_wall_general_L_proof.py, Step 5): derive the per-cell edge-sum
vanishing u_a^T V_cell = 0, u_b^T V_cell = 0 (on x=0 and x=L-1 boundary
cells) LOCALLY, from a compact-localized-state (CLS) basis of the flat
band null(A_open + 3I), instead of only verifying it via a full global
nullspace computation at each tested L.

PREREGISTERED PLAN (written before running; results recorded as-is):

  P1 (sentinel). Rebuild L=3 A_open, take the exact QQ nullspace of
     (A_open+3I) (expect dim 108), and directly check u_a^T V_cell = 0,
     u_b^T V_cell = 0 on all 18 boundary cells (x=0 and x=L-1 walls only).
     This must reproduce the Step-5 result of
     bcc_single_wall_general_L_proof.py. Pipeline invalid if it fails.

  P2 (CLS extraction at L=4). For 27 seed classes -- every combination of
     {interior, at-0, at-(L-1)} independently on each of the 3 axes (1
     bulk + 6 face + 12 edge + 8 corner) -- solve the EXACT nullspace of
     (A_open+3I) restricted to a small window (one BC cell; if that yields
     no nonzero compact solution, enlarge once to the window plus every
     BC cell reached by the window's nonzero couplings, then stop -- no
     further enlargement). Collect the nonzero solutions found as
     "prototypes" (each expressed as a small dict of
     (relative BC-cell offset, local face index 0..19) -> exact
     rational coefficient, referenced to the seed cell).

  P3 (span check). For every prototype found, and every candidate seed
     position in range(L)^3, translate the prototype and *directly verify*
     (A_open+3I) . v = 0 exactly for the translated candidate (this is the
     robust check -- it does not assume translation symmetry survives near
     a second boundary; invalid translates are simply rejected). Collect
     all valid translates as columns of a matrix T. Compute rank(T) exactly
     (via t - dim(nullspace(T))) and compare to the full nullspace
     dimension (288 at L=4; 600 at L=5 if budget allows). If rank(T) <
     dim, report the deficit and, as a diagnostic, which of the 27 seed
     classes failed to produce a prototype (the natural first suspects for
     the missing directions) -- first-class NEGATIVE, not papered over.

  P4 (local derivation + closure). For every valid translate vector v
     collected in P3, and for every x=0 / x=L-1 boundary cell v touches,
     verify EXACTLY that u_a^T v|_cell = 0 and u_b^T v|_cell = 0 (the same
     wall-specific index sets as bcc_single_wall_general_L_proof.py). This
     is now a purely LOCAL statement about each finite-support prototype,
     derived directly from the local restriction of (A_open+3I)v=0 on its
     own window -- no global nullspace solve is required to state it, only
     to FIND the prototypes and to check the span. State the induction
     honestly:
       (i)   prototypes are L-independent by construction IF the window
             and its neighbor-row footprint never touch a box boundary
             other than the ones baked into the seed class -- checked by
             the same direct-verification re-derivation at L=4 and (if
             budget allows) L=5, not merely embedding under symmetry.
       (ii)  span at tested L: machine-verified (P3).
       (iii) span for all L: NOT proven by a dimension-count polynomial
             identity here -- marked explicitly as
             [logical step, unverified] unless a clean argument falls out.
     Verdict: THEOREM / THEOREM-modulo-span / BROKEN-at-X, chosen honestly
     from what P1-P4 actually show.

RULES: exact rational arithmetic (sympy Rational / DomainMatrix over QQ)
in every assertion. Numeric only ever used for support bookkeeping
(never for a pass/fail judgment). NEGATIVE results recorded as-is.
Exact nullspace work capped at L<=5 (L=6 is explicitly NOT attempted).
"""

import io
import itertools
import sys
import time
from collections import defaultdict

import numpy as np
from sympy import Rational
from sympy.polys.matrices import DomainMatrix
from sympy.polys.domains import QQ

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

OUT_PATH = ("d:/AI thoery/.agent/scripts/"
            "有趣的拓扑和几何的互洽/角亏格与边界微扰/bcc_cls_closure_proof_results.txt")

_LOG_LINES = []
_T_START = time.time()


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


def elapsed():
    return time.time() - _T_START


# ---------------------------------------------------------------------------
# Construction identical to bcc_single_wall_general_L_proof.py /
# bcc_lemma_A_prime_exact.py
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
REF_LOCAL_INDEX = {f: idx for idx, f in enumerate(REF_FACES)}


def bc_faces(i, j, k):
    return [translate_face(f, (i, j, k)) for f in REF_FACES]


def local_face_idx(face, owner):
    shifted = translate_face(face, tuple(-c for c in owner))
    return REF_LOCAL_INDEX[shifted]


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


def exact_nullspace_dm(F_int, n):
    """Exact QQ nullspace of integer matrix F_int (n x n), as DomainMatrix
    (n x m, columns = basis vectors)."""
    dm_int = DomainMatrix.from_list_sympy(
        n, n, [[Rational(int(x)) for x in row] for row in F_int]
    )
    dm = dm_int.convert_to(QQ)
    ns = dm.nullspace()  # rows = basis vectors (m, n)
    return ns.transpose()  # n x m


def build_rank2_block():
    near_ua_idx = [0, 6, 7]
    near_ub_idx = [10, 16, 17]
    far_ua_idx = [5, 8, 9]
    far_ub_idx = [15, 18, 19]
    return {
        0: (near_ua_idx, near_ub_idx),   # wall label 0 = i==0
        1: (far_ua_idx, far_ub_idx),     # wall label 1 = i==L-1
    }


def owner_local_to_row_map(open_faces, owner_bc):
    d = {}
    for row_idx, (f, ob) in enumerate(zip(open_faces, owner_bc)):
        li = local_face_idx(f, ob)
        d[(ob, li)] = row_idx
    return d


def owner_to_rows_map(owner_bc, n):
    d = defaultdict(list)
    for idx in range(n):
        d[owner_bc[idx]].append(idx)
    return d


# ---------------------------------------------------------------------------
# P1: sentinel -- direct global check of Step 5 at L=3
# ---------------------------------------------------------------------------

def check_local_vanishing_global(open_faces, owner_bc, V_sym, L, wall_blocks,
                                  owner_local_to_row, m_flat):
    boundary_cells = []
    for j, k in itertools.product(range(L), repeat=2):
        boundary_cells.append((0, (0, j, k)))
        if L - 1 != 0:
            boundary_cells.append((1, (L - 1, j, k)))
    all_ok = True
    n_checked = 0
    first_failure = None
    for wall_label, cell in boundary_cells:
        n_checked += 1
        ua_idx, ub_idx = wall_blocks[wall_label]
        for name, idxs in (("u_a", ua_idx), ("u_b", ub_idx)):
            rows = [owner_local_to_row[(cell, li)] for li in idxs]
            for col in range(m_flat):
                s = sum(V_sym[r, col] for r in rows)
                if s != 0:
                    all_ok = False
                    if first_failure is None:
                        first_failure = (cell, name, col, s)
    return all_ok, n_checked, first_failure


def run_P1():
    log("=" * 92)
    log("P1 (SENTINEL): L=3, direct global check of Step 5 "
        "(u_a^T V_cell=0, u_b^T V_cell=0)")
    log("=" * 92)
    L = 3
    t0 = time.time()
    open_faces, owner_bc, A_open = build_open(L)
    n = A_open.shape[0]
    F = A_open.astype(np.int64) + 3 * np.eye(n, dtype=np.int64)
    log(f"[L=3] n = {n}")
    V_dm = exact_nullspace_dm(F, n)
    m_flat = V_dm.shape[1]
    log(f"[L=3] nullspace dim = {m_flat} (expect 108), {time.time()-t0:.1f}s")
    V_sym = V_dm.to_Matrix()
    wall_blocks = build_rank2_block()
    owner_local_to_row = owner_local_to_row_map(open_faces, owner_bc)
    all_ok, n_checked, first_failure = check_local_vanishing_global(
        open_faces, owner_bc, V_sym, L, wall_blocks, owner_local_to_row, m_flat)
    log(f"[L=3] boundary cells checked = {n_checked} (expect 18), "
        f"all vanish exactly? {all_ok}")
    if not all_ok:
        log(f"[L=3] FIRST FAILURE: {first_failure}")
    p1_pass = (m_flat == 108) and all_ok and (n_checked == 18)
    log(f"\nP1 VERDICT: dim==108? {m_flat==108}  cells==18? {n_checked==18}  "
        f"all_vanish? {all_ok}  => P1 {'PASS' if p1_pass else 'FAIL -- PIPELINE INVALID'}")
    log(f"[L=3] elapsed {time.time()-t0:.1f}s")
    flush_log()
    return p1_pass


# ---------------------------------------------------------------------------
# P2: CLS extraction via small-window nullspace
# ---------------------------------------------------------------------------

def seed_classes(L):
    """27 seed classes: every combination of {0 (at wall 0), 'mid'
    (interior), L-1 (at far wall)} independently per axis. Interior
    representative fixed at 1 (valid since L>=3, and for L=4/5 both give a
    genuine interior cell)."""
    axis_states = [0, 'mid', L - 1]
    classes = {}
    for sx, sy, sz in itertools.product(axis_states, repeat=3):
        i = 1 if sx == 'mid' else sx
        j = 1 if sy == 'mid' else sy
        k = 1 if sz == 'mid' else sz
        nb = sum(1 for s in (sx, sy, sz) if s != 'mid')
        label = f"x{'m' if sx=='mid' else sx}_y{'m' if sy=='mid' else sy}_z{'m' if sz=='mid' else sz}"
        classes[label] = {"seed": (i, j, k), "boundary_count": nb}
    return classes


def extract_prototypes_for_seed(seed_cell, owner_bc, open_faces, F, n,
                                 owner_to_rows, max_enlarge=1):
    """Try window = {seed_cell}; if empty nullspace, enlarge once to
    include every BC cell touched by the window's nonzero F-couplings,
    then stop (per spec: 'enlarge only if empty', single enlargement)."""
    W_cells = {seed_cell}
    diag = {"shells_tried": 0, "final_window_size": None, "nullspace_dim_at_stop": 0}
    for shell in range(max_enlarge + 1):
        diag["shells_tried"] = shell + 1
        W_rows = sorted(idx for c in W_cells for idx in owner_to_rows.get(c, []))
        if not W_rows:
            break
        R = set(W_rows)
        for w in W_rows:
            nz = np.nonzero(F[:, w])[0]
            R.update(nz.tolist())
        R = sorted(R)
        sub = F[np.ix_(R, W_rows)]
        dm = DomainMatrix.from_list_sympy(
            len(R), len(W_rows), [[Rational(int(x)) for x in row] for row in sub]
        ).convert_to(QQ)
        ns = dm.nullspace()
        k = ns.shape[0]
        diag["final_window_size"] = len(W_cells)
        diag["nullspace_dim_at_stop"] = k
        if k > 0:
            ns_mat = ns.to_Matrix()  # k x len(W_rows)
            protos = []
            for r in range(k):
                pattern = {}
                for ci, w in enumerate(W_rows):
                    val = ns_mat[r, ci]
                    if val != 0:
                        cell = owner_bc[w]
                        rel = tuple(cell[a] - seed_cell[a] for a in range(3))
                        li = local_face_idx(open_faces[w], cell)
                        pattern[(rel, li)] = val
                if pattern:
                    protos.append(pattern)
            return protos, diag
        # enlarge
        new_cells = {owner_bc[r] for r in R} - W_cells
        if not new_cells:
            break
        W_cells |= new_cells
    return [], diag


def dedup_prototypes(protos):
    seen = set()
    out = []
    for p in protos:
        key = frozenset(p.items())
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def run_P2(L):
    log("\n" + "=" * 92)
    log(f"P2: CLS extraction at L={L} -- 27 seed classes, window = 1 cell "
        "(enlarge once if empty)")
    log("=" * 92)
    t0 = time.time()
    open_faces, owner_bc, A_open = build_open(L)
    n = A_open.shape[0]
    F = A_open.astype(np.int64) + 3 * np.eye(n, dtype=np.int64)
    owner_to_rows = owner_to_rows_map(owner_bc, n)
    log(f"[L={L}] n = {n}, built in {time.time()-t0:.1f}s")

    classes = seed_classes(L)
    results = {}
    for label, info in classes.items():
        seed = info["seed"]
        protos, diag = extract_prototypes_for_seed(
            seed, owner_bc, open_faces, F, n, owner_to_rows)
        protos = dedup_prototypes(protos)
        results[label] = {"seed": seed, "boundary_count": info["boundary_count"],
                           "protos": protos, "diag": diag}
        log(f"  [{label:>16}] seed={seed} b.c.={info['boundary_count']} "
            f"window_shells={diag['shells_tried']} "
            f"final_window_size={diag['final_window_size']} "
            f"prototypes_found={len(protos)}")
    n_found = sum(1 for r in results.values() if r["protos"])
    n_empty = 27 - n_found
    log(f"\n[L={L}] classes with >=1 prototype: {n_found} / 27 "
        f"(empty: {n_empty})")
    if n_empty:
        empty_labels = [lab for lab, r in results.items() if not r["protos"]]
        log(f"[L={L}] EMPTY classes (no compact prototype found within window cap): "
            f"{empty_labels}")
    log(f"[L={L}] P2 elapsed {time.time()-t0:.1f}s")
    flush_log()
    return open_faces, owner_bc, A_open, F, n, results


# ---------------------------------------------------------------------------
# P3: span check via direct re-verification of translated candidates
# ---------------------------------------------------------------------------

def verify_translate(pattern, c1, owner_local_to_row, F, L):
    v = {}
    for (rel, li), val in pattern.items():
        cell = tuple(c1[a] + rel[a] for a in range(3))
        if not all(0 <= cell[a] < L for a in range(3)):
            return None
        key = (cell, li)
        if key not in owner_local_to_row:
            return None
        row = owner_local_to_row[key]
        v[row] = v.get(row, Rational(0)) + val
    touched_rows = set()
    for j in v:
        nz = np.nonzero(F[:, j])[0]
        touched_rows.update(nz.tolist())
    for i in touched_rows:
        s = Rational(0)
        for j, val in v.items():
            fij = int(F[i, j])
            if fij != 0:
                s += fij * val
        if s != 0:
            return None
    return v


def run_P3(L, open_faces, owner_bc, F, n, proto_results, m_flat_expected):
    log("\n" + "=" * 92)
    log(f"P3: span check at L={L} -- direct-verify all translates, "
        f"compare rank(T) to nullspace dim {m_flat_expected}")
    log("=" * 92)
    t0 = time.time()
    owner_local_to_row = owner_local_to_row_map(open_faces, owner_bc)

    all_positions = list(itertools.product(range(L), repeat=3))
    columns = []
    col_meta = []
    seen_cols = set()
    for label, r in proto_results.items():
        for pi, pattern in enumerate(r["protos"]):
            n_valid = 0
            for c1 in all_positions:
                v = verify_translate(pattern, c1, owner_local_to_row, F, L)
                if v is not None:
                    key = frozenset(v.items())
                    if key not in seen_cols:
                        seen_cols.add(key)
                        columns.append(v)
                        col_meta.append((label, pi, c1))
                        n_valid += 1
            r.setdefault("n_valid_translates", {})[pi] = n_valid
    t_col = len(columns)
    log(f"[L={L}] total distinct valid translate columns collected: {t_col}")
    log(f"[L={L}] translate collection elapsed {time.time()-t0:.1f}s")
    flush_log()

    if t_col == 0:
        log(f"[L={L}] NO translate columns at all -- rank(T)=0. Deficit = {m_flat_expected}.")
        return 0, columns, col_meta

    t1 = time.time()
    T_rows = [[Rational(0)] * t_col for _ in range(n)]
    for cidx, v in enumerate(columns):
        for row, val in v.items():
            T_rows[row][cidx] = val
    T_dm = DomainMatrix.from_list_sympy(n, t_col, T_rows).convert_to(QQ)
    log(f"[L={L}] T matrix built ({n} x {t_col}) in {time.time()-t1:.1f}s; "
        f"computing exact nullspace of T ...")
    t2 = time.time()
    T_ns = T_dm.nullspace()
    nullity_T = T_ns.shape[0]
    rank_T = t_col - nullity_T
    log(f"[L={L}] rank(T) = {rank_T}  (t_col={t_col}, nullity={nullity_T}), "
        f"computed in {time.time()-t2:.1f}s")
    deficit = m_flat_expected - rank_T
    log(f"[L={L}] full nullspace dim = {m_flat_expected}; deficit = {deficit}")
    if deficit == 0:
        log(f"[L={L}] SPAN CONFIRMED: compact prototypes' translates exactly span "
            f"the full flat-band nullspace.")
    elif deficit > 0:
        log(f"[L={L}] SPAN DEFICIT of {deficit} dimensions (NEGATIVE, reported as-is).")
        empty_labels = [lab for lab, r in proto_results.items() if not r["protos"]]
        log(f"[L={L}]   Diagnostic: seed classes with NO compact prototype found "
            f"(first suspects for the missing directions): {empty_labels}")
    else:
        log(f"[L={L}] rank(T) > expected nullspace dim -- IMPOSSIBLE, pipeline bug "
            f"(rank cannot exceed ambient nullspace dimension). Reported as-is.")
    log(f"[L={L}] P3 total elapsed {time.time()-t0:.1f}s")
    flush_log()
    return rank_T, columns, col_meta


# ---------------------------------------------------------------------------
# P4: local u_a/u_b vanishing on every collected translate + closure writeup
# ---------------------------------------------------------------------------

def run_P4_correct(L, open_faces, owner_bc, columns, col_meta, wall_blocks):
    log("\n" + "=" * 92)
    log(f"P4: local u_a^T v=0 / u_b^T v=0 check on every collected translate at L={L}")
    log("=" * 92)
    t0 = time.time()
    owner_local_to_row = owner_local_to_row_map(open_faces, owner_bc)
    all_ok = True
    n_cell_checks = 0
    n_vectors_touching_wall = 0
    first_failure = None
    for v, meta in zip(columns, col_meta):
        touched_cells = set()
        for row in v:
            cell = owner_bc[row]
            if cell[0] == 0 or cell[0] == L - 1:
                touched_cells.add(cell)
        if touched_cells:
            n_vectors_touching_wall += 1
        for cell in touched_cells:
            wall_label = 0 if cell[0] == 0 else 1
            ua_idx, ub_idx = wall_blocks[wall_label]
            for name, idxs in (("u_a", ua_idx), ("u_b", ub_idx)):
                s = Rational(0)
                for li in idxs:
                    row = owner_local_to_row[(cell, li)]
                    s += v.get(row, Rational(0))
                n_cell_checks += 1
                if s != 0:
                    all_ok = False
                    if first_failure is None:
                        first_failure = (meta, cell, name, s)
    log(f"[L={L}] translate vectors touching a wall cell: {n_vectors_touching_wall} / {len(columns)}")
    log(f"[L={L}] total (vector,cell,u_a/u_b) checks: {n_cell_checks}")
    log(f"[L={L}] all vanish exactly? {all_ok}")
    if not all_ok:
        log(f"[L={L}] FIRST FAILURE: {first_failure}")
    log(f"[L={L}] P4 local-check elapsed {time.time()-t0:.1f}s")
    flush_log()
    return all_ok, n_cell_checks


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    log("=" * 92)
    log("CLS CLOSURE PROOF: deriving Step-5 per-cell vanishing locally from")
    log("compact-localized-state (CLS) prototypes of the flat band")
    log("=" * 92)
    log("\nPreregistered plan: P1 sentinel (L=3 direct global check), "
        "P2 CLS extraction (L=4, 27 seed classes), P3 span check (L=4, "
        "L=5 if budget allows), P4 local u_a/u_b closure + honest induction "
        "writeup. Recorded BEFORE running.")
    flush_log()

    p1_pass = run_P1()
    if not p1_pass:
        log("\nP1 sentinel FAILED -- aborting (pipeline does not reproduce the "
            "established Step-5 result at L=3, so nothing downstream is trustworthy).")
        flush_log()
        return

    wall_blocks = build_rank2_block()

    # ---------------- L=4 ----------------
    open_faces4, owner_bc4, A_open4, F4, n4, proto_results4 = run_P2(4)
    expected_dim4 = 288
    # need the actual nullspace dim (should equal 288, but verify honestly)
    V4_dm = exact_nullspace_dm(F4, n4)
    m_flat4 = V4_dm.shape[1]
    log(f"[L=4] independently confirmed full nullspace dim = {m_flat4} (expect 288)")
    flush_log()

    rank_T4, columns4, col_meta4 = run_P3(4, open_faces4, owner_bc4, F4, n4,
                                           proto_results4, m_flat4)
    p4ok4, n_checks4 = run_P4_correct(4, open_faces4, owner_bc4, columns4, col_meta4,
                                       wall_blocks)

    span_ok_4 = (rank_T4 == m_flat4)

    # ---------------- L=5 (only if budget allows) ----------------
    L5_done = False
    span_ok_5 = None
    p4ok5 = None
    n_checks5 = None
    rank_T5 = None
    m_flat5 = None
    remaining = 560 - elapsed()  # soft cap inside the 600s hard Bash timeout
    log(f"\n[budget] elapsed so far = {elapsed():.0f}s; remaining soft budget for "
        f"L=5 attempt = {remaining:.0f}s")
    flush_log()
    if remaining > 150:
        open_faces5, owner_bc5, A_open5, F5, n5, proto_results5 = run_P2(5)
        expected_dim5 = 600
        t_ns5 = time.time()
        V5_dm = exact_nullspace_dm(F5, n5)
        m_flat5 = V5_dm.shape[1]
        log(f"[L=5] full nullspace dim = {m_flat5} (expect 600), "
            f"{time.time()-t_ns5:.1f}s")
        flush_log()
        remaining2 = 580 - elapsed()
        if remaining2 > 30:
            rank_T5, columns5, col_meta5 = run_P3(5, open_faces5, owner_bc5, F5, n5,
                                                   proto_results5, m_flat5)
            p4ok5, n_checks5 = run_P4_correct(5, open_faces5, owner_bc5, columns5,
                                               col_meta5, wall_blocks)
            span_ok_5 = (rank_T5 == m_flat5)
            L5_done = True
        else:
            log(f"[L=5] skipping P3/P4 span check -- insufficient remaining budget "
                f"({remaining2:.0f}s left).")
            flush_log()
    else:
        log(f"[L=5] skipped entirely -- insufficient remaining budget.")
        flush_log()

    # ---------------- P4 closure writeup ----------------
    log("\n" + "=" * 92)
    log("P4: CLOSURE ARGUMENT / HONEST INDUCTION STATEMENT")
    log("=" * 92)
    log("(i)   Prototypes are extracted from a window (1 BC cell, enlarged at most")
    log("      once) whose defining equation is (A_open+3I) restricted to that")
    log("      window's own rows/columns -- purely LOCAL data, referencing only the")
    log("      seed cell's boundary class (which of the 3 axes sit at 0 / L-1 /")
    log("      interior), never L itself. Every candidate translate is then")
    log("      DIRECTLY re-verified against (A_open+3I)v=0 at the target L (not")
    log("      merely assumed valid by symmetry) -- this was done independently at")
    log(f"      L=4{' and L=5' if L5_done else ''}. Where the same seed-class prototype was found and")
    log("      validated at more than one L, that is machine evidence (not proof)")
    log("      of L-independence of the local window equation itself.")
    log("(ii)  Span at tested L: machine-verified via exact rank(T) vs the")
    log("      independently-computed full nullspace dimension (P3 above).")
    log("(iii) Span for all L: NOT established by a dimension-count polynomial")
    log("      identity in this script -- this remains a")
    log("      [logical step, unverified] extrapolation from L=4"
        + (" and L=5" if L5_done else "") + " to all L.")
    log("")
    log("(iv)  Per-cell u_a/u_b vanishing (P4 local check above) was verified")
    log("      EXACTLY on every individually-validated translate vector that")
    log("      touches a wall cell, at each tested L -- this is now a genuinely")
    log("      LOCAL statement (each check only used one prototype's own finite")
    log("      support), not a global nullspace fact.")

    # ---------------- FINAL VERDICT ----------------
    log("\n" + "=" * 92)
    log("FINAL VERDICT")
    log("=" * 92)
    log(f"  P1 (sentinel, L=3):                 {'PASS' if p1_pass else 'FAIL'}")
    log(f"  P2 (CLS extraction, L=4):           "
        f"{sum(1 for r in proto_results4.values() if r['protos'])}/27 seed classes yielded a prototype")
    log(f"  P3 (span check, L=4):               rank(T)={rank_T4}, dim={m_flat4}, "
        f"{'SPAN OK' if span_ok_4 else 'DEFICIT ' + str(m_flat4-rank_T4)}")
    log(f"  P4 (local u_a/u_b check, L=4):       {n_checks4} checks, "
        f"{'ALL VANISH' if p4ok4 else 'FAILURE FOUND'}")
    if L5_done:
        log(f"  P2 (CLS extraction, L=5):           "
            f"{sum(1 for r in proto_results5.values() if r['protos'])}/27 seed classes yielded a prototype")
        log(f"  P3 (span check, L=5):               rank(T)={rank_T5}, dim={m_flat5}, "
            f"{'SPAN OK' if span_ok_5 else 'DEFICIT ' + str(m_flat5-rank_T5)}")
        log(f"  P4 (local u_a/u_b check, L=5):       {n_checks5} checks, "
            f"{'ALL VANISH' if p4ok5 else 'FAILURE FOUND'}")
    else:
        log(f"  L=5 span/local check:                SKIPPED (budget)")

    local_ok_all = p4ok4 and (p4ok5 if L5_done else True)
    span_ok_all = span_ok_4 and (span_ok_5 if L5_done else True)

    if p1_pass and local_ok_all and span_ok_all:
        verdict = "THEOREM (span confirmed + local closure verified at all tested L)"
    elif p1_pass and local_ok_all and not span_ok_all:
        verdict = "THEOREM-modulo-span (local u_a/u_b closure holds on every found " \
                  "prototype; the compact prototypes found do NOT provably span the " \
                  "full flat band at the tested L -- see deficit + diagnostic above)"
    elif not local_ok_all:
        verdict = "BROKEN-at-local-check (a compact prototype touching a wall cell " \
                  "violates u_a^T v=0 or u_b^T v=0 -- see FIRST FAILURE above)"
    else:
        verdict = "INCONCLUSIVE"
    log(f"\n  VERDICT: {verdict}")
    log(f"\n  Total elapsed: {elapsed():.1f}s")
    log("\n=== DONE ===")
    flush_log()


if __name__ == "__main__":
    try:
        main()
    finally:
        flush_log()
        print(f"\n[results written to {OUT_PATH}]")
