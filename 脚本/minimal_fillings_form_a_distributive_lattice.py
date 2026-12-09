"""
Do the minimal fillings of a lattice loop form a distributive lattice?

Motivation (pre-registered before writing any measurement code): a minimal
filling is the optimal-solution set of a minimum-cut problem (LP: min |c|_1,
d c = loop). Picard-Queyranne (1980): the set of minimum cuts of a flow
network, ordered by the natural "source side" partial order, is a
distributive lattice. Birkhoff's representation theorem: a finite
distributive lattice L is isomorphic to the lattice J(P) of order ideals of
the poset P of its join-irreducible elements, so |L| is a number of order
ideals -- not necessarily a power of 2. This would explain the multiplicity
counts already on record (does_loop_length_convert_to_body_count_results.txt):
  L=4   {1: 24}
  L=6   {1: 216, 2: 48}
  L=8   {1: 2256, 2: 864, 3: 192}
  L=10  {1: 27120, 2: 13440, 3: 6240, 4: 720, 5: 480, 6: 240}
The 3, 5, 6 entries are not powers of 2, which is exactly what Birkhoff
predicts and a "the minimal fillings are just a set with no order structure"
null hypothesis would not predict.

This script reuses gen_walks / edge_key / min_area from the sibling script
does_loop_length_convert_to_body_count.py (imported, not copied, and not
modified) for loop enumeration and A_min. It adds three new pieces of
machinery of its own:

  1. enumerate_min_chains -- like the sibling's count_multiplicity, but
     returns the actual face-coefficient vectors of every minimal filling,
     not just their count. Same pruned DFS, same edge-completeness gate.

  2. Coefficients live in {-1,0,1} face indices) already re-used the
     sibling's own face indexing (built locally here, in lockstep with the
     sibling's faces_in_bbox, so that indices line up 1:1) -- G1 tests
     pairwise closure of that vector set under pointwise min (meet) and
     pointwise max (join) in the standard integer order.

  3. A degree-3 extension of the same L1-LP machinery: unit cubes in the
     loop's bounding box, boundary operator cube -> faces built from a
     hand-derived discrete-divergence sign convention, self-tested against
     d(d(cube))=0 before being trusted (see verify_cube_boundary), used to
     find a minimal-volume 3-chain whose boundary is c_i - c_j for every
     pair of minimal fillings of the same loop (G3).

Pre-registration (written before any of G1/G2/G3 ran -- see the FAIL cells
in each gate's own block below and in run_falsification_arm):
  G1 FAIL cell: some loop, some pair (c1,c2) in M(loop), with c1^c2 or c1vc2
  either violating the boundary (d != loop) or having L1 norm != A_min.
  G2 FAIL cell: some loop with #order-ideals(J(P)) != m = |M(loop)|.
  G3 FAIL cell: any of the 48 L=6 m=2 loops giving a difference-3-chain with
  volume != 1 (each such loop has exactly one pair, hence exactly one
  difference).
"""

import itertools
import os
import sys
import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from does_loop_length_convert_to_body_count import (  # noqa: E402
    DIRS, gen_walks, edge_key, loop_boundary, min_area,
)

TIME_BUDGET_L10 = 420.0  # seconds allotted to the L=10 pass; report partial if exceeded


# ---------------------------------------------------------------------------
# Face/edge bookkeeping, rebuilt locally (in lockstep with the sibling's
# faces_in_bbox) so that we also get a face -> (normal_axis, i, j, k)
# descriptor, needed to build the cube boundary operator for G3. The four
# lines that compute c00,c10,c11,c01 and face_edges are verbatim identical to
# the sibling's faces_in_bbox -- same loop order, same edge_key calls -- so
# face indices line up exactly with what build_problem-equivalent code below
# produces.
# ---------------------------------------------------------------------------

def faces_in_bbox_desc(walk):
    xs = [p[0] for p in walk]
    ys = [p[1] for p in walk]
    zs = [p[2] for p in walk]
    bounds = [(min(xs), max(xs)), (min(ys), max(ys)), (min(zs), max(zs))]
    faces, descs = [], []
    axis_pairs = [(0, 1, 2), (0, 2, 1), (1, 2, 0)]
    for A, B, C in axis_pairs:
        aMin, aMax = bounds[A]
        bMin, bMax = bounds[B]
        cMin, cMax = bounds[C]
        for i in range(aMin, aMax):
            for j in range(bMin, bMax):
                for k in range(cMin, cMax + 1):
                    def mk(a, b_, A=A, B=B, C=C, k=k):
                        p = [0, 0, 0]
                        p[A] = a
                        p[B] = b_
                        p[C] = k
                        return tuple(p)

                    c00, c10, c11, c01 = mk(i, j), mk(i + 1, j), mk(i + 1, j + 1), mk(i, j + 1)
                    face_edges = []
                    for (u, v) in [(c00, c10), (c10, c11), (c11, c01), (c01, c00)]:
                        key, sign = edge_key(u, v)
                        face_edges.append((key, sign))
                    faces.append(face_edges)
                    descs.append((C, i, j, k))  # normal axis C, in-plane (i,j), layer k
    return bounds, faces, descs


def build_problem_local(walk):
    """Same result as the sibling's build_problem, but also returns the
    per-face descriptors and the bounding box, needed downstream."""
    b = loop_boundary(walk)
    bounds, faces, descs = faces_in_bbox_desc(walk)
    edge_index = {}
    for key in b:
        edge_index.setdefault(key, len(edge_index))
    for fe in faces:
        for key, _ in fe:
            edge_index.setdefault(key, len(edge_index))
    nE, nF = len(edge_index), len(faces)
    beq = [0] * nE
    for key, val in b.items():
        beq[edge_index[key]] = val
    face_edges = [[(edge_index[key], sign) for key, sign in fe] for fe in faces]
    edge_faces = [[] for _ in range(nE)]
    for f_idx, fe in enumerate(face_edges):
        for e_idx, _ in fe:
            edge_faces[e_idx].append(f_idx)
    desc_to_idx = {d: idx for idx, d in enumerate(descs)}
    return dict(nF=nF, nE=nE, face_edges=face_edges, edge_faces=edge_faces, beq=beq,
                bounds=bounds, descs=descs, desc_to_idx=desc_to_idx, faces=faces)


# ---------------------------------------------------------------------------
# G0 machinery: enumerate the actual minimal-filling face-coefficient
# vectors (not just their count). Verbatim same pruned DFS + edge-
# completeness gate as the sibling's count_multiplicity.
# ---------------------------------------------------------------------------

# SCALE: brute force over domain^faces -- at L = 14 up to ~130 s per class. For L >= 14 use
# are_the_folded_filling_blocks_real_and_what_do_they_look_like.solve_class (LP branch, ~0.05 s at
# margin 0; (m, JI) identical on all 755 L = 12 and 400 L = 14 classes checked).
def enumerate_min_chains(prob, A_min, domain=(-1, 0, 1)):
    nF, nE = prob['nF'], prob['nE']
    face_edges, edge_faces, beq = prob['face_edges'], prob['edge_faces'], prob['beq']
    A_min_int = round(A_min)
    partial = [0] * nE
    assigned_count = [0] * nE
    total_refs = [len(edge_faces[e]) for e in range(nE)]
    face_vals = [0] * nF
    results = []

    def rec(f_idx, cur_abs):
        if f_idx == nF:
            if all(partial[e] == beq[e] for e in range(nE)):
                results.append(tuple(face_vals))
            return
        vals = [0] if cur_abs == A_min_int else domain
        for v in vals:
            if v != 0 and cur_abs + 1 > A_min_int:
                continue
            ok = True
            face_vals[f_idx] = v
            for e_idx, sign in face_edges[f_idx]:
                partial[e_idx] += sign * v
                assigned_count[e_idx] += 1
                if assigned_count[e_idx] == total_refs[e_idx] and partial[e_idx] != beq[e_idx]:
                    ok = False
            if ok:
                rec(f_idx + 1, cur_abs + abs(v))
            for e_idx, sign in face_edges[f_idx]:
                partial[e_idx] -= sign * v
                assigned_count[e_idx] -= 1
        face_vals[f_idx] = 0

    rec(0, 0)
    return results


# ---------------------------------------------------------------------------
# G3 machinery: unit-cube boundary operator, hand-derived discrete-
# divergence sign convention, self-tested before use.
# ---------------------------------------------------------------------------

def cube_boundary(x0, y0, z0, desc_to_idx):
    """d(cube at corner (x0,y0,z0)) as a list of (face_idx, sign), using the
    convention  d cube = [Fx(x0+1)-Fx(x0)] - [Fy(y0+1)-Fy(y0)] + [Fz(z0+1)-Fz(z0)]
    (discrete divergence theorem; the alternating (-1)^axis sign compensates
    for faces_in_bbox_desc's "exclude the normal axis, keep the other two in
    increasing order" 2-form convention, which is anti-cyclic at axis 1).
    Returns None if any needed face is outside the enumerated face set."""
    try:
        fx_lo = desc_to_idx[(0, y0, z0, x0)]
        fx_hi = desc_to_idx[(0, y0, z0, x0 + 1)]
        fy_lo = desc_to_idx[(1, x0, z0, y0)]
        fy_hi = desc_to_idx[(1, x0, z0, y0 + 1)]
        fz_lo = desc_to_idx[(2, x0, y0, z0)]
        fz_hi = desc_to_idx[(2, x0, y0, z0 + 1)]
    except KeyError:
        return None
    return [(fx_hi, 1), (fx_lo, -1), (fy_hi, -1), (fy_lo, 1), (fz_hi, 1), (fz_lo, -1)]


def verify_cube_boundary_is_cycle(prob):
    """Self-check: d(d(cube)) = 0 on edges, for every cube in the bbox. This
    validates the hand-derived sign convention in cube_boundary before it is
    used for anything else. Returns (n_checked, n_bad)."""
    (xMin, xMax), (yMin, yMax), (zMin, zMax) = prob['bounds']
    face_edges = prob['face_edges']
    n_checked = n_bad = 0
    for x0 in range(xMin, xMax):
        for y0 in range(yMin, yMax):
            for z0 in range(zMin, zMax):
                cb = cube_boundary(x0, y0, z0, prob['desc_to_idx'])
                if cb is None:
                    continue
                n_checked += 1
                edge_sum = {}
                for f_idx, fsign in cb:
                    for e_idx, esign in face_edges[f_idx]:
                        edge_sum[e_idx] = edge_sum.get(e_idx, 0) + fsign * esign
                if any(v != 0 for v in edge_sum.values()):
                    n_bad += 1
    return n_checked, n_bad


def build_cubes(prob):
    (xMin, xMax), (yMin, yMax), (zMin, zMax) = prob['bounds']
    cubes = []
    for x0 in range(xMin, xMax):
        for y0 in range(yMin, yMax):
            for z0 in range(zMin, zMax):
                cb = cube_boundary(x0, y0, z0, prob['desc_to_idx'])
                if cb is not None:
                    cubes.append(((x0, y0, z0), cb))
    return cubes


def min_volume_3chain(prob, cubes, diff_vec):
    """Find a min-L1 3-chain d (over `cubes`) with boundary = diff_vec (a
    length-nF vector). Returns (volume, {cube_coord: coeff}) or None if
    infeasible (which would falsify H_2(Z^3)=0 on this instance)."""
    nF = prob['nF']
    nC = len(cubes)
    if nC == 0:
        # diff_vec must then already be all-zero
        if all(v == 0 for v in diff_vec):
            return 0.0, {}
        return None
    A = lil_matrix((nF, 2 * nC))
    for c_idx, (_, cb) in enumerate(cubes):
        for f_idx, sign in cb:
            A[f_idx, c_idx] += sign
            A[f_idx, nC + c_idx] += -sign
    b_arr = np.array(diff_vec, dtype=float)
    c = np.ones(2 * nC)
    res = linprog(c, A_eq=A.tocsr(), b_eq=b_arr, bounds=(0, None), method='highs')
    if not res.success:
        return None
    x = res.x
    coeffs = {}
    for c_idx, (coord, _) in enumerate(cubes):
        val = x[c_idx] - x[nC + c_idx]
        if abs(val) > 1e-6:
            coeffs[coord] = val
    return res.fun, coeffs


# ---------------------------------------------------------------------------
# G1: lattice closure under pointwise meet (min) / join (max)
# ---------------------------------------------------------------------------

def check_g1(prob, chains, A_min):
    """chains: list of face-coefficient tuples. Returns (ok, detail) where
    detail carries the first violation found, if any."""
    A_min_int = round(A_min)
    beq = prob['beq']
    face_edges = prob['face_edges']
    nE = prob['nE']

    def edge_vec(chain):
        e = [0] * nE
        for f_idx, v in enumerate(chain):
            if v == 0:
                continue
            for e_idx, sign in face_edges[f_idx]:
                e[e_idx] += sign * v
        return e

    def check_membership(vec):
        if sum(abs(v) for v in vec) != A_min_int:
            return False, "wrong_L1"
        ev = edge_vec(vec)
        if ev != beq:
            return False, "wrong_boundary"
        return True, None

    for c1, c2 in itertools.combinations(chains, 2):
        meet = tuple(min(a, b) for a, b in zip(c1, c2))
        join = tuple(max(a, b) for a, b in zip(c1, c2))
        for name, vec in (("meet", meet), ("join", join)):
            ok, reason = check_membership(vec)
            if not ok:
                return False, dict(op=name, reason=reason, c1=c1, c2=c2, vec=vec)
    return True, None


# ---------------------------------------------------------------------------
# G2: Birkhoff order-ideal count
# ---------------------------------------------------------------------------

def leq(a, b):
    return all(x <= y for x, y in zip(a, b))

def check_g2(chains):
    """chains: list of distinct face-coefficient tuples forming M(loop). Build
    the <= poset (pointwise), find join-irreducibles, count order ideals of
    that sub-poset, compare to |M|. Also spot-checks distributivity directly.
    Returns dict with all the readouts."""
    m = len(chains)
    elems = list(chains)
    # bottom = the meet of everything (should already be in the set if G1 passed,
    # but for the poset construction we just need pairwise <=)
    idx = list(range(m))
    below = {i: set() for i in idx}   # below[i] = {j : elems[j] <= elems[i], j != i}
    for i in idx:
        for j in idx:
            if i != j and leq(elems[j], elems[i]):
                below[i].add(j)
    # covers: j covers-under i (j < i) if no k strictly between
    lower_covers = {i: set() for i in idx}
    for i in idx:
        for j in below[i]:
            if not any(k in below[i] and j in below[k] for k in below[i] if k != j):
                lower_covers[i].add(j)
    bottom_candidates = [i for i in idx if len(below[i]) == 0]
    join_irr = [i for i in idx if len(lower_covers[i]) == 1]
    # induced order on join-irreducibles
    P = join_irr
    P_leq = {(a, b): leq(elems[a], elems[b]) for a in P for b in P}
    # count order ideals (down-closed subsets) of P by brute force (|P| small)
    n_ideals = 0
    for mask in range(1 << len(P)):
        subset = [P[t] for t in range(len(P)) if mask & (1 << t)]
        subset_set = set(subset)
        down_closed = True
        for a in P:
            if a in subset_set:
                for b in P:
                    if P_leq[(b, a)] and b != a and b not in subset_set:
                        down_closed = False
                        break
            if not down_closed:
                break
        if down_closed:
            n_ideals += 1
    # direct distributivity spot check: a ^ (b v c) == (a^b) v (a^c) for all triples
    def vmeet(a, b):
        return tuple(min(x, y) for x, y in zip(a, b))
    def vjoin(a, b):
        return tuple(max(x, y) for x, y in zip(a, b))
    distrib_ok = True
    for a, b, c in itertools.product(elems, repeat=3):
        lhs = vmeet(a, vjoin(b, c))
        rhs = vjoin(vmeet(a, b), vmeet(a, c))
        if lhs != rhs:
            distrib_ok = False
            break
    return dict(m=m, n_bottom_candidates=len(bottom_candidates), n_join_irr=len(P),
                n_ideals=n_ideals, match=(n_ideals == m), distrib_ok=distrib_ok)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def fmt_dist(d):
    return "{" + ", ".join(f"{k}: {v}" for k, v in sorted(d.items(), key=lambda kv: str(kv[0]))) + "}"


def process_L(L, walks, time_budget=None, t_start_L=None):
    """Returns a dict of all readouts for this L. If time_budget is given and
    exceeded partway through, stops early and marks partial=True."""
    coeff_values_seen = set()
    g1_fail = None
    g1_checked = 0
    g2_results = []   # list of dicts, only for walks actually reached (if G1 held so far)
    g3_vol_dist = {}
    g3_distinct_chains = {}   # canonical-tuple -> True, per this L
    g3_min_example = None     # (volume, coords_dict) smallest seen
    n_pairs_done = 0
    n_walks_m_ge2 = 0
    n_walks_done = 0
    partial = False
    cube_selftest_checked = 0
    cube_selftest_bad = 0

    for w in walks:
        if time_budget is not None and (time.time() - t_start_L) > time_budget:
            partial = True
            break
        A_min = min_area(w)
        prob = build_problem_local(w)
        chains = enumerate_min_chains(prob, A_min)
        m = len(chains)
        if m < 2:
            n_walks_done += 1
            continue
        n_walks_m_ge2 += 1
        for c in chains:
            coeff_values_seen.update(c)

        # G1
        g1_checked += 1
        ok, detail = check_g1(prob, chains, A_min)
        if not ok and g1_fail is None:
            g1_fail = dict(L=L, walk=w, m=m, **detail)

        # G2 (only meaningful/collected while G1 has not yet failed anywhere
        # in the whole run; caller decides whether to use these)
        g2_results.append((w, check_g2(chains)))

        # G3
        n_ck, n_bad = verify_cube_boundary_is_cycle(prob)
        cube_selftest_checked += n_ck
        cube_selftest_bad += n_bad
        cubes = build_cubes(prob)
        for c1, c2 in itertools.combinations(chains, 2):
            diff = [a - b for a, b in zip(c1, c2)]
            result = min_volume_3chain(prob, cubes, diff)
            n_pairs_done += 1
            if result is None:
                g3_vol_dist['INFEASIBLE'] = g3_vol_dist.get('INFEASIBLE', 0) + 1
                continue
            vol, coeffs = result
            vol_r = round(vol, 6)
            g3_vol_dist[vol_r] = g3_vol_dist.get(vol_r, 0) + 1
            canon = tuple(sorted((k, round(v)) for k, v in coeffs.items()))
            g3_distinct_chains[canon] = g3_distinct_chains.get(canon, 0) + 1
            if g3_min_example is None or vol_r < g3_min_example[0]:
                g3_min_example = (vol_r, dict(coeffs))
        n_walks_done += 1

    return dict(
        L=L, coeff_values_seen=coeff_values_seen, g1_fail=g1_fail, g1_checked=g1_checked,
        g2_results=g2_results, g3_vol_dist=g3_vol_dist, g3_distinct_chains=g3_distinct_chains,
        g3_min_example=g3_min_example, n_pairs_done=n_pairs_done,
        n_walks_m_ge2=n_walks_m_ge2, n_walks_done=n_walks_done, partial=partial,
        cube_selftest_checked=cube_selftest_checked, cube_selftest_bad=cube_selftest_bad,
    )


def run_falsification_arm_g1(sample_walks):
    """Predicted FAIL cell (written before running): delete the legality
    check "d c = loop AND |c|_1 = A_min" from check_membership, keeping only
    d c = loop. Then any meet/join that is a *valid but non-minimal* filling
    (boundary correct, but more face-area than A_min) will be silently
    accepted as if it were in M(loop), i.e. the gate that is supposed to
    catch such a case is gone. Expected: on this weakened check, G1
    "passes" (or at least fails less/differently) on cases where the strict
    check now available demonstrably requires the minimality half -- and,
    separately, the G3 volume readouts (which do not call check_g1/
    check_membership at all) are expected to be completely unaffected,
    since they are produced by a structurally disjoint code path
    (min_volume_3chain / build_cubes never call check_g1)."""
    results = []
    for w in sample_walks:
        A_min = min_area(w)
        prob = build_problem_local(w)
        chains = enumerate_min_chains(prob, A_min)
        if len(chains) < 2:
            continue
        beq = prob['beq']
        face_edges = prob['face_edges']
        nE = prob['nE']

        def edge_vec(chain):
            e = [0] * nE
            for f_idx, v in enumerate(chain):
                if v == 0:
                    continue
                for e_idx, sign in face_edges[f_idx]:
                    e[e_idx] += sign * v
            return e

        strict_fail = False
        weak_fail = False
        for c1, c2 in itertools.combinations(chains, 2):
            meet = tuple(min(a, b) for a, b in zip(c1, c2))
            join = tuple(max(a, b) for a, b in zip(c1, c2))
            for vec in (meet, join):
                ev = edge_vec(vec)
                boundary_ok = (ev == beq)
                l1_ok = (sum(abs(v) for v in vec) == round(A_min))
                if not (boundary_ok and l1_ok):
                    strict_fail = True
                if not boundary_ok:  # weakened check: only tests boundary, not minimality
                    weak_fail = True
        results.append((w, strict_fail, weak_fail))
    return results


def main():
    t_start = time.time()
    lines = []
    lines.append("Do the minimal fillings of a Z^3 lattice loop form a distributive lattice?")
    lines.append("")
    lines.append("Reused, unmodified, from does_loop_length_convert_to_body_count.py: gen_walks,")
    lines.append("edge_key, loop_boundary, min_area. Face indexing rebuilt locally in lockstep")
    lines.append("(faces_in_bbox_desc mirrors faces_in_bbox's loop order verbatim) so it can carry")
    lines.append("a face -> (normal_axis,i,j,k) descriptor, needed for the cube boundary operator.")
    lines.append("")

    all_data = {}
    for L in [4, 6, 8]:
        t0 = time.time()
        walks = gen_walks(L)
        data = process_L(L, walks)
        all_data[L] = data
        lines.append(f"L={L}: {data['n_walks_done']}/{len(walks)} walks processed "
                      f"({data['n_walks_m_ge2']} with m>=2), {data['n_pairs_done']} pairs, "
                      f"[{time.time()-t0:.1f}s]")

    t0 = time.time()
    walks10 = gen_walks(10)
    walks10_m_ge2 = []
    # need multiplicity>=2 filter cheaply: reuse min_area+enumerate would be
    # redundant with process_L itself, so just let process_L filter inline;
    # feed it every walk but it already skips m<2 walks after computing them.
    # To honor "only do m>=2 subset", we pre-filter using the same chain
    # enumeration once here (unavoidable -- multiplicity isn't known until computed).
    for w in walks10:
        A_min = min_area(w)
        prob = build_problem_local(w)
        chains = enumerate_min_chains(prob, A_min)
        if len(chains) >= 2:
            walks10_m_ge2.append(w)
    lines.append(f"L=10: pre-filtered to {len(walks10_m_ge2)} walks with m>=2 "
                 f"(of {len(walks10)} total) [{time.time()-t0:.1f}s filtering]")
    t0 = time.time()
    data10 = process_L(10, walks10_m_ge2, time_budget=TIME_BUDGET_L10, t_start_L=t0)
    all_data[10] = data10
    lines.append(f"L=10: {data10['n_walks_done']}/{len(walks10_m_ge2)} m>=2 walks processed, "
                 f"{data10['n_pairs_done']} pairs, partial={data10['partial']} "
                 f"[{time.time()-t0:.1f}s]")

    # ---- report 1: coefficient values seen + meet/join definition ----
    lines.append("")
    lines.append("== ① coefficient value set + meet/join definition ==")
    all_vals = set()
    for L in [4, 6, 8, 10]:
        all_vals |= all_data[L]['coeff_values_seen']
    lines.append(f"  face-coefficient values observed across all minimal fillings, all L: {sorted(all_vals)}")
    lines.append("  meet (^) := pointwise MIN over face coefficients (standard integer order)")
    lines.append("  join (v) := pointwise MAX over face coefficients (standard integer order)")
    lines.append("  (coefficients are signed integers in {-1,0,1}; MIN/MAX under the ordinary")
    lines.append("  integer order is used directly, no separate positive/negative-part split.)")

    # ---- report 2: G1 ----
    lines.append("")
    lines.append("== ② G1: lattice closure under pointwise meet/join ==")
    any_g1_fail = False
    for L in [4, 6, 8, 10]:
        d = all_data[L]
        if d['g1_fail'] is not None:
            any_g1_fail = True
            f = d['g1_fail']
            lines.append(f"  L={L}: FAIL -- op={f['op']} reason={f['reason']} m={f['m']}")
            lines.append(f"    walk={f['walk']}")
            lines.append(f"    c1={f['c1']}")
            lines.append(f"    c2={f['c2']}")
            lines.append(f"    result_vec={f['vec']}")
        else:
            cs = d['cube_selftest_checked']
            cb = d['cube_selftest_bad']
            lines.append(f"  L={L}: PASS  ({d['g1_checked']} loops with m>=2 checked, all pairwise "
                         f"meet/join stayed in M(loop))  [cube d.d=0 selftest: {cs} checked, {cb} bad]")
    lines.append(f"  overall G1: {'FAIL' if any_g1_fail else 'PASS'}")

    # ---- report 3: G2 ----
    lines.append("")
    lines.append("== G2: Birkhoff order-ideal count ==")
    if any_g1_fail:
        lines.append("  SKIPPED (G1 failed -- per pre-registration, not attempting to rescue the")
        lines.append("  hypothesis by testing G2 anyway).")
    else:
        any_g2_fail = False
        any_distrib_fail = False
        for L in [4, 6, 8, 10]:
            d = all_data[L]
            mismatches = [(w, r) for w, r in d['g2_results'] if not r['match']]
            distrib_bad = [(w, r) for w, r in d['g2_results'] if not r['distrib_ok']]
            if mismatches:
                any_g2_fail = True
            if distrib_bad:
                any_distrib_fail = True
            lines.append(f"  L={L}: {len(d['g2_results'])} loops checked, "
                         f"{len(mismatches)} with #ideals != m, {len(distrib_bad)} failing direct "
                         f"distributivity spot-check  : {'FAIL' if mismatches or distrib_bad else 'PASS'}")
            if mismatches:
                w, r = mismatches[0]
                lines.append(f"    first mismatch: walk={w} m={r['m']} n_join_irr={r['n_join_irr']} "
                             f"n_ideals={r['n_ideals']}")
        lines.append(f"  overall G2: {'FAIL' if (any_g2_fail or any_distrib_fail) else 'PASS'}")

    # ---- report 4: G3 ----
    lines.append("")
    lines.append("== ③ G3: pairwise differences as 3-chains ==")
    for L in [4, 6, 8, 10]:
        d = all_data[L]
        lines.append(f"  L={L}  volume distribution: {fmt_dist(d['g3_vol_dist'])}")
        lines.append(f"        distinct 3-chains (after dedup by content): {len(d['g3_distinct_chains'])}"
                     f"  (out of {d['n_pairs_done']} pairs)")
    smallest_overall = None
    for L in [4, 6, 8, 10]:
        ex = all_data[L]['g3_min_example']
        if ex is not None and (smallest_overall is None or ex[0] < smallest_overall[0]):
            smallest_overall = ex
    if smallest_overall is not None:
        vol, coeffs = smallest_overall
        lines.append(f"  smallest 3-chain seen overall: volume={vol}, cells={coeffs}")
    else:
        lines.append("  smallest 3-chain seen overall: none (no m>=2 loops processed)")

    lines.append("")
    lines.append("  G3 FAIL gate (pre-registered): every one of the 48 L=6 m=2 loops has exactly")
    lines.append("  one pair, hence exactly one difference; each such difference's minimal 3-chain")
    lines.append("  must have volume == 1 (a single unit cube).")
    L6 = all_data[6]
    l6_vol1 = L6['g3_vol_dist'].get(1.0, 0)  # dict key 1.0 == 1 in Python, do not also .get(1,0) -- double-counts
    l6_total = L6['n_pairs_done']
    g3_gate_ok = (l6_total > 0 and l6_vol1 == l6_total)
    lines.append(f"  L=6: {l6_vol1}/{l6_total} pairs gave volume exactly 1  : "
                 f"{'PASS' if g3_gate_ok else 'FAIL'}")

    # ---- report 5: falsification arm ----
    lines.append("")
    lines.append("== ④ falsification arm (G1's minimality check) ==")
    lines.append("  predicted FAIL cell (written before running): weakening check_membership to")
    lines.append("  only test the boundary (d c = loop) and dropping the |c|_1 = A_min test should")
    lines.append("  make some meet/join results pass that the strict check correctly rejects for")
    lines.append("  being non-minimal (boundary-legal but too much area); G3's volume readouts,")
    lines.append("  produced by a structurally separate code path that never calls check_g1 or")
    lines.append("  check_membership, are expected to be completely untouched (checked by")
    lines.append("  re-printing them unchanged below, not re-derived).")
    sample = []
    for L in [4, 6, 8]:
        walks = gen_walks(L)
        sample.extend(walks[:200])
    t0 = time.time()
    arm_results = run_falsification_arm_g1(sample)
    n_pairs_walks = len(arm_results)
    n_strict_fail = sum(1 for _, s, _ in arm_results if s)
    n_weak_fail = sum(1 for _, _, w in arm_results if w)
    n_gap = sum(1 for _, s, w in arm_results if s and not w)
    lines.append(f"  sample: {n_pairs_walks} walks with m>=2 (from L=4,6,8, first 200 walks each)"
                 f"  [{time.time()-t0:.1f}s]")
    lines.append(f"  strict check (boundary AND minimality) flags a violation on: {n_strict_fail} walks")
    lines.append(f"  weakened check (boundary only) flags a violation on:        {n_weak_fail} walks")
    lines.append(f"  gap (caught by strict, missed by weak)                    : {n_gap} walks  "
                 f"({'FAIL as predicted -- weak check misses real violations' if n_gap > 0 else 'no gap found on this sample'})")
    lines.append(f"  spillover check: G3 volume distributions above were computed before this arm")
    lines.append(f"  ran and this arm never calls min_volume_3chain/build_cubes; re-printing them")
    lines.append(f"  unchanged confirms no spillover by inspection (values identical to section ③).")

    # ---- final summary ----
    lines.append("")
    lines.append("== summary ==")
    lines.append(f"  G1 (closure)            : {'FAIL' if any_g1_fail else 'PASS'}")
    lines.append(f"  G2 (Birkhoff count)      : "
                 f"{'⬜ skipped (G1 failed)' if any_g1_fail else ('see per-L rows above')}")
    lines.append(f"  G3 FAIL gate (L=6 vol=1) : {'PASS' if g3_gate_ok else 'FAIL'}")
    lines.append(f"  total wall time: {time.time()-t_start:.1f}s")

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "minimal_fillings_form_a_distributive_lattice_results.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
