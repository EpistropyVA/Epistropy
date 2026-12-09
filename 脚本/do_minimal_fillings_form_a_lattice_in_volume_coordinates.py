"""
Do the minimal fillings of a Z^3 lattice loop form a lattice in volume
coordinates h (pointwise max / min), rather than in 2-chain coefficients?

What is computed
  For every self-avoiding rooted directed closed walk gamma of length
  L = 6, 8, 10 on Z^3 (one representative per O_h orbit, orbit sizes carried
  as weights), all minimal fillings c_i (min |c|_1 with d c = gamma) are
  enumerated; each is written as c_i = c_0 + d h_i with h_i : unit cubes -> Z
  (bounded support, unique). Pairs (h_i, h_j) are tested for
  h_i v h_j (pointwise max) and h_i ^ h_j (pointwise min) staying minimal.
  The lattice shape (size, chain or not, Hasse edges, join-irreducible poset)
  is reported per loop.

Reuse (imported, not copied, not modified)
  does_loop_length_convert_to_body_count.py : gen_walks, min_area, loop_boundary
  minimal_fillings_form_a_distributive_lattice.py : build_problem_local,
      enumerate_min_chains (pruned DFS over {-1,0,1} face coefficients,
      bounding-box faces), cube_boundary, verify_cube_boundary_is_cycle,
      faces_in_bbox_desc
  O_h orbit reduction is NOT present in either sibling (no orbit code there);
  it is added here: the 48 signed permutations act on the walk's vertex
  sequence (origin fixed, traversal order kept), canonical form = min tuple.

Scope
  d = 3, L <= 10. The filling domain of the sibling is the loop's bounding box
  with coefficients in {-1,0,1}; two definitional checks below test whether
  that domain loses minimizers relative to "any finite 2-chain in Z^3":
  (D1) LP on the bounding box enlarged by a margin of 2: max face mass
       outside the bounding box among fillings of cost <= A_min.
  (D2) independent brute force over h in {-3..3}^(cubes in bbox) (convex
       cost), compared as a set with the DFS output.
  D1 covers margin 2 only; D2 covers |h| <= 3 only.

Arms
  ARM (pre-registered): support-count cost sum_f min(|c(f)|,1).
  ARM B (added after ARM returned 0 violations, therefore post hoc, not
  pre-registered): cost sum_f ||c(f)| - 1|, non-convex, same brute-force
  domain. It exists only to show the v/^ test can register violations at
  all on this family; it is not evidence for the derivation.
"""

import itertools
import os
import sys
import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from does_loop_length_convert_to_body_count import (  # noqa: E402
    gen_walks, min_area, loop_boundary, edge_key,
)
from minimal_fillings_form_a_distributive_lattice import (  # noqa: E402
    build_problem_local, enumerate_min_chains, cube_boundary,
    verify_cube_boundary_is_cycle, faces_in_bbox_desc,
)

PREREG = """\
Do the minimal fillings of a Z^3 lattice loop form a lattice in volume coordinates?

== pre-registration (fixed before any readout below was produced) ==
Derivation under test:
  Every filling is c = c_0 + d h, h : unit cubes -> Z with bounded support
  (h = 0 at infinity). Cost |c|_1 = sum_f |c_0(f) + h(u_f) - h(v_f)|
  (u_f, v_f = the two cubes on either side of face f, sign by orientation).
  Each term is a convex function of h(u) - h(v) => cost is L-natural-convex
  (Murota) => the minimizer set M is closed under h v h' (pointwise max)
  and h ^ h' (pointwise min).
FAIL cell:
  some loop gamma and h, h' in M with (h v h') not in M or (h ^ h') not in M
  => derivation wrong, or the sibling's "minimal filling" differs from the
  definition above (checked separately by D1/D2; if D1/D2 show a difference
  the run reports it instead of a verdict).
Hand-computed gate (implementation must pass):
  L=6 staircase hexagon (6 edges of a cube corner): 2 minimal fillings of 3
  faces each, difference = boundary of one unit cube => h in {0, 1_cube},
  lattice = 2-element chain.
Contrast (arm 4): the same pairs under pointwise min/max of 2-chain
  coefficients -- expected to reproduce the recorded L=6 counterexample
  (disjoint supports, coefficient-wise min = zero chain).
Falsification arm:
  replace the cost by the non-convex support count sum_f min(|c(f)|,1);
  minimizer set by brute force over h in {-3..3}^(bbox cubes); the same
  v/^ test is expected to show violations. FAIL cell of the arm = 0
  violations (then the test has no power to separate convex from non-convex
  costs on this family, reported as-is).
"""

OH = [(perm, signs) for perm in itertools.permutations(range(3))
      for signs in itertools.product((1, -1), repeat=3)]


def apply_g(g, p):
    perm, s = g
    return (s[0] * p[perm[0]], s[1] * p[perm[1]], s[2] * p[perm[2]])


def canon(walk):
    return min(tuple(apply_g(g, p) for p in walk) for g in OH)


def orbits(walks):
    orb = {}
    for w in walks:
        orb.setdefault(canon(w), []).append(w)
    return orb


# ---------------------------------------------------------------------------
# per-loop objects
# ---------------------------------------------------------------------------

def setup(walk):
    prob = build_problem_local(walk)
    (xMin, xMax), (yMin, yMax), (zMin, zMax) = prob['bounds']
    cubes = []
    for x0 in range(xMin, xMax):
        for y0 in range(yMin, yMax):
            for z0 in range(zMin, zMax):
                cb = cube_boundary(x0, y0, z0, prob['desc_to_idx'])
                assert cb is not None
                cubes.append(((x0, y0, z0), cb))
    nF, nE, nC = prob['nF'], prob['nE'], len(cubes)
    D = np.zeros((nF, nC), dtype=np.int64)          # cube -> face boundary
    for ci, (_, cb) in enumerate(cubes):
        for f, s in cb:
            D[f, ci] += s
    B = np.zeros((nE, nF), dtype=np.int64)          # face -> edge boundary
    for f, fe in enumerate(prob['face_edges']):
        for e, s in fe:
            B[e, f] += s
    beq = np.array(prob['beq'], dtype=np.int64)
    return prob, cubes, D, B, beq


def solve_h(D, diff):
    """unique integer h with D h = diff (D injective on bbox cubes)."""
    nC = D.shape[1]
    if nC == 0:
        assert not np.any(diff)
        return np.zeros(0, dtype=np.int64)
    sol, *_ = np.linalg.lstsq(D.astype(float), diff.astype(float), rcond=None)
    h = np.rint(sol).astype(np.int64)
    assert np.array_equal(D @ h, diff), "no exact integer h"
    return h


def is_min_convex(c, B, beq, A):
    return np.array_equal(B @ c, beq) and int(np.abs(c).sum()) == A


def leq(a, b):
    return all(x <= y for x, y in zip(a, b))


# ---------------------------------------------------------------------------
# lattice shape
# ---------------------------------------------------------------------------

def poset_iso(n, rel_a, rel_b):
    """rel_*: set of strict pairs (i,j) meaning i<j on {0..n-1}."""
    if len(rel_a) != len(rel_b):
        return False
    for p in itertools.permutations(range(n)):
        if all((p[i], p[j]) in rel_b for (i, j) in rel_a):
            return True
    return False


def model_posets(n):
    """candidate named posets on n points: (name, strict relation set)."""
    out = []
    out.append((f"chain{n}", {(i, j) for i in range(n) for j in range(i + 1, n)}))
    out.append((f"antichain{n}", set()))
    # disjoint unions of chains (partitions of n into >=2 parts)
    def parts(k, mx):
        if k == 0:
            yield []
            return
        for a in range(min(k, mx), 0, -1):
            for rest in parts(k - a, a):
                yield [a] + rest
    for pr in parts(n, n):
        if len(pr) < 2 or all(a == 1 for a in pr):
            continue
        rel, off = set(), 0
        for a in pr:
            rel |= {(off + i, off + j) for i in range(a) for j in range(i + 1, a)}
            off += a
        out.append(("chains(" + "+".join(map(str, pr)) + ")", rel))
    if n == 3:
        out.append(("V(0<1,0<2)", {(0, 1), (0, 2)}))
        out.append(("Lambda(1<0,2<0)", {(1, 0), (2, 0)}))
    # grid [a]x[b]
    for a in range(2, n):
        if n % a == 0 and n // a >= 2 and a <= n // a:
            b = n // a
            idx = {(i, j): i * b + j for i in range(a) for j in range(b)}
            rel = {(idx[p], idx[q]) for p in idx for q in idx
                   if p != q and p[0] <= q[0] and p[1] <= q[1]}
            out.append((f"grid[{a}]x[{b}]", rel))
    return out


def lattice_shape(H):
    m = len(H)
    lt = [[i != j and leq(H[i], H[j]) for j in range(m)] for i in range(m)]
    covers = [(i, j) for i in range(m) for j in range(m)
              if lt[i][j] and not any(lt[i][k] and lt[k][j] for k in range(m))]
    is_chain = all(lt[i][j] or lt[j][i] for i in range(m) for j in range(i + 1, m))
    lower = {j: [i for (i, jj) in covers if jj == j] for j in range(m)}
    bottoms = [j for j in range(m) if not lower[j]]
    ji = [j for j in range(m) if len(lower[j]) == 1]
    rank = {x: sum(1 for j in ji if j == x or lt[j][x]) for x in range(m)}
    prof = [0] * (max(rank.values()) + 1)
    for x in range(m):
        prof[rank[x]] += 1
    n = len(ji)
    prel = {(a, b) for a in range(n) for b in range(n) if lt[ji[a]][ji[b]]}
    names = [nm for nm, rel in model_posets(n) if poset_iso(n, prel, rel)] if n <= 7 else []
    pcovers = sum(1 for (a, b) in prel if not any((a, k) in prel and (k, b) in prel for k in range(n)))
    steps = sorted(set((int(np.abs(np.array(H[j]) - np.array(H[i])).sum()),
                        int(np.abs(np.array(H[j]) - np.array(H[i])).max())) for i, j in covers))
    return dict(m=m, chain=is_chain, hasse=len(covers), n_bottom=len(bottoms), P=n,
                P_covers=pcovers, P_name=names[0] if names else "unnamed",
                rank_profile=tuple(prof), steps=tuple(steps))


def J_name(P_name, P):
    if P_name.startswith("chain") and not P_name.startswith("chains"):
        return f"chain C{P + 1}"
    if P_name.startswith("antichain"):
        return f"Boolean B{P}"
    if P_name.startswith("chains("):
        parts = P_name[7:-1].split("+")
        return "product " + "x".join(f"C{int(a) + 1}" for a in parts)
    if P_name.startswith("grid"):
        return "Young interval L(" + P_name[5] + "," + P_name[-2] + ") = [0,(2,2)]"
    if P_name.startswith("V("):
        return "Young interval [0,(2,1)]"
    if P_name.startswith("Lambda("):
        return "Young interval [(1),(2,2)]"
    return "J(" + P_name + ")"


# ---------------------------------------------------------------------------
# definitional checks D1 / D2
# ---------------------------------------------------------------------------

def outside_mass_lp(walk, A, margin=2):
    b = loop_boundary(walk)
    xs, ys, zs = zip(*walk)
    lo = (min(xs) - margin, min(ys) - margin, min(zs) - margin)
    hi = (max(xs) + margin, max(ys) + margin, max(zs) + margin)
    _, faces, descs = faces_in_bbox_desc([lo, hi])
    _, _, inner = faces_in_bbox_desc(walk)
    inner = set(inner)
    eidx = {}
    for key in b:
        eidx.setdefault(key, len(eidx))
    for fe in faces:
        for key, _ in fe:
            eidx.setdefault(key, len(eidx))
    nE, nF = len(eidx), len(faces)
    Aeq = lil_matrix((nE, 2 * nF))
    for f, fe in enumerate(faces):
        for key, s in fe:
            Aeq[eidx[key], f] += s
            Aeq[eidx[key], nF + f] -= s
    beq = np.zeros(nE)
    for key, v in b.items():
        beq[eidx[key]] = v
    # (a) A_min on the enlarged box
    r0 = linprog(np.ones(2 * nF), A_eq=Aeq.tocsr(), b_eq=beq, bounds=(0, None), method='highs')
    # (b) max outside mass subject to cost <= A
    out = np.array([0.0 if d in inner else 1.0 for d in descs])
    obj = -np.concatenate([out, out])
    r1 = linprog(obj, A_ub=np.ones((1, 2 * nF)), b_ub=[A + 1e-9], A_eq=Aeq.tocsr(),
                 b_eq=beq, bounds=(0, None), method='highs')
    return r0.fun, -r1.fun


def brute_force(c0, D, B, beq, K=3):
    """all h in {-K..K}^nC; returns (convex_min, convex argmin list,
    support_min, support argmin list, hit_range_edge flags)."""
    nC = D.shape[1]
    if nC == 0:
        return None
    grid = np.array(list(itertools.product(range(-K, K + 1), repeat=nC)), dtype=np.int64)
    C = c0[None, :] + grid @ D.T
    conv = np.abs(C).sum(axis=1)
    supp = (C != 0).sum(axis=1)
    # boundary is automatic (d d = 0); asserted once
    assert np.array_equal(B @ C[0], beq)
    cm, sm = conv.min(), supp.min()
    Hc = [tuple(g) for g in grid[conv == cm]]
    Hs = [tuple(g) for g in grid[supp == sm]]
    edge_c = any(max(abs(x) for x in h) == K for h in Hc)
    edge_s = any(max(abs(x) for x in h) == K for h in Hs)
    nonc = np.abs(np.abs(C) - 1).sum(axis=1)   # arm B: g(t) = ||t|-1|, non-convex
    return int(cm), Hc, int(sm), Hs, edge_c, edge_s, grid, conv, supp, nonc


def closure_violations(H, valfun, target):
    """pairs (i<j) where join or meet has value != target. valfun(h)->int."""
    bad = tot = 0
    for a, b in itertools.combinations(H, 2):
        tot += 1
        j = tuple(max(x, y) for x, y in zip(a, b))
        m = tuple(min(x, y) for x, y in zip(a, b))
        if valfun(j) != target or valfun(m) != target:
            bad += 1
    return bad, tot


# ---------------------------------------------------------------------------
# per-representative processing
# ---------------------------------------------------------------------------

def process(walk):
    A_f = min_area(walk)
    A = int(round(A_f))
    assert abs(A_f - A) < 1e-9
    prob, cubes, D, B, beq = setup(walk)
    nck, nbad = verify_cube_boundary_is_cycle(prob)
    chains = [np.array(c, dtype=np.int64) for c in enumerate_min_chains(prob, A_f)]
    m = len(chains)
    res = dict(A=A, m=m, nC=len(cubes), cube_selftest=(nck, nbad))
    # D1
    A_ext, out_mass = outside_mass_lp(walk, A)
    res['D1'] = (round(A_ext, 6) == A, round(out_mass, 6))
    c0 = chains[0]
    Hs = [tuple(int(x) for x in solve_h(D, c - c0)) for c in chains]
    chain_set = {tuple(c) for c in chains}
    # D2 + falsification arm
    bf = brute_force(c0, D, B, beq)
    if bf is None:
        res['D2'] = (A == int(np.abs(c0).sum()) and m == 1, False)
        res['arm'] = (0, 0, None)
        res['armB'] = (0, 0, 0)
    else:
        cm, Hc, sm, Hsupp, edge_c, edge_s, grid, conv, supp, nonc = bf
        bm = nonc.min()
        HB = [tuple(g) for g in grid[nonc == bm]]
        gi = {tuple(g): i for i, g in enumerate(grid)}
        bbad, btot = closure_violations(HB, lambda h: int(nonc[gi[h]]), int(bm))
        res['armB'] = (bbad, btot, int(set(HB) != set(Hs)))
        res['D2'] = (cm == A and set(Hc) == set(Hs), edge_c)
        gidx = {tuple(g): i for i, g in enumerate(grid)}
        sv = lambda h: int(supp[gidx[h]])
        bad_s, tot_s = closure_violations(Hsupp, sv, sm)
        res['arm'] = (bad_s, tot_s, (sm, len(Hsupp), edge_s, sm < A, set(Hsupp) != set(Hs)))
    if m < 2:
        return res
    # test 2: v/^ in h coordinates
    def cval(h):
        return (c0 + D @ np.array(h, dtype=np.int64))
    bad_h = tot = 0
    bad_c = 0
    for i, j in itertools.combinations(range(m), 2):
        tot += 1
        hj = tuple(max(x, y) for x, y in zip(Hs[i], Hs[j]))
        hm = tuple(min(x, y) for x, y in zip(Hs[i], Hs[j]))
        cj, cm_ = cval(hj), cval(hm)
        okh = (is_min_convex(cj, B, beq, A) and is_min_convex(cm_, B, beq, A)
               and tuple(cj) in chain_set and tuple(cm_) in chain_set)
        bad_h += (not okh)
        # contrast: coefficient-wise
        kj = np.maximum(chains[i], chains[j])
        km = np.minimum(chains[i], chains[j])
        okc = is_min_convex(kj, B, beq, A) and is_min_convex(km, B, beq, A)
        bad_c += (not okc)
    res.update(pairs=tot, bad_h=bad_h, bad_c=bad_c, shape=lattice_shape(Hs), H=Hs,
               cubes=[cc for cc, _ in cubes])
    return res


def is_staircase(walk):
    xs, ys, zs = zip(*walk)
    return len(walk) == 6 and all(max(a) - min(a) == 1 for a in (xs, ys, zs))


def fmt(d):
    return "{" + ", ".join(f"{k}: {v}" for k, v in sorted(d.items(), key=lambda kv: str(kv[0]))) + "}"


def main():
    T0 = time.time()
    lines = [PREREG, "== readouts =="]
    summary = {}
    all_walk_check = {}
    for L in (6, 8, 10):
        t0 = time.time()
        walks = gen_walks(L)
        orb = orbits(walks)
        reps = sorted(orb)
        n_cov = sum(len(v) for v in orb.values())
        agg = dict(orbits=len(reps), walks=len(walks), covered=n_cov)
        m_dist_w, m_dist_o = {}, {}
        pairs_o = pairs_w = bad_h_o = bad_h_w = bad_c_o = bad_c_w = 0
        shapes = {}
        d1_bad = d2_bad = d2_edge = selftest_bad = 0
        arm_bad_o = arm_tot_o = arm_bad_w = arm_tot_w = 0
        arm_diff_sets = arm_smaller = arm_edge = 0
        armB_bad = armB_tot = armB_diff = armB_orb_bad = 0
        m2_orbits = m2_walks = 0
        stair_gate = []
        c_counterexample = None
        for r in reps:
            w = r
            sz = len(orb[r])
            res = process(w)
            m = res['m']
            m_dist_o[m] = m_dist_o.get(m, 0) + 1
            m_dist_w[m] = m_dist_w.get(m, 0) + sz
            selftest_bad += res['cube_selftest'][1]
            d1_bad += (not res['D1'][0]) or res['D1'][1] > 1e-9
            d2_bad += not res['D2'][0]
            d2_edge += bool(res['D2'][1])
            ab, at, info = res['arm']
            arm_bad_o += ab
            arm_tot_o += at
            arm_bad_w += ab * sz
            arm_tot_w += at * sz
            bb, bt, bd = res['armB']
            armB_bad += bb
            armB_tot += bt
            armB_diff += bd
            armB_orb_bad += (bb > 0)
            if info is not None:
                arm_edge += bool(info[2])
                arm_smaller += bool(info[3])
                arm_diff_sets += bool(info[4])
            if m < 2:
                continue
            m2_orbits += 1
            m2_walks += sz
            pairs_o += res['pairs']
            pairs_w += res['pairs'] * sz
            bad_h_o += res['bad_h']
            bad_h_w += res['bad_h'] * sz
            bad_c_o += res['bad_c']
            bad_c_w += res['bad_c'] * sz
            s = res['shape']
            key = (s['m'], s['chain'], s['hasse'], s['P'], s['P_name'], s['rank_profile'], s['steps'])
            e = shapes.setdefault(key, [0, 0, None])
            e[0] += 1
            e[1] += sz
            if e[2] is None:
                e[2] = (w, res['H'], res['cubes'])
            if L == 6:
                # staircase gate: find any walk in the orbit that is a staircase
                st = any(is_staircase(x) for x in orb[r])
                stair_gate.append((st, s['m'], s['chain'], res['H']))
            if res['bad_c'] and c_counterexample is None and L == 6:
                c_counterexample = w
        dt = time.time() - t0
        lines.append("")
        lines.append(f"-- L={L} --  [{dt:.1f}s]")
        lines.append(f"  walks {len(walks)} · O_h orbits {len(reps)} · covered by orbits {n_cov}"
                     f" ({'all' if n_cov == len(walks) else 'MISSING'})")
        lines.append(f"  multiplicity by orbit rep {fmt(m_dist_o)}")
        lines.append(f"  multiplicity by walk (orbit-weighted) {fmt(m_dist_w)}")
        lines.append(f"  m>=2: {m2_orbits} orbits covering {m2_walks} walks")
        lines.append(f"  cube d.d=0 selftest bad: {selftest_bad}")
        lines.append(f"  D1 (margin-2 LP: A_min unchanged and zero outside mass at cost A_min) "
                     f"failures: {d1_bad}/{len(reps)} orbits")
        lines.append(f"  D2 (brute force h in {{-3..3}}^cubes == DFS set, convex min == A_min) "
                     f"failures: {d2_bad}/{len(reps)} · minimizer on |h|=3 edge: {d2_edge}")
        lines.append(f"  TEST v/^ in h: violations {bad_h_o}/{pairs_o} pairs (orbit reps) · "
                     f"{bad_h_w}/{pairs_w} (orbit-weighted)")
        lines.append(f"  CONTRAST coefficient-wise min/max on c: violations {bad_c_o}/{pairs_o} (reps) · "
                     f"{bad_c_w}/{pairs_w} (weighted)")
        lines.append(f"  ARM support-count cost: violations {arm_bad_o}/{arm_tot_o} pairs (reps) · "
                     f"{arm_bad_w}/{arm_tot_w} (weighted) · orbits whose support-argmin set != "
                     f"L1-argmin set: {arm_diff_sets} · support-min < A_min: {arm_smaller} · "
                     f"support argmin on |h|=3 edge: {arm_edge}")
        lines.append(f"  ARM B (post hoc, added after ARM came out 0) cost sum_f ||c(f)|-1| on h in "
                     f"{{-3..3}}^cubes, all orbits: violations {armB_bad}/{armB_tot} pairs (reps) · "
                     f"orbits with >=1 violation {armB_orb_bad}/{len(reps)} · argmin set != L1-argmin set: {armB_diff}")
        lines.append("  lattice shapes (m, chain?, Hasse edges, |P|, P, rank profile, cover steps (L1,Linf))"
                     " -> orbits / walks:")
        for key, (no, nw, ex) in sorted(shapes.items(), key=lambda kv: (kv[0][0], str(kv[0]))):
            m, ch, hs, P, pn, prof, steps = key
            lines.append(f"    m={m} chain={ch} hasse={hs} |P|={P} P={pn} ~ {J_name(pn, P)} "
                         f"rank={prof} steps={steps} -> {no} / {nw}")
            if m >= 5 or L == 6:
                wex, Hex, cubes = ex
                lines.append(f"       example walk {wex}")
                lines.append(f"       cubes {cubes}")
                lines.append(f"       h vectors {Hex}")
        if L == 6:
            ok = (all(m == 2 and ch for _, m, ch, _ in stair_gate)
                  and all(sorted(H) == [(0,), (1,)] or sorted(H) == [(-1,), (0,)]
                          for _, _, _, H in stair_gate)
                  and any(st for st, _, _, _ in stair_gate))
            lines.append(f"  HAND GATE (staircase -> h in {{0, 1_cube}}, 2-chain): "
                         f"{'PASS' if ok else 'FAIL'}  ({len(stair_gate)} m>=2 orbits, staircase present in "
                         f"{sum(st for st, *_ in stair_gate)})")
            if c_counterexample:
                lines.append(f"  contrast counterexample (first L=6 rep): {c_counterexample}")
        summary[L] = (bad_h_o, pairs_o, bad_h_w, pairs_w, bad_c_o, bad_c_w, arm_bad_o, arm_tot_o,
                      armB_bad, armB_tot)
        print("\n".join(lines[-12:]), flush=True)

    # O_h invariance check: L=6 and L=8 all walks (not only reps)
    lines.append("")
    lines.append("-- O_h invariance check: every walk at L=6,8 (not only reps) --")
    for L in (6, 8):
        bh = bc = tp = 0
        for w in gen_walks(L):
            r = process(w)
            if r['m'] >= 2:
                bh += r['bad_h']
                bc += r['bad_c']
                tp += r['pairs']
        lines.append(f"  L={L}: v/^ in h violations {bh}/{tp} · coefficient-wise {bc}/{tp} "
                     f"(compare orbit-weighted rows above)")

    lines.append("")
    lines.append("== summary ==")
    for L, (bo, po, bw, pw, co, cw, ab, at, bb, bt) in summary.items():
        lines.append(f"  L={L}: h-lattice violations {bo}/{po} reps, {bw}/{pw} weighted · "
                     f"c-coefficient violations {co}/{po} reps, {cw}/{pw} weighted · "
                     f"support-cost arm {ab}/{at} reps · arm B {bb}/{bt} reps")
    lines.append(f"  total wall time {time.time() - T0:.1f}s")
    out = os.path.join(HERE, "do_minimal_fillings_form_a_lattice_in_volume_coordinates_results.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[-8:]))


if __name__ == "__main__":
    main()
