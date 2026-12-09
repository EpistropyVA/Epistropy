# -*- coding: utf-8 -*-
"""
does_loop_reversal_fix_filling_orbits_and_what_is_max_poset_at_twelve.py

What is computed
  (1) L = 12 extension of the minimal-filling lattice census on Z^3
      self-avoiding closed walks: walks, O_h orbits (original convention:
      rooted directed walks at the origin, O_h acting, traversal order kept),
      multiplicity m (number of minimal fillings) weighted by walks,
      (m, |P|) with |P| := number of bbox cubes whose h-span > 0
      ("touched cubes", the convention of
      does_the_filling_lattice_need_a_height_beyond_one.py), the size of the
      join-irreducible poset JI of the h-lattice (reported separately, it is
      not the same number), max |P|, max m, per-loop max h-span.
      L = 6, 8, 10 are recomputed by the same pipeline as a reconciliation gate.
  (2) Loop reversal gamma -> gamma-bar on oriented loops (equivalence:
      translation + cyclic shift of the start point), and on orbits of
      oriented loops under O_h (48) and O (24 rotations), split m = 1 / m >= 2;
      for m >= 2 cross-tabulated with JI ~= JI^op (J(JI) self-dual).
      L = 4, 6, 8, 10, 12.

Method
  m, touched, spans, JI depend only on the unoriented unrooted polygon up to
  O_h (reversal sends c -> -c, O_h maps minimal fillings bijectively), so the
  filling machinery runs once per O_h class of polygons (translation +
  cyclic shift + reversal + O_h), weighted by 2L x (#polygons in the class)
  rooted directed walks. Filling machinery reused (imported, not modified):
  do_minimal_fillings_form_a_lattice_in_volume_coordinates.py : setup,
  solve_h, lattice_shape, outside_mass_lp (D1), apply_g, OH, orbits, canon;
  does_loop_length_convert_to_body_count.py : gen_walks, min_area;
  minimal_fillings_form_a_distributive_lattice.py : enumerate_min_chains.
  D2 (brute force h in {-3..3}^(bbox cubes), convex cost) is re-implemented
  here in chunks (the original materialises 7^nC rows at once; nC reaches 8
  at L = 12), compared as a set with the DFS output, for every class and L.
  Canonical forms for (2): a loop is the sorted tuple of directed edges
  (u, v) after translating the componentwise-min vertex to the origin; this
  quotients translation and cyclic shift simultaneously. Group elements act
  on that edge set, then the result is re-normalised. Reversal = swap (u, v)
  in every edge, applied before canonicalisation.

Scope
  d = 3, L in {4, 6, 8, 10, 12}; fillings restricted to the loop bbox with
  face coefficients in {-1, 0, 1} (sibling convention), checked by D1
  (margin-2 LP) and D2 (|h| <= 3).
"""

import itertools
import os
import sys
import time
import collections
import pickle
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import do_minimal_fillings_form_a_lattice_in_volume_coordinates as Z  # noqa: E402
from does_loop_length_convert_to_body_count import gen_walks, min_area  # noqa: E402
from minimal_fillings_form_a_distributive_lattice import enumerate_min_chains  # noqa: E402

PREREG = """\
Does loop reversal fix filling orbits, and what is max |P| at L = 12?

== pre-registration (written into this header before any L = 12 or reversal readout) ==
Reconciliation gate (reuse must reproduce, else the run is invalid):
  L=6 walks 264, O_h orbits 7, m by walk {1:216, 2:48};
  L=8 walks 3312, orbits 76, {1:2256, 2:864, 3:192};
  (m, |P|) L=6 {(2,1):48}; L=8 {(2,1):864, (3,2):192};
  L=10 {(2,1):13440, (3,2):6240, (4,2):480, (4,3):240, (5,3):480, (6,4):240}.
Readout 1, FAIL cells:
  (a) max |P| at L=6/8/10 is 1/2/4; "strict doubling" predicts 8 at L=12.
      FAIL cell = measured max |P| (touched cubes) at L=12 != 8.
  (b) per-cube h-span <= 1 held for all loops at L <= 10.
      FAIL cell = some loop at L=12 with a cube of span >= 2 (first one reported).
Readout 2, hand-computed gates:
  L=4 unit square: 1 oriented-loop orbit under O_h and under O, reversal
  lands in the same orbit in both (180 deg rotation about an in-plane axis).
  L=6 staircase hexagon (m=2, P = single point): under O_h reversal lands in
  the same orbit. Under O: not predicted, reported as measured.
  Oriented-loop level: gamma-bar = gamma is expected to have 0 solutions
  (as a 1-chain gamma-bar = -gamma != gamma); FAIL cell = any solution
  (would mean the canonical form is broken).
Non-predictions: no prediction on the reversal-orbit counts or on the
  self-dual cross-table.
"""

ROT = [g for g in Z.OH
       if round(np.linalg.det(np.array([[g[1][i] * (1 if g[0][i] == j else 0)
                                         for j in range(3)] for i in range(3)]))) == 1]
assert len(Z.OH) == 48 and len(ROT) == 24


# ---------------------------------------------------------------------------
# canonical forms
# ---------------------------------------------------------------------------

def norm_dir(edges):
    mx = min(min(u[0], v[0]) for u, v in edges)
    my = min(min(u[1], v[1]) for u, v in edges)
    mz = min(min(u[2], v[2]) for u, v in edges)
    return tuple(sorted(((u[0] - mx, u[1] - my, u[2] - mz), (v[0] - mx, v[1] - my, v[2] - mz))
                        for u, v in edges))


def walk_dir_edges(w):
    L = len(w)
    return [(w[i], w[(i + 1) % L]) for i in range(L)]


def unoriented(key):
    return tuple(sorted(tuple(sorted(e)) for e in key))


def act(g, key):
    return norm_dir([(Z.apply_g(g, u), Z.apply_g(g, v)) for u, v in key])


def rev(key):
    return tuple(sorted((v, u) for u, v in key))


def orbit_partition(keys, G, actfn):
    """orbit id for every key in `keys` (a set closed under G)."""
    oid = {}
    reps = []
    for k in sorted(keys):
        if k in oid:
            continue
        i = len(reps)
        reps.append(k)
        for g in G:
            im = actfn(g, k)
            assert im in keys
            oid[im] = i
    return oid, reps


def act_und(g, ukey):
    return unoriented(norm_dir([(Z.apply_g(g, u), Z.apply_g(g, v)) for u, v in ukey]))


# ---------------------------------------------------------------------------
# posets
# ---------------------------------------------------------------------------

def ji_poset(H):
    m = len(H)
    lt = [[i != j and Z.leq(H[i], H[j]) for j in range(m)] for i in range(m)]
    covers = [(i, j) for i in range(m) for j in range(m)
              if lt[i][j] and not any(lt[i][k] and lt[k][j] for k in range(m))]
    lower = collections.Counter(j for _, j in covers)
    ji = [j for j in range(m) if lower[j] == 1]
    n = len(ji)
    rel = {(a, b) for a in range(n) for b in range(n) if lt[ji[a]][ji[b]]}
    return n, rel


def iso(n, ra, rb):
    if len(ra) != len(rb):
        return False
    up_a = [sum(1 for (x, y) in ra if x == i) for i in range(n)]
    dn_a = [sum(1 for (x, y) in ra if y == i) for i in range(n)]
    up_b = [sum(1 for (x, y) in rb if x == i) for i in range(n)]
    dn_b = [sum(1 for (x, y) in rb if y == i) for i in range(n)]
    if sorted(zip(up_a, dn_a)) != sorted(zip(up_b, dn_b)):
        return False
    img = [None] * n
    used = [False] * n

    def rec(i):
        if i == n:
            return True
        for t in range(n):
            if used[t] or (up_a[i], dn_a[i]) != (up_b[t], dn_b[t]):
                continue
            ok = True
            for j in range(i):
                if ((j, i) in ra) != ((img[j], t) in rb) or ((i, j) in ra) != ((t, img[j]) in rb):
                    ok = False
                    break
            if not ok:
                continue
            img[i] = t
            used[t] = True
            if rec(i + 1):
                return True
            used[t] = False
        img[i] = None
        return False

    return rec(0)


# ---------------------------------------------------------------------------
# per-polygon-class processing
# ---------------------------------------------------------------------------

def d2_chunked(c0, D, K=3, chunk=500000):
    nC = D.shape[1]
    base = 2 * K + 1
    total = base ** nC
    best = None
    arg = []
    pw = base ** np.arange(nC - 1, -1, -1, dtype=np.int64)
    c0f = c0.astype(np.float64)
    DTf = D.T.astype(np.float64)
    for s in range(0, total, chunk):
        idx = np.arange(s, min(total, s + chunk), dtype=np.int64)
        grid = (idx[:, None] // pw[None, :]) % base - K
        # float64 BLAS matmul; entries are small integers (|.| <= 6*K+1), exact
        cost = np.rint(np.abs(c0f[None, :] + grid.astype(np.float64) @ DTf).sum(axis=1)).astype(np.int64)
        cm = int(cost.min())
        if best is None or cm < best:
            best, arg = cm, []
        if cm == best:
            arg.extend(tuple(int(x) for x in r) for r in grid[cost == cm])
    edge = any(max(abs(x) for x in h) == K for h in arg)
    return best, set(arg), edge


def process(walk):
    A_f = min_area(walk)
    A = int(round(A_f))
    assert abs(A_f - A) < 1e-9
    prob, cubes, D, B, beq = Z.setup(walk)
    chains = [np.array(c, dtype=np.int64) for c in enumerate_min_chains(prob, A_f)]
    m = len(chains)
    A_ext, out_mass = Z.outside_mass_lp(walk, A)
    d1_ok = round(A_ext, 6) == A and round(out_mass, 6) <= 1e-9
    c0 = chains[0]
    Hs = [tuple(int(x) for x in Z.solve_h(D, c - c0)) for c in chains]
    nC = D.shape[1]
    if nC == 0:
        d2_ok, d2_edge = (m == 1), False
    else:
        cm, argset, d2_edge = d2_chunked(c0, D)
        d2_ok = (cm == A and argset == set(Hs))
    res = dict(A=A, m=m, nC=nC, d1=d1_ok, d2=d2_ok, d2_edge=d2_edge)
    if m >= 2:
        spans = [max(h[i] for h in Hs) - min(h[i] for h in Hs) for i in range(nC)]
        n, rel = ji_poset(Hs)
        relop = {(b, a) for (a, b) in rel}
        res.update(maxspan=max(spans), touched=sum(1 for s in spans if s > 0),
                   JI=n, selfdual=iso(n, rel, relop), H=Hs,
                   cubes=[cc for cc, _ in cubes])
    else:
        res.update(maxspan=0, touched=0, JI=0, selfdual=True)
    return res


def fmt(d):
    return "{" + ", ".join(f"{k}: {v}" for k, v in sorted(d.items())) + "}"


def main():
    T0 = time.time()
    out = [PREREG, "== readouts =="]

    def log(s=""):
        print(s, flush=True)
        out.append(s)

    EXPECT_W = {6: 264, 8: 3312}
    EXPECT_O = {6: 7, 8: 76}
    EXPECT_M = {6: {1: 216, 2: 48}, 8: {1: 2256, 2: 864, 3: 192}}
    EXPECT_MP = {6: {(2, 1): 48}, 8: {(2, 1): 864, (3, 2): 192},
                 10: {(2, 1): 13440, (3, 2): 6240, (4, 2): 480, (4, 3): 240, (5, 3): 480, (6, 4): 240}}
    gate = []
    rev_rows = []
    Ls = tuple(int(x) for x in sys.argv[1:]) or (4, 6, 8, 10, 12)
    for L in Ls:
        t0 = time.time()
        walks = gen_walks(L)
        W = len(walks)
        # original-convention O_h orbits of rooted directed walks: by direct
        # orbit marking for L <= 10 (cross-checked against the original canon()
        # for L <= 8), and for every L via stabilisers (below), asserted equal.
        n_rooted_mark = None
        if L <= 10:
            wset = set(walks)
            seen = set()
            n_rooted_mark = 0
            for w in walks:
                if w in seen:
                    continue
                n_rooted_mark += 1
                for g in Z.OH:
                    im = tuple(Z.apply_g(g, p) for p in w)
                    assert im in wset
                    seen.add(im)
            del seen, wset
            if L <= 8:
                assert len(Z.orbits(walks)) == n_rooted_mark
        # oriented loops and polygons
        okeys = {}
        for w in walks:
            k = norm_dir(walk_dir_edges(w))
            if k not in okeys:
                okeys[k] = w
        del walks
        n_or = len(okeys)
        assert n_or * L == W, (n_or, L, W)
        # gamma-bar = gamma at oriented level
        n_fix = sum(1 for k in okeys if rev(k) == k)
        # polygon O_h classes
        polys = {}
        for k, w in okeys.items():
            polys.setdefault(unoriented(k), w)
        n_poly = len(polys)
        assert n_poly * 2 * L == W
        poly_oid, poly_reps = orbit_partition(set(polys), Z.OH, act_und)
        cls_size = collections.Counter(poly_oid.values())
        # rooted directed walk <-> (polygon, directed edge); O_h x translations
        # orbits = sum over polygon classes of stabiliser orbits on the 2L
        # directed edges of the class representative.
        n_rooted_orb = 0
        for pk in poly_reps:
            dedges = set()
            for u, v in pk:
                dedges.add((u, v))
                dedges.add((v, u))
            stab = []
            for g in Z.OH:
                pts = [(Z.apply_g(g, u), Z.apply_g(g, v)) for u, v in pk]
                t = tuple(-min(min(a[i], b[i]) for a, b in pts) for i in range(3))
                im = tuple(sorted(tuple(sorted((tuple(a[i] + t[i] for i in range(3)),
                                                 tuple(b[i] + t[i] for i in range(3)))))
                                  for a, b in pts))
                if im == pk:
                    stab.append((g, t))
            left = set(dedges)
            while left:
                u, v = left.pop()
                n_rooted_orb += 1
                for g, t in stab:
                    gu = tuple(Z.apply_g(g, u)[i] + t[i] for i in range(3))
                    gv = tuple(Z.apply_g(g, v)[i] + t[i] for i in range(3))
                    assert (gu, gv) in dedges
                    left.discard((gu, gv))
        if n_rooted_mark is not None:
            assert n_rooted_mark == n_rooted_orb, (n_rooted_mark, n_rooted_orb)
        # filling machinery once per polygon class
        cls = {}
        d1_bad = d2_bad = d2_edge = 0
        first_span2 = None
        # resumable per-class cache (the L = 12 run exceeds one 10-minute
        # foreground slot); cache lives in the system temp dir, keyed by the
        # canonical polygon, and only memoises process() output.
        cache_path = os.path.join(tempfile.gettempdir(), f"loop_reversal_cache_L{L}.pkl")
        cache = {}
        if os.path.exists(cache_path):
            with open(cache_path, "rb") as f:
                cache = pickle.load(f)
        t_save = time.time()
        for i, pk in enumerate(poly_reps):
            if pk in cache:
                r = cache[pk]
            else:
                r = process(polys[pk])
                cache[pk] = r
                if time.time() - t_save > 30:
                    with open(cache_path, "wb") as f:
                        pickle.dump(cache, f)
                    t_save = time.time()
                    print(f"    [L={L}] {i + 1}/{len(poly_reps)} classes", flush=True)
            cls[i] = r
            d1_bad += not r['d1']
            d2_bad += not r['d2']
            d2_edge += r['d2_edge']
            if r['maxspan'] >= 2 and first_span2 is None:
                first_span2 = (polys[pk], r['cubes'], r['H'])
        with open(cache_path, "wb") as f:
            pickle.dump(cache, f)
        mW = collections.Counter()
        mP = collections.Counter()
        mJ = collections.Counter()
        spanW = collections.Counter()
        for i, r in cls.items():
            wt = cls_size[i] * 2 * L
            mW[r['m']] += wt
            if r['m'] >= 2:
                mP[(r['m'], r['touched'])] += wt
                mJ[(r['m'], r['JI'])] += wt
                spanW[r['maxspan']] += wt
        dt = time.time() - t0
        log("")
        log(f"-- L={L} --  [{dt:.1f}s]")
        log(f"  walks {W} · O_h orbits of rooted directed walks (original convention) {n_rooted_orb}"
            f" · oriented loops (mod translation+cyclic shift) {n_or} · polygons {n_poly}"
            f" · O_h polygon classes (also mod reversal) {len(poly_reps)}")
        log(f"  D1 failures {d1_bad}/{len(poly_reps)} · D2 (chunked brute force |h|<=3, set == DFS) "
            f"failures {d2_bad}/{len(poly_reps)} · D2 minimiser on |h|=3 edge {d2_edge}")
        log(f"  multiplicity by walk {fmt(mW)}")
        log(f"  (m, |P| = touched cubes) by walk {fmt(mP)}")
        log(f"  (m, |JI| = join-irreducibles) by walk {fmt(mJ)}")
        if mP:
            log(f"  max |P| (touched) {max(p for _, p in mP)} · max |JI| {max(j for _, j in mJ)}"
                f" · max m {max(mW)}")
        log(f"  per-loop max h-span (m>=2) by walk {fmt(spanW)}")
        if first_span2:
            log(f"  FIRST span>=2: walk {first_span2[0]} cubes {first_span2[1]} H {first_span2[2]}")
        # reconciliation
        if L in EXPECT_W:
            gate.append((L, 'walks', W == EXPECT_W[L]))
            gate.append((L, 'orbits', n_rooted_orb == EXPECT_O[L]))
            gate.append((L, 'm', dict(mW) == EXPECT_M[L]))
        if L in EXPECT_MP:
            gate.append((L, '(m,P)', dict(mP) == EXPECT_MP[L]))
        if L == 12:
            maxP = max(p for _, p in mP)
            log(f"  PREREG (a) max |P| == 8 ? measured {maxP} -> {'PASS' if maxP == 8 else 'FAIL'}")
            log(f"  PREREG (b) span <= 1 ? {'PASS' if first_span2 is None else 'FAIL'}")
        # reversal on oriented-loop orbits
        log(f"  reversal, oriented level: loops with gamma-bar == gamma: {n_fix}/{n_or}")
        pidx = poly_oid
        for gname, G in (("O_h", Z.OH), ("O", ROT)):
            oid, reps = orbit_partition(set(okeys), G, act)
            tab = collections.Counter()
            cross = collections.Counter()
            for j, k in enumerate(reps):
                r = cls[pidx[unoriented(k)]]
                mcls = "m=1" if r['m'] == 1 else "m>=2"
                selfrev = oid[rev(k)] == j
                tab[(mcls, "self" if selfrev else "paired")] += 1
                if r['m'] >= 2:
                    cross[("self-rev" if selfrev else "paired", "P~P^op" if r['selfdual'] else "P!~P^op")] += 1
            for mcls in ("m=1", "m>=2"):
                s, p = tab[(mcls, "self")], tab[(mcls, "paired")]
                rev_rows.append((L, gname, mcls, s + p, s, p // 2))
                log(f"  reversal {gname} {mcls}: orbits {s + p} · self-reverse {s} · paired orbits {p}"
                    f" ({p // 2} pairs)")
            log(f"  reversal {gname} m>=2 cross (reversal x JI self-dual): {fmt(cross)}")
            if L == 4:
                gate.append((4, f'hand {gname}', tab[("m=1", "self")] == 1 and tab[("m=1", "paired")] == 0))
            if L == 6:
                stair = [k for k in reps if cls[pidx[unoriented(k)]]['m'] == 2]
                selfs = [oid[rev(k)] == oid[k] for k in stair]
                log(f"  L=6 staircase under {gname}: {len(stair)} oriented orbits, self-reverse {selfs}")
                if gname == "O_h":
                    gate.append((6, 'hand O_h staircase', all(selfs) and len(stair) >= 1))
        out_mid = os.path.join(HERE, "does_loop_reversal_fix_filling_orbits_and_what_is_max_poset_at_twelve_results.txt")
        with open(out_mid, "w", encoding="utf-8") as f:
            f.write("\n".join(out) + "\n")
    log("")
    log("== gates ==")
    for L, name, ok in gate:
        log(f"  L={L} {name}: {'PASS' if ok else 'FAIL'}")
    log(f"  reconciliation overall: {'PASS' if all(ok for *_, ok in gate) else 'FAIL'}")
    log("")
    log("== reversal table (L, group, m-class, orbits, self-reverse, pairs) ==")
    for row in rev_rows:
        log("  " + " | ".join(str(x) for x in row))
    log(f"  total wall time {time.time() - T0:.1f}s")
    with open(os.path.join(HERE, "does_loop_reversal_fix_filling_orbits_and_what_is_max_poset_at_twelve_results.txt"),
              "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
