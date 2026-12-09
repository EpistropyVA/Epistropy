# -*- coding: utf-8 -*-
"""
is_every_filling_poset_a_single_octant_corner_stack.py

What is computed
  For every O_h polygon class with m >= 2 minimal fillings of self-avoiding
  closed walks on Z^3, L = 6, 8, 10, 12:
    P  := join-irreducibles of the filling lattice M in volume coordinates
          h : bbox cubes -> Z, shifted to the minimum (values in {0,1}),
          order = inclusion of supports; each P element carries the cube set
          it flips first (support minus support of its unique lower cover).
    D1 box      : P ~= [a]x[b]x[c] (product of chains, a<=b<=c, abc = |P|)
                  and |J(P)| = MacMahon PP(a,b,c).
    D2 octant   : for every connected block B of P (component of the Hasse
                  graph), which s in {+-1}^3 make the P order on B EXACTLY the
                  product order c <=_s c' <=> s_i c_i <= s_i c'_i (all i),
                  restricted to the representative cubes (lower corners).
                  Elements flipping >1 cube are flagged; all representative
                  choices are tried and reported as any/all.
    D3          : |J(P)| vs prod_B |J(B)| vs m (Birkhoff survival gate).
    Control     : for blocks of size >= 3, the fraction of label permutations
                  (same Hasse shape, cube coordinates re-assigned bijectively)
                  that still pass D2 -- measures how much D2 discriminates.
    Observation : fraction of Hasse edges whose two representative cubes are
                  face-adjacent.

Method
  Per-class filling data (list of h vectors H, bbox cube lower corners) is read
  from the memo cache of
  does_loop_reversal_fix_filling_orbits_and_what_is_max_poset_at_twelve.py
  (system temp dir, loop_reversal_cache_L{L}.pkl). Gates on the reuse:
  (g1) for L = 6, 8 every class is recomputed fresh by that script's process()
       and compared with the cache (m, H);
  (g2) walk-weighted (m, |JI|) (class weight = |O_h orbit| x 2L) must equal the
       '(m, |JI| = join-irreducibles) by walk' line of that script's results.

Scope
  d = 3, L in {6, 8, 10, 12}, m >= 2 classes only; fillings restricted to the
  loop bbox as in the sibling scripts. Cube coordinates = lower corners.
"""

import itertools
import os
import sys
import time
import pickle
import tempfile
import collections
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import does_loop_reversal_fix_filling_orbits_and_what_is_max_poset_at_twelve as R  # noqa: E402
import do_minimal_fillings_form_a_lattice_in_volume_coordinates as Z  # noqa: E402

OUT = os.path.join(HERE, "is_every_filling_poset_a_single_octant_corner_stack_results.txt")

PREREG = """\
Is every filling poset a single-octant corner stack?

== pre-registration (written before any readout) ==
Hypothesis H2 (D2): for every m >= 2 class at L = 6..12, every connected block
  B of P is the restriction of <=_s to its representative cubes for some s.
  FAIL cell: a block for which none of the 8 s works (first counterexample
  reported with cube coordinates and Hasse edges).
D1 expectation (hand-computed upstream): the box classes are exactly those with
  (m, |P|) in {(2,1),(3,2),(4,3),(5,4),(6,4),(10,6),(20,8)}; (20,8) is
  [2]x[2]x[2]. FAIL cell: a class in these 7 cells that is not a box, or a box
  class outside them.
Hand gate: L = 6 staircase hexagon: P = single point, box 1x1x1, D2 holds for
  all 8 s.
Empty-gate check (argued before running): a block of size 1 passes for all 8 s;
  a connected block of size 2 is a 2-chain on two distinct cubes and passes for
  s_i = sign(c'_i - c_i) -- so D2 is vacuous on blocks of size <= 2. Size-3
  blocks are NOT automatically passed (e.g. chain a<b<c with a_x<b_x>c_x fails,
  V/Lambda need the two tops/bottoms s-incomparable). The discriminating
  readout is therefore the pass rate on blocks of size >= 3 and, separately,
  >= 4; the permutation control reports how often a random re-labelling of the
  same cubes would pass.
Survival gate D3: |J(P)| == prod |J(B)| == m for every class (Birkhoff);
  any inequality means the pipeline is broken.
Reuse gates g1, g2 (see docstring) must PASS, else the run is invalid.
Non-predictions: whether blocks of one loop share s; the permutation-control
  rates; face-adjacency of Hasse edges.
"""


# ---------------------------------------------------------------------------
# posets
# ---------------------------------------------------------------------------

def lattice_P(H, cubes):
    nC = len(cubes)
    hmin = tuple(min(h[i] for h in H) for i in range(nC))
    Hs = set(tuple(h[i] - hmin[i] for i in range(nC)) for h in H)
    assert hmin in set(tuple(h) for h in H), "no minimum element"
    assert all(v in (0, 1) for h in Hs for v in h)
    S = [frozenset(i for i in range(nC) if h[i]) for h in Hs]
    Sset = set(S)
    for a in S:                      # closed under union / intersection
        for b in S:
            assert a | b in Sset and a & b in Sset
    lower_covers = {}
    for x in S:
        below = [y for y in S if y < x]
        lower_covers[x] = [y for y in below if not any(y < z < x for z in below)]
    ji = sorted([x for x in S if len(lower_covers[x]) == 1], key=lambda s: (len(s), sorted(s)))
    flips = [sorted(x - lower_covers[x][0]) for x in ji]
    n = len(ji)
    lt = {(a, b) for a in range(n) for b in range(n) if ji[a] < ji[b]}
    # partition check: flip sets partition the touched cubes
    touched = set().union(*S) if S else set()
    allflip = [c for f in flips for c in f]
    part_ok = sorted(allflip) == sorted(touched)
    return n, lt, flips, len(S), part_ok


def hasse(n, lt):
    return [(a, b) for (a, b) in lt if not any((a, k) in lt and (k, b) in lt for k in range(n))]


def blocks_of(n, lt):
    par = list(range(n))

    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for a, b in lt:
        par[f(a)] = f(b)
    comp = collections.defaultdict(list)
    for i in range(n):
        comp[f(i)].append(i)
    return sorted(comp.values(), key=lambda B: (-len(B), B))


def count_ideals(elems, lt):
    elems = list(elems)
    k = len(elems)
    cnt = 0
    for mask in range(1 << k):
        I = {elems[i] for i in range(k) if mask >> i & 1}
        if all(a in I for (a, b) in lt if b in I and a in elems):
            cnt += 1
    return cnt


def macmahon(a, b, c):
    p = Fraction(1)
    for i in range(1, a + 1):
        for j in range(1, b + 1):
            for k in range(1, c + 1):
                p *= Fraction(i + j + k - 1, i + j + k - 2)
    assert p.denominator == 1
    return int(p)


def box_poset(a, b, c):
    pts = list(itertools.product(range(a), range(b), range(c)))
    n = len(pts)
    lt = {(i, j) for i in range(n) for j in range(n)
          if i != j and all(pts[i][t] <= pts[j][t] for t in range(3))}
    return n, lt


def which_box(n, lt):
    for a in range(1, n + 1):
        for b in range(a, n + 1):
            if n % (a * b):
                continue
            c = n // (a * b)
            if c < b:
                continue
            nb, ltb = box_poset(a, b, c)
            if R.iso(n, lt, ltb):
                return (a, b, c)
    return None


SIGNS = list(itertools.product((1, -1), repeat=3))


def sstr(s):
    return "".join("+" if x > 0 else "-" for x in s)


def d2_ok(B, lt, coord, s):
    for a in B:
        for b in B:
            if a == b:
                continue
            ca, cb = coord[a], coord[b]
            le = all(s[i] * ca[i] <= s[i] * cb[i] for i in range(3)) and ca != cb
            if le != ((a, b) in lt):
                return False
    return True


def d2_signs(B, lt, coord):
    return [s for s in SIGNS if d2_ok(B, lt, coord, s)]


def perm_control(B, lt, coord):
    """fraction of bijective re-assignments of B's coordinates passing D2."""
    cs = [coord[x] for x in B]
    tot = ok = 0
    for perm in itertools.permutations(range(len(B))):
        c2 = {B[i]: cs[perm[i]] for i in range(len(B))}
        tot += 1
        ok += any(d2_ok(B, lt, c2, s) for s in SIGNS)
    return ok, tot


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def walk_from_poly(pk):
    adj = collections.defaultdict(list)
    for u, v in pk:
        adj[u].append(v)
        adj[v].append(u)
    start = min(adj)
    w = [start]
    prev, cur = None, start
    while True:
        nxt = [x for x in adj[cur] if x != prev]
        nxt = nxt[0] if prev is not None else adj[cur][0]
        if nxt == start:
            break
        w.append(nxt)
        prev, cur = cur, nxt
    o = w[0]
    return tuple(tuple(p[i] - o[i] for i in range(3)) for p in w)


def parse_prev_mJ():
    path = os.path.join(HERE, "does_loop_reversal_fix_filling_orbits_and_what_is_max_poset_at_twelve_results.txt")
    out = {}
    L = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("-- L="):
                L = int(line.split("=")[1].split()[0])
            if "(m, |JI| = join-irreducibles) by walk" in line:
                body = line.split("by walk")[1].strip()
                out[L] = dict(eval(body))
    return out


def main():
    T0 = time.time()
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(PREREG)
    lines = []

    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    prev_mJ = parse_prev_mJ()
    gates = []
    EXP_BOX = {(2, 1), (3, 2), (4, 3), (5, 4), (6, 4), (10, 6), (20, 8)}
    first_fail = None
    all_fails = []
    stats = collections.Counter()          # (size-bucket, pass) over blocks
    ctrl = collections.defaultdict(lambda: [0, 0])  # size -> [ok, tot]
    adj_edges = [0, 0]
    d1_bad = []
    d3_bad = []
    multi_rows = []
    agg = collections.Counter()
    rows = []
    for L in (6, 8, 10, 12):
        cp = os.path.join(tempfile.gettempdir(), f"loop_reversal_cache_L{L}.pkl")
        with open(cp, "rb") as f:
            cache = pickle.load(f)
        mJ = collections.Counter()
        g1_ok = True
        keys = sorted(cache)
        cid = 0
        for pk in keys:
            r = cache[pk]
            orb = {R.act_und(g, pk) for g in Z.OH}
            wt = len(orb) * 2 * L
            if L <= 8:
                fresh = R.process(walk_from_poly(pk))
                if fresh['m'] != r['m'] or (r['m'] >= 2 and fresh['H'] != r['H']):
                    g1_ok = False
            if r['m'] < 2:
                continue
            mJ[(r['m'], r['JI'])] += wt
            cid += 1
            n, lt, flips, nlat, part_ok = lattice_P(r['H'], r['cubes'])
            assert nlat == r['m'] and n == r['JI'] and part_ok
            coords = [[tuple(r['cubes'][c]) for c in fl] for fl in flips]
            H_ = hasse(n, lt)
            Bs = blocks_of(n, lt)
            box = which_box(n, lt)
            JP = count_ideals(range(n), lt)
            JB = [count_ideals(B, {(a, b) for (a, b) in lt if a in B and b in B}) for B in Bs]
            prodJB = 1
            for x in JB:
                prodJB *= x
            d1 = box is not None and JP == macmahon(*box)
            if (d1 and (r['m'], n) not in EXP_BOX) or (not d1 and (r['m'], n) in EXP_BOX):
                d1_bad.append((L, cid, r['m'], n, box))
            if not (JP == prodJB == r['m']):
                d3_bad.append((L, cid, JP, prodJB, r['m']))
            blk_desc = []
            svalid_sets = []
            for B in Bs:
                multi = [x for x in B if len(coords[x]) > 1]
                choices = [coords[x] if len(coords[x]) > 1 else coords[x][:1] for x in B]
                valid_any, valid_all = set(), None
                for ch in itertools.product(*choices):
                    cd = dict(zip(B, ch))
                    vs = set(d2_signs(B, lt, cd))
                    valid_any |= vs
                    valid_all = vs if valid_all is None else (valid_all & vs)
                if multi:
                    multi_rows.append((L, cid, len(B), [len(coords[x]) for x in multi],
                                       len(valid_any), len(valid_all)))
                ok = bool(valid_any)
                bucket = len(B)
                stats[(bucket, ok)] += 1
                if not ok:
                    ff = (L, cid, pk, [(x, coords[x]) for x in B],
                          [(a, b, tuple(coords[b][0][i] - coords[a][0][i] for i in range(3)))
                           for (a, b) in H_ if a in B])
                    all_fails.append(ff)
                    if first_fail is None:
                        first_fail = ff
                if len(B) >= 2:
                    svalid_sets.append(valid_any)
                if len(B) >= 3 and not multi:
                    cd = {x: coords[x][0] for x in B}
                    o, t = perm_control(B, lt, cd)
                    ctrl[len(B)][0] += o
                    ctrl[len(B)][1] += t
                for (a, b) in H_:
                    if a in B:
                        ca, cb = coords[a][0], coords[b][0]
                        adj_edges[1] += 1
                        adj_edges[0] += sum(abs(ca[i] - cb[i]) for i in range(3)) == 1
                ssx = "*" if len(B) == 1 else ",".join(sstr(s) for s in sorted(valid_any, reverse=True)) or "NONE"
                blk_desc.append(f"{len(B)}:[{ssx}]")
            if svalid_sets:
                common = set.intersection(*svalid_sets)
                same = ("n/a(1 block>=2)" if len(svalid_sets) == 1
                        else ("yes " + ",".join(sstr(s) for s in sorted(common, reverse=True)) if common else "NO"))
            else:
                same = "n/a(all singletons)"
            d2 = "FAIL" if "NONE" in " ".join(blk_desc) else "PASS"
            shape = "x".join(map(str, box)) if box else "-"
            sizes = "+".join(str(len(B)) for B in Bs)
            rows.append(f"  L={L:2d} cls#{cid:3d} m={r['m']:2d} |P|={n} touched={r['touched']} "
                        f"blocks={len(Bs)} sizes={sizes} D1={'box ' + shape if d1 else 'no'} "
                        f"D2={d2} s=[{' | '.join(blk_desc)}] same-s={same} "
                        f"D3 J(P)={JP} prodJ(B)={prodJB} m={r['m']}")
            agg[(L, r['m'], n, sizes, shape if d1 else "-", d2,
                 same.split()[0] if same.startswith("yes") else same)] += 1
            if L == 6:
                gates.append(("hand L=6 staircase: P point, box 1x1x1, D2 all 8 s",
                              n == 1 and box == (1, 1, 1) and d1 and blk_desc == ["1:[*]"]
                              and len(d2_signs(Bs[0], lt, {0: coords[0][0]})) == 8))
        if L <= 8:
            gates.append((f"g1 L={L} cache == fresh process()", g1_ok))
        gates.append((f"g2 L={L} walk-weighted (m,|JI|) == previous results", dict(mJ) == prev_mJ.get(L)))
        print(f"  L={L} done {time.time() - T0:.1f}s", flush=True)

    log("")
    log("== readouts ==")
    log("-- gates --")
    for name, ok in gates:
        log(f"  {name}: {'PASS' if ok else 'FAIL'}")
    log("")
    log("-- D2 pass rate by block size (blocks, all L, m>=2 classes) --")
    for sz in sorted({k[0] for k in stats}):
        p, fl = stats[(sz, True)], stats[(sz, False)]
        log(f"  size {sz}: {p}/{p + fl}")
    ge3 = sum(v for (sz, ok), v in stats.items() if sz >= 3 and ok), sum(v for (sz, ok), v in stats.items() if sz >= 3)
    ge4 = sum(v for (sz, ok), v in stats.items() if sz >= 4 and ok), sum(v for (sz, ok), v in stats.items() if sz >= 4)
    log(f"  size >= 3: {ge3[0]}/{ge3[1]} · size >= 4: {ge4[0]}/{ge4[1]}")
    log("  permutation control (fraction of coordinate re-labellings passing D2, blocks without multi-cube elements):")
    for sz in sorted(ctrl):
        o, t = ctrl[sz]
        log(f"    size {sz}: {o}/{t} = {o / t:.4f}")
    log(f"  observation: Hasse edges joining face-adjacent representative cubes {adj_edges[0]}/{adj_edges[1]}")
    log("")
    log(f"-- PREREG D2 FAIL cell: {'TRIGGERED' if first_fail else 'not triggered'}")
    if first_fail:
        log(f"   first counterexample: L={first_fail[0]} cls#{first_fail[1]} polygon {first_fail[2]}")
        log(f"   elements (id, flip cubes) {first_fail[3]}")
        log(f"   Hasse edges (lower, upper, upper-lower cube step) {first_fail[4]}")
        log(f"   all failing blocks ({len(all_fails)}):")
        for ff in all_fails:
            log(f"     L={ff[0]} cls#{ff[1]} elements {ff[3]} Hasse (lower, upper, step) {ff[4]}")
    log(f"-- PREREG D1 expectation: {'matches' if not d1_bad else 'MISMATCH'}"
        + (f" ; mismatches (L, cls, m, |P|, box) {d1_bad}" if d1_bad else ""))
    log(f"-- D3 survival gate (J(P) == prod J(B) == m): {'PASS' if not d3_bad else 'FAIL ' + str(d3_bad)}")
    log(f"-- multi-cube P elements (L, cls, block size, #cubes per multi element, #s any-choice, #s all-choices): {multi_rows}")
    log("")
    log("== aggregate (L, m, |P|, block sizes, box shape, D2, same-s across blocks) : #classes ==")
    for k in sorted(agg):
        log(f"  {k} : {agg[k]}")
    log("")
    log("== per-class rows (cls# = index among m>=2 classes in sorted canonical-polygon order) ==")
    for row in rows:
        log(row)
    log(f"  total wall time {time.time() - T0:.1f}s")
    with open(OUT, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
