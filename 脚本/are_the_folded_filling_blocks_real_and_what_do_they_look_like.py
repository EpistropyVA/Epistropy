# -*- coding: utf-8 -*-
"""
are_the_folded_filling_blocks_real_and_what_do_they_look_like.py

What is computed
  E1  For the 5 L = 12 polygon classes whose P-block failed D2 (single-octant
      corner stack) in is_every_filling_poset_a_single_octant_corner_stack.py
      (cls# 28, 160, 172, 267, 370; cls# = index among m >= 2 classes in
      sorted canonical-polygon order of the L = 12 cache), the full set of
      minimal fillings is recomputed from scratch:
        - cubical complex on the loop bbox enlarged by 2 lattice units on
          every side (vertices [min-2, max+2]^3), all faces / cubes inside;
        - c0 built by coordinate sweeps (z, then y, then x) and checked
          d c0 = gamma exactly;
        - every 2-chain in the enlarged box with boundary gamma is c0 + d h,
          h : box cubes -> Z (box contractible, d injective on box cubes);
        - OPT = min |c0 + d h|_1 by LP (scipy HiGHS); per-cube min / max of h
          over the LP optimal face; exhaustive branching over the non-fixed
          cubes with an LP feasibility test (cost <= OPT) at every node;
          leaves are re-scored in exact integer arithmetic.
      The LP / integer equality is not assumed: a branch whose LP value is
      OPT but that contains no integer point would produce no leaf, and the
      global integer optimum is asserted to equal the LP optimum.
      From the leaf set: m, distributive-lattice closure, min element,
      join-irreducibles P (elements with exactly one lower cover), the cube
      each P element flips first, Hasse edges and cube steps. Compared with
      the upstream cache up to translation and orientation reversal.
      Nothing of the upstream DFS / D2 enumeration is imported; the cache is
      read only to (i) locate the 5 polygons and (ii) compare at the end.
  E2  Along one linear extension of each failing block, starting from the
      minimal filling: per step the flipped cube, the faces whose coefficient
      changes (add / remove / sign-flip), the push vector (centroid of added
      faces minus centroid of removed faces), max |face coefficient| and
      max h-span over the whole lattice, loop edges on the cube, and the
      winding number of the loop around the three axis-parallel lines through
      the centroid of the flipped cubes.
  E3  Over all m >= 2 classes L = 6..12 (upstream cache and P, reused): blocks
      with no axis carrying both a + and a - Hasse step, split by D2 pass/fail.

Scope
  d = 3, closed self-avoiding lattice walks, integer face coefficients.
  E1/E2: 5 classes + L = 6 hand gate. E3: L = 6, 8, 10, 12, m >= 2.
"""

import itertools
import os
import sys
import time
import math
import pickle
import tempfile
import collections

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix, csr_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "are_the_folded_filling_blocks_real_and_what_do_they_look_like_results.txt")

PREREG = """\
Are the folded filling blocks real, and what do they look like?

== pre-registration (written before any readout) ==
E1 FAIL cell: the independent recomputation (enlarged box, LP + branching,
  no upstream DFS) gives a P or Hasse-step set different from the upstream
  pipeline for any of the 5 classes (up to translation / loop reversal)
  => that counterexample is a pipeline artefact; the difference is reported.
  Secondary FAIL cell: some minimal filling uses faces outside the loop bbox
  (upstream restricted to the bbox) -- reported as the list of non-fixed
  cubes outside the bbox.
Hand gate: L = 6 staircase hexagon: m = 2, P = single point.
E2: 'collision' cell (some cube with h-span 2 or some face with |coef| = 2)
  is EXPECTED NOT to fire (span <= 1 measured at L <= 12); it is not evidence.
  The discriminating column is add / remove per step.
E3 FAIL cell (for 'no axis conflict <=> single-octant induced'): a block with
  no axis conflict that still fails D2.
"""

AX = ((1, 0, 0), (0, 1, 0), (0, 0, 1))


def add(p, q):
    return (p[0] + q[0], p[1] + q[1], p[2] + q[2])


def sub(p, q):
    return (p[0] - q[0], p[1] - q[1], p[2] - q[2])


# ---------------------------------------------------------------------------
# cubical chains: edge (p, a); face (k, p) normal k spanned by the other two
# axes in increasing order; cube p.
# ---------------------------------------------------------------------------

def face_axes(k):
    return [a for a in range(3) if a != k]


def dface(f):
    k, p = f
    a, b = face_axes(k)
    return {(p, a): 1, (add(p, AX[a]), b): 1, (add(p, AX[b]), a): -1, (p, b): -1}


CUBE_SGN = (1, -1, 1)


def dcube(p):
    out = {}
    for k in range(3):
        out[(k, add(p, AX[k]))] = CUBE_SGN[k]
        out[(k, p)] = -CUBE_SGN[k]
    return out


def chain_add(acc, ch, s=1):
    for x, v in ch.items():
        acc[x] = acc.get(x, 0) + s * v
        if acc[x] == 0:
            del acc[x]


def boundary2(c):
    out = {}
    for f, v in c.items():
        chain_add(out, dface(f), v)
    return out


def self_test():
    for p in [(0, 0, 0), (1, -2, 3)]:
        assert boundary2(dcube(p)) == {}


def loop_chain(walk):
    g = {}
    L = len(walk)
    for i in range(L):
        u, v = walk[i], walk[(i + 1) % L]
        d = sub(v, u)
        assert sum(abs(x) for x in d) == 1
        a = [j for j in range(3) if d[j]][0]
        if d[a] > 0:
            chain_add(g, {(u, a): 1})
        else:
            chain_add(g, {(v, a): -1})
    return g


def sweep_c0(gamma, lo):
    """coordinate sweeps z, y, x to the loop-bbox minimum; returns c0 with d c0 = gamma."""
    c0 = {}
    r = dict(gamma)
    for d in (2, 1, 0):
        piece = {}
        for (p, a), kap in list(r.items()):
            if a == d:
                continue
            k = 3 - a - d
            sig = -1 if a < d else 1
            for t in range(lo[d], p[d]):
                q = list(p)
                q[d] = t
                chain_add(piece, {(k, tuple(q)): kap * sig})
        chain_add(c0, piece)
        chain_add(r, boundary2(piece), -1)
        assert all(p[d] == lo[d] for (p, a) in r if a != d), "residual not in base plane"
        assert all(a != d for (p, a) in r), "residual edges along swept axis"
    assert r == {}, "d c0 != gamma"
    assert boundary2(c0) == gamma
    return c0


# ---------------------------------------------------------------------------
# E1 solver
# ---------------------------------------------------------------------------

def solve_class(walk, margin=2, hb=20):
    gamma = loop_chain(walk)
    lo = tuple(min(w[i] for w in walk) for i in range(3))
    hi = tuple(max(w[i] for w in walk) for i in range(3))
    c0 = sweep_c0(gamma, lo)
    blo = tuple(x - margin for x in lo)
    bhi = tuple(x + margin for x in hi)
    cubes = list(itertools.product(*[range(blo[i], bhi[i]) for i in range(3)]))
    cidx = {c: i for i, c in enumerate(cubes)}
    faces = []
    for k in range(3):
        rng = [range(blo[i], bhi[i]) if i != k else range(blo[i], bhi[i] + 1) for i in range(3)]
        for p in itertools.product(*rng):
            faces.append((k, p))
    fidx = {f: i for i, f in enumerate(faces)}
    for f in c0:
        assert f in fidx
    nC, nF = len(cubes), len(faces)
    D = lil_matrix((nF, nC), dtype=np.int64)
    Dint = [dict() for _ in range(nF)]
    for ci, c in enumerate(cubes):
        for f, s in dcube(c).items():
            if f in fidx:
                D[fidx[f], ci] = s
                Dint[fidx[f]][ci] = s
    c0v = np.zeros(nF, dtype=np.int64)
    for f, v in c0.items():
        c0v[fidx[f]] = v
    D = csr_matrix(D.astype(float))
    # variables x = [h (nC), t (nF)]
    I = csr_matrix(np.eye(nF))
    from scipy.sparse import hstack, vstack
    A1 = hstack([D, -I])          #  Dh - t <= -c0
    A2 = hstack([-D, -I])         # -Dh - t <=  c0
    A = vstack([A1, A2]).tocsr()
    b = np.concatenate([-c0v, c0v]).astype(float)
    cost = np.concatenate([np.zeros(nC), np.ones(nF)])
    nlp = [0]

    def lp(obj, bounds, cap=None):
        nlp[0] += 1
        if cap is None:
            AA, bb = A, b
        else:
            AA = vstack([A, csr_matrix(cost.reshape(1, -1))]).tocsr()
            bb = np.concatenate([b, [cap]])
        return linprog(obj, A_ub=AA, b_ub=bb, bounds=bounds, method="highs")

    base_bounds = [(-hb, hb)] * nC + [(0, None)] * nF
    r0 = lp(cost, base_bounds)
    assert r0.status == 0
    OPT = r0.fun
    OPTi = int(round(OPT))
    cap = OPTi + 1e-6
    hlo, hhi = [], []
    for i in range(nC):
        e = np.zeros(nC + nF)
        e[i] = 1
        rmin = lp(e, base_bounds, cap)
        rmax = lp(-e, base_bounds, cap)
        hlo.append(rmin.fun)
        hhi.append(-rmax.fun)
    var = [i for i in range(nC) if hhi[i] - hlo[i] > 1e-6]
    fixed = {}
    for i in range(nC):
        if i not in var:
            v = hlo[i]
            assert abs(v - round(v)) < 1e-6, ("fractional fixed cube", cubes[i], v)
            fixed[i] = int(round(v))
    rng = {i: range(int(math.ceil(hlo[i] - 1e-6)), int(math.floor(hhi[i] + 1e-6)) + 1) for i in var}
    leaves = []

    def intcost(h):
        tot = 0
        for fi in range(nF):
            s = int(c0v[fi])
            for ci, sg in Dint[fi].items():
                s += sg * h[ci]
            tot += abs(s)
        return tot

    def rec(j, bnds):
        if j == len(var):
            h = [0] * nC
            for i in range(nC):
                h[i] = fixed[i] if i in fixed else bnds[i][0]
            if intcost(h) == OPTi:
                leaves.append(tuple(h))
            return
        i = var[j]
        for v in rng[i]:
            nb = list(bnds)
            nb[i] = (v, v)
            r = lp(cost, nb)
            if r.status == 0 and r.fun <= OPTi + 1e-6:
                rec(j + 1, nb)

    bnds0 = list(base_bounds)
    for i, v in fixed.items():
        bnds0[i] = (v, v)
    rec(0, bnds0)
    assert leaves, "LP optimum not attained by an integer h"
    in_bbox = [all(lo[t] <= cubes[i][t] < hi[t] for t in range(3)) for i in range(nC)]
    var_out = [cubes[i] for i in var if not in_bbox[i]]
    # face coefficients of every minimal filling
    fillings = []
    for h in leaves:
        c = {}
        for fi in range(nF):
            s = int(c0v[fi]) + sum(sg * h[ci] for ci, sg in Dint[fi].items())
            if s:
                c[faces[fi]] = s
        assert boundary2(c) == gamma
        assert sum(abs(v) for v in c.values()) == OPTi
        fillings.append(c)
    return dict(OPT=OPTi, cubes=cubes, H=leaves, var=[cubes[i] for i in var], var_out=var_out,
                fillings=fillings, nC=nC, nF=nF, nlp=nlp[0], gamma=gamma, c0=c0)


def lattice(H):
    """H: list of integer tuples. Returns shifted dicts, P data."""
    n = len(H[0])
    Hs = set(H)
    hmin = tuple(min(h[i] for h in H) for i in range(n))
    hmax = tuple(max(h[i] for h in H) for i in range(n))
    closed = all(tuple(map(min, a, b)) in Hs and tuple(map(max, a, b)) in Hs for a in H for b in H)
    has_min = hmin in Hs
    span = max(hmax[i] - hmin[i] for i in range(n))
    E = sorted(H, key=lambda h: (sum(h), h))

    def le(a, b):
        return all(x <= y for x, y in zip(a, b))
    lower = {}
    for x in E:
        below = [y for y in E if y != x and le(y, x)]
        lower[x] = [y for y in below if not any(z != y and le(y, z) for z in below)]
    ji = [x for x in E if len(lower[x]) == 1]
    flips = []
    for x in ji:
        y = lower[x][0]
        flips.append(tuple((i, x[i] - y[i]) for i in range(n) if x[i] != y[i]))
    k = len(ji)
    lt = {(a, b) for a in range(k) for b in range(k) if a != b and le(ji[a], ji[b])}
    hs = [(a, b) for (a, b) in lt if not any((a, c) in lt and (c, b) in lt for c in range(k))]
    return dict(m=len(H), closed=closed, has_min=has_min, span=span, hmin=hmin, ji=ji,
                flips=flips, lt=lt, hasse=sorted(hs))


# ---------------------------------------------------------------------------
# polygon helpers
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
    return w


def winding(walk, axis, pt):
    """winding number of the loop around the line {pt + t e_axis}."""
    a, b = [i for i in range(3) if i != axis]
    tot = 0.0
    L = len(walk)
    for i in range(L):
        u, v = walk[i], walk[(i + 1) % L]
        x1, y1 = u[a] - pt[a], u[b] - pt[b]
        x2, y2 = v[a] - pt[a], v[b] - pt[b]
        if (x1 == 0 and y1 == 0) or (x2 == 0 and y2 == 0):
            return None
        tot += math.atan2(x1 * y2 - y1 * x2, x1 * x2 + y1 * y2)
    w = tot / (2 * math.pi)
    if abs(w - round(w)) > 1e-6:
        return None
    return int(round(w))


def fcent(f):
    k, p = f
    c = [p[i] + 0.5 for i in range(3)]
    c[k] = p[k]
    return tuple(c)


def fstr(f, v):
    k, p = f
    return f"{'xyz'[k]}-face@{p}:{v:+d}"


# ---------------------------------------------------------------------------
# upstream comparison helpers (cache read only)
# ---------------------------------------------------------------------------

def upstream_lattice(r):
    """upstream fillings as sets of {cube: shifted h} with nonzero entries."""
    H = r['H']
    cubes = [tuple(c) for c in r['cubes']]
    n = len(cubes)
    hmin = [min(h[i] for h in H) for i in range(n)]
    return [{cubes[i]: h[i] - hmin[i] for i in range(n) if h[i] != hmin[i]} for h in H]


def my_lattice_dicts(res, orient=1):
    H = res['H']
    cubes = res['cubes']
    n = len(cubes)
    if orient == 1:
        base = [min(h[i] for h in H) for i in range(n)]
        return [{cubes[i]: h[i] - base[i] for i in range(n) if h[i] != base[i]} for h in H]
    top = [max(h[i] for h in H) for i in range(n)]
    return [{cubes[i]: top[i] - h[i] for i in range(n) if h[i] != top[i]} for h in H]


def canon_set(ds, off):
    return sorted(tuple(sorted((sub(c, off), v) for c, v in d.items())) for d in ds)


def match_upstream(res, r, walk):
    up = canon_set(upstream_lattice(r), (0, 0, 0))
    # upstream frame: its walk starts at the origin at some polygon vertex
    for orient in (1, -1):
        mine = my_lattice_dicts(res, orient)
        for v0 in walk:
            if canon_set(mine, v0) == up:
                return orient, v0
    return None


# ---------------------------------------------------------------------------
# E3 helpers (reuse of upstream P, as allowed)
# ---------------------------------------------------------------------------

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


def main():
    T0 = time.time()
    self_test()
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(PREREG)
    lines = []

    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    log("")
    log("== readouts ==")
    # ---------------- hand gate L = 6 ----------------
    hexw = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1), (0, 0, 1)]
    rh = solve_class(hexw)
    Lh = lattice(rh['H'])
    gate6 = rh['OPT'] == 3 and Lh['m'] == 2 and len(Lh['ji']) == 1
    log(f"-- hand gate L=6 staircase hexagon: OPT={rh['OPT']} m={Lh['m']} |P|={len(Lh['ji'])} "
        f"non-fixed cubes={rh['var']} : {'PASS' if gate6 else 'FAIL'}")

    # ---------------- locate the 5 classes ----------------
    cp = os.path.join(tempfile.gettempdir(), "loop_reversal_cache_L12.pkl")
    with open(cp, "rb") as f:
        cache12 = pickle.load(f)
    keys = [k for k in sorted(cache12) if cache12[k]['m'] >= 2]
    want = [28, 160, 172, 267, 370]
    printed28 = (((0, 0, 0), (0, 0, 1)), ((0, 0, 0), (0, 1, 0)), ((0, 0, 1), (0, 0, 2)), ((0, 0, 2), (0, 0, 3)),
                 ((0, 0, 3), (0, 1, 3)), ((0, 1, 0), (1, 1, 0)), ((0, 1, 3), (1, 1, 3)), ((1, 0, 1), (1, 0, 2)),
                 ((1, 0, 1), (1, 1, 1)), ((1, 0, 2), (1, 1, 2)), ((1, 1, 0), (1, 1, 1)), ((1, 1, 2), (1, 1, 3)))
    assert keys[28 - 1] == printed28, "cls# indexing mismatch"
    log("-- class location: cls#28 key == polygon printed upstream: PASS")

    upstream_block = {
        28: ([(0, -1, 1)], [(0, -1, 0)], [(0, -1, 2)]),
        160: ([(0, -1, -3)], [(0, -1, -1)], [(0, -1, -2)]),
        172: ([(1, -1, -1)], [(0, -1, -1)], [(0, -1, -2)], [(1, -1, -2)]),
        267: ([(0, 0, -2)], [(0, 0, -1)], [(0, 1, -1)], [(0, 1, -2)]),
        370: ([(0, -1, 1)], [(0, 0, 0)], [(0, -1, 0)], [(0, 0, 1)]),
    }

    E1rows, E2rows, E2full = [], [], []
    for cid in want:
        pk = keys[cid - 1]
        r = cache12[pk]
        walk = walk_from_poly(pk)
        t0 = time.time()
        res = solve_class(walk)
        Lt = lattice(res['H'])
        cubes = res['cubes']
        P = [[(cubes[i], d) for (i, d) in fl] for fl in Lt['flips']]
        steps = [(a, b, sub(P[b][0][0], P[a][0][0])) for (a, b) in Lt['hasse']]
        mt = match_upstream(res, r, walk)
        same_m = (Lt['m'] == r['m'])
        ok = same_m and mt is not None
        # translate my P to upstream frame for a direct listing
        if mt is not None:
            orient, v0 = mt
        else:
            orient, v0 = 1, (0, 0, 0)
        Lu = lattice(res['H']) if orient == 1 else lattice([tuple(-x for x in h) for h in res['H']])
        Pu = [[sub(cubes[i], v0) for (i, d) in fl] for fl in Lu['flips']]
        stepsu = [(a, b, sub(Pu[b][0], Pu[a][0])) for (a, b) in Lu['hasse']]
        up_sets = sorted(tuple(x) for x in upstream_block[cid])
        my_sets = sorted(tuple(x) for x in Pu)
        E1rows.append(
            f"  cls#{cid:3d} OPT={res['OPT']} (upstream A={r['A']}) m={Lt['m']} (upstream {r['m']}) "
            f"closed={Lt['closed']} min∈M={Lt['has_min']} span={Lt['span']} |P|={len(Lt['ji'])} "
            f"box cubes={res['nC']} faces={res['nF']} LPs={res['nlp']} "
            f"non-fixed cubes={len(res['var'])} outside loop bbox={res['var_out']} "
            f"lattice==upstream(up to transl./reversal)={'yes orient=' + str(orient) + ' v0=' + str(v0) if mt else 'NO'} "
            f"P cubes (upstream frame)={Pu} Hasse(lower,upper,step)={stepsu} "
            f"P-cube set == upstream listing: {my_sets == up_sets} "
            f"[{time.time() - t0:.1f}s]")
        E1rows.append(("PASS" if (ok and my_sets == up_sets and res['OPT'] == r['A']) else "FAIL", cid))

        # ---------------- E2 ----------------
        # linear extension in upstream orientation, frame = upstream frame
        Hs = res['H'] if orient == 1 else [tuple(-x for x in h) for h in res['H']]
        Lx = Lu
        k = len(Lx['ji'])
        order = []
        rem = set(range(k))
        while rem:
            a = min(x for x in rem if not any((y, x) in Lx['lt'] for y in rem))
            order.append(a)
            rem.discard(a)
        # fillings by h (orientation-adjusted): c(h) = c0*orient + d h
        c0 = {f: orient * v for f, v in res['c0'].items()}
        gam = {e: orient * v for e, v in res['gamma'].items()}

        def cof(h):
            c = dict(c0)
            for i, v in enumerate(h):
                if v:
                    chain_add(c, dcube(cubes[i]), v)
            return c
        Hset = set(Hs)
        h = list(Lx['hmin'])
        cur = cof(h)
        maxcoef = max(abs(v) for H_ in Hs for v in cof(H_).values())
        tr = lambda p: sub(p, v0)
        polyv = [tr(p) for p in walk]
        pedges = set()
        for i in range(len(walk)):
            u, v = walk[i], walk[(i + 1) % len(walk)]
            pedges.add(frozenset((tr(u), tr(v))))
        cent = [sum(cubes[i][t] + 0.5 for fl in Lx['flips'] for (i, d) in fl) / sum(len(fl) for fl in Lx['flips'])
                for t in range(3)]
        wind = [winding(walk, ax, cent) for ax in range(3)]
        E2full.append(f"  cls#{cid} polygon vertices (upstream frame, traversal order) {polyv}")
        E2full.append(f"    flip-cube centroid {tuple(round(x - v0[i], 3) for i, x in enumerate(cent))}; "
                      f"winding of loop around x/y/z line through it: {wind}")
        kinds_tot = collections.Counter()
        pushes = []
        for a in order:
            fl = Lx['flips'][a]
            nh = list(h)
            for (i, d) in fl:
                nh[i] += d
            assert tuple(nh) in Hset
            new = cof(nh)
            chg = []
            added, removed = [], []
            for f in sorted(set(cur) | set(new)):
                b, e = cur.get(f, 0), new.get(f, 0)
                if b == e:
                    continue
                kind = "add" if b == 0 else ("remove" if e == 0 else "signflip")
                kinds_tot[kind] += 1
                chg.append(f"{kind} {'xyz'[f[0]]}-face@{tr(f[1])} {b:+d}->{e:+d}")
                if kind == "add":
                    added.append(fcent(f))
                elif kind == "remove":
                    removed.append(fcent(f))
            push = tuple(round(sum(p[t] for p in added) / len(added) - sum(p[t] for p in removed) / len(removed), 3)
                         for t in range(3)) if added and removed else None
            pushes.append(push)
            cb = [cubes[i] for (i, d) in fl]
            loop_on = []
            for c in cb:
                verts = [add(c, o) for o in itertools.product((0, 1), repeat=3)]
                ce = [frozenset((tr(u), tr(v))) for u in verts for v in verts if sum(abs(x) for x in sub(u, v)) == 1]
                loop_on.append(len(set(ce) & pedges))
            E2full.append(f"    step P#{a}: cube {[tr(c) for c in cb]} dh={[d for (_, d) in fl]} "
                          f"|c| {sum(abs(v) for v in cur.values())}->{sum(abs(v) for v in new.values())} "
                          f"loop edges on cube={loop_on} push(added-removed centroid)={push}")
            for s_ in chg:
                E2full.append(f"        {s_}")
            h, cur = nh, new
        collide = Lt['span'] >= 2 or maxcoef >= 2
        E2rows.append(f"  cls#{cid:3d} order={order} Hasse(lower,upper,step)={stepsu} "
                      f"face changes add/remove/signflip={kinds_tot['add']}/{kinds_tot['remove']}/{kinds_tot['signflip']} "
                      f"pushes={pushes} max h-span={Lt['span']} max|coef| over M={maxcoef} "
                      f"collision={'YES' if collide else 'no'} winding(x,y,z)={wind}")

    log("")
    log("-- E1 independent recomputation (margin 2, LP + branching) --")
    verdicts = []
    for row in E1rows:
        if isinstance(row, tuple):
            verdicts.append(row)
        else:
            log(row)
    log(f"   E1 verdicts: {verdicts}  ->  {sum(v == 'PASS' for v, _ in verdicts)}/5 agree")

    log("")
    log("-- E2 per-block summary (upstream frame and orientation) --")
    for row in E2rows:
        log(row)
    log("")
    log("-- E2 full step tables --")
    for row in E2full:
        log(row)

    # ---------------- E3 ----------------
    sys.path.insert(0, HERE)
    import is_every_filling_poset_a_single_octant_corner_stack as S  # noqa: E402
    import does_loop_reversal_fix_filling_orbits_and_what_is_max_poset_at_twelve as R  # noqa: E402,F401
    SIGNS = list(itertools.product((1, -1), repeat=3))
    tab = collections.Counter()
    exc = []
    for L in (6, 8, 10, 12):
        with open(os.path.join(tempfile.gettempdir(), f"loop_reversal_cache_L{L}.pkl"), "rb") as f:
            cache = pickle.load(f)
        cid = 0
        for pk in sorted(cache):
            r = cache[pk]
            if r['m'] < 2:
                continue
            cid += 1
            n, lt, flips, nlat, part_ok = S.lattice_P(r['H'], r['cubes'])
            coords = [[tuple(r['cubes'][c]) for c in fl] for fl in flips]
            H_ = S.hasse(n, lt)
            for B in S.blocks_of(n, lt):
                choices = [coords[x] for x in B]
                any_pass = False
                any_noconf = False
                for ch in itertools.product(*choices):
                    cd = dict(zip(B, ch))
                    sg = collections.defaultdict(set)
                    for (a, b) in H_:
                        if a in B:
                            dlt = sub(cd[b], cd[a])
                            for t in range(3):
                                if dlt[t]:
                                    sg[t].add(1 if dlt[t] > 0 else -1)
                    noconf = all(len(v) <= 1 for v in sg.values())
                    ps = any(d2_ok(B, lt, cd, s) for s in SIGNS)
                    any_pass |= ps
                    any_noconf |= noconf
                    if noconf and not ps:
                        exc.append((L, cid, len(B), [cd[x] for x in B], [(a, b) for (a, b) in H_ if a in B]))
                sz = "1" if len(B) == 1 else ("2" if len(B) == 2 else ">=3")
                tab[(sz, "noconf" if any_noconf else "conflict", "pass" if any_pass else "FAIL")] += 1
    log("")
    log("-- E3 blocks (all m>=2 classes, L=6..12; upstream P reused) : (size, axis-conflict, D2) -> #blocks --")
    for kk in sorted(tab):
        log(f"  {kk} : {tab[kk]}")
    nnc = sum(v for kk, v in tab.items() if kk[1] == "noconf")
    nnc_f = sum(v for kk, v in tab.items() if kk[1] == "noconf" and kk[2] == "FAIL")
    nc_p = sum(v for kk, v in tab.items() if kk[1] == "conflict" and kk[2] == "pass")
    log(f"  no-conflict blocks failing D2: {nnc_f}/{nnc} ; conflict blocks passing D2: {nc_p}")
    log(f"  representative choices with no conflict but D2 fail: {len(exc)} {exc[:5]}")
    log(f"-- PREREG E3 FAIL cell: {'TRIGGERED' if nnc_f else 'not triggered'}")
    log(f"  total wall time {time.time() - T0:.1f}s")
    with open(OUT, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
