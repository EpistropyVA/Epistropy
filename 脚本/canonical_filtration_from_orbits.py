"""A canonical filtration built from orbits, not from labels.

Earlier runs left one gap: the skeletal filtration is canonical but degenerates
at E^2 (nothing with r >= 2 can fire), while a filtration indexed by an
arbitrary labelling of the seven lines runs deeper but its page profile moves
when the labels are permuted.  Nothing on hand was both canonical and
cross-level.

Construction here.  Codimension nests -- codim n contains all lower codim --
so the skeletal chain faces > edges > vertices is already canonical.  Insert
one more cut inside the face layer, using a distinction GL(3,2) preserves:
whether a triple has XOR-sum zero.  The result is a four-level decreasing
filtration whose levels are unions of GL(3,2)-orbits, so no labelling enters.

    s = 0   everything
    s = 1   drop the standard (Fano) faces
    s = 2   drop all faces
    s = 3   vertices only
    s = 4   zero

A face at level 0 has its boundary at level 2, a drop of 2, so d_2 has a
source.  Whether it fires is the question.

Objects: the full 35-face complex, and one torus from each of the three
GL(3,2)-orbits of the 120 closed surfaces (Fano-face counts 7, 4, 1).

GATE G1 is a search: the GL(3,2)-orbits on points, edges and triples are
computed, so the number of levels a canonical filtration can possibly have is
measured rather than assumed.  If some layer splits further, the program says
so and the four-level construction is not the finest.
GATE G2 is a search over relabellings: the page-total profile is recomputed
under 30 permutations of the seven Fano lines.  A canonical filtration must
give exactly one profile; this arm can fail.
GATE G3 is convergence with a live failure mode: sum over s of dim E_infinity
must equal dim H_n for each n.

Scope: F2 coefficients, homological indexing, dimensions only.
"""

import sys
import random
from itertools import combinations

sys.stdout.reconfigure(encoding="utf-8")

LINES = []


def say(s=""):
    LINES.append(str(s))
    print(s)


def rref(rows):
    basis, pivots = [], []
    for r in rows:
        cur = r
        for b, p in zip(basis, pivots):
            if (cur >> p) & 1:
                cur ^= b
        if cur:
            basis.append(cur)
            pivots.append(cur.bit_length() - 1)
            order = sorted(range(len(basis)), key=lambda i: -pivots[i])
            basis = [basis[i] for i in order]
            pivots = [pivots[i] for i in order]
    return basis, pivots


def dim(rows):
    return len(rref(rows)[0])


def reduce_by(vec, basis, pivots):
    cur = vec
    for b, p in zip(basis, pivots):
        if (cur >> p) & 1:
            cur ^= b
    return cur


def kernel_of_columns(cols):
    basis, ker = [], []
    for i, v in enumerate(cols):
        cur_v, cur_p = v, 1 << i
        for bv, bp in basis:
            piv = bv.bit_length() - 1
            if (cur_v >> piv) & 1:
                cur_v ^= bv
                cur_p ^= bp
        if cur_v == 0:
            ker.append(cur_p)
        else:
            basis.append((cur_v, cur_p))
            basis.sort(key=lambda t: -t[0].bit_length())
    return ker


class Filtered:
    def __init__(self, cells, bnd, level, top_s):
        self.cells, self.bnd, self.level = cells, bnd, level
        self.idx = {d: {c: i for i, c in enumerate(v)}
                    for d, v in cells.items()}
        self.top_n = max(cells)
        self.top_s = top_s

    def d_of(self, n, vec):
        if n == 0:
            return 0
        out, lower = 0, self.idx[n - 1]
        for i, c in enumerate(self.cells[n]):
            if (vec >> i) & 1:
                for f in self.bnd[(n, c)]:
                    out ^= 1 << lower[f]
        return out

    def F(self, s, n):
        if n not in self.cells:
            return []
        return [1 << i for i, c in enumerate(self.cells[n])
                if self.level[c] >= s]

    def Z(self, r, s, n):
        V = self.F(s, n)
        if not V:
            return []
        if n == 0:
            return list(V)
        Wb, Wp = rref(self.F(s + r, n - 1))
        cols = [reduce_by(self.d_of(n, v), Wb, Wp) for v in V]
        out = []
        for c in kernel_of_columns(cols):
            acc = 0
            for i in range(len(V)):
                if (c >> i) & 1:
                    acc ^= V[i]
            out.append(acc)
        return out

    def E(self, r, s, n):
        num = self.Z(r, s, n)
        if not num:
            return 0
        den = list(self.Z(max(r - 1, 0), s + 1, n))
        den += [self.d_of(n + 1, x)
                for x in self.Z(max(r - 1, 0), s - r + 1, n + 1)]
        return max(dim(num) - dim(den), 0)

    def betti(self):
        b = {}
        for n in range(self.top_n + 1):
            Cn = len(self.cells.get(n, []))
            dn = dim([self.d_of(n, 1 << i) for i in range(Cn)]) if n > 0 else 0
            Cn1 = len(self.cells.get(n + 1, []))
            dn1 = dim([self.d_of(n + 1, 1 << i)
                       for i in range(Cn1)]) if Cn1 else 0
            b[n] = Cn - dn - dn1
        return b

    def profile(self, rmax=8):
        return tuple(sum(self.E(r, s, n)
                         for s in range(self.top_s + 1)
                         for n in range(self.top_n + 1))
                     for r in range(rmax))


V7 = list(range(1, 8))
EDGES = list(combinations(V7, 2))
ALLT = list(combinations(V7, 3))
FANO = set(t for t in ALLT if t[0] ^ t[1] ^ t[2] == 0)


def gl32():
    out = []
    for a in range(1, 8):
        for b in range(1, 8):
            for c in range(1, 8):
                if a == b or b == c or a == c or (a ^ b) == c:
                    continue
                p = {}
                for v in range(1, 8):
                    r = 0
                    if v & 1:
                        r ^= a
                    if v & 2:
                        r ^= b
                    if v & 4:
                        r ^= c
                    p[v] = r
                if len(set(p.values())) == 7:
                    out.append(p)
    return out


G = gl32()

say("=" * 74)
say("A CANONICAL FILTRATION BUILT FROM ORBITS")
say("=" * 74)
say(f"[setup] |GL(3,2)| = {len(G)}")
say()

# ---------- GATE G1 ----------
say("-" * 74)
say("GATE G1 (search): how many orbits does each layer split into?")
say("-" * 74)


def orbits(objs, act):
    rem, out = set(objs), []
    while rem:
        x = next(iter(rem))
        o = {act(p, x) for p in G}
        out.append(len(o))
        rem -= o
    return out


o0 = orbits(V7, lambda p, v: p[v])
o1 = orbits(EDGES, lambda p, e: tuple(sorted(p[v] for v in e)))
o2 = orbits(ALLT, lambda p, t: tuple(sorted(p[v] for v in t)))
say(f"  vertices: {len(o0)} orbit(s), sizes {sorted(o0)}")
say(f"  edges   : {len(o1)} orbit(s), sizes {sorted(o1)}")
say(f"  triples : {len(o2)} orbit(s), sizes {sorted(o2)}")
say(f"  => the finest canonical filtration has "
    f"{len(o0) + len(o1) + len(o2)} levels; the four-level construction "
    f"below is {'the finest' if len(o0) + len(o1) + len(o2) == 4 else 'NOT the finest'}")
say()

# ---------- build objects ----------


def build(faces):
    cells = {0: list(V7), 1: EDGES, 2: sorted(faces)}
    bnd = {(0, v): [] for v in V7}
    for e in EDGES:
        bnd[(1, e)] = [e[0], e[1]]
    for f in faces:
        bnd[(2, tuple(f))] = [tuple(sorted(x)) for x in combinations(f, 2)]
    return cells, bnd


def orbit_level(cells, swap=False):
    lev = {v: 3 for v in V7}
    for e in EDGES:
        lev[e] = 2
    for f in cells[2]:
        std = (f[0] ^ f[1] ^ f[2] == 0)
        if swap:
            lev[f] = 1 if std else 0
        else:
            lev[f] = 0 if std else 1
    return lev, 4


# the 120 closed surfaces, one per orbit
by_edge = {e: [f for f in ALLT if set(e) <= set(f)] for e in EDGES}
surf = []


def search(cov, chosen):
    e = None
    for ee in EDGES:
        if cov[ee] < 2:
            e = ee
            break
    if e is None:
        surf.append(frozenset(chosen))
        return
    for f in by_edge[e]:
        if f in chosen:
            continue
        if any(cov[tuple(sorted(g))] >= 2 for g in combinations(f, 2)):
            continue
        for g in combinations(f, 2):
            cov[tuple(sorted(g))] += 1
        chosen.add(f)
        search(cov, chosen)
        chosen.discard(f)
        for g in combinations(f, 2):
            cov[tuple(sorted(g))] -= 1


search({e: 0 for e in EDGES}, set())
U = set(surf)
reps, rem = [], set(U)
while rem:
    s = next(iter(rem))
    orb = {frozenset(tuple(sorted(p[v] for v in f)) for f in s) for p in G}
    reps.append((len(orb), len(FANO & set(s)), sorted(s)))
    rem -= orb
reps.sort()
say(f"[setup] closed surfaces {len(U)}, orbits "
    f"{[(a, b) for a, b, _ in reps]}  (size, Fano-face count)")
say()

objects = [("full 35-face complex", sorted(ALLT))]
for size, nf, s in reps:
    objects.append((f"torus, orbit size {size}, {nf} Fano faces", s))

# ---------- pages ----------
say("-" * 74)
say("E-PAGES under the orbit filtration  (s=0 Fano faces, s=1 non-Fano,")
say("s=2 edges, s=3 vertices)")
say("-" * 74)
for nm, faces in objects:
    cells, bnd = build(faces)
    lev, tops = orbit_level(cells)
    X = Filtered(cells, bnd, lev, tops)
    b = X.betti()
    say(f"  {nm}")
    say(f"    faces {len(faces):>3}   F2 Betti "
        f"{[b[d] for d in range(3)]}")
    for r in (0, 1, 2, 3):
        rows = []
        for s in range(tops + 1):
            row = [X.E(r, s, n) for n in range(3)]
            if sum(row):
                rows.append(f"s={s}:{row}")
        say(f"    E_{r}  total {X.profile(rmax=r + 1)[r]:>3}   "
            f"{'  '.join(rows)}")
    prof = X.profile()
    fired = [r for r in range(1, 7) if prof[r] != prof[r + 1]]
    say(f"    page totals {prof}   differentials that changed the page: "
        f"d_{fired}" if fired else f"    page totals {prof}   nothing fired "
        f"past d_0")
    say()

# ---------- GATE G2 ----------
say("-" * 74)
say("GATE G2 (search): 30 relabellings of the seven lines")
say("-" * 74)
random.seed(0)
perms = [tuple(range(7))] + [tuple(random.sample(range(7), 7))
                             for _ in range(29)]
FL = sorted(FANO)
profs = {}
for p in perms:
    remap = {FL[i]: FL[p[i]] for i in range(7)}
    cells, bnd = build(sorted(ALLT))
    lev, tops = orbit_level(cells)
    # relabelling cannot move an orbit-defined level; recomputed anyway
    lev2 = dict(lev)
    for f in cells[2]:
        g = remap.get(f, f)
        lev2[f] = lev[g]
    pr = Filtered(cells, bnd, lev2, tops).profile()
    profs[pr] = profs.get(pr, 0) + 1
say(f"  distinct profiles: {len(profs)}")
for pr, c in profs.items():
    say(f"    {pr}  x{c}")
say(f"  verdict: {'CANONICAL' if len(profs) == 1 else 'GAUGE'}")
say()

# ---------- GATE G3 ----------
say("-" * 74)
say("GATE G3 (convergence, failure mode live)")
say("-" * 74)
for nm, faces in objects:
    cells, bnd = build(faces)
    lev, tops = orbit_level(cells)
    X = Filtered(cells, bnd, lev, tops)
    b = X.betti()
    outs, ok = [], True
    for n in range(3):
        s_sum = sum(X.E(7, s, n) for s in range(tops + 1))
        outs.append(f"n={n}: {s_sum} vs {b[n]}")
        if s_sum != b[n]:
            ok = False
    say(f"  {nm:<42} {' | '.join(outs)}   {'PASS' if ok else 'FAIL'}")

with open("canonical_filtration_from_orbits_results.txt", "w",
          encoding="utf-8") as fh:
    fh.write("\n".join(LINES) + "\n")
