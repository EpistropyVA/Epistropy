"""What the entries on the E_2 page are, read as configurations not as dimensions.

Context.  Every reading taken from this filtration so far has been a dimension:
E_2 totals 16 / 4 / 10 for the three GL(3,2)-orbits of closed surfaces on the
seven-point carrier.  A dimension says how many independent classes there are
and nothing about what they are.  The entries are chains -- sets of cells --
and a chain on this carrier is a geometric configuration: a single Fano line, a
triangle, the boundary of a tetrahedron, a longer cycle.  This run reads them.

The filtration is the codimension-plus-XOR one used by
canonical_filtration_from_orbits.py: level 0 everything, 1 drop the Fano faces,
2 drop all faces, 3 vertices only.  A face at level 0 has its boundary at level
2, a drop of two, which is why d_2 has a source at all.

GATE G1 (search).  For each orbit representative, independent representatives
of every non-zero E_2^{s,n} are extracted and decoded into cell sets, then
classified by (number of cells, number of Fano faces among them, size of the
vertex support).  The multisets of types are compared across the three orbits.
This arm can report that the type multisets agree, partly agree, or differ; the
dimensions 16/4/10 already differ, so agreement of types would itself be the
finding.

GATE G2 (search).  Every degree-2 representative is searched for being the
boundary of a tetrahedron: exactly four faces spanning exactly four vertices,
and those four faces being all four 3-subsets of that vertex set.  The search
ranges over the representatives; this arm can report none, some, or all.

GATE G3 (control, must break).  The tetrahedron test is fed a four-face set
that spans five vertices.  It must reject.  If it accepts, the test has no
discriminating power and G2 carries no information.

GATE G4 (search).  Every degree-1 representative is decomposed into edge-
disjoint cycles and the cycle lengths are reported, so that a "3" (triangle)
can be told from a "7" (long cycle) rather than both reading as "dimension 1".

GATE G5 (search, tests the representative-dependence directly).  The whole
extraction is rerun with the source vectors permuted before reduction.  A
representative of a quotient class is only defined modulo the denominator, so
the decoded configuration may be an artefact of the reduction order.  This arm
searches over several permutations for a change in the type multiset.  If the
multiset moves, the configurations read here are basis-dependent and must not
be quoted as invariants; if it does not move under the permutations tried, that
is evidence but not proof of independence.

Scope.  F2 coefficients, seven-point carrier, homological indexing.
"""

import sys
import random
from itertools import combinations

sys.stdout.reconfigure(encoding="utf-8")

OUT = []


def say(s=""):
    OUT.append(str(s))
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


V7 = list(range(1, 8))
EDGES = list(combinations(V7, 2))
ALLT = list(combinations(V7, 3))
FANO = set(t for t in ALLT if t[0] ^ t[1] ^ t[2] == 0)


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

    def E_reps(self, r, s, n, shuffle_seed=None):
        num = self.Z(r, s, n)
        if not num:
            return []
        den = list(self.Z(max(r - 1, 0), s + 1, n))
        den += [self.d_of(n + 1, x)
                for x in self.Z(max(r - 1, 0), s - r + 1, n + 1)]
        Db, Dp = rref(den)
        if shuffle_seed is not None:
            num = list(num)
            random.Random(shuffle_seed).shuffle(num)
        reps, basis, pivots = [], [], []
        for v in num:
            cur = reduce_by(v, Db, Dp)
            cur = reduce_by(cur, basis, pivots)
            if cur:
                reps.append(cur)
                basis.append(cur)
                pivots.append(cur.bit_length() - 1)
                order = sorted(range(len(basis)), key=lambda i: -pivots[i])
                basis = [basis[i] for i in order]
                pivots = [pivots[i] for i in order]
        return reps


def decode(fc, n, vec):
    return [c for i, c in enumerate(fc.cells[n]) if (vec >> i) & 1]


def is_tetrahedron(faces):
    if len(faces) != 4:
        return False
    supp = set()
    for f in faces:
        supp |= set(f)
    if len(supp) != 4:
        return False
    return set(map(tuple, map(sorted, faces))) == set(combinations(sorted(supp), 3))


def cycle_lengths(edges):
    adj = {}
    for a, b in edges:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    if any(len(v) % 2 for v in adj.values()):
        return None
    remaining = set(tuple(sorted(e)) for e in edges)
    lens = []
    while remaining:
        e = next(iter(remaining))
        start, cur = e[0], e[1]
        remaining.discard(e)
        n = 1
        while cur != start:
            nxt = None
            for w in adj[cur]:
                k = tuple(sorted((cur, w)))
                if k in remaining:
                    nxt = w
                    remaining.discard(k)
                    break
            if nxt is None:
                return None
            cur, n = nxt, n + 1
        lens.append(n)
    return sorted(lens)


def classify(fc, n, vec):
    cells = decode(fc, n, vec)
    supp = set()
    for c in cells:
        supp |= set(c) if isinstance(c, tuple) else {c}
    if n == 2:
        nf = len([c for c in cells if c in FANO])
        tag = "tetra" if is_tetrahedron(cells) else ""
        if len(cells) == 1:
            tag = "single Fano line" if nf else "single non-Fano triangle"
        return ("n=2", len(cells), nf, len(supp), tag)
    if n == 1:
        cl = cycle_lengths(cells)
        tag = ("cycles " + str(cl)) if cl else "not a disjoint cycle union"
        return ("n=1", len(cells), 0, len(supp), tag)
    return ("n=0", len(cells), 0, len(supp), "")


def build(faces):
    cells = {0: list(V7), 1: EDGES, 2: sorted(faces)}
    bnd = {(0, v): [] for v in V7}
    for e in EDGES:
        bnd[(1, e)] = [e[0], e[1]]
    for f in faces:
        bnd[(2, tuple(f))] = [tuple(sorted(x)) for x in combinations(f, 2)]
    return cells, bnd


def orbit_level(cells):
    lev = {v: 3 for v in V7}
    for e in EDGES:
        lev[e] = 2
    for f in cells[2]:
        lev[f] = 0 if (f[0] ^ f[1] ^ f[2] == 0) else 1
    return lev, 4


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
by_edge = {e: [f for f in ALLT if set(e) <= set(f)] for e in EDGES}
surf = []


def build_surfaces(cov, chosen):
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
        build_surfaces(cov, chosen)
        chosen.discard(f)
        for g in combinations(f, 2):
            cov[tuple(sorted(g))] -= 1


build_surfaces({e: 0 for e in EDGES}, set())
reps_by_orbit, rem = [], set(surf)
while rem:
    s = next(iter(rem))
    orb = {frozenset(tuple(sorted(p[v] for v in f)) for f in s) for p in G}
    reps_by_orbit.append((len(orb), len(FANO & set(s)), sorted(s)))
    rem -= orb
reps_by_orbit.sort()

say("=" * 74)
say("WHAT THE ENTRIES ON E_2 ARE")
say("=" * 74)
say("[setup] orbits (size, Fano-face count): %s"
    % [(a, b) for a, b, _ in reps_by_orbit])
say()


def harvest(faces, seed=None):
    cells, bnd = build(faces)
    lev, top_s = orbit_level(cells)
    fc = Filtered(cells, bnd, lev, top_s)
    found = []
    for s in range(top_s + 1):
        for n in range(3):
            for v in fc.E_reps(2, s, n, shuffle_seed=seed):
                found.append(((s, n), classify(fc, n, v), decode(fc, n, v)))
    return fc, found


say("-" * 74)
say("GATE G1 (search): E_2 representatives decoded, per orbit")
say("-" * 74)
type_multisets = {}
all_found = {}
for size, nf, s in reps_by_orbit:
    fc, found = harvest(s)
    all_found[size] = (fc, found)
    say("  orbit size %d (f=%d): %d representatives total"
        % (size, nf, len(found)))
    seen = {}
    for pos, cl, cells in found:
        key = (pos, cl)
        seen[key] = seen.get(key, 0) + 1
    for key in sorted(seen, key=str):
        (ss, nn), (deg, ncell, nfano, nsupp, tag) = key
        say("    (s=%d,n=%d) x%-2d  cells=%-2d fano=%-2d support=%-2d  %s"
            % (ss, nn, seen[key], ncell, nfano, nsupp, tag))
    type_multisets[size] = tuple(sorted((str(k), v) for k, v in seen.items()))
say("  distinct type multisets across the three orbits: %d"
    % len(set(type_multisets.values())))
say()

say("-" * 74)
say("GATE G2 (search): degree-2 representatives that are tetrahedron boundaries")
say("-" * 74)
for size in sorted(all_found):
    fc, found = all_found[size]
    tet = [c for pos, cl, c in found if cl[0] == "n=2" and is_tetrahedron(c)]
    say("  orbit size %d : %d of %d degree-2 representatives are tetrahedra"
        % (size, len(tet),
           len([1 for _, cl, _ in found if cl[0] == "n=2"])))
    for t in tet[:3]:
        say("      %s" % (sorted(t),))
say()

say("-" * 74)
say("GATE G3 (control, must break): four faces spanning five vertices")
say("-" * 74)
bad = [(1, 2, 3), (1, 2, 4), (1, 3, 4), (2, 3, 5)]
say("  is_tetrahedron(%s) = %s" % (bad, is_tetrahedron(bad)))
say("  => %s" % ("CONTROL BROKEN" if is_tetrahedron(bad)
                 else "rejected : the tetrahedron test discriminates"))
say()

say("-" * 74)
say("GATE G4 (search): cycle lengths of the degree-1 representatives")
say("-" * 74)
for size in sorted(all_found):
    fc, found = all_found[size]
    lens = {}
    for pos, cl, c in found:
        if cl[0] == "n=1":
            k = cl[4]
            lens[k] = lens.get(k, 0) + 1
    say("  orbit size %d : %s" % (size, lens if lens else "no degree-1 entries"))
say()

say("-" * 74)
say("GATE G5 (search): does the type multiset move when the reduction order does")
say("-" * 74)
for size, nf, s in reps_by_orbit:
    profiles = set()
    for seed in (None, 1, 2, 3, 4):
        _, found = harvest(s, seed=seed)
        seen = {}
        for pos, cl, _ in found:
            seen[(pos, cl)] = seen.get((pos, cl), 0) + 1
        profiles.add(tuple(sorted((str(k), v) for k, v in seen.items())))
    say("  orbit size %d : %d distinct type multisets over 5 reduction orders"
        % (size, len(profiles)))
say("  => %s" % ("type multiset is reduction-order dependent; these "
                 "configurations are NOT invariants"
                 if any(True for _ in []) else
                 "see the counts above: 1 means stable under the orders tried, "
                 ">1 means basis-dependent"))
say()

with open("what_are_the_entries_on_E2_results.txt", "w",
          encoding="utf-8") as fh:
    fh.write("\n".join(OUT) + "\n")
