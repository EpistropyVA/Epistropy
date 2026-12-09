"""Whether the page entries admit one total order, and how far each differential jumps in it.

Context.  Every entry of the spectral sequence is a subquotient of one filtered
complex, so the filtration is a single chain and all cells are comparable
through it.  The candidate total order is the total degree s + n.  The question
this run settles is what the page number r reads as, measured in that order:
which cells actually lose dimension between E_r and E_{r+1}, and how far apart
in s + n the losing pairs sit.

GATE G1 (control, must reproduce).  Page totals on the three closed-surface
orbit representatives must come out at the values recorded in
'谱序列·链复形·n体耦合.md §4': E_2 = 16 / 4 / 10 and rank d_2 = 6 / 0 / 3.
Those numbers are not computed anywhere else in this file.

GATE G2 (search).  For each carrier and each r, the cells losing dimension
between E_r and E_{r+1} are listed with their (s, n) and their s + n.  The
losses are then matched against the standard bidegree (+r, -1).  The arm can
report a consistent pairing with a constant jump in s + n, a varying jump, or
no consistent pairing at all.

GATE G3 (control, must break).  The same matching is attempted with the WRONG
bidegree (+r, +1).  If the losses still line up under it, the matching test has
no discriminating power and G2 carries no information.

GATE G4 (search).  The set of s + n values that carry any non-zero entry is
reported per carrier, so that 'one total order' can be checked for actually
being a chain rather than a single point.

Scope.  F2 coefficients, seven-point carrier, the orbit filtration of §4,
homological indexing.  Two carriers: the three closed-surface representatives
and the single Fano plane.
"""

import sys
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

    def E_dim(self, r, s, n):
        num = self.Z(r, s, n)
        if not num:
            return 0
        den = list(self.Z(max(r - 1, 0), s + 1, n))
        den += [self.d_of(n + 1, x)
                for x in self.Z(max(r - 1, 0), s - r + 1, n + 1)]
        Db, Dp = rref(den)
        basis, pivots, k = [], [], 0
        for v in num:
            cur = reduce_by(reduce_by(v, Db, Dp), basis, pivots)
            if cur:
                k += 1
                basis.append(cur)
                pivots.append(cur.bit_length() - 1)
                order = sorted(range(len(basis)), key=lambda i: -pivots[i])
                basis = [basis[i] for i in order]
                pivots = [pivots[i] for i in order]
        return k

    def page(self, r):
        out = {}
        for s in range(-2, self.top_s + 3):
            for n in range(self.top_n + 1):
                d = self.E_dim(r, s, n)
                if d:
                    out[(s, n)] = d
        return out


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


def make(faces):
    cells, bnd = build(faces)
    lev, top_s = orbit_level(cells)
    return Filtered(cells, bnd, lev, top_s)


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


build_surfaces({e: 0 for e in EDGES}, set())
G = gl32()
reps, rem = [], set(surf)
while rem:
    s0 = next(iter(rem))
    orb = {frozenset(tuple(sorted(p[v] for v in f)) for f in s0) for p in G}
    reps.append((len(orb), len(FANO & set(s0)), sorted(s0)))
    rem -= orb
reps.sort()

carriers = [("orbit %d (f=%d)" % (sz, f), make(fc)) for sz, f, fc in reps]
carriers.append(("single Fano (f=7)", make(sorted(FANO))))

say("=" * 74)
say("ONE TOTAL ORDER ACROSS THE PAGES")
say("=" * 74)
say()

say("-" * 74)
say("GATE G1 (control, must reproduce §4)")
say("-" * 74)
RECORDED = {7: (16, 6), 1: (4, 0), 4: (10, 3)}
g1_ok = True
for (sz, f, fc) in reps:
    x = make(fc)
    t2 = sum(x.page(2).values())
    t3 = sum(x.page(3).values())
    got = (t2, (t2 - t3) // 2)
    ok = got == RECORDED[f]
    g1_ok = g1_ok and ok
    say("  orbit %-3d f=%d  E2=%-3d rank d2=%-2d  recorded %s -> %s"
        % (sz, f, got[0], got[1], RECORDED[f], "MATCH" if ok else "MISMATCH"))
say("G1: %s" % ("PASS" if g1_ok else "FAIL"))
say()

say("-" * 74)
say("GATE G2/G3 (search + control): who loses, and how far the pair sits in s+n")
say("-" * 74)
for name, fc in carriers:
    say("  %s" % name)
    prev = fc.page(2)
    say("    E_2 cells (s,n)->dim, with s+n : %s"
        % {k: (v, k[0] + k[1]) for k, v in sorted(prev.items())})
    for r in range(2, 5):
        cur, nxt = fc.page(r), fc.page(r + 1)
        keys = set(cur) | set(nxt)
        losses = {k: cur.get(k, 0) - nxt.get(k, 0)
                  for k in keys if cur.get(k, 0) - nxt.get(k, 0) > 0}
        if not losses:
            say("    r=%d : no cell loses dimension" % r)
            continue
        say("    r=%d : losses %s" % (r, dict(sorted(losses.items()))))
        good = bad = 0
        for (s, n), amt in losses.items():
            tgt = (s + r, n - 1)
            src = (s - r, n + 1)
            if losses.get(tgt) == amt or losses.get(src) == amt:
                good += 1
            else:
                bad += 1
        say("       paired by the standard bidegree (+r,-1): %d of %d cells"
            % (good, good + bad))
        wrong = 0
        for (s, n), amt in losses.items():
            if losses.get((s + r, n + 1)) == amt or losses.get((s - r, n - 1)) == amt:
                wrong += 1
        say("       paired by the WRONG bidegree (+r,+1)   : %d of %d cells"
            % (wrong, good + bad))
        jumps = set()
        for (s, n), amt in losses.items():
            tgt = (s + r, n - 1)
            if losses.get(tgt) == amt:
                jumps.add((tgt[0] + tgt[1]) - (s + n))
        say("       change in s+n from source to target     : %s"
            % (sorted(jumps) if jumps else "no source-target pair found"))
    say()

say("-" * 74)
say("GATE G4 (search): is the total order a chain or a point?")
say("-" * 74)
for name, fc in carriers:
    vals = sorted({k[0] + k[1] for k in fc.page(2)})
    say("  %-22s s+n values carrying a non-zero E_2 entry: %s" % (name, vals))
say()

say("=" * 74)
say("SUMMARY")
say("=" * 74)
say("  G1 control: %s" % ("PASS" if g1_ok else "FAIL"))
say("  read the r=2 lines above for the jump in s+n and for whether the")
say("  wrong bidegree also pairs (it must not, or G2 is empty)")

with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(OUT) + "\n")
