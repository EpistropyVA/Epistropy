"""What rank d_2 reads on a single-Fano carrier, where the closed-surface reading was taken on fourteen faces.

Context.  The recorded readings E_2 = 2f+2, rank d_2 = f-1, E_3 = 4 were taken
on the closed surfaces of K_7 in the torus: seven vertices, twenty-one edges,
FOURTEEN faces, every edge in exactly two faces, and f = how many of those
faces are Fano lines (f = 7 / 1 / 4 on the three GL(3,2)-orbits).  They were
computed for one representative per orbit, three surfaces in all, and extended
to the other 117 by equivariance.

A different carrier is asked about here: the single Fano plane, seven lines,
each line taken once.  Twenty-one edges, each edge in exactly ONE face.  That
is not a closed surface -- it has boundary -- and the filtration used on the
surfaces assigns level 0 to Fano faces and level 1 to non-Fano faces, so on the
single-Fano carrier the level-1 row is empty.  The formulas above were fitted
on three points of one carrier and are extrapolated here on purpose, so that
the extrapolation can fail visibly.

Indexing.  Homological.  F2 coefficients throughout.  Filtration levels:
vertices 3, edges 2, Fano faces 0, non-Fano faces 1.  Page totals are summed
over all (s, n).  rank d_r is read as (dim E_r - dim E_{r+1}) / 2, since one
differential kills one source and one target; that identity is itself checked
against the recorded 16 - 2*6 = 4 in gate G1.

GATE G1 (control, must reproduce).  The whole pipeline is run on the three
closed-surface representatives and the page totals are compared against the
values recorded in the product tree: E_2 = 16 / 4 / 10, rank d_2 = 6 / 0 / 3,
E_3 = 4 / 4 / 4.  Those constants come from an earlier run recorded in
'谱序列·链复形·n体耦合.md §4', not from this file's own arithmetic.  A mismatch
means this file's E-page code is not the code that produced them and every
other arm here is void.

GATE G2 (search).  The single-Fano carrier is built and its page totals for
r = 2, 3, 4, 5 are computed.  The machine is not told what to expect.  The arm
can report a nonzero d_2, a zero d_2, or a collapse before page 2.

GATE G3 (search, tests a formula on a carrier it was not fitted on).  With
f = 7 the recorded formulas predict E_2 = 2*7+2 = 16 and rank d_2 = 7-1 = 6.
Both are compared against G2's measured values.  This arm can report that both
hold, that one holds, or that neither holds.

GATE G4 (control, must break).  The same code is run with a constant
filtration, every cell at level 0.  A one-step filtration admits no differential
crossing two levels, so rank d_2 must be 0 and E_2 must equal E_infinity.  A
nonzero reading here means the page code manufactures differentials.

GATE G5 (search).  The largest r with rank d_r nonzero is searched for on the
single-Fano carrier, r ranging to 5.  Scope guard: this is the flag depth of
THIS filtration on THIS carrier.  It is not the max r = 2 claimed for the
order-4 elements in 'S⁰串联 §1b.35', which is a different spectral sequence on
a different filtration; the two are not to be merged.

GATE G6 (search).  Plain F2 Betti numbers of the single-Fano carrier are
computed independently of the filtration, so that the page readings can be
checked against the homology they are supposed to be a graded piece of:
sum of E_infinity totals must equal sum of Betti numbers, since over a field
the extension splits.

Scope.  F2 coefficients.  Seven-point carrier.  Two carriers only: the three
closed-surface orbit representatives, and the single Fano plane.  No claim is
made about the other 117 surfaces beyond what equivariance already gave.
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

    def E_reps(self, r, s, n):
        num = self.Z(r, s, n)
        if not num:
            return []
        den = list(self.Z(max(r - 1, 0), s + 1, n))
        den += [self.d_of(n + 1, x)
                for x in self.Z(max(r - 1, 0), s - r + 1, n + 1)]
        Db, Dp = rref(den)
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

    def page_profile(self, r):
        cell, total = {}, 0
        for s in range(-1, self.top_s + 2):
            for n in range(self.top_n + 1):
                k = len(self.E_reps(r, s, n))
                if k:
                    cell[(s, n)] = k
                    total += k
        return total, cell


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


def flat_level(cells):
    lev = {v: 0 for v in V7}
    for e in EDGES:
        lev[e] = 0
    for f in cells[2]:
        lev[f] = 0
    return lev, 1


def make(faces, leveller=orbit_level):
    cells, bnd = build(faces)
    lev, top_s = leveller(cells)
    return Filtered(cells, bnd, lev, top_s)


def pages(fc, upto=5):
    tot = {}
    for r in range(2, upto + 1):
        tot[r], _ = fc.page_profile(r)
    ranks = {r: (tot[r] - tot[r + 1]) // 2 for r in range(2, upto)}
    parity_ok = all((tot[r] - tot[r + 1]) % 2 == 0 for r in range(2, upto))
    return tot, ranks, parity_ok


def betti(fc):
    b = {}
    for n in range(fc.top_n + 1):
        cn = len(fc.cells[n])
        rk_n = dim([fc.d_of(n, 1 << i) for i in range(cn)]) if n > 0 else 0
        ker = cn - rk_n
        if n + 1 in fc.cells:
            rk_up = dim([fc.d_of(n + 1, 1 << i)
                         for i in range(len(fc.cells[n + 1]))])
        else:
            rk_up = 0
        b[n] = ker - rk_up
    return b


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


say("=" * 74)
say("RANK d_2 ON THE SINGLE-FANO CARRIER")
say("=" * 74)
say()

# ---------------------------------------------------------------- G1 control
say("-" * 74)
say("GATE G1 (control, must reproduce the recorded closed-surface readings)")
say("-" * 74)

G = gl32()
build_surfaces({e: 0 for e in EDGES}, set())
reps_by_orbit, rem = [], set(surf)
while rem:
    s = next(iter(rem))
    orb = {frozenset(tuple(sorted(p[v] for v in f)) for f in s) for p in G}
    reps_by_orbit.append((len(orb), len(FANO & set(s)), sorted(s)))
    rem -= orb
reps_by_orbit.sort()

say("closed surfaces: %d distinct (%d raw appends, order-duplicates)   "
    "orbits (size, f): %s"
    % (len(set(surf)), len(surf),
       [(a, b) for a, b, _ in reps_by_orbit]))

RECORDED = {7: (16, 6, 4), 1: (4, 0, 4), 4: (10, 3, 4)}
g1_ok = True
for size, f, faces in reps_by_orbit:
    fc = make(faces)
    tot, ranks, parity = pages(fc)
    want = RECORDED.get(f)
    got = (tot[2], ranks[2], tot[3])
    ok = (want == got) and parity
    g1_ok = g1_ok and ok
    say("  orbit size %-3d f=%d  faces=%d  E2=%-3d rank d2=%-2d E3=%-3d "
        "E4=%-3d | recorded %s -> %s"
        % (size, f, len(faces), tot[2], ranks[2], tot[3], tot[4],
           want, "MATCH" if ok else "MISMATCH"))
say("G1: %s" % ("PASS -- pipeline reproduces the recorded readings" if g1_ok
                else "FAIL -- readings not reproduced, all other arms void"))
say()

# --------------------------------------------------------------- G4 control
say("-" * 74)
say("GATE G4 (control, must break: constant filtration admits no d_2)")
say("-" * 74)
flat = make(sorted(FANO), flat_level)
ftot, franks, fparity = pages(flat)
g4_ok = (franks[2] == 0 and ftot[2] == ftot[5])
say("  flat filtration on the single-Fano carrier: E2=%d E3=%d E4=%d E5=%d "
    "rank d2=%d" % (ftot[2], ftot[3], ftot[4], ftot[5], franks[2]))
say("G4: %s" % ("PASS -- no differential manufactured" if g4_ok
                else "FAIL -- page code manufactures differentials"))
say()

# ------------------------------------------------------------ G2/G3/G5 search
say("-" * 74)
say("GATE G2 (search): the single-Fano carrier, orbit filtration")
say("-" * 74)
sf = make(sorted(FANO))
say("  cells: %d vertices, %d edges, %d faces (all Fano lines, f=%d)"
    % (len(sf.cells[0]), len(sf.cells[1]), len(sf.cells[2]), len(FANO)))
edge_mult = {}
for f in sf.cells[2]:
    for e in combinations(f, 2):
        edge_mult[tuple(sorted(e))] = edge_mult.get(tuple(sorted(e)), 0) + 1
say("  edge multiplicities: %s"
    % sorted(set(edge_mult.get(e, 0) for e in EDGES)))

stot, sranks, sparity = pages(sf)
for r in range(2, 6):
    _, cell = sf.page_profile(r)
    say("  E_%d total = %-3d  cells %s" % (r, stot[r], dict(sorted(cell.items()))))
for r in sorted(sranks):
    say("  rank d_%d = %d" % (r, sranks[r]))
say("  parity check (E_r - E_{r+1} even at every r): %s" % sparity)
say()

say("-" * 74)
say("GATE G3 (search): do E_2 = 2f+2 and rank d_2 = f-1 survive the carrier change?")
say("-" * 74)
f_sf = len(FANO)
pred_E2, pred_d2 = 2 * f_sf + 2, f_sf - 1
say("  f = %d  ->  predicted E_2 = %d, predicted rank d_2 = %d"
    % (f_sf, pred_E2, pred_d2))
say("  measured  E_2 = %d, measured  rank d_2 = %d" % (stot[2], sranks[2]))
say("  E_2 formula:      %s" % ("HOLDS" if stot[2] == pred_E2 else "FAILS"))
say("  rank d_2 formula: %s" % ("HOLDS" if sranks[2] == pred_d2 else "FAILS"))
say()

say("-" * 74)
say("GATE G5 (search): largest r with rank d_r nonzero on this carrier")
say("-" * 74)
nz = [r for r in sorted(sranks) if sranks[r] != 0]
say("  nonzero differentials at r = %s" % (nz if nz else "none"))
say("  max r with d_r nonzero: %s" % (max(nz) if nz else "collapsed at E_2"))
say("  scope: flag depth of THIS filtration on THIS carrier. Not the max r = 2")
say("         of the order-4 elements in S0-chain 1b.35 -- different spectral")
say("         sequence, different filtration, not to be merged.")
say()

# ---------------------------------------------------------------- G6 search
say("-" * 74)
say("GATE G6 (search): plain F2 homology, checked against E_infinity")
say("-" * 74)
b = betti(sf)
say("  Betti numbers of the single-Fano carrier: %s" % dict(sorted(b.items())))
say("  sum of Betti = %d" % sum(b.values()))
say("  E_5 total (page has stabilised: E_4 = E_5 is %s) = %d"
    % (stot[4] == stot[5], stot[5]))
g6_ok = (sum(b.values()) == stot[5])
say("G6: %s" % ("PASS -- graded pieces sum to the homology (field coefficients)"
               if g6_ok else "FAIL -- page total does not match the homology"))
say()

# comparison against the closed-surface carrier with the same f
say("-" * 74)
say("SIDE BY SIDE, same f = 7, two carriers")
say("-" * 74)
big = [r for r in reps_by_orbit if r[1] == 7][0]
bfc = make(big[2])
btot, branks, _ = pages(bfc)
bb = betti(bfc)
say("  closed surface, 14 faces : E2=%-3d rank d2=%-2d E_inf=%-3d Betti=%s"
    % (btot[2], branks[2], btot[5], dict(sorted(bb.items()))))
say("  single Fano,     7 faces : E2=%-3d rank d2=%-2d E_inf=%-3d Betti=%s"
    % (stot[2], sranks[2], stot[5], dict(sorted(b.items()))))
say()

say("=" * 74)
say("SUMMARY")
say("=" * 74)
say("  G1 control  : %s" % ("PASS" if g1_ok else "FAIL"))
say("  G4 control  : %s" % ("PASS" if g4_ok else "FAIL"))
say("  G6 check    : %s" % ("PASS" if g6_ok else "FAIL"))
say("  measured on the single-Fano carrier: E_2=%d, rank d_2=%d, E_inf=%d"
    % (stot[2], sranks[2], stot[5]))
say("  the two fitted formulas: E_2=2f+2 %s, rank d_2=f-1 %s"
    % ("HOLDS" if stot[2] == pred_E2 else "FAILS",
       "HOLDS" if sranks[2] == pred_d2 else "FAILS"))

with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(OUT) + "\n")
