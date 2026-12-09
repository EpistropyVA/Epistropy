"""Where the second grading axis carries anything the first does not.

Context.  '谱序列·链复形·n体耦合.md §4' records that on the orbit filtration the
level s decides the cell degree n -- vertices s=3, edges s=2, faces s=0 or 1 --
so the two gradings are not independent and the three non-zero E_2 cells lie on
one diagonal.  The one place where a single n admits two values of s is n=2,
where s=0 marks a Fano line and s=1 marks a non-Fano triangle.  '§1b.35'
supplies what that split is: the 2-flats of F2^3 number fourteen, seven through
the origin and seven not; the ones through the origin are the Fano lines, the
ones not through it are affine planes, each the coset of exactly one line.

So the split at n=2 is the split between 'passes through the origin' and 'does
not'.  This run measures how much of the second axis that one bit accounts for.

GATE G1 (control, must reproduce).  The 2-flat census of F2^3 is recomputed
from scratch: the count must come out 14, split 7 through the origin and 7 not,
and the seven through the origin must coincide with the seven canonical Fano
lines after deleting the origin.  These are the values recorded in §1b.35.

GATE G2 (search).  Over the three closed-surface orbit representatives the
support of the E_2 page is listed as (s, n) pairs and the relation s + n is
computed per cell.  The arm can report a constant sum, a sum with exceptions,
or no pattern.

GATE G3 (search).  The cell (s=1, n=2) -- the lateral, non-origin, affine row --
is read on every one of the three orbits, and also on the single-Fano carrier
where that row is empty by construction.  The arm can report non-zero, zero, or
absent.

GATE G4 (control, must break).  The same reader is pointed at (s=0, n=2), the
row that is known to be populated, and must return a non-zero dimension.  If it
returns zero for both rows the reader is blind rather than the row empty.

GATE G5 (search).  For each orbit the number of faces at level 0 and level 1 is
counted, so that a zero reading at (1,2) can be told apart from an empty row:
a populated row that still gives zero on E_2 is a cancellation, an empty row is
an absence.

Scope.  F2 coefficients, seven-point carrier, the orbit filtration of §4.  No
claim about other filtrations.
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
        basis, pivots = [], []
        k = 0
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


say("=" * 74)
say("WHERE THE SECOND AXIS CARRIES A BIT")
say("=" * 74)
say()

say("-" * 74)
say("GATE G1 (control): the 2-flat census of F2^3")
say("-" * 74)
flats = []
for quad in combinations(range(8), 4):
    x = 0
    for v in quad:
        x ^= v
    if x == 0:
        flats.append(quad)
through = [q for q in flats if 0 in q]
away = [q for q in flats if 0 not in q]
say("  criterion: a 4-set is a 2-flat iff the XOR of its four points is zero")
say("  2-flats found: %d   through the origin: %d   not: %d"
    % (len(flats), len(through), len(away)))
lines_from_flats = sorted(tuple(x for x in q if x) for q in through)
g1_ok = (len(flats) == 14 and len(through) == 7 and len(away) == 7
         and lines_from_flats == sorted(FANO))
say("  origin-flats minus the origin == the canonical Fano lines: %s"
    % (lines_from_flats == sorted(FANO)))
say("  recorded in §1b.35: 14, split 7 / 7")
say("G1: %s" % ("PASS" if g1_ok else "FAIL"))
say()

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

say("-" * 74)
say("GATE G2 (search): the E_2 support as (s, n), and the sum s + n")
say("-" * 74)
for size, f, faces in reps:
    fc = make(faces)
    cells = []
    for s in range(-1, 6):
        for n in range(3):
            d = fc.E_dim(2, s, n)
            if d:
                cells.append(((s, n), d, s + n))
    say("  orbit %-3d f=%d : %s"
        % (size, f, "  ".join("(s=%d,n=%d)dim%d s+n=%d" % (c[0][0], c[0][1], c[1], c[2])
                              for c in cells)))
sums = set()
for size, f, faces in reps:
    fc = make(faces)
    for s in range(-1, 6):
        for n in range(3):
            if fc.E_dim(2, s, n):
                sums.add(s + n)
say("  set of s+n values over all populated cells: %s" % sorted(sums))
say()

say("-" * 74)
say("GATE G3/G4/G5 (search + control): the lateral row (s=1, n=2)")
say("-" * 74)
say("  orbit   faces at level 0 (Fano)   at level 1 (affine)   E_2(0,2)   E_2(1,2)")
for size, f, faces in reps:
    fc = make(faces)
    l0 = sum(1 for c in fc.cells[2] if fc.level[c] == 0)
    l1 = sum(1 for c in fc.cells[2] if fc.level[c] == 1)
    say("  %-6d  %-24d %-21d %-10d %d"
        % (size, l0, l1, fc.E_dim(2, 0, 2), fc.E_dim(2, 1, 2)))
sf = make(sorted(FANO))
say("  single Fano carrier: level-0 faces %d, level-1 faces %d, "
    "E_2(0,2)=%d, E_2(1,2)=%d"
    % (sum(1 for c in sf.cells[2] if sf.level[c] == 0),
       sum(1 for c in sf.cells[2] if sf.level[c] == 1),
       sf.E_dim(2, 0, 2), sf.E_dim(2, 1, 2)))
g4_ok = any(make(faces).E_dim(2, 0, 2) for _, _, faces in reps)
say("G4: %s" % ("PASS -- the reader does return non-zero somewhere"
               if g4_ok else "FAIL -- reader is blind"))
say()

say("=" * 74)
say("SUMMARY")
say("=" * 74)
say("  G1 %s | G4 %s" % ("PASS" if g1_ok else "FAIL", "PASS" if g4_ok else "FAIL"))
say("  populated cells satisfy s+n in %s" % sorted(sums))
say("  the affine (level-1) face row is populated as cells but reads")
say("  E_2(1,2) = %s on the three orbits"
    % [make(faces).E_dim(2, 1, 2) for _, _, faces in reps])

with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(OUT) + "\n")
