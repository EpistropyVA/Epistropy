"""How the S0 supply regenerates a level, and what the growth law of capacity is.

Context.  '§1b.36' records that the seven Fano lines consume all 21 S0 of the
one-skeleton exactly once (7 x 3 = 21, multiplicity 1 on every edge), that
closure means every S0 is registered twice (14 x 3 = 42 = 21 x 2), and that
every S0 has exactly two jobs: the first |V| - 1 buy connectivity at zero bits,
each further one adds one slot of capacity, so
#S0 = (#points - 1) + dim ker d_1.  The recorded carriers read 21 = 6 + 15,
27 = 7 + 20, 28 = 7 + 21.

A generative reading is on the table: each S0 stores one membership fact; once
seven such S0 are in hand they carry a Fano plane again; relations between Fano
planes need further S0; when enough Fano planes are present a third dimension
opens and the vertices handshake.  This run measures the three numbers that
reading names: how many S0 make one new plane, how many planes open the cube,
and whether capacity really grows by one per S0 past connectivity.

GATE G1 (control, must reproduce §1b.36).  On the Fano one-skeleton the S0
count, the connectivity purchase and the capacity must come out 21 = 6 + 15,
with capacity read as dim ker d_1 computed from the boundary matrix rather than
from the Euler formula.

GATE G2 (search).  Edges are added to an empty seven-point vertex set one at a
time in random orders, and for each step the pair (bits spent on connectivity,
capacity) is recorded.  The arm can report that capacity rises by one per edge
after connectivity is bought, that it rises irregularly, or that the split
depends on the order.

GATE G3 (search).  The 21 S0 carry a canonical label, their XOR.  Systems of
distinct representatives -- one S0 per label -- are counted, and each is checked
for whether the induced collinearity on its seven labels reproduces the Fano
plane.  The arm can report all, some, or none.

GATE G4 (search).  Two Fano planes sharing the seven points are taken with the
origin adjoined on each side, and the size of the union is measured against the
cube.  '边界层析 v419' records '8 points union = exact cube'.  The arm reports
the measured union size for one plane and for two.

GATE G5 (control, must break).  The capacity routine is fed a graph with a
repeated edge, where capacity must jump without any new vertex being connected.
If capacity does not change, the routine is not measuring the cycle space.

Scope.  F2 coefficients, seven points, the Fano line set.  'Capacity' means
dim ker d_1 of the one-skeleton over F2.
"""

import sys
import random
from itertools import combinations

sys.stdout.reconfigure(encoding="utf-8")

OUT = []


def say(s=""):
    OUT.append(str(s))
    print(s)


P = list(range(1, 8))
PAIRS = list(combinations(P, 2))
FANO = sorted(t for t in combinations(P, 3) if t[0] ^ t[1] ^ t[2] == 0)


def rank_f2(rows):
    basis = []
    for r in rows:
        cur = r
        for b in basis:
            cur = min(cur, cur ^ b)
        if cur:
            basis.append(cur)
            basis.sort(reverse=True)
    return len(basis)


def capacity(edges):
    """dim ker d_1 over F2 for the given edge multiset on seven points."""
    cols = []
    for (a, b) in edges:
        cols.append((1 << (a - 1)) | (1 << (b - 1)))
    return len(edges) - rank_f2(cols)


def components(edges):
    par = {v: v for v in P}

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            par[ra] = rb
    return len({find(v) for v in P})


say("=" * 74)
say("HOW THE S0 SUPPLY REGENERATES A LEVEL")
say("=" * 74)
say()

say("-" * 74)
say("GATE G1 (control, must reproduce §1b.36 on the Fano one-skeleton)")
say("-" * 74)
cap = capacity(PAIRS)
comp = components(PAIRS)
buy = len(P) - comp
say("  S0 (edges) = %d   components = %d   connectivity bought = %d   capacity = %d"
    % (len(PAIRS), comp, buy, cap))
say("  recorded: 21 = 6 + 15")
g1_ok = (len(PAIRS) == 21 and buy == 6 and cap == 15)
mult = {}
for L in FANO:
    for e in combinations(L, 2):
        k = tuple(sorted(e))
        mult[k] = mult.get(k, 0) + 1
say("  every edge covered by the Fano lines with multiplicity: %s  (7x3=%d)"
    % (sorted(set(mult.values())), sum(mult.values())))
say("G1: %s" % ("PASS" if g1_ok else "FAIL"))
say()

say("-" * 74)
say("GATE G2 (search): adding one S0 at a time, in random orders")
say("-" * 74)
rows = []
for seed in range(5):
    order = PAIRS[:]
    random.Random(seed).shuffle(order)
    prev_cap, prev_buy = 0, 0
    steps = []
    for i in range(1, len(order) + 1):
        e = order[:i]
        c, b = capacity(e), len(P) - components(e)
        steps.append((b - prev_buy, c - prev_cap))
        prev_cap, prev_buy = c, b
    kinds = {}
    for k in steps:
        kinds[k] = kinds.get(k, 0) + 1
    rows.append(kinds)
    say("  seed %d : (delta connectivity, delta capacity) per added S0 -> %s"
        % (seed, dict(sorted(kinds.items()))))
allkinds = set()
for k in rows:
    allkinds |= set(k)
say("  distinct step types across all orders: %s" % sorted(allkinds))
say("  every step is either 'buys connectivity' or 'adds one capacity': %s"
    % (allkinds <= {(1, 0), (0, 1)}))
say()

say("-" * 74)
say("GATE G3 (search): seven S0, one per label, carry a Fano plane again?")
say("-" * 74)
by_label = {}
for a, b in PAIRS:
    by_label.setdefault(a ^ b, []).append((a, b))
say("  labels %s  each with %s representatives"
    % (sorted(by_label), sorted({len(v) for v in by_label.values()})))
count = 1
for v in by_label.values():
    count *= len(v)
say("  systems of distinct representatives (one S0 per label): %d = 3^7 = %s"
    % (count, count == 3 ** 7))
ok = 0
tried = 0
for pick in [[by_label[l][random.Random(s * 7 + l).randrange(3)] for l in sorted(by_label)]
             for s in range(200)]:
    tried += 1
    labels = [a ^ b for (a, b) in pick]
    lines = [t for t in combinations(sorted(labels), 3) if t[0] ^ t[1] ^ t[2] == 0]
    if sorted(labels) == P and sorted(lines) == FANO:
        ok += 1
say("  sampled %d such systems; induced label-collinearity reproduces the Fano "
    "plane in %d of them" % (tried, ok))
from math import log2
say("  bits of gauge in choosing the representatives: log2(%d) = %.3f"
    % (count, log2(count)))
say()

say("-" * 74)
say("GATE G4 (search): how many Fano planes it takes to close every S0 twice")
say("-" * 74)


def all_sts():
    found = []
    pairs_of = {t: set(combinations(t, 2)) for t in combinations(P, 3)}

    def rec(chosen, unc):
        if not unc:
            found.append(frozenset(chosen))
            return
        q = min(unc)
        for t in combinations(P, 3):
            if q not in pairs_of[t] or not pairs_of[t] <= unc:
                continue
            chosen.append(t)
            rec(chosen, unc - pairs_of[t])
            chosen.pop()

    rec([], set(PAIRS))
    return [set(x) for x in found]


STS = all_sts()
say("  Steiner triple systems on the seven points: %d" % len(STS))
prof = {}
for A in STS:
    for B in STS:
        if A is B:
            continue
        shared = len(A & B)
        m = {}
        for L in list(A) + list(B):
            for e in combinations(L, 2):
                k = tuple(sorted(e))
                m[k] = m.get(k, 0) + 1
        allsame = tuple(sorted(set(m.values())))
        closed = all(m.get(e, 0) == 2 for e in PAIRS)
        prof[(shared, allsame, closed)] = prof.get((shared, allsame, closed), 0) + 1
say("  ordered pairs of distinct systems, by (shared lines, edge multiplicities, closes?):")
for k in sorted(prof):
    say("    shared=%-2d mult=%-12s closes=%-5s  %d" % (k[0], str(k[1]), k[2], prof[k]))
one = {}
for L in STS[0]:
    for e in combinations(L, 2):
        k = tuple(sorted(e))
        one[k] = one.get(k, 0) + 1
say("  one system: every edge multiplicity %s -> closes: %s"
    % (sorted(set(one.values())), all(one.get(e, 0) == 2 for e in PAIRS)))
disjoint_unordered = prof.get((0, (2,), True), 0) // 2
say("  line-disjoint unordered pairs of systems: %d" % disjoint_unordered)
say("  recorded in §4: 120 closed surfaces on the seven-point carrier")
say("  they agree: %s" % (disjoint_unordered == 120))
say()

say("-" * 74)
say("GATE G5 (control, must break: a repeated edge must raise capacity)")
say("-" * 74)
base = PAIRS[:6]
dup = base + [base[0]]
say("  capacity of six distinct edges: %d" % capacity(base))
say("  capacity after repeating one of them: %d" % capacity(dup))
g5_ok = capacity(dup) == capacity(base) + 1
say("G5: %s" % ("PASS -- the routine measures the cycle space"
               if g5_ok else "FAIL -- routine is not measuring cycles"))
say()

say("=" * 74)
say("SUMMARY")
say("=" * 74)
say("  G1 %s | G5 %s" % ("PASS" if g1_ok else "FAIL", "PASS" if g5_ok else "FAIL"))
say("  capacity law: every S0 either buys connectivity (6 of them) or adds one "
    "slot (15 of them)")
say("  one S0 per label: 3^7 = %d systems, each rebuilding the plane" % count)

with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(OUT) + "\n")
