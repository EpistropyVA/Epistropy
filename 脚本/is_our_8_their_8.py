"""Is the size-8 orbit's complementary half orthogonal to the fixed Fano plane?

Context.  A second literature pass returned the verbatim definition used in
arXiv:2408.03743 Prop. 2.1: two Fano planes are orthogonal when any line of one
meets any line of the other in exactly one point, and there are precisely eight
Fano planes orthogonal to a given one, counted directly as 4 x 2.

A local run found that the size-8 GL(3,2)-orbit of the 120 closed surfaces
consists of the eight surfaces whose fourteen faces contain all seven lines of
the fixed F2^3 Fano plane.  Whether "our eight" is "their eight" depends on a
question no run has asked yet: are the seven complementary faces a Fano plane
ORTHOGONAL to the fixed one, in the paper's sense?  Same count is not same
object, so this is tested rather than asserted.

GATE G1 (search).  For each of the eight surfaces in the size-8 orbit, the
seven complementary faces are extracted and every (line of F, line of S) pair
is checked for meeting in exactly one point.  The search is over the 7 x 7 = 49
pairs per surface for any pair meeting in zero or two points.  This arm can
report ORTHOGONAL for all eight, for some, or for none.

GATE G2 (search).  The eight complementary halves are collected as sets and
counted after deduplication.  If "our eight" is "their eight", eight distinct
Fano planes should appear.  Fewer would mean the orbit is not in bijection with
the orthogonal planes.

GATE G3 (control, must break).  The orthogonality test is fed the fixed Fano
plane against itself.  A plane is never orthogonal to itself (each line meets
itself in three points), so the test must report failure here.  If it passes,
the test accepts anything and G1 carries no information.

GATE G4 (search).  The same orthogonality test is run on the complementary
halves of the two size-56 orbits, to see whether orthogonality also holds there
(which would mean it does not characterise the size-8 orbit).

Scope.  Seven-point carrier, F2^3 labelling fixed.
"""

import sys
from itertools import combinations

sys.stdout.reconfigure(encoding="utf-8")

OUT = []


def say(s=""):
    OUT.append(str(s))
    print(s)


V7 = list(range(1, 8))
EDGES = list(combinations(V7, 2))
ALLT = list(combinations(V7, 3))
FANO = frozenset(t for t in ALLT if t[0] ^ t[1] ^ t[2] == 0)


def orthogonal(A, B):
    """Every line of A meets every line of B in exactly one point."""
    for a in A:
        for b in B:
            if len(set(a) & set(b)) != 1:
                return False
    return True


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
surfaces = []


def build(cov, chosen):
    e = None
    for ee in EDGES:
        if cov[ee] < 2:
            e = ee
            break
    if e is None:
        surfaces.append(frozenset(chosen))
        return
    for f in by_edge[e]:
        if f in chosen:
            continue
        if any(cov[tuple(sorted(g))] >= 2 for g in combinations(f, 2)):
            continue
        for g in combinations(f, 2):
            cov[tuple(sorted(g))] += 1
        chosen.add(f)
        build(cov, chosen)
        chosen.discard(f)
        for g in combinations(f, 2):
            cov[tuple(sorted(g))] -= 1


build({e: 0 for e in EDGES}, set())
surfaces = sorted(set(surfaces), key=lambda s: sorted(s))


def act(p, s):
    return frozenset(tuple(sorted(p[v] for v in f)) for f in s)


rem, ORB = set(surfaces), []
while rem:
    x = next(iter(rem))
    o = {act(p, x) for p in G}
    ORB.append(sorted(o, key=lambda s: sorted(s)))
    rem -= o
ORB.sort(key=len)

say("=" * 74)
say("IS OUR EIGHT THEIR EIGHT")
say("=" * 74)
say("[setup] orbit sizes %s, Fano-face counts %s"
    % ([len(o) for o in ORB],
       [len([f for f in o[0] if f in FANO]) for o in ORB]))
say("[definition used] orthogonal: every line of one meets every line of the")
say("                  other in exactly one point (arXiv:2408.03743 Prop 2.1)")
say()

say("-" * 74)
say("GATE G1 (search): complementary half of each size-8 surface vs the Fano plane")
say("-" * 74)
ok = 0
halves = set()
for s in ORB[0]:
    rest = frozenset(f for f in s if f not in FANO)
    halves.add(rest)
    res = orthogonal(FANO, rest)
    ok += 1 if res else 0
    say("  complementary half of size %d : orthogonal = %s" % (len(rest), res))
say("  => %d of %d are orthogonal to the fixed Fano plane" % (ok, len(ORB[0])))
say()

say("-" * 74)
say("GATE G2 (search): how many DISTINCT complementary halves")
say("-" * 74)
say("  distinct complementary halves in the size-8 orbit: %d" % len(halves))
say("  => %s" % ("bijection with the eight orthogonal planes is possible"
                 if len(halves) == 8 else
                 "not eight distinct halves; the identification fails"))
say()

say("-" * 74)
say("GATE G3 (control, must break): the Fano plane against itself")
say("-" * 74)
say("  orthogonal(FANO, FANO) = %s" % orthogonal(FANO, FANO))
say("  => %s" % ("CONTROL BROKEN, the test accepts anything"
                 if orthogonal(FANO, FANO) else
                 "rejected : the orthogonality test has discriminating power"))
say()

say("-" * 74)
say("GATE G4 (search): does orthogonality also hold in the two size-56 orbits")
say("-" * 74)
for oi in (1, 2):
    n_orth = 0
    for s in ORB[oi]:
        shared = frozenset(f for f in s if f in FANO)
        rest = frozenset(f for f in s if f not in FANO)
        if len(rest) == 7 and orthogonal(FANO, rest):
            n_orth += 1
    say("  orbit %d (size %d, f=%d): %d surfaces have a 7-face complement "
        "orthogonal to the Fano plane"
        % (oi, len(ORB[oi]),
           len([f for f in ORB[oi][0] if f in FANO]), n_orth))
say()

say("=" * 74)
say("READING")
say("=" * 74)
if ok == 8 and len(halves) == 8:
    say("  the size-8 orbit is in bijection with the eight Fano planes")
    say("  orthogonal to the fixed one; our eight IS their eight.")
else:
    say("  the identification does not close; our eight and their eight are")
    say("  two eights until a further argument is supplied.")

with open("is_our_8_their_8_results.txt", "w", encoding="utf-8") as fh:
    fh.write("\n".join(OUT) + "\n")
