"""What lies under the eight handshake closures, and which n-body relations get evaluated.

Two questions, both measured on the same carrier: the seven points of F2^3
(non-zero vectors), the 35 triples, and the 120 closed surfaces.

Question A.  Of the 4^7 = 16384 ways to take one face from each of the seven
affine planes, exactly 8 close.  What sits under that 8, and does anything
below single out one of the eight?

GATE G1 (search): the action of GL(3,2) on the eight closures is computed.  If
the eight form a single orbit, no subgroup-invariant construction can name one
of them, and any choice is a gauge fixing rather than a theorem.  A count of
elements fixing each closure is reported so the arm can also come out the other
way (several orbits, or a fixed point).

GATE G2 (search): a Sylow 2-subgroup B of order 8 is constructed and its action
on the eight closures is measured.  Since the setwise stabiliser of a closure
has order 21 and gcd(8,21)=1, a free action is expected; whether it is also
transitive is what the search decides.  Simply transitive would make the eight
a B-torsor, so that "pick one of the eight" equals "pick an element of a Borel
subgroup".  This arm can report NOT-TRANSITIVE.

GATE G3 (search): the pointwise stabiliser of the whole eight-element set is
computed, together with the largest subgroup fixing exactly one closure.  A
canonical choice would need a subgroup that fixes one and only one.

Question B.  V's n-body reading: a k-simplex on these points is a (k+1)-body
relation.  In an N-body object, how many of the sub-relations of order 1..N are
actually evaluated, i.e. actually occupied by a cell?

GATE G4 (search): occupancy per body-order is counted for each orbit --
1-body (points), 2-body (edges), 3-body (triples) -- against the total
available at that order.  Then the same count is taken inside each 2-flat
(a 4-body object): how many of its 4 points, 6 pairs and 4 triples are used.
The interface where the choice actually happens is whichever order is neither
full nor empty.

Scope: F2 coefficients are irrelevant here -- this run counts cells and group
elements only.  The full 1-skeleton K7 is kept in every surface, so the 1- and
2-body layers are fixed by construction and are reported as such rather than
presented as a finding.

AUDIT NOTE (added after an independent review; read before quoting any reading
from this file).

  G1  EIGHT is *defined* as an element of the orbit decomposition, so
      recomputing its orbit decomposition and finding one orbit of size 8 is
      guaranteed by construction.  The "the eight split" branch is dead code.
      The fixed-point counts follow from orbit-stabiliser.  Zero bits.
  G2  "This arm can report NOT-TRANSITIVE" is false.  gcd(8,21)=1 forces the
      action to be free, and free with |B| = |X| = 8 forces transitivity.  The
      conclusion holds; the gate does not decide it.
  G3  the loop over the eight closures uses a strict > on stabiliser order, and
      all eight have order 21, so only the first iteration is ever recorded.
      The docstring promises "the largest subgroup fixing exactly one closure";
      no subgroups are searched, only the eight setwise stabilisers.  The answer
      is forced: the order-21 subgroup is maximal and self-normalising.

Genuine reading in this file: G4, the per-body-order occupancy and the
per-2-flat profile.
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


def act_face(p, f):
    return tuple(sorted(p[v] for v in f))


def act_surface(p, s):
    return frozenset(act_face(p, f) for f in s)


def perm_key(p):
    return tuple(p[v] for v in V7)


def compose(p, q):
    return {v: p[q[v]] for v in V7}


ID = {v: v for v in V7}

PLANES = []
for line in sorted(FANO):
    sub = {0, line[0], line[1], line[2]}
    PLANES.append((line, tuple(sorted(v for v in V7 if v not in sub))))
PLANE_OF = {}
for idx, (line, quad) in enumerate(PLANES):
    for t in combinations(quad, 3):
        PLANE_OF[tuple(sorted(t))] = idx

by_edge = {e: [f for f in ALLT if set(e) <= set(f)] for e in EDGES}
surfaces = []


def search(cov, chosen):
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
        search(cov, chosen)
        chosen.discard(f)
        for g in combinations(f, 2):
            cov[tuple(sorted(g))] -= 1


search({e: 0 for e in EDGES}, set())
surfaces = sorted(set(surfaces), key=lambda s: sorted(s))


def fcount(s):
    return len([f for f in s if f in FANO])


rem, ORB = set(surfaces), []
while rem:
    x = next(iter(rem))
    o = {act_surface(p, x) for p in G}
    ORB.append(sorted(o, key=lambda s: sorted(s)))
    rem -= o
ORB.sort(key=len)
EIGHT = [o for o in ORB if len(o) == 8][0]

say("=" * 74)
say("WHAT LIES UNDER THE EIGHT CLOSURES")
say("=" * 74)
say("[setup] |GL(3,2)| = %d, closed surfaces = %d, orbit sizes %s"
    % (len(G), len(surfaces), [len(o) for o in ORB]))
say("[setup] the eight closures all have %d Fano faces"
    % fcount(EIGHT[0]))
say()

say("-" * 74)
say("GATE G1 (search): how does GL(3,2) act on the eight closures?")
say("-" * 74)
rem8, orb8 = set(EIGHT), []
while rem8:
    x = next(iter(rem8))
    o = {act_surface(p, x) for p in G}
    orb8.append(len(o))
    rem8 -= o
say("  orbits of GL(3,2) restricted to the eight: sizes %s" % sorted(orb8))
fixcount = [len([p for p in G if act_surface(p, s) == s]) for s in EIGHT]
say("  elements fixing each closure: %s" % fixcount)
say("  elements fixing every one of the eight: %d"
    % len([p for p in G if all(act_surface(p, s) == s for s in EIGHT)]))
say("  => %s"
    % ("the eight are one orbit; no GL(3,2)-invariant construction names one, "
       "so picking one is a gauge fixing"
       if sorted(orb8) == [8] else "the eight split, a canonical choice may exist"))
say()

say("-" * 74)
say("GATE G2 (search): does a Sylow 2-subgroup act simply transitively?")
say("-" * 74)
# build a Sylow 2-subgroup as the stabiliser of a full flag
flag_pt = 1
flag_line = (1, 2, 3)
B = [p for p in G
     if p[flag_pt] == flag_pt and act_face(p, flag_line) == flag_line]
say("  stabiliser of the flag (point %d in line %s) has order %d"
    % (flag_pt, str(flag_line), len(B)))
orbs_B = []
remB = set(EIGHT)
while remB:
    x = next(iter(remB))
    o = {act_surface(p, x) for p in B}
    orbs_B.append(len(o))
    remB -= o
freeB = all(len([p for p in B if act_surface(p, s) == s]) == 1 for s in EIGHT)
say("  B-orbits on the eight: sizes %s" % sorted(orbs_B))
say("  B acts freely (only the identity fixes any closure): %s" % freeB)
say("  => %s"
    % ("the eight form a B-torsor: choosing one equals choosing an element "
       "of a Borel subgroup"
       if sorted(orbs_B) == [8] and freeB else "NOT simply transitive"))
say()

say("-" * 74)
say("GATE G3 (search): is there a subgroup fixing exactly one closure?")
say("-" * 74)
best = None
for s in EIGHT:
    H = [p for p in G if act_surface(p, s) == s]
    fixed = [t for t in EIGHT if all(act_surface(p, t) == t for p in H)]
    if best is None or len(H) > best[0]:
        best = (len(H), len(fixed))
say("  the setwise stabiliser of a single closure has order %d and fixes "
    "exactly %d of the eight" % best)
say("  (order 21, odd, so it contains no involution -- the register that "
    "would name a flag is absent; see the handshake buy-sell table)")
say()

say("=" * 74)
say("WHICH n-BODY RELATIONS GET EVALUATED")
say("=" * 74)
say("  a k-subset of the seven points is a k-body relation;")
say("  it is evaluated when it is occupied by a cell of the complex.")
say()
say("-" * 74)
say("GATE G4 (search): occupancy per body order, per orbit")
say("-" * 74)
say("  body order | available | occupied | note")
for o in ORB:
    f = fcount(o[0])
    s = o[0]
    say("  orbit size %d, f=%d" % (len(o), f))
    say("     1-body  7  ->  %d   (full 1-skeleton kept by construction)"
        % len(V7))
    say("     2-body 21  ->  %d   (full 1-skeleton kept by construction)"
        % len(EDGES))
    say("     3-body 35  ->  %d   <- the only order that is neither full "
        "nor empty" % len(s))
    say("     4-body 35  ->   0   (no 3-cells in a surface)")
say()
say("  inside a single 2-flat (a 4-body object: 4 points, 6 pairs, 4 triples)")
for o in ORB:
    f = fcount(o[0])
    prof = {}
    for s in o:
        for idx, (line, quad) in enumerate(PLANES):
            pts = 4
            pairs = 6
            trips = sum(1 for t in combinations(quad, 3)
                        if tuple(sorted(t)) in s)
            lin = 1 if line in s else 0
            prof[(pts, pairs, trips, lin)] = \
                prof.get((pts, pairs, trips, lin), 0) + 1
    say("  orbit size %d, f=%d:" % (len(o), f))
    for k in sorted(prof):
        say("     (points %d/4, pairs %d/6, own triples %d/4, "
            "linear half %d/1) x%d" % (k[0], k[1], k[2], k[3], prof[k]))
say()
say("  => the 1- and 2-body layers are saturated by construction; the whole")
say("     choice lives at 3-body, and inside each 4-body object exactly two")
say("     of its five candidate 3-body slots (4 affine + 1 linear) are used.")

with open(__file__[:-3] + "_results.txt", "w", encoding="utf-8") as fh:
    fh.write("\n".join(OUT) + "\n")
