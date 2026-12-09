"""Does the size-8 orbit consist of biembeddings of two Fano planes?

Context.  The 120 closed surfaces on the seven-point carrier fall into three
GL(3,2)-orbits of sizes 8 / 56 / 56, with Fano-face counts f = 7 / 1 / 4.  The
literature on triangular embeddings of K7 in the torus names a specific family:
a triangular embedding whose 14 faces split into two Steiner triple systems of
order 7 (two Fano planes) is called a biembedding, and the reported count is
that exactly eight Fano planes are orthogonal to any given one.  This run tests
whether the size-8 orbit is that family, using only local computation.

GATE G1 (search).  For every one of the 120 surfaces, the 14 faces are searched
for a partition into two blocks of seven such that each block is itself a
Steiner triple system on the seven points (every pair of points covered exactly
once).  The search ranges over all 2-colourings consistent with the STS
condition, implemented by testing the two candidate blocks directly.  This arm
can report that no surface admits such a partition, that some do, or that all
do; the outcome is not fixed by the construction.

GATE G2 (search).  For the surfaces that do admit such a partition, the two
blocks are each tested for being the Fano plane of the F2^3 structure, i.e. the
set of triples with XOR zero.  A block can be an STS without being that
particular one (an STS(7) is unique up to relabelling but not as a labelled
set), so this is a strictly stronger condition and the arm can fail.

GATE G3 (search).  Stabiliser orders in GL(3,2) are computed by direct orbit
counting for one representative of each orbit, and checked against 168 / orbit
size.  The literature reading to compare against is that the colour-preserving
automorphism group of the embedding is the Frobenius group of order 21.

GATE G4 (control, must break).  The STS test is fed a block that is known not
to be an STS -- seven triples chosen so that some pair is covered twice.  If
the test accepts it, the test has no discriminating power.

Scope.  Seven-point carrier, F2^3 labelling fixed.  No claim is made here about
the two size-56 orbits beyond what the gates report.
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


def is_sts(block):
    """A set of triples on seven points covering every pair exactly once."""
    if len(block) != 7:
        return False
    seen = set()
    for t in block:
        for e in combinations(sorted(t), 2):
            if e in seen:
                return False
            seen.add(e)
    return len(seen) == 21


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
say("IS THE SIZE-8 ORBIT THE FANO BIEMBEDDING FAMILY")
say("=" * 74)
say("[setup] %d surfaces, orbit sizes %s, Fano-face counts %s"
    % (len(surfaces), [len(o) for o in ORB],
       [len([f for f in o[0] if f in FANO]) for o in ORB]))
say()

say("-" * 74)
say("GATE G1 (search): which surfaces split into two Steiner triple systems")
say("-" * 74)
splits = {}
for oi, o in enumerate(ORB):
    n_ok = 0
    for s in o:
        faces = list(s)
        found = False
        for block in combinations(faces, 7):
            rest = [f for f in faces if f not in block]
            if is_sts(set(block)) and is_sts(set(rest)):
                found = True
                break
        if found:
            n_ok += 1
    splits[oi] = n_ok
    say("  orbit %d (size %2d, f=%d): %d of %d admit a two-STS split"
        % (oi, len(o), len([f for f in o[0] if f in FANO]), n_ok, len(o)))
say()

say("-" * 74)
say("GATE G2 (search): is one of the two blocks the F2^3 Fano plane itself")
say("-" * 74)
for oi, o in enumerate(ORB):
    n_fano = 0
    for s in o:
        rest = frozenset(f for f in s if f not in FANO)
        if FANO <= s and is_sts(set(rest)):
            n_fano += 1
    say("  orbit %d (size %2d): %d of %d contain the Fano plane AND have the "
        "complementary seven faces forming an STS"
        % (oi, len(o), n_fano, len(o)))
say()

say("-" * 74)
say("GATE G3 (search): stabiliser orders in GL(3,2)")
say("-" * 74)
for oi, o in enumerate(ORB):
    rep = o[0]
    stab = [p for p in G if act(p, rep) == rep]
    say("  orbit %d: size %2d, |Stab| = %3d, size x |Stab| = %d  (|GL(3,2)| = %d)"
        % (oi, len(o), len(stab), len(o) * len(stab), len(G)))
say("  literature comparison: the colour-preserving automorphism group of a")
say("  triangular embedding of K7 is reported as the Frobenius group of order 21")
say()

say("-" * 74)
say("GATE G4 (control, must break): feed the STS test a non-STS block")
say("-" * 74)
bad = list(sorted(FANO))[:6] + [(1, 2, 4)]
say("  block with a repeated pair accepted by is_sts? %s" % is_sts(set(bad)))
say("  => %s" % ("CONTROL BROKEN, the STS test accepts anything"
                 if is_sts(set(bad)) else
                 "rejected : the STS test has discriminating power"))
say()

say("=" * 74)
say("READING")
say("=" * 74)
for oi, o in enumerate(ORB):
    say("  orbit %d : size %2d, f = %d, two-STS split on %d of %d"
        % (oi, len(o), len([f for f in o[0] if f in FANO]),
           splits[oi], len(o)))

with open("orbit8_is_the_fano_biembedding_results.txt", "w",
          encoding="utf-8") as fh:
    fh.write("\n".join(OUT) + "\n")
