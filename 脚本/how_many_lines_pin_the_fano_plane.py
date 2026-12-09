"""How many lines of a Fano plane pin the remaining ones, and what that does to the completion reading.

Context.  The organisation-floor table in '谱序列·链复形·n体耦合.md §4' reads the
three GL(3,2)-orbits of closed surfaces by f, the number of faces that are Fano
lines: f = 7 is recorded as "1 Fano plane, 7/7 full", f = 4 as "4/7 not
enough", f = 1 as "1/7 not enough".  That table treats f as a completion
measure against a floor of seven.  If four lines already determine the other
three, the floor is four and not seven, and the two "not enough" cells are
answering the wrong question.

The question is asked on the seven-point set, not inside the fixed F2^3
labelling.  Inside the labelling there is exactly one line set (the triples
with XOR zero).  As a point set of size seven there are thirty Steiner triple
systems, and the question is how many of them contain a given sub-collection
of the canonical seven lines.

GATE G1 (control, must reproduce an external value).  All Steiner triple
systems on seven labelled points are enumerated from scratch.  The count must
come out at 30, which is the classical value and is not computed anywhere else
in this file.  A different count means the enumerator is wrong and every arm
below is void.

GATE G2 (search).  For every k from 1 to 7 and every k-subset of the canonical
seven lines, the number of STS(7) containing that subset is counted.  The
distribution over subsets is reported per k.  The smallest k at which every
k-subset has exactly one extension is read off.  The machine is not told what
that k is.

GATE G3 (search).  At k = 4 specifically, the subsets are split into those with
a unique extension and those with more than one, and the two classes are
described by an invariant that does not mention the answer: how many points
each subset covers, and how many pairs of its lines meet.

GATE G4 (control, must break).  A four-triple collection that lies in no
Steiner system at all is fed to the same counter.  It must return zero.  If it
returns a positive count the containment test is not testing containment.

GATE G5 (search, the framework-side question).  The f = 4 orbit representative
is rebuilt, its four Fano faces are extracted, and that specific four-subset is
looked up in the G2 table.  This decides whether the "4/7 not enough" cell is
about a determining or a non-determining four-subset.

Scope.  Seven labelled points.  Steiner triple systems of order seven, i.e.
Fano planes as incidence structures on that point set.  No claim about q > 2 or
about larger point sets.
"""

import sys
from itertools import combinations

sys.stdout.reconfigure(encoding="utf-8")

OUT = []


def say(s=""):
    OUT.append(str(s))
    print(s)


PTS = list(range(1, 8))
PAIRS = list(combinations(PTS, 2))
ALLT = [t for t in combinations(PTS, 3)]
CANON = sorted(t for t in ALLT if t[0] ^ t[1] ^ t[2] == 0)

pairs_of = {t: set(combinations(t, 2)) for t in ALLT}


def all_sts():
    """Every partition of the 21 pairs into 7 triples, built pair by pair."""
    found = []
    uncovered0 = set(PAIRS)

    def rec(chosen, uncovered):
        if not uncovered:
            found.append(tuple(sorted(chosen)))
            return
        p = min(uncovered)
        for t in ALLT:
            if p not in pairs_of[t]:
                continue
            if not pairs_of[t] <= uncovered:
                continue
            chosen.append(t)
            rec(chosen, uncovered - pairs_of[t])
            chosen.pop()

    rec([], uncovered0)
    return found


STS = all_sts()
STS_SETS = [set(s) for s in STS]

say("=" * 74)
say("HOW MANY LINES PIN THE FANO PLANE")
say("=" * 74)
say()

say("-" * 74)
say("GATE G1 (control, must reproduce the classical count)")
say("-" * 74)
say("  Steiner triple systems on 7 labelled points enumerated: %d" % len(STS))
say("  classical value: 30")
g1_ok = (len(STS) == 30)
say("  canonical XOR-zero line set is among them: %s" % (set(CANON) in STS_SETS))
say("G1: %s" % ("PASS" if g1_ok and set(CANON) in STS_SETS else "FAIL"))
say()


def extensions(sub):
    return [s for s in STS_SETS if set(sub) <= s]


say("-" * 74)
say("GATE G2 (search): extensions of every k-subset of the canonical seven")
say("-" * 74)
first_pinning_k = None
table = {}
for k in range(1, 8):
    counts = {}
    for sub in combinations(CANON, k):
        c = len(extensions(sub))
        counts[c] = counts.get(c, 0) + 1
    table[k] = counts
    uniq = (set(counts) == {1})
    if uniq and first_pinning_k is None:
        first_pinning_k = k
    say("  k=%d  subsets=%-3d  extension-count distribution %s%s"
        % (k, sum(counts.values()), dict(sorted(counts.items())),
           "   <- every subset pins" if uniq else ""))
say()
say("  smallest k at which EVERY k-subset has a unique extension: %s"
    % first_pinning_k)
say()

say("-" * 74)
say("GATE G3 (search): what separates the pinning 4-subsets from the rest")
say("-" * 74)
by_class = {}
for sub in combinations(CANON, 4):
    c = len(extensions(sub))
    supp = set()
    for t in sub:
        supp |= set(t)
    meets = sum(1 for a, b in combinations(sub, 2) if set(a) & set(b))
    key = (c, len(supp), meets)
    by_class[key] = by_class.get(key, 0) + 1
say("  (extensions, points covered, pairs of lines that meet) -> how many 4-subsets")
for key in sorted(by_class):
    say("    %-14s %d" % (str(key), by_class[key]))
say()

say("-" * 74)
say("GATE G6 (search): which 3-subsets fail to pin, described without naming the answer")
say("-" * 74)
fail3, pass3 = [], []
for sub in combinations(CANON, 3):
    (fail3 if len(extensions(sub)) > 1 else pass3).append(sub)
say("  3-subsets that pin: %d   that do not: %d" % (len(pass3), len(fail3)))


def common_points(sub):
    inter = set(sub[0])
    for t in sub[1:]:
        inter &= set(t)
    return sorted(inter)


def profile(subs):
    d = {}
    for sub in subs:
        supp = set()
        for t in sub:
            supp |= set(t)
        key = (len(common_points(sub)), len(supp))
        d[key] = d.get(key, 0) + 1
    return dict(sorted(d.items()))


say("  (size of common intersection, points covered) -> count")
say("    non-pinning: %s" % profile(fail3))
say("    pinning    : %s" % profile(pass3))
concurrent = [sub for sub in combinations(CANON, 3) if len(common_points(sub)) == 1]
say("  3-subsets with a common point: %d" % len(concurrent))
say("  do the non-pinning ones coincide with the concurrent ones? %s"
    % (set(fail3) == set(concurrent)))
say("  each point of the seven lies on how many canonical lines: %s"
    % sorted({sum(1 for t in CANON if v in t) for v in PTS}))
say()

say("-" * 74)
say("GATE G4 (control, must break: a four-triple set inside no Steiner system)")
say("-" * 74)
bad = [(1, 2, 3), (1, 2, 4), (5, 6, 7), (3, 4, 5)]
nbad = len(extensions(bad))
say("  fed %s  ->  extensions = %d" % (bad, nbad))
say("  (the first two triples share the pair (1,2), so no Steiner system holds both)")
g4_ok = (nbad == 0)
say("G4: %s" % ("PASS" if g4_ok else "FAIL -- containment test is not testing containment"))
say()

say("-" * 74)
say("GATE G5 (search): the f = 4 orbit representative's own four Fano faces")
say("-" * 74)

EDGES = PAIRS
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
CAN = set(CANON)
reps, rem = [], set(surf)
while rem:
    s = next(iter(rem))
    orb = {frozenset(tuple(sorted(p[v] for v in f)) for f in s) for p in G}
    reps.append((len(orb), len(CAN & set(s)), sorted(s)))
    rem -= orb
reps.sort()

for size, f, faces in reps:
    fano_faces = sorted(t for t in faces if t in CAN)
    n_ext = len(extensions(fano_faces)) if fano_faces else len(STS)
    say("  orbit size %-3d  f=%d  its Fano faces %s"
        % (size, f, fano_faces if f <= 4 else "(all seven)"))
    say("                 extensions of that set inside STS(7): %d%s"
        % (n_ext, "   <- pinned" if n_ext == 1 else "   <- not pinned"))
say()

say("=" * 74)
say("SUMMARY")
say("=" * 74)
say("  G1 control : %s" % ("PASS" if g1_ok else "FAIL"))
say("  G4 control : %s" % ("PASS" if g4_ok else "FAIL"))
say("  smallest k that always pins: %s" % first_pinning_k)
say("  k=4 distribution: %s" % dict(sorted(table[4].items())))

with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(OUT) + "\n")
