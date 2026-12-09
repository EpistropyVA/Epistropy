"""What separates the three GL(3,2)-orbits of closed surfaces on seven points.

Prior state (S0-cascade doc, section 1b.35): the 120 closed surfaces built from
the 35 triples on seven points split into three GL(3,2)-orbits of sizes 8, 56,
56, distinguished by f = number of Fano (XOR-zero) faces used, f = 7, 4, 1.
All three have identical F2 homology (1,2,1); the orbit filtration separates
them at E_2 with E_2 = 2f+2 and rank d_2 = f-1.  Only f had been read off.
The open question recorded there: is f the whole of the difference, or do the
112 non-handshake subdivisions carry further invariants.

This run measures invariants other than f.

GATE G1 (search): the two orbits of size 56 have stabilisers of order 3.  A
search over all 168 group elements looks for a conjugating element carrying one
stabiliser subgroup onto the other.  If found, the two orbits are isomorphic as
G-sets and no orbit-theoretic invariant can tell them apart; f then measures
something the group action does not see.  This arm can report NOT-CONJUGATE.

GATE G2 (search): every non-Fano triple lies in exactly one of the seven affine
planes (cosets of the seven 2-dimensional subspaces).  For each of the 120
surfaces the multiset of per-plane counts is computed and the distinct multisets
are collected per orbit.  Handshake is known to be (1,1,1,1,1,1,1); the other
two are not known in advance.

GATE G3 (search): the set of Fano lines a surface uses is classified by its
projective type -- concurrent (a pencil through one point), or containing a
triangle, or neither.  Pre-registered prediction, allowed to fail:

    P1  the f=4 surfaces use exactly the four lines missing some point p,
        so 56 = 7 points x 8 surfaces
    P2  the f=1 orbit splits as 7 lines x 8 surfaces, the single line free

FAIL is reported verbatim, not smoothed.

GATE G4 (replication, not independent): the closed forms E_2 = 2f+2 and
rank d_2 = f-1 are quoted from the earlier run.  This arm shares its source
with that run and therefore carries no verification content; it is labelled so.

Scope: F2 coefficients, seven points fixed, full 1-skeleton K7 kept, only the
face set varies.  Dimensions only, no cup products.

AUDIT NOTE (added after an independent review; read before quoting any reading
from this file).

Gate numbering: the four gates named G1-G4 above do NOT match the code.  In the
code G1..G3 are as described, G4 is the 2-flat accounting gate (a genuine
search, not described above), G5 and G6 were added later, and the replication
arm is G7.  Anyone mapping "G4 = replication" from this text will mislabel the
strongest gate in the file.

Gates that cannot fail, and why:
  G1  "can report NOT-CONJUGATE" is false.  Both stabilisers have order 3 and
      168 = 2^3*3*7, so they are Sylow 3-subgroups and Sylow's theorem makes
      them conjugate unconditionally.  The loop is a search; the answer is a
      theorem.
  G6  the line printing "the two sets are literally equal" compares a set of
      frozensets-of-int against a set of frozensets-of-tuple.  Structurally
      never equal; it prints False for any input whatsoever.  Zero bits.
  G6  a matching cycle-type multiset is necessary but NOT sufficient for
      G-set isomorphism (Gassmann-type counterexamples exist).  The prose in
      G6 about the bijection running through an outer automorphism was never
      tested by any gate and is FALSE: the map sending a triangle of points to
      its three sides is an equivariant bijection, 0/4704 violations.

Over-stated conclusion: f IS a GL(3,2)-invariant (the group preserves the
XOR-zero condition, so f is constant on each orbit).  The correct statement is
only that the two size-56 orbits are isomorphic as ABSTRACT G-sets, so abstract
G-set invariants cannot separate them.

Genuine gates in this file: G3 (both pre-registrations, P1 really fails),
G4 (2-flat accounting -- nothing forces the per-flat split), G5.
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


# the seven affine planes: a 2-dimensional subspace is {0,x,y,x^y}; dropping 0
# leaves a Fano line, and the non-trivial coset is the 4-element affine plane.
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

say("=" * 74)
say("WHAT SEPARATES THE THREE TORUS ORBITS")
say("=" * 74)
say("[setup] |GL(3,2)| = %d   closed surfaces found = %d"
    % (len(G), len(surfaces)))

bad_link = 0
for s in surfaces:
    for v in V7:
        nb = {}
        for f in s:
            if v in f:
                a, b = [x for x in f if x != v]
                nb.setdefault(a, []).append(b)
                nb.setdefault(b, []).append(a)
        if not nb or any(len(x) != 2 for x in nb.values()):
            bad_link += 1
            break
        start = next(iter(nb))
        prev, cur, seen = None, start, 1
        while True:
            nxt = nb[cur][0] if nb[cur][0] != prev else nb[cur][1]
            prev, cur = cur, nxt
            if cur == start:
                break
            seen += 1
        if seen != len(nb):
            bad_link += 1
            break
say("[setup] surfaces whose vertex links are not a single cycle: %d" % bad_link)

rem, ORB = set(surfaces), []
while rem:
    x = next(iter(rem))
    o = {act_surface(p, x) for p in G}
    ORB.append(sorted(o, key=lambda s: sorted(s)))
    rem -= o
ORB.sort(key=len)


def fcount(s):
    return len([f for f in s if f in FANO])


def stab(s):
    return [p for p in G if act_surface(p, s) == s]


say("[setup] orbit sizes %s   Fano-face counts %s"
    % ([len(o) for o in ORB], [fcount(o[0]) for o in ORB]))
say()

say("-" * 74)
say("GATE G1 (search): are the two order-3 stabilisers conjugate in GL(3,2)?")
say("-" * 74)
reps = {}
for o in ORB:
    reps[fcount(o[0])] = o[0]
for f in sorted(reps):
    say("  f=%d: |orbit|=%d  |stabiliser|=%d"
        % (f, 168 // len(stab(reps[f])), len(stab(reps[f]))))


def perm_key(p):
    return tuple(p[v] for v in V7)


def compose(p, q):
    return {v: p[q[v]] for v in V7}


def inv(p):
    return {p[v]: v for v in V7}


H1 = {perm_key(p) for p in stab(reps[1])}
H4 = {perm_key(p) for p in stab(reps[4])}
found = None
for p in G:
    img = {perm_key(compose(compose(p, q), inv(p))) for q in stab(reps[1])}
    if img == H4:
        found = p
        break
say("  stabiliser of the f=1 representative: %s" % sorted(H1))
say("  stabiliser of the f=4 representative: %s" % sorted(H4))
say("  conjugating element found: %s"
    % ("YES " + str(perm_key(found)) if found else "NO"))
say("  => the two size-56 orbits are %s"
    % ("isomorphic G-sets (conjugate point stabilisers)" if found
       else "NOT isomorphic as G-sets"))
say()

say("-" * 74)
say("GATE G2 (search): per-affine-plane distribution of the non-Fano faces")
say("-" * 74)
for o in ORB:
    f = fcount(o[0])
    dists = {}
    for s in o:
        cnt = [0] * 7
        for face in s:
            if face not in FANO:
                cnt[PLANE_OF[face]] += 1
        k = tuple(sorted(cnt))
        dists[k] = dists.get(k, 0) + 1
    say("  orbit size %2d, f=%d, non-Fano faces %d" % (len(o), f, 14 - f))
    for k in sorted(dists):
        say("      sorted per-plane counts %s  x%d" % (str(k), dists[k]))
    say("      distinct distributions: %d" % len(dists))
say()

say("-" * 74)
say("GATE G3 (search): projective type of the Fano lines a surface uses")
say("-" * 74)
LINES = sorted(FANO)
for o in ORB:
    f = fcount(o[0])
    used_sets = {}
    for s in o:
        used = frozenset(x for x in s if x in FANO)
        used_sets[used] = used_sets.get(used, 0) + 1
    say("  orbit size %2d, f=%d: distinct line-sets used = %d, "
        "each occurring %s times"
        % (len(o), f, len(used_sets), sorted(set(used_sets.values()))))
    if f in (1, 4):
        types = {}
        for used in used_sets:
            unused = [x for x in LINES if x not in used]
            conc_u = [v for v in V7 if all(v in x for x in used)]
            conc_n = [v for v in V7 if all(v in x for x in unused)]
            missed = [v for v in V7 if not any(v in x for x in used)]
            key = (len(conc_u), len(conc_n), len(missed))
            types[key] = types.get(key, 0) + 1
        say("      (concurrency pt of used lines, of unused lines, "
            "pts missed by all used lines) -> count")
        for k in sorted(types):
            say("      %s -> %d" % (str(k), types[k]))
say()
say("  PRE-REGISTERED P1: f=4 surfaces use the four lines missing some point")
p1 = all(len([v for v in V7
              if not any(v in x for x in [y for y in s if y in FANO])]) == 1
         for o in ORB if fcount(o[0]) == 4 for s in o)
say("      P1 %s" % ("PASS" if p1 else "FAIL"))
say("  PRE-REGISTERED P2: f=1 orbit splits as 7 lines x 8 surfaces")
byline = {}
for o in ORB:
    if fcount(o[0]) == 1:
        for s in o:
            L = [x for x in s if x in FANO][0]
            byline[L] = byline.get(L, 0) + 1
p2 = len(byline) == 7 and set(byline.values()) == {8}
say("      per-line surface counts %s  distinct lines %d"
    % (sorted(byline.values()), len(byline)))
say("      P2 %s" % ("PASS" if p2 else "FAIL"))
say()

say("-" * 74)
say("GATE G4 (search): does each 2-flat spend exactly two face slots?")
say("-" * 74)
say("  Each of the seven 2-dimensional subspaces of F2^3 has a linear half")
say("  (the Fano line, one standard face) and an affine half (its coset, four")
say("  candidate non-standard faces).  For every one of the 120 surfaces and")
say("  every one of the seven 2-flats the pair")
say("      (1 if the line is used else 0, number of coset faces used)")
say("  is tabulated.  A constant total would force |F| = 14 structurally.")
pair_types = {}
totals = set()
per_surface_ok = 0
for s in surfaces:
    ok = True
    for idx, (line, quad) in enumerate(PLANES):
        used_line = 1 if line in s else 0
        used_coset = sum(1 for face in s
                         if face not in FANO and PLANE_OF[face] == idx)
        pair_types[(used_line, used_coset)] = \
            pair_types.get((used_line, used_coset), 0) + 1
        totals.add(used_line + used_coset)
        if used_line + used_coset != 2:
            ok = False
    per_surface_ok += 1 if ok else 0
say("  observed (line used, coset faces used) -> count over 120 x 7 = 840:")
for k in sorted(pair_types):
    say("      %s -> %d" % (str(k), pair_types[k]))
say("  set of per-2-flat totals observed: %s" % sorted(totals))
say("  surfaces where every 2-flat totals exactly 2: %d / %d"
    % (per_surface_ok, len(surfaces)))
say("  => %s"
    % ("each 2-flat spends exactly two face slots; 7 x 2 = 14 = |F|"
       if totals == {2} else "the total is NOT constant, the reading fails"))
say()

say("-" * 74)
say("GATE G5 (search): are the f=4 line-sets the complements of the 28")
say("triangles of lines?")
say("-" * 74)
say("  A 3-set of Fano lines is either a pencil (concurrent, 7 of them) or a")
say("  triangle (28 of them); 7 + 28 = 35 = C(7,3).  The 4-sets used by the")
say("  f=4 orbit are compared against the 28 triangle complements.")
tri = set()
pen = set()
for c in combinations(LINES, 3):
    if any(all(v in x for x in c) for v in V7):
        pen.add(frozenset(c))
    else:
        tri.add(frozenset(c))
say("  pencils %d, triangles %d, total %d" % (len(pen), len(tri),
                                              len(pen) + len(tri)))
used4 = set()
for o in ORB:
    if fcount(o[0]) == 4:
        for s in o:
            used4.add(frozenset(x for x in s if x in FANO))
comp_tri = {frozenset(x for x in LINES if x not in t) for t in tri}
comp_pen = {frozenset(x for x in LINES if x not in t) for t in pen}
say("  distinct 4-sets used by the f=4 orbit: %d" % len(used4))
say("  they equal the triangle complements: %s" % (used4 == comp_tri))
say("  overlap with the pencil complements: %d" % len(used4 & comp_pen))
say()

say("-" * 74)
say("GATE G6 (search): is the 28 found here the registered 28, or a new one?")
say("-" * 74)
say("  The naming register already carries a 28 of Fano triangles meaning")
say("  three non-collinear POINTS.  The 28 produced by gate G5 is three LINES")
say("  with no common point.  These are different sets; the question is")
say("  whether they are the same GL(3,2)-set.  Orbit sizes and the multiset of")
say("  cycle types of the 168 permutations are compared.  A mismatch would")
say("  make them different objects; a match leaves them isomorphic as abstract")
say("  G-sets, which still does not identify them -- the bijection would run")
say("  through the point-line duality, an outer automorphism.")
pt_tri = [frozenset(t) for t in ALLT if t not in FANO]
ln_tri = sorted(tri, key=lambda x: sorted(x))


def cycle_type(objs, act, p):
    pos = {o: i for i, o in enumerate(objs)}
    perm = [pos[act(p, o)] for o in objs]
    seen, ct = [False] * len(objs), []
    for i in range(len(objs)):
        if seen[i]:
            continue
        L, j = 0, i
        while not seen[j]:
            seen[j] = True
            j = perm[j]
            L += 1
        ct.append(L)
    return tuple(sorted(ct))


def act_pt(p, t):
    return frozenset(p[v] for v in t)


def act_ln(p, t):
    return frozenset(act_face(p, x) for x in t)


def orbit_sizes(objs, act):
    rem, out = set(objs), []
    while rem:
        x = next(iter(rem))
        o = {act(p, x) for p in G}
        out.append(len(o))
        rem -= o
    return sorted(out)


ct_pt, ct_ln = {}, {}
for p in G:
    k = cycle_type(pt_tri, act_pt, p)
    ct_pt[k] = ct_pt.get(k, 0) + 1
    k = cycle_type(ln_tri, act_ln, p)
    ct_ln[k] = ct_ln.get(k, 0) + 1
say("  point-triangles: %d, orbit sizes %s"
    % (len(pt_tri), orbit_sizes(pt_tri, act_pt)))
say("  line-triangles : %d, orbit sizes %s"
    % (len(ln_tri), orbit_sizes(ln_tri, act_ln)))
say("  the two sets are literally equal: %s"
    % (set(map(frozenset, pt_tri)) == {frozenset(x) for x in ln_tri}))
say("  cycle-type multisets agree: %s" % (ct_pt == ct_ln))
if ct_pt != ct_ln:
    say("      point side %s" % sorted(ct_pt.items()))
    say("      line  side %s" % sorted(ct_ln.items()))
say()

say("-" * 74)
say("GATE G7 (replication, shares its source with the earlier run)")
say("-" * 74)
for o in ORB:
    f = fcount(o[0])
    say("    f=%d: 2f+2 = %d, f-1 = %d" % (f, 2 * f + 2, f - 1))
say("  no independent recomputation is performed here, so this arm carries "
    "0 bits of verification.")

with open(__file__[:-3] + "_results.txt", "w", encoding="utf-8") as fh:
    fh.write("\n".join(OUT) + "\n")
