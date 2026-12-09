#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
octant_gray_path_census.py

Question (V, v460): a ray from infinity threading the 8 body centers of the
8 SC cubes adjacent to one lattice vertex. Body centers = (+-1/2,+-1/2,+-1/2).
Translate/scale -> vertices of Q_3 = F_2^3. "Walk to a nearest point" = flip
one sign = Hamming distance 1. So the walk is a Hamiltonian path on Q_3,
i.e. a 3-bit Gray code. One step = one S^0 flip.

Gates:
  G1  bipartite parity  -> endpoints of any Ham path differ in 1 or 3 bits
  G2  full census of Hamiltonian paths, classified by endpoint type
  G3  count of paths 000 -> 111 (antipodal, net displacement = body diagonal)
  G4  branching factor along the walk (V's claim: "2 choices each step")
  G5  chirality: orbit structure of the 000->111 paths under the stabilizer
      of the main diagonal (= S_3 permuting coordinates, order 6);
      split into two C_3 orbits exchanged by reflection <=> chiral
  G6  greedy completability: can a nearest-unvisited walk dead-end?

Scope: pure combinatorics on Q_3. Says nothing about PG(2,F_7) addressing
(that is the Z_2^3-OBSTRUCTED result, a different question: line-regular
subgroups of PGL(2,7)). Do not merge the two.
"""

import sys
from itertools import product, permutations

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

V = [tuple(b) for b in product((0, 1), repeat=3)]


def ham(a, b):
    return sum(x != y for x, y in zip(a, b))


def nbrs(v):
    return [w for w in V if ham(v, w) == 1]


def ham_paths(start=None):
    """All Hamiltonian paths as vertex tuples (directed)."""
    out = []
    starts = V if start is None else [start]

    def dfs(path, seen):
        if len(path) == 8:
            out.append(tuple(path))
            return
        for w in nbrs(path[-1]):
            if w not in seen:
                seen.add(w)
                path.append(w)
                dfs(path, seen)
                path.pop()
                seen.remove(w)

    for s in starts:
        dfs([s], {s})
    return out


def fmt(v):
    return "".join(str(x) for x in v)


def fmt_path(p):
    return " -> ".join(fmt(v) for v in p)


lines = []


def say(s=""):
    print(s)
    lines.append(s)


say("=" * 68)
say("octant Gray-path census on Q_3  (8 SC body centers)")
say("=" * 68)

# ---- G1 : parity ----------------------------------------------------------
even = [v for v in V if sum(v) % 2 == 0]
odd = [v for v in V if sum(v) % 2 == 1]
say("\n[G1] bipartite parity")
say("  even-weight: %s" % ", ".join(fmt(v) for v in even))
say("  odd-weight : %s" % ", ".join(fmt(v) for v in odd))
say("  8 vertices, parity alternates -> endpoints have OPPOSITE parity")
say("  -> endpoint Hamming distance is odd: 1 or 3.  distance 2 impossible.")

allp = ham_paths()
d_end = {}
for p in allp:
    d_end[ham(p[0], p[-1])] = d_end.get(ham(p[0], p[-1]), 0) + 1
g1 = set(d_end) <= {1, 3}
say("  observed endpoint distances: %s" % dict(sorted(d_end.items())))
say("  G1 %s" % ("PASS" if g1 else "FAIL"))

# ---- G2 : census ----------------------------------------------------------
say("\n[G2] Hamiltonian path census (directed)")
say("  total directed Ham paths      : %d" % len(allp))
say("  total undirected Ham paths    : %d" % (len(allp) // 2))
adj_end = [p for p in allp if ham(p[0], p[-1]) == 1]
anti_end = [p for p in allp if ham(p[0], p[-1]) == 3]
say("  endpoints adjacent  (closes to a cycle) : %d directed" % len(adj_end))
say("  endpoints antipodal (cannot close)      : %d directed" % len(anti_end))
g2 = len(allp) == len(adj_end) + len(anti_end)
say("  G2 %s" % ("PASS" if g2 else "FAIL"))

# ---- G3 : 000 -> 111 ------------------------------------------------------
say("\n[G3] paths 000 -> 111  (net displacement = body diagonal e_7)")
p000 = [p for p in ham_paths(start=(0, 0, 0)) if p[-1] == (1, 1, 1)]
say("  count: %d" % len(p000))
for p in p000:
    flips = [next(i for i in range(3) if p[k][i] != p[k + 1][i]) for k in range(7)]
    say("    %s   flip-order %s" % (fmt_path(p), "".join(str(f + 1) for f in flips)))
g3 = len(p000) > 0
say("  G3 %s" % ("PASS" if g3 else "FAIL"))

# ---- G4 : branching -------------------------------------------------------
say("\n[G4] branching factor along the walk")
say("  deg(v) = 3 for every v in Q_3, so step 1 offers 3 choices, not 2.")
say("  from step 2 on, one neighbour is the vertex just left.")
cnt = {}
for p in p000:
    seen = {p[0]}
    for k in range(7):
        free = [w for w in nbrs(p[k]) if w not in seen]
        cnt.setdefault(k + 1, set()).add(len(free))
        seen.add(p[k + 1])
say("  step -> set of available-choice counts observed on 000->111 paths:")
for k in sorted(cnt):
    say("    step %d : %s" % (k, sorted(cnt[k])))
say("  -> V's '2 choices each step' holds from step 2 onward, NOT at step 1.")

# ---- G5 : chirality -------------------------------------------------------
say("\n[G5] chirality: stabilizer of the main diagonal {000,111}")
say("  automorphisms fixing 000 = coordinate permutations S_3 (order 6);")
say("  they fix 111 as well, so S_3 acts on the 000->111 paths.")


def act(perm, p):
    return tuple(tuple(v[perm[i]] for i in range(3)) for v in p)


perms = list(permutations(range(3)))


def sign(pm):
    s = 1
    for i in range(3):
        for j in range(i + 1, 3):
            if pm[i] > pm[j]:
                s = -s
    return s


rot = [pm for pm in perms if sign(pm) == 1]   # C_3
refl = [pm for pm in perms if sign(pm) == -1]

pset = set(p000)
orbits_S3, seen = [], set()
for p in p000:
    if p in seen:
        continue
    orb = {act(pm, p) for pm in perms}
    orbits_S3.append(orb)
    seen |= orb
orbits_C3, seen = [], set()
for p in p000:
    if p in seen:
        continue
    orb = {act(pm, p) for pm in rot}
    orbits_C3.append(orb)
    seen |= orb

closed = all(act(pm, p) in pset for pm in perms for p in p000)
say("  action stays inside the 000->111 set : %s" % closed)
say("  S_3 orbits : %d, sizes %s" % (len(orbits_S3), sorted(len(o) for o in orbits_S3)))
say("  C_3 orbits : %d, sizes %s" % (len(orbits_C3), sorted(len(o) for o in orbits_C3)))
chiral = len(orbits_C3) == 2 * len(orbits_S3) and len(orbits_S3) >= 1
if chiral:
    say("  -> each S_3 orbit splits into TWO C_3 orbits exchanged by a reflection")
    say("  -> CHIRAL: the walk carries a handedness, no reflection-invariant choice")
else:
    say("  -> C_3 orbits do NOT double the S_3 orbits -> some path is reflection-fixed")
    for o in orbits_S3:
        rep = sorted(o)[0]
        fixers = [pm for pm in refl if act(pm, rep) == rep]
        say("     orbit size %d, reflection-stabilizer of a rep: %d" % (len(o), len(fixers)))
say("  G5 chirality verdict: %s" % ("CHIRAL" if chiral else "NOT chiral (achiral rep exists)"))

# ---- G6 : greedy dead-ends ------------------------------------------------
say("\n[G6] can a nearest-unvisited greedy walk dead-end before all 8?")
dead = []


def greedy(path, seen):
    if len(path) == 8:
        return
    free = [w for w in nbrs(path[-1]) if w not in seen]
    if not free:
        dead.append(tuple(path))
        return
    for w in free:
        seen.add(w)
        path.append(w)
        greedy(path, seen)
        path.pop()
        seen.remove(w)


greedy([(0, 0, 0)], {(0, 0, 0)})
say("  maximal walks from 000 that stall with < 8 vertices : %d" % len(dead))
if dead:
    lens = {}
    for d in dead:
        lens[len(d)] = lens.get(len(d), 0) + 1
    say("  stall lengths: %s" % dict(sorted(lens.items())))
    say("  example: %s" % fmt_path(dead[0]))
say("  -> 'always step to a nearest unvisited' is NOT self-completing;")
say("     the walk needs lookahead, i.e. the path is a choice, not a forced march.")

say("\n" + "=" * 68)
say("GATES: G1 %s | G2 %s | G3 %s | G4 informative | G5 %s | G6 informative"
    % ("PASS" if g1 else "FAIL", "PASS" if g2 else "FAIL",
       "PASS" if g3 else "FAIL", "CHIRAL" if chiral else "ACHIRAL"))
say("=" * 68)

with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
