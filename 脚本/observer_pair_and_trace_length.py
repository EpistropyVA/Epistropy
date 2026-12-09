#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
observer_pair_and_trace_length.py

WHY THIS EXISTS
    The boundary-tomography document carries a rigidity skeleton
    (v418): "a handshake is TWO DIFFERENT vertices -- a single vertex
    unfolding self-reference still has to mint an origin, i.e. build a
    second vertex; geometric fidelity => zero dimension gap => isomorphic
    peers; the minimal isomorphic pair is the double Fano."  It also
    carries the dimension-gap reading rule: an observation ACROSS a
    dimension gap keeps only topology (bare integer counts), while an
    observation between peers at zero gap keeps geometry.

    That prose is turned into counts here.  How much can one marked
    vertex actually distinguish?  How much can two?  And is e_7 really
    the longest of the seven, as the deformation-tension picture says?

WHAT IS MEASURED
    O1  the discrimination ladder: the order of the automorphism group
        of a genuine octonion table with 0, 1, and 2 marked vertices,
        and the orbit pattern in each case
    O2  the Euclidean lengths of the 7 points in the cube embedding
        {0,1}^3 -- the embedding W2 3.2 says supplies the metric
    O3  how many ordered-free bases there are, and how many of them
        have a given point as their XOR-sum ("who is e_7")
    O4  whether choosing the marked point and choosing L_inf are one
        freedom or two, for a fixed table

REGISTERED PREDICTIONS (falsification arm)
    Q1  0 marks -> |Aut| = 21, one orbit of 7
        1 mark  -> order 3, orbits 1 + 3 + 3
        2 marks -> order 1, seven singleton orbits, for EVERY pair
    Q2  the 7 lengths are 1 (three times), sqrt2 (three times),
        sqrt3 (once); e_7 is the unique longest, and it is the body
        diagonal
    Q3  there are 28 three-element bases, and each of the 7 points is
        the XOR-sum of exactly 4 of them
    Q4  for a fixed table, marked point -> L_inf is a bijection, so the
        two gauge choices are ONE freedom
"""

import sys
import itertools
from math import sqrt

sys.stdout.reconfigure(encoding='utf-8')

LINES = [(1, 2, 3), (1, 4, 5), (2, 4, 6), (2, 5, 7),
         (1, 6, 7), (3, 4, 7), (3, 5, 6)]
LINESET = set(tuple(sorted(L)) for L in LINES)
SC = {1: "x+", 2: "y+", 3: "z-", 4: "z+", 5: "y-", 6: "x-", 7: "v0"}
CD_FLIPS = (0, 0, 0, 0, 1, 0, 1)


def table_from_orientation(flips):
    tab = {}
    for a in range(8):
        tab[(0, a)] = (1, a)
        tab[(a, 0)] = (1, a)
    for a in range(1, 8):
        tab[(a, a)] = (-1, 0)
    for i, (a, b, c) in enumerate(LINES):
        t = (a, c, b) if flips[i] else (a, b, c)
        x, y, z = t
        for (p, q, r) in [(x, y, z), (y, z, x), (z, x, y)]:
            tab[(p, q)] = (1, r)
            tab[(q, p)] = (-1, r)
    return tab


def gl32_perms():
    pts = list(range(1, 8))
    out = []
    for cols in itertools.product(range(1, 8), repeat=3):
        c1, c2, c3 = cols
        perm = {0: 0}
        for v in pts:
            r = 0
            if v & 1:
                r ^= c1
            if v & 2:
                r ^= c2
            if v & 4:
                r ^= c3
            perm[v] = r
        if sorted(perm[v] for v in pts) == pts:
            out.append(perm)
    return out


G = gl32_perms()


def perm_aut(tab):
    grp = []
    for p in G:
        ok = True
        for a in range(8):
            for b in range(8):
                s, c = tab[(a, b)]
                s2, c2 = tab[(p[a], p[b])]
                if (s2, c2) != (s, p[c]):
                    ok = False
                    break
            if not ok:
                break
        if ok:
            grp.append(p)
    return grp


def orbits(grp):
    seen, out = set(), []
    for v in range(1, 8):
        if v in seen:
            continue
        o = tuple(sorted({p[v] for p in grp}))
        out.append(o)
        seen |= set(o)
    return out


def coords(k):
    return (k & 1, (k >> 1) & 1, (k >> 2) & 1)


def norm(k):
    return sqrt(sum(c * c for c in coords(k)))


def main():
    print("=" * 76)
    print("observer_pair_and_trace_length.py")
    print("=" * 76)

    A = perm_aut(table_from_orientation(CD_FLIPS))

    print("")
    print("[O1] discrimination ladder -- how much can N marked vertices see")
    print("     0 marks : |Aut| = %d   orbits = %s" % (len(A), orbits(A)))
    st1 = [p for p in A if p[7] == 7]
    print("     1 mark (e_7) : order %d   orbits = %s"
          % (len(st1), orbits(st1)))
    print("     -> one vertex can name TWO CLASSES of three, never an")
    print("        individual point.")
    worst, allpairs = 0, True
    shapes = set()
    for p, q in itertools.permutations(range(1, 8), 2):
        st2 = [g for g in A if g[p] == p and g[q] == q]
        worst = max(worst, len(st2))
        shapes.add(tuple(len(o) for o in orbits(st2)))
        if len(st2) != 1:
            allpairs = False
    print("     2 marks : largest two-point stabiliser over all %d ordered"
          % len(list(itertools.permutations(range(1, 8), 2))))
    print("               pairs = %d ; orbit shapes seen = %s"
          % (worst, sorted(shapes)))
    print("     -> two vertices leave NO nontrivial automorphism: all")
    print("        seven points become individually nameable.")
    q1 = (len(A) == 21 and len(orbits(A)) == 1
          and len(st1) == 3 and sorted(len(o) for o in orbits(st1)) == [1, 3, 3]
          and allpairs)
    print("     Q1 : %s" % ("PASS" if q1 else "FAIL"))
    print("     ladder 21 -> 3 -> 1 for 0 / 1 / 2 marked vertices.")
    print("     'a handshake is two different vertices' is therefore a")
    print("     rigidity floor, not a convention: one is not enough and")
    print("     two are already enough.")

    print("")
    print("[O2] lengths in the cube embedding")
    lens = {}
    for v in range(1, 8):
        n = norm(v)
        lens.setdefault(round(n, 6), []).append(v)
        print("     e%-2d %-4s coords %-10s |v| = %.6f  weight %d"
              % (v, SC[v], str(coords(v)), n, bin(v).count("1")))
    longest = max(lens)
    print("     length classes : %s"
          % {k: [("e%d" % v) for v in vs] for k, vs in sorted(lens.items())})
    print("     unique longest : %s  (= the body diagonal (1,1,1))"
          % [("e%d" % v) for v in lens[longest]])
    q2 = (sorted(round(norm(v), 6) for v in range(1, 8))
          == sorted([1.0, 1.0, 1.0, round(sqrt(2), 6), round(sqrt(2), 6),
                     round(sqrt(2), 6), round(sqrt(3), 6)])
          and lens[longest] == [7])
    print("     Q2 : %s" % ("PASS" if q2 else "FAIL"))
    print("     CAUTION: length is supplied by the embedding (W2 3.2 says")
    print("     PG(2,F_2) carries no metric of its own), so 'longest' is")
    print("     an embedding statement, exactly like 'orthogonal axes'.")

    print("")
    print("[O3] who is e_7 -- counting bases")
    bases = [g for g in itertools.combinations(range(1, 8), 3)
             if len({0} | {a for a in g}
                    | {g[0] ^ g[1], g[0] ^ g[2], g[1] ^ g[2],
                       g[0] ^ g[1] ^ g[2]}) == 8]
    cnt = {}
    for g in bases:
        s = g[0] ^ g[1] ^ g[2]
        cnt[s] = cnt.get(s, 0) + 1
    print("     number of 3-element bases : %d" % len(bases))
    print("     XOR-sum distribution :")
    for s in sorted(cnt):
        print("       trace = e%-2d %-4s : %d bases" % (s, SC[s], cnt[s]))
    q3 = (len(bases) == 28 and set(cnt.values()) == {4} and len(cnt) == 7)
    print("     Q3 : %s" % ("PASS" if q3 else "FAIL"))
    print("     -> 'who is e_7' is not a separate unknown: it is the")
    print("        XOR-sum of whichever three S^0 are taken as")
    print("        generators.  28 bases, 4 per trace, 7 traces.")

    print("")
    print("[O4] marked point versus L_inf, for a fixed table")
    img = {}
    for v in range(1, 8):
        H = [p for p in A if p[v] == v]
        obs = [o for o in orbits(H) if len(o) == 3]
        hit = [o for o in obs if tuple(sorted(o)) in LINESET]
        img[v] = hit[0] if len(hit) == 1 else None
        print("     mark e%-2d %-4s -> L_inf = %-12s  (mark on it? %s)"
              % (v, SC[v], str(img[v]),
                 v in img[v] if img[v] else "n/a"))
    q4 = (len({tuple(sorted(L)) for L in img.values()}) == 7)
    print("     distinct L_inf produced : %d" % len(set(img.values())))
    print("     Q4 (bijection => ONE freedom, not two) : %s"
          % ("PASS" if q4 else "FAIL"))

    print("")
    print("[O5] what is NOT computed here")
    print("     whether e_7's probe, once in 3D, can read its 2D")
    print("     companions is a reading-type question, not a group")
    print("     computation.  The corpus answers it with the")
    print("     dimension-gap rule (boundary tomography, v418): an")
    print("     observation across a dimension gap keeps only the bare")
    print("     integer topology; geometry survives only between peers")
    print("     at zero gap.  No script here measures that; it is")
    print("     quoted, not verified.")

    print("")
    print("=" * 76)


if __name__ == "__main__":
    main()
