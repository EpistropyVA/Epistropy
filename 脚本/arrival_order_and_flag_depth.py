#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
arrival_order_and_flag_depth.py

WHY THIS EXISTS
    Two proposals are tested.

    (a) ARRIVAL, NOT CHOICE.  If the first three S^0 to reach the 2D
        interface become the generators, then the basis is fixed by
        arrival order rather than selected.  That is legitimate only if
        no residual freedom survives the arrival, i.e. only if the
        automorphism group acts SIMPLY transitively on ordered bases.
        Also tested: whether any three S^0 will do, or whether some
        triples fail to span.

    (b) ORBIT HEIGHT = FLAG DEPTH.  The proposal is that the height of
        an orbit is the depth of a flag, and that chaining subgroups
        produces the orbit structure.  The flag stabiliser (Borel) is
        computed and its orbits on points and on lines are measured
        against the Schubert sizes q^0, q^1, q^2.

    A side result: the two non-conjugate order-24 subgroups found
    earlier this session (point stabiliser and line stabiliser) are the
    two maximal parabolic subgroups, and their intersection at an
    incident pair is the Borel.

REGISTERED PREDICTIONS (falsification arm; FAIL reported plainly)
    R1  |GL(3,2)| = 168 = 7*6*4 = the number of ordered bases, and the
        action on ordered bases is simply transitive (every stabiliser
        of an ordered basis is trivial)
    R2  of the C(7,3) = 35 unordered triples of points, 28 span F_2^3
        and 7 span only a plane -- those 7 are exactly the Fano lines
    R3  two independent points already force a third: the span of two
        distinct nonzero vectors has exactly 3 nonzero elements
    R4  the flag stabiliser has order 8, there are 21 flags, and the
        Borel orbits on the 7 points have sizes 1, 2, 4; likewise on
        the 7 lines
    R5  point stabiliser and line stabiliser both have order 24, are
        not conjugate, and intersect in the Borel (order 8) exactly
        when the point lies on the line
"""

import sys
import itertools

sys.stdout.reconfigure(encoding='utf-8')

LINES = [(1, 2, 3), (1, 4, 5), (2, 4, 6), (2, 5, 7),
         (1, 6, 7), (3, 4, 7), (3, 5, 6)]
LINESET = set(tuple(sorted(L)) for L in LINES)
SC = {1: "x+", 2: "y+", 3: "z-", 4: "z+", 5: "y-", 6: "x-", 7: "v0"}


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


def key(g):
    return tuple(g[v] for v in range(1, 8))


def span(gens):
    s = {0}
    for g in gens:
        s |= {x ^ g for x in s}
    return s


def orbits_on(grp, universe, act):
    seen, out = set(), []
    for u in universe:
        if u in seen:
            continue
        o = {act(g, u) for g in grp}
        out.append(tuple(sorted(o)))
        seen |= o
    return out


def act_pt(g, p):
    return g[p]


def act_line(g, L):
    return tuple(sorted(g[v] for v in L))


def conjugate(H1, H2):
    K2 = {key(p) for p in H2}
    for g in G:
        ginv = {g[v]: v for v in range(8)}
        conj = {key({v: g[h[ginv[v]]] for v in range(8)}) for h in H1}
        if conj == K2:
            return True
    return False


def main():
    print("=" * 76)
    print("arrival_order_and_flag_depth.py")
    print("=" * 76)

    # -------------------------------------------------------------- R1
    print("")
    print("[R1] arrival order as a complete gauge fixing")
    ordered_bases = [t for t in itertools.permutations(range(1, 8), 3)
                     if len(span(t)) == 8]
    print("     |GL(3,2)|                    = %d" % len(G))
    print("     ordered bases (a,b,c)        = %d   = 7*6*4 = %d"
          % (len(ordered_bases), 7 * 6 * 4))
    stabs = set()
    B0 = ordered_bases[0]
    for g in G:
        if tuple(g[v] for v in B0) == B0:
            stabs.add(key(g))
    img = {tuple(g[v] for v in B0) for g in G}
    print("     stabiliser of one ordered basis : %d" % len(stabs))
    print("     images of one ordered basis     : %d" % len(img))
    r1 = (len(G) == 168 == len(ordered_bases) and len(stabs) == 1
          and len(img) == len(ordered_bases))
    print("     R1 (simply transitive on ordered bases) : %s"
          % ("PASS" if r1 else "FAIL"))
    print("     -> every arrival order is carried to every other by")
    print("        exactly ONE automorphism.  Nothing distinguishes")
    print("        them, and nothing is left over afterwards.")
    print("        'whoever arrives first' is therefore a complete")
    print("        gauge fixing, not a preference.")

    # -------------------------------------------------------------- R2
    print("")
    print("[R2] do any three S^0 do?")
    triples = list(itertools.combinations(range(1, 8), 3))
    spanning = [t for t in triples if len(span(t)) == 8]
    flat = [t for t in triples if len(span(t)) == 4]
    print("     unordered triples of points   : %d" % len(triples))
    print("     spanning F_2^3 (a basis)      : %d" % len(spanning))
    print("     spanning only a plane         : %d" % len(flat))
    print("     the flat ones are exactly the Fano lines : %s"
          % (set(tuple(sorted(t)) for t in flat) == LINESET))
    r2 = (len(triples) == 35 and len(spanning) == 28 and len(flat) == 7
          and set(tuple(sorted(t)) for t in flat) == LINESET)
    print("     R2 : %s" % ("PASS" if r2 else "FAIL"))
    print("     -> 7 of 35 triples fail.  Three S^0 give the plane only")
    print("        if they are NOT already collinear; three collinear")
    print("        S^0 give back a line and nothing more.")

    # -------------------------------------------------------------- R3
    print("")
    print("[R3] how many S^0 does the FIRST line need?")
    for a, b in [(1, 2), (1, 4), (2, 4)]:
        S = span((a, b))
        nz = sorted(x for x in S if x)
        print("     span(e%d, e%d) = %-16s nonzero %s  -> third point e%d"
              % (a, b, str(tuple(sorted(S))), str(tuple(nz)), a ^ b))
    r3 = all(len(span((a, b))) == 4 for a, b in
             itertools.combinations(range(1, 8), 2))
    print("     every pair of distinct points spans a 4-element")
    print("     subspace with exactly 3 nonzero elements : %s" % r3)
    print("     R3 : %s" % ("PASS" if r3 else "FAIL"))
    print("     -> TWO S^0 already force the third (a xor b).  The first")
    print("        line appears at the SECOND arrival, not the third.")
    print("        Fano mechanism section 1 says the same: 2 applications")
    print("        of S^0 give PG(1,F_2), a 3-point line; the third gives")
    print("        the plane.")

    # -------------------------------------------------------------- R4
    print("")
    print("[R4] flags, the Borel, and orbit heights")
    flags = [(p, L) for L in LINES for p in L]
    print("     flags (point on line)        : %d" % len(flags))
    p0, L0 = 1, (1, 2, 3)
    B = [g for g in G if g[p0] == p0 and act_line(g, L0) == tuple(sorted(L0))]
    print("     flag stabiliser |B|          : %d   (168/21 = %d)"
          % (len(B), 168 // 21))
    obp = orbits_on(B, list(range(1, 8)), act_pt)
    obl = orbits_on(B, [tuple(sorted(L)) for L in LINES], act_line)
    print("     Borel orbits on the 7 points : %s"
          % [len(o) for o in obp])
    for o in sorted(obp, key=len):
        print("       size %-3d %s" % (len(o), str(o)))
    print("     Borel orbits on the 7 lines  : %s"
          % [len(o) for o in obl])
    for o in sorted(obl, key=len):
        print("       size %-3d %s" % (len(o), str(o)))
    r4 = (len(flags) == 21 and len(B) == 8
          and sorted(len(o) for o in obp) == [1, 2, 4]
          and sorted(len(o) for o in obl) == [1, 2, 4])
    print("     R4 : %s" % ("PASS" if r4 else "FAIL"))
    print("     sizes 1, 2, 4 = q^0, q^1, q^2 with q = 2 : the Schubert")
    print("     cells.  THREE orbits, and the flag has THREE levels")
    print("     (point, line, plane).  Orbit height = flag depth.")

    # -------------------------------------------------------------- R5
    print("")
    print("[R5] the two order-24 subgroups are the two maximal parabolics")
    P1 = [g for g in G if g[p0] == p0]
    P2 = [g for g in G if act_line(g, L0) == tuple(sorted(L0))]
    inter_in = [g for g in P1 if g in P2]
    Lnot = (3, 5, 6)           # a line not through p0 = e1
    P2b = [g for g in G if act_line(g, Lnot) == tuple(sorted(Lnot))]
    inter_out = [g for g in P1 if g in P2b]
    print("     |P1| = Stab(point e%d)        : %d" % (p0, len(P1)))
    print("     |P2| = Stab(line %s)     : %d" % (str(L0), len(P2)))
    print("     conjugate in GL(3,2)         : %s" % conjugate(P1, P2))
    print("     P1 cap P2, point ON line     : %d  (= |B| ? %s)"
          % (len(inter_in), len(inter_in) == len(B)))
    print("     e%d on %s : %s" % (p0, str(Lnot), p0 in Lnot))
    print("     P1 cap P2', point NOT on line: %d" % len(inter_out))
    r5 = (len(P1) == 24 and len(P2) == 24 and not conjugate(P1, P2)
          and len(inter_in) == 8)
    print("     R5 : %s" % ("PASS" if r5 else "FAIL"))
    print("     -> the two 24s are the point-type and line-type maximal")
    print("        parabolics, exchanged by point-line duality; their")
    print("        intersection along an incident pair is the Borel.")
    print("        Their non-conjugacy is the standard structure of a")
    print("        rank-2 group of Lie type, not an accident.")

    print("")
    print("=" * 76)


if __name__ == "__main__":
    main()
