#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
w2_trichotomy_and_circle_claim.py

WHY THIS EXISTS
    The W2 saddle-manifold document classifies the 7 Fano lines from the
    vertex-sewing condition, independently of any cocycle: three Trans
    lines through e_7, three Base lines, one Mid line (the circle
    {e3,e5,e6}).  Three things are checked against that text.

    W1  does the W2 Base/Trans/Mid trichotomy coincide, line for line,
        with the trichotomy measured earlier from SC labels (3 hub /
        3 two-positive-one-negative / 1 all-negative)?
    W2c W2 section 3.3 states that the circle is "the unique line of
        PG(2,F_2) not containing e_7".  Count the lines not containing
        e_7.  If that count is not 1, find the property that IS unique
        to the circle, and check whether the conclusion drawn from the
        claim survives the wrong premise.
    W3  the intersection L_inf INTERSECT circle, for every candidate
        line.  W2 section 4.6 builds the Hopf link at the single point
        of that intersection.  If a candidate meets the circle in three
        points instead of one, that mechanism has no single crossing
        point and the candidate is excluded on W2 grounds alone.

REGISTERED PREDICTIONS (falsification arm; FAIL reported plainly)
    W1  Trans = the 3 lines through e_7 = the 3 SC axes;
        Base = the 3 lines with two basis vectors;
        Mid  = the pure-XOR line
    W2c the number of lines not containing e_7 is 4, not 1, so the
        stated uniqueness is false as written; the true unique property
        is being disjoint from {e_1, e_2, e_4, e_7}
    W3  the three Base lines each meet the circle in exactly 1 point,
        and the circle meets itself in 3, so exactly one of the four
        joint-selector candidates is excluded by the W2 mechanism
"""

import sys
import itertools

sys.stdout.reconfigure(encoding='utf-8')

LINES = [(1, 2, 3), (1, 4, 5), (2, 4, 6), (2, 5, 7),
         (1, 6, 7), (3, 4, 7), (3, 5, 6)]
SC = {1: "x+", 2: "y+", 3: "z-", 4: "z+", 5: "y-", 6: "x-", 7: "v0"}
BASIS = {1, 2, 4}          # d1, d2, d3 : the three positive anchors
ANCHOR = 7                 # e_7 = d1 + d2 + d3
CIRCLE = (3, 5, 6)
STAR_VERTS = BASIS | {ANCHOR}


def w2_type(L):
    s = set(L)
    if ANCHOR in s:
        return "Trans"
    if len(s & BASIS) == 2:
        return "Base"
    if len(s & BASIS) == 0:
        return "Mid"
    return "unclassified(basis=%d)" % len(s & BASIS)


def sc_type(L):
    s = set(L)
    if ANCHOR in s:
        return "hub (SC axis)"
    npos = len(s & {1, 2, 4})
    nneg = len(s & {3, 5, 6})
    if npos == 2 and nneg == 1:
        return "2 pos + 1 neg"
    if npos == 0 and nneg == 3:
        return "all negative"
    return "other"


def main():
    print("=" * 76)
    print("w2_trichotomy_and_circle_claim.py")
    print("=" * 76)

    print("")
    print("[W1] W2 trichotomy versus the SC trichotomy")
    print("     %-12s %-16s %-10s %s" % ("line", "SC labels", "W2 type", "SC type"))
    pairs = {}
    for L in LINES:
        w, s = w2_type(L), sc_type(L)
        pairs[(w, s)] = pairs.get((w, s), 0) + 1
        print("     %-12s {%-14s} %-10s %s"
              % (str(L), ", ".join(SC[v] for v in L), w, s))
    print("     (W2 type, SC type) pairings observed :")
    for k in sorted(pairs):
        print("       %-30s count %d" % (str(k), pairs[k]))
    w1 = (len(pairs) == 3
          and pairs.get(("Trans", "hub (SC axis)")) == 3
          and pairs.get(("Base", "2 pos + 1 neg")) == 3
          and pairs.get(("Mid", "all negative")) == 1)
    print("     W1 (the two trichotomies coincide line for line) : %s"
          % ("PASS" if w1 else "FAIL"))

    print("")
    print("[W2c] the section-3.3 uniqueness claim")
    not_e7 = [L for L in LINES if ANCHOR not in set(L)]
    print("     lines NOT containing e_7 : %d" % len(not_e7))
    for L in not_e7:
        print("       %-12s {%s}" % (str(L), ", ".join(SC[v] for v in L)))
    print("     claim as written ('the unique line not containing e_7')")
    print("     is therefore : %s" % ("TRUE" if len(not_e7) == 1 else "FALSE"))
    disj = [L for L in LINES if not (set(L) & STAR_VERTS)]
    print("     lines disjoint from star vertices {e1,e2,e4,e7} : %d" % len(disj))
    for L in disj:
        print("       %-12s {%s}" % (str(L), ", ".join(SC[v] for v in L)))
    print("     -> the true unique property of the circle is disjointness")
    print("        from the star vertex set, not absence of e_7 alone.")
    print("     does the CONCLUSION survive?  the stated reason was")
    print("     'not containing e_7 => cannot reach C_3 via star(e_7)'.")
    for L in not_e7:
        meet = sorted(set(L) & STAR_VERTS)
        print("       %-12s meets star vertices at %-12s -> can reach C_3 : %s"
              % (str(L), str(meet), bool(meet)))
    w2c = (len(not_e7) == 4 and len(disj) == 1 and disj[0] == CIRCLE)
    print("     W2c : %s" % ("PASS" if w2c else "FAIL"))

    print("")
    print("[W3] intersection with the circle, per L_inf candidate")
    cand = [L for L in LINES if ANCHOR not in set(L)]
    print("     %-12s %-14s %-10s %s"
          % ("candidate", "cap circle", "size", "Hopf mechanism"))
    ok3 = True
    for L in cand:
        inter = sorted(set(L) & set(CIRCLE))
        n = len(inter)
        if w2_type(L) == "Base":
            verdict = "single crossing point e%d" % inter[0] if n == 1 else "BROKEN"
            if n != 1:
                ok3 = False
        else:
            verdict = "no single point (L_inf IS the circle)" if n == 3 \
                      else "BROKEN"
            if n != 3:
                ok3 = False
        print("     %-12s %-14s %-10d %s"
              % (str(L), str(tuple(inter)), n, verdict))
    print("     W3 : %s" % ("PASS" if ok3 else "FAIL"))
    print("     reading: the three Base candidates each give exactly one")
    print("     double-constraint point (e3 / e5 / e6), which is where")
    print("     W2 section 4.6 generates the Hopf link.  The Mid")
    print("     candidate coincides with the circle, so S^1 closure and")
    print("     H closure would conflict along the whole line instead of")
    print("     at one point, and no single crossing exists.")

    print("")
    print("[W4] which circle point is the bridge, per Base candidate")
    for L in cand:
        if w2_type(L) != "Base":
            continue
        b = sorted(set(L) & set(CIRCLE))[0]
        print("     L_inf = %-12s -> bridge point e%d = %s"
              % (str(L), b, SC[b]))
    print("     the three are exchanged by S_3 permuting the basis")
    print("     {e1,e2,e4} = {x+,y+,z+}, so they are equivalent unless")
    print("     something outside W2 distinguishes the three axes.")

    print("")
    print("=" * 76)


if __name__ == "__main__":
    main()
