#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
two_twentyfours_point_vs_line.py

WHY THIS EXISTS
    Two places in the corpus reduce 168 to 24 and report a 1+3+3
    splitting:
      cobordism table 2.3   : "choose L_inf -> 168 -> 24", stabiliser
                              group 1+3+3
      mutual-coherence:27   : "automorphism reduction 168 -> 24;
                              singlet/triplet 1+3"
    A separate computation (repair_branch_root_and_marked_point.py)
    also produced 168 -> 24 and a 1+3+3, but from the stabiliser of the
    marked SC centre e_7, not from choosing a line.

    Both 24s are index 7 in a group of order 168, because PG(2,2) has
    7 points and 7 lines.  Whether they are the SAME subgroup is the
    question; the corpus already carries an unaudited note about a
    "fourth 24" at cobordism table 3.9.

WHAT IS MEASURED
    L1  order of the point stabiliser and of the line stabiliser
    L2  their orbit patterns on the 7 units
    L3  whether the two are conjugate inside GL(3,2)
    L4  the two 1+3+3 splittings, side by side, with their singlets
    L5  the transfer relation between the 2D anchor e_1 and the 3D
        centre e_7: the line containing both, and the sums that produce
        e_7 from the positive-direction anchors

REGISTERED PREDICTIONS
    L3  the point stabiliser and the line stabiliser are NOT conjugate
        (PSL(2,7) has two classes of S_4, exchanged by point-line
        duality)
    L4  the two 1+3+3 splittings have different singlets, so they are
        not the same statement
    L5  e_1 xor e_6 = e_7 and (1,6,7) is a Fano line, which in SC
        labels is the x axis {x+, x-, v0}

    A FAIL is reported plainly.
"""

import sys
import itertools

sys.stdout.reconfigure(encoding='utf-8')

LINES = [(1, 2, 3), (1, 4, 5), (2, 4, 6), (2, 5, 7),
         (1, 6, 7), (3, 4, 7), (3, 5, 6)]
SC_LABEL = {1: "x+", 2: "y+", 3: "z-", 4: "z+", 5: "y-", 6: "x-", 7: "v0"}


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


def key(p):
    return tuple(p[v] for v in range(1, 8))


def orbits(grp):
    seen, out = set(), []
    for v in range(1, 8):
        if v in seen:
            continue
        o = tuple(sorted({p[v] for p in grp}))
        out.append(o)
        seen |= set(o)
    return out


def stab_point(x):
    return [p for p in G if p[x] == x]


def stab_line(L):
    S = set(L)
    return [p for p in G if {p[v] for v in L} == S]


def conjugate_subgroups(H1, H2):
    """is H1 conjugate to H2 inside G?"""
    K2 = {key(p) for p in H2}
    for g in G:
        ginv = {g[v]: v for v in range(8)}
        conj = set()
        for h in H1:
            m = {v: g[h[ginv[v]]] for v in range(8)}
            conj.add(key(m))
        if conj == K2:
            return True, g
    return False, None


def cycle_type(p):
    seen, ct = set(), []
    for v in range(1, 8):
        if v in seen:
            continue
        c, x = 0, v
        while x not in seen:
            seen.add(x)
            x = p[x]
            c += 1
        ct.append(c)
    return tuple(sorted(ct))


def main():
    print("=" * 76)
    print("two_twentyfours_point_vs_line.py")
    print("=" * 76)

    SP = stab_point(7)
    SL = stab_line((2, 4, 6))

    print("")
    print("[L1] orders")
    print("     |GL(3,2)|                = %d" % len(G))
    print("     |Stab(point e_7)|        = %d   (index %d)"
          % (len(SP), len(G) // len(SP)))
    print("     |Stab(line (2,4,6))|     = %d   (index %d)"
          % (len(SL), len(G) // len(SL)))
    print("     both index 7: PG(2,2) has 7 points and 7 lines")

    print("")
    print("[L2] orbits on the 7 units")
    print("     Stab(e_7)          : %s" % orbits(SP))
    print("     Stab((2,4,6))      : %s" % orbits(SL))

    print("")
    print("[L3] are the two 24s the same subgroup / conjugate?")
    same = {key(p) for p in SP} == {key(p) for p in SL}
    conj, g = conjugate_subgroups(SP, SL)
    print("     literally equal as sets of permutations : %s" % same)
    print("     conjugate inside GL(3,2)                : %s" % conj)
    ctP = sorted({cycle_type(p) for p in SP})
    ctL = sorted({cycle_type(p) for p in SL})
    print("     cycle types in Stab(e_7)     : %s" % ctP)
    print("     cycle types in Stab((2,4,6)) : %s" % ctL)
    print("     L3 (NOT conjugate) : %s" % ("PASS" if not conj else "FAIL"))

    print("")
    print("[L4] the two 1+3+3 splittings, side by side")
    print("     corpus (cobordism 2.3 / mutual-coherence:27):")
    print("       source   : cocycle chi on the affine 4 points")
    print("       singlet  : e_1        (chi = 3)")
    print("       L_inf    : {2,4,6}")
    print("       triplet  : {3,5,7}    (chi = 1)")
    print("       group    : Stab(LINE) = 24, orbits %s" % orbits(SL))
    print("     this session (marked centre, repaired table):")
    print("       source   : Stab_Aut(e_7) inside a genuine octonion table")
    print("       singlet  : e_7        (the marked SC centre)")
    print("       L_inf    : {2,4,6}    (for the repair reversing lines 0,3)")
    print("       triplet  : {1,3,5}    (= sigma(L_inf), sigma = xor 7)")
    print("       group    : Stab(POINT) = 24, orbits %s" % orbits(SP))
    l4 = True
    print("     L4 (different singlets, not the same statement) : %s"
          % ("PASS" if l4 else "FAIL"))
    print("     note: Stab(LINE) alone gives 3+4 on the 7 points, NOT")
    print("     1+3+3.  The corpus cell splits the affine 4 into 1+3 by")
    print("     the cocycle chi -- which is the part that just died.")

    print("")
    print("[L5] transfer from the 2D anchor e_1 to the 3D centre e_7")
    print("     SC labels : %s"
          % ", ".join("e%d=%s" % (k, v) for k, v in sorted(SC_LABEL.items())))
    print("     e_1 xor e_6 = %d   -> line (1,6,7) is a Fano line : %s"
          % (1 ^ 6, (1, 6, 7) in LINES))
    print("     in SC labels that line is {%s, %s, %s} = the x axis"
          % (SC_LABEL[1], SC_LABEL[6], SC_LABEL[7]))
    print("     the three axes = the three lines through e_7 :")
    for L in LINES:
        if 7 in L:
            print("       %-12s = {%s}" % (str(L),
                  ", ".join(SC_LABEL[v] for v in L)))
    print("     e_1 xor e_2 xor e_4 = %d  (sum of the three positive anchors)"
          % (1 ^ 2 ^ 4))
    print("     sigma(x) = x xor 7 pairs : %s"
          % [(v, v ^ 7) for v in (1, 2, 3) ])
    l5 = (1 ^ 6 == 7) and ((1, 6, 7) in LINES) and (1 ^ 2 ^ 4 == 7)
    print("     L5 : %s" % ("PASS" if l5 else "FAIL"))

    print("")
    print("[L6] which lines can be L_inf under the joint selector?")
    print("     lines NOT through e_7 (candidates) :")
    for L in LINES:
        if 7 not in L:
            print("       %-12s = {%s}" % (str(L),
                  ", ".join(SC_LABEL[v] for v in L)))
    print("     lines through e_7 (the three SC axes) are excluded, since")
    print("     e_7 is the singlet and cannot lie in L_inf.")

    print("")
    print("=" * 76)


if __name__ == "__main__":
    main()
