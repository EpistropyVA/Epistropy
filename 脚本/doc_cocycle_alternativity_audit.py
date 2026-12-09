#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
doc_cocycle_alternativity_audit.py

WHAT IS AUDITED
    The oriented triple list o0 (ascending orientation; an earlier label 'Cartan-Schouten' was wrong: o0 is not alternative, so no octonion table) of
        product/math/F2^3射影几何与Clifford-八元数分叉的Fano机制.md
        section 11 (and its appendix B "Cocycle全表")
    read as: listed cyclic order = positive, e_i^2 = -1, e_0 = unit,
    index = F2^3 value per that document's own e_k <-> F2^3 table.

WHY
    A previous run measured the pure-permutation automorphism group of this
    table as 3, and of the Cayley-Dickson octonions as 21.  Chasing that gap
    exposed that the first alternativity check used was too weak: it tested
    only (aa)b = a(ab) on basis elements, which does NOT imply the alternator
    is antisymmetric.  This file runs the correct test.

CHECKS
    A1  appendix B and the section-11 triple list encode the SAME table
        (guards against a transcription error on the reading side).
    A2  alternator [x,y,z] = (xy)z - x(yz) antisymmetric on basis triples.
        This IS sufficient: the alternator is trilinear, so antisymmetry on a
        basis gives antisymmetry everywhere, which is alternativity.
    A3  how many of the 2^7 orientations of these 7 lines give an alternative
        algebra, and what is the minimal number of triples that must be
        reversed to reach one from the document's listed orientation.

    No claim is registered about whether the document intends a different
    convention.  The deliverable is the measurement plus the minimal repair.
"""

import sys

sys.stdout.reconfigure(encoding='utf-8')

DOC = [(1, 2, 3), (1, 4, 5), (2, 4, 6), (2, 5, 7),
       (1, 6, 7), (3, 4, 7), (3, 5, 6)]

# appendix B: anchor -> positive neighbour set (e_a e_b = +e_{a^b} for b in set)
APPENDIX_B = {1: {2, 4, 6}, 2: {3, 4, 5}, 3: {1, 4, 5}, 4: {5, 6, 7},
              5: {1, 6, 7}, 6: {2, 3, 7}, 7: {1, 2, 3}}


def build(flips=0, triples=DOC):
    tab = {}
    for a in range(8):
        tab[(0, a)] = (1, a)
        tab[(a, 0)] = (1, a)
    for a in range(1, 8):
        tab[(a, a)] = (-1, 0)
    for idx, (a, b, c) in enumerate(triples):
        if flips >> idx & 1:
            a, b, c = a, c, b
        for (x, y, z) in [(a, b, c), (b, c, a), (c, a, b)]:
            tab[(x, y)] = (1, z)
            tab[(y, x)] = (-1, z)
    return tab


def bm(tab, s, a, t, b):
    q, c = tab[(a, b)]
    return (s * t * q, c)


def alternator(tab, i, j, k):
    s1, c1 = tab[(i, j)]
    L = bm(tab, s1, c1, 1, k)
    s2, c2 = tab[(j, k)]
    R = bm(tab, 1, i, s2, c2)
    d = {}
    d[L[1]] = d.get(L[1], 0) + L[0]
    d[R[1]] = d.get(R[1], 0) - R[0]
    return tuple(sorted((x, y) for x, y in d.items() if y != 0))


def neg(v):
    return tuple(sorted((x, -y) for x, y in v))


def violations(tab):
    n = 0
    for i in range(8):
        for j in range(8):
            for k in range(8):
                A = alternator(tab, i, j, k)
                if alternator(tab, j, i, k) != neg(A):
                    n += 1
                if alternator(tab, i, k, j) != neg(A):
                    n += 1
    return n


def cd_table():
    from fractions import Fraction

    def cj(x):
        o = [-c for c in x]
        o[0] = x[0]
        return o

    def mu(x, y):
        if len(x) == 1:
            return [x[0] * y[0]]
        h = len(x) // 2
        a, b = x[:h], x[h:]
        c, d = y[:h], y[h:]
        t1 = [p - q for p, q in zip(mu(a, c), mu(cj(d), b))]
        t2 = [p + q for p, q in zip(mu(d, a), mu(b, cj(c)))]
        return t1 + t2

    tab = {}
    for a in range(8):
        for b in range(8):
            ea = [Fraction(0)] * 8
            ea[a] = Fraction(1)
            eb = [Fraction(0)] * 8
            eb[b] = Fraction(1)
            pr = mu(ea, eb)
            c = next(t for t, v in enumerate(pr) if v != 0)
            tab[(a, b)] = (int(pr[c]), c)
    return tab


def main():
    print("=" * 76)
    print("doc_cocycle_alternativity_audit.py")
    print("=" * 76)

    tab = build(0)

    print("\n[A1] appendix B vs the section-11 triple list")
    mism = 0
    for a in range(1, 8):
        pos = {b for b in range(1, 8) if b != a and tab[(a, b)][0] == 1}
        if pos != APPENDIX_B[a]:
            mism += 1
            print("     anchor e%d: triples give %s, appendix B says %s"
                  % (a, sorted(pos), sorted(APPENDIX_B[a])))
    print("     mismatched anchors:", mism,
          "->", "IDENTICAL (reading is faithful)" if mism == 0 else "DIFFER")

    print("\n[A2] alternator antisymmetry (the correct alternativity test)")
    vd = violations(tab)
    vc = violations(cd_table())
    print("     document table       : %d violations" % vd)
    print("     Cayley-Dickson table : %d violations" % vc)
    print("     document table is alternative ->", "yes" if vd == 0 else "NO")
    print("     ! the earlier weak test only checked (aa)b = a(ab) on basis")
    print("       elements and passed BOTH tables.  That condition does not")
    print("       imply antisymmetry of the trilinear alternator.")

    print("\n[A3] orientation census over the 2^7 sign choices of these 7 lines")
    good = [f for f in range(128) if violations(build(f)) == 0]
    print("     orientations giving an alternative algebra: %d / 128"
          % len(good))
    print("     document's own orientation (flips = 0) is among them:",
          0 in good)
    print("     minimal repairs, by number of triples reversed:")
    for f in sorted(good, key=lambda f: bin(f).count('1'))[:4]:
        flipped = [DOC[i] for i in range(7) if f >> i & 1]
        print("        reverse %d triple(s): %s" % (bin(f).count('1'), flipped))

    print("\n" + "=" * 76)
    print("READING")
    print("  the 7 UNORDERED lines are correct and match the octonions.")
    print("  the ORIENTATION as listed is not one of the 16 that give an")
    print("  octonion algebra; exactly one triple has to be reversed, and the")
    print("  minimal repair reverses (2,4,6) -- which is the very line that")
    print("  section 12 singles out as the unique L_inf.")
    print("  CONSEQUENCE: anything downstream that invokes O or G2 (section 13's")
    print("  SU(3) = Stab_{G2}(e_1), the H matter base, 'o0')")
    print("  needs re-checking after the repair.  The chi computation itself is")
    print("  well defined on any table; the identification of that table as the")
    print("  octonions is what fails.")
    print("=" * 76)


if __name__ == "__main__":
    main()
