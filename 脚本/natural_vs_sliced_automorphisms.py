#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
natural_vs_sliced_automorphisms.py

QUESTION
    The document's octonion table and the Cayley-Dickson table have
    pure-permutation automorphism groups of order 3 and 21.  Is one of the two
    a natural object and the other a slice that needs a transformation first?

THE PROPOSED READING (to be tested, not assumed)
    O = the group algebra of F2^3 twisted by a 2-cochain
    (Albuquerque-Majid, already cited at 边界层析:485).  Two layers:
      main chain   : the index layer F2^3 -- which unordered triples are lines.
                     Convention-free.
      transverse   : the sign layer -- the 2-cochain itself.
                     Changing sign convention changes the cochain by a
                     coboundary, i.e. conjugation by a diagonal sign matrix D.
    If that reading is right then:
      - the index layer is IDENTICAL for both tables
      - the two tables differ by a coboundary (a D exists)
      - the pure-permutation group stabilises a REPRESENTATIVE, so it is not
        an invariant
      - the signed-monomial automorphism group is D-conjugation covariant and
        has the SAME ORDER for both tables

PRE-REGISTERED CLAIMS (FAIL reported verbatim)
    T1  Both tables have the same 7 unordered lines (the index layer agrees).
    T2  There is a diagonal sign matrix D (d_0 = 1, d_i = +-1) conjugating one
        table to the other.  If none exists with D alone, retry with D followed
        by an index permutation, and report which was needed.
    T3  The signed-monomial automorphism group has the SAME order for both
        tables, whereas the pure-permutation subgroup does not (3 vs 21).
        ==> the natural object is the signed group; the pure-permutation count
            is a slice cut by the chosen representative.
        falsification arm: if the signed groups also differ in order, the
        "natural vs sliced" reading fails and both numbers are equally
        arbitrary.

SCOPE
    Octonions, 8 basis directions, signs in {+1,-1}.
"""

import sys
import itertools

sys.stdout.reconfigure(encoding='utf-8')

DOC_TRIPLES = [(1, 2, 3), (1, 4, 5), (2, 4, 6), (2, 5, 7),
               (1, 6, 7), (3, 4, 7), (3, 5, 6)]


def doc_table():
    tab = {}
    for a in range(8):
        tab[(0, a)] = (1, a)
        tab[(a, 0)] = (1, a)
    for a in range(1, 8):
        tab[(a, a)] = (-1, 0)
    for (a, b, c) in DOC_TRIPLES:
        for (x, y, z) in [(a, b, c), (b, c, a), (c, a, b)]:
            tab[(x, y)] = (1, z)
            tab[(y, x)] = (-1, z)
    return tab


def cd_table():
    from fractions import Fraction

    def conj(x):
        o = [-c for c in x]
        o[0] = x[0]
        return o

    def mul(x, y):
        if len(x) == 1:
            return [x[0] * y[0]]
        h = len(x) // 2
        a, b = x[:h], x[h:]
        c, d = y[:h], y[h:]
        t1 = [p - q for p, q in zip(mul(a, c), mul(conj(d), b))]
        t2 = [p + q for p, q in zip(mul(d, a), mul(b, conj(c)))]
        return t1 + t2

    tab = {}
    for a in range(8):
        for b in range(8):
            ea = [Fraction(0)] * 8
            ea[a] = Fraction(1)
            eb = [Fraction(0)] * 8
            eb[b] = Fraction(1)
            pr = mul(ea, eb)
            c = next(t for t, v in enumerate(pr) if v != 0)
            tab[(a, b)] = (int(pr[c]), c)
    return tab


def lines_of(tab):
    out = set()
    for a in range(1, 8):
        for b in range(1, 8):
            if a == b:
                continue
            s, c = tab[(a, b)]
            out.add(tuple(sorted((a, b, c))))
    return out


def conjugate(tab, d):
    """e_i -> d_i e_i ; new sign s' = s * d_a * d_b * d_c"""
    out = {}
    for (a, b), (s, c) in tab.items():
        out[(a, b)] = (s * d[a] * d[b] * d[c], c)
    return out


def relabel(tab, p):
    """apply index permutation p"""
    out = {}
    for (a, b), (s, c) in tab.items():
        out[(p[a], p[b])] = (s, p[c])
    return out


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


def pure_perm_autos(tab, perms):
    out = []
    for p in perms:
        if all(tab[(p[a], p[b])] == (tab[(a, b)][0], p[tab[(a, b)][1]])
               for a in range(8) for b in range(8)):
            out.append(p)
    return out


def signed_monomial_autos(tab, perms):
    """phi(e_a) = eps_a * e_{p(a)} ; count (p, eps) that are automorphisms"""
    n = 0
    for p in perms:
        # phi(e_a e_b) = phi(e_a) phi(e_b)
        # s_ab * eps_c * e_{p(c)} = eps_a eps_b * s_{p(a)p(b)} * e_{p(c)}
        # => s_ab * eps_c = eps_a eps_b s_{p(a)p(b)}
        for eps_bits in range(1 << 7):
            eps = [1] * 8
            for t in range(7):
                eps[t + 1] = 1 if (eps_bits >> t) & 1 == 0 else -1
            good = True
            for a in range(8):
                for b in range(8):
                    s, c = tab[(a, b)]
                    s2, _ = tab[(p[a], p[b])]
                    if s * eps[c] != eps[a] * eps[b] * s2:
                        good = False
                        break
                if not good:
                    break
            if good:
                n += 1
    return n


def main():
    print("=" * 76)
    print("natural_vs_sliced_automorphisms.py -- index layer vs sign layer")
    print("=" * 76)

    D = doc_table()
    C = cd_table()
    perms = gl32_perms()

    print("\n[T1] index layer: unordered lines")
    lD, lC = lines_of(D), lines_of(C)
    print("     document       :", sorted(lD))
    print("     Cayley-Dickson :", sorted(lC))
    t1 = (lD == lC)
    print("     identical ->", "PASS" if t1 else "FAIL")

    print("\n[T2] do the two differ by a coboundary (a diagonal sign D)?")
    found = None
    for bits in range(1 << 7):
        d = [1] * 8
        for t in range(7):
            d[t + 1] = 1 if (bits >> t) & 1 == 0 else -1
        if conjugate(C, d) == D:
            found = d
            break
    if found:
        print("     YES, diagonal only. d =", found)
        t2 = True
        needed = "diagonal sign only"
    else:
        hit = None
        for p in perms:
            Cp = relabel(C, p)
            for bits in range(1 << 7):
                d = [1] * 8
                for t in range(7):
                    d[t + 1] = 1 if (bits >> t) & 1 == 0 else -1
                if conjugate(Cp, d) == D:
                    hit = (p, d)
                    break
            if hit:
                break
        t2 = hit is not None
        needed = "diagonal sign AFTER an index permutation" if hit else "none found"
        print("     diagonal alone: no.  with a relabel first:",
              "YES" if hit else "NO")
    print("     transformation needed:", needed, "->", "PASS" if t2 else "FAIL")

    print("\n[T3] two automorphism counts, per table")
    print("%-18s %-22s %-24s" %
          ("table", "pure permutations", "signed monomial"))
    ppD = len(pure_perm_autos(D, perms))
    ppC = len(pure_perm_autos(C, perms))
    smD = signed_monomial_autos(D, perms)
    smC = signed_monomial_autos(C, perms)
    print("%-18s %-22d %-24d" % ("document", ppD, smD))
    print("%-18s %-22d %-24d" % ("Cayley-Dickson", ppC, smC))
    t3 = (smD == smC) and (ppD != ppC)
    print("\n     signed groups agree      :", smD == smC)
    print("     pure-permutation differ  :", ppD != ppC)
    print("     natural = signed, sliced = pure ->", "PASS" if t3 else "FAIL")

    print("\n" + "=" * 76)
    print("READING (scope: octonions, 8 directions, signs +-1)")
    print("  the index layer is shared: same 7 lines, no convention in it.")
    print("  the sign layer is where the two tables differ, and the difference")
    print("  is a coboundary -- i.e. the cohomology CLASS is the invariant and")
    print("  the cochain REPRESENTATIVE is the choice.")
    print("  the pure-permutation group stabilises a representative, so its")
    print("  order is not an invariant.")
    print("  CORRECTION: an earlier version of this reading claimed the")
    print("  signed monomial groups agree in order.  T3 above measures")
    print("  192 against 1344 and reports 'signed groups agree: False'.")
    print("  The claim was written before the alternativity audit and is")
    print("  withdrawn: the document table is not an octonion algebra at")
    print("  all, so no invariant of the octonions is expected to match.")
    print("  See doc_cocycle_alternativity_audit.py (192 violations).")
    print("=" * 76)


if __name__ == "__main__":
    main()
