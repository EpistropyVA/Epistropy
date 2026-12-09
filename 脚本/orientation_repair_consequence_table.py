#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
orientation_repair_consequence_table.py

WHY THIS EXISTS
    The section-11 cocycle orientation is not an octonion orientation
    (192 alternator-antisymmetry violations).  Four minimal repairs are
    known.  Choosing among them was logged as a DOCUMENT decision, but
    the consequence of each choice is measurable, so it is measured here
    first and the decision is made against the table, not before it.

WHAT IS COMPUTED, over all 2^7 = 128 orientations of the 7 Fano lines
    O1  alternator antisymmetry (the trilinear test; a basis check is
        sufficient because the alternator is trilinear)
    O2  pure index-permutation automorphism group order and its orbits
        on the 7 imaginary units
    O3  the section-12 chi table: for each of the 7 lines taken as
        L_inf, chi(p) = |positive-set(p) INTERSECT L_inf| over the 4
        affine points, and the resulting type (all-different / 1+3 / 2+2)
    O4  whether a UNIQUE 1+3 line exists, and which line it is

REGISTERED PREDICTIONS (falsification arm; at least one is expected to
fail, and a FAIL is reported plainly, not softened)
    P1  every alternative (= octonion) orientation has pure-permutation
        automorphism order 21 and is transitive on the 7 units, hence no
        L_inf can be singled out by orbit splitting
    P2  a unique 1+3 line occurs among alternative orientations too, so
        the 1+3 criterion does not discriminate octonion from
        non-octonion tables
    P3  reversing (2,4,6) changes the chi table of section 12

POSITIVE CONTROL
    the Cayley-Dickson table must appear among the alternative
    orientations and reproduce order 21 with a single orbit.
"""

import sys
import itertools
from fractions import Fraction

sys.stdout.reconfigure(encoding='utf-8')

LINES = [(1, 2, 3), (1, 4, 5), (2, 4, 6), (2, 5, 7),
         (1, 6, 7), (3, 4, 7), (3, 5, 6)]
DOC_ORIENT = tuple([0] * 7)          # flips = 0 is the document's own list
MIN_REPAIRS = [
    ("reverse (2,4,6)", (2,)),
    ("reverse (1,2,3)+(2,5,7)", (0, 3)),
    ("reverse (1,4,5)+(3,4,7)", (1, 5)),
    ("reverse (1,6,7)+(3,5,6)", (4, 6)),
]


# ---------------------------------------------------------------- tables

def table_from_orientation(flips):
    """flips[i] = 1 means line i is listed in reversed cyclic order."""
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


def cd_table():
    def conj(x):
        out = [-c for c in x]
        out[0] = x[0]
        return out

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


# ------------------------------------------------------ O1 alternativity

def vec_mul_basis(tab, a, b):
    v = [0] * 8
    s, c = tab[(a, b)]
    v[c] = s
    return v


def mul_vec_basis(tab, v, c):
    out = [0] * 8
    for k in range(8):
        if v[k]:
            s, t = tab[(k, c)]
            out[t] += v[k] * s
    return out


def basis_mul_vec(tab, a, v):
    out = [0] * 8
    for k in range(8):
        if v[k]:
            s, t = tab[(a, k)]
            out[t] += v[k] * s
    return out


def alternator(tab, a, b, c):
    left = mul_vec_basis(tab, vec_mul_basis(tab, a, b), c)
    right = basis_mul_vec(tab, a, vec_mul_basis(tab, b, c))
    return [l - r for l, r in zip(left, right)]


def alternator_violations(tab):
    n = 0
    for a in range(8):
        for b in range(8):
            for c in range(8):
                A = alternator(tab, a, b, c)
                B = alternator(tab, b, a, c)
                C = alternator(tab, a, c, b)
                if any(x + y for x, y in zip(A, B)):
                    n += 1
                if any(x + y for x, y in zip(A, C)):
                    n += 1
    return n


# --------------------------------------------------- O2 automorphisms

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


PERMS = gl32_perms()


def perm_aut_group(tab):
    grp = []
    for p in PERMS:
        good = True
        for a in range(8):
            for b in range(8):
                s, c = tab[(a, b)]
                s2, c2 = tab[(p[a], p[b])]
                if (s2, c2) != (s, p[c]):
                    good = False
                    break
            if not good:
                break
        if good:
            grp.append(p)
    seen, orbs = set(), []
    for v in range(1, 8):
        if v in seen:
            continue
        o = tuple(sorted({p[v] for p in grp}))
        orbs.append(o)
        seen |= set(o)
    return len(grp), tuple(orbs)


# --------------------------------------------------------- O3/O4 chi

def positive_set(tab, p):
    """q such that e_p e_q = + e_{p xor q}"""
    return {q for q in range(1, 8) if q != p and tab[(p, q)] == (1, p ^ q)}


def chi_profile(tab, line):
    L = set(line)
    affine = [p for p in range(1, 8) if p not in L]
    return tuple(len(positive_set(tab, p) & L) for p in affine), affine


def chi_type(prof):
    mult = sorted((prof.count(v) for v in set(prof)), reverse=True)
    if mult == [1, 1, 1, 1]:
        return "all-different"
    if mult == [3, 1]:
        return "1+3"
    if mult == [2, 2]:
        return "2+2"
    if mult == [2, 1, 1]:
        return "2+1+1"
    if mult == [4]:
        return "4+0"
    return "other" + str(mult)


def chi_table(tab):
    rows = []
    for line in LINES:
        prof, affine = chi_profile(tab, line)
        rows.append((line, tuple(affine), prof, chi_type(prof)))
    return rows


def unique_1p3(rows):
    hits = [r for r in rows if r[3] == "1+3"]
    if len(hits) == 1:
        return hits[0][0]
    return None


# ------------------------------------------------------------- report

def show_chi_table(rows, tag):
    print("     %s" % tag)
    print("       %-12s %-16s %-14s %s" % ("L_inf", "affine pts", "chi", "type"))
    for line, affine, prof, ty in rows:
        star = " <<<" if ty == "1+3" else ""
        print("       %-12s %-16s %-14s %s%s"
              % (str(line), str(affine), str(prof), ty, star))


def main():
    print("=" * 76)
    print("orientation_repair_consequence_table.py")
    print("=" * 76)

    CD = cd_table()

    alt_orients, non_alt = [], []
    data = {}
    for flips in itertools.product((0, 1), repeat=7):
        tab = table_from_orientation(flips)
        viol = alternator_violations(tab)
        order, orbs = perm_aut_group(tab)
        rows = chi_table(tab)
        u = unique_1p3(rows)
        data[flips] = (viol, order, orbs, rows, u)
        if viol == 0:
            alt_orients.append(flips)
        else:
            non_alt.append(flips)

    print("")
    print("[O1] alternator antisymmetry over all 128 orientations")
    print("     alternative (octonion) orientations : %d" % len(alt_orients))
    print("     non-alternative                     : %d" % len(non_alt))
    print("     document's orientation (flips=0) violations : %d"
          % data[DOC_ORIENT][0])

    print("")
    print("[PC] positive control -- Cayley-Dickson table")
    cd_viol = alternator_violations(CD)
    cd_order, cd_orbs = perm_aut_group(CD)
    print("     violations : %d   perm-aut order : %d   orbits : %s"
          % (cd_viol, cd_order, list(cd_orbs)))
    match = [f for f in alt_orients if table_from_orientation(f) == CD]
    if match:
        print("     CD is literally one of the 128 orientations : YES flips=%s"
              % str(match[0]))
    else:
        print("     CD is literally one of the 128 orientations : NO")
    ctl = (cd_viol == 0 and cd_order == 21 and len(cd_orbs) == 1)
    print("     control PASS : %s" % ctl)

    print("")
    print("[P1] every octonion orientation has perm-aut order 21 and is")
    print("     transitive on the 7 units?")
    orders = sorted({data[f][1] for f in alt_orients})
    shapes = {}
    for f in alt_orients:
        key = (data[f][1], tuple(len(o) for o in data[f][2]))
        shapes[key] = shapes.get(key, 0) + 1
    print("     perm-aut orders among the %d octonion orientations : %s"
          % (len(alt_orients), orders))
    for k in sorted(shapes):
        print("       order %-4d orbit sizes %-16s count %d"
              % (k[0], str(k[1]), shapes[k]))
    p1 = (orders == [21]) and all(len(data[f][2]) == 1 for f in alt_orients)
    print("     P1 : %s" % ("PASS" if p1 else "FAIL"))

    print("")
    print("[P2] does a unique 1+3 line occur among octonion orientations?")
    alt_u = [f for f in alt_orients if data[f][4] is not None]
    non_u = [f for f in non_alt if data[f][4] is not None]
    print("     octonion orientations with a unique 1+3 line     : %d / %d"
          % (len(alt_u), len(alt_orients)))
    print("     non-octonion orientations with a unique 1+3 line : %d / %d"
          % (len(non_u), len(non_alt)))
    if alt_u:
        which = {}
        for f in alt_u:
            which[data[f][4]] = which.get(data[f][4], 0) + 1
        print("     which line gets it, among octonion orientations:")
        for L in sorted(which):
            print("       %-12s : %d" % (str(L), which[L]))
    p2 = len(alt_u) > 0
    print("     P2 : %s" % ("PASS" if p2 else "FAIL"))
    tot_u = len(alt_u) + len(non_u)
    if tot_u:
        print("     discriminating power of 'unique 1+3' for octonion-ness:")
        print("       P(octonion | unique 1+3) = %d/%d = %.3f  (prior %d/128 = %.3f)"
              % (len(alt_u), tot_u, len(alt_u) / tot_u,
                 len(alt_orients), len(alt_orients) / 128.0))

    print("")
    print("[O3] the document's own table -- section 12 chi table, reproduced")
    show_chi_table(data[DOC_ORIENT][3], "flips = 0 (document, NOT octonion)")
    print("     perm-aut order %d orbits %s"
          % (data[DOC_ORIENT][1], list(data[DOC_ORIENT][2])))
    print("     unique 1+3 line : %s" % str(data[DOC_ORIENT][4]))

    print("")
    print("[O4] consequence table for the four minimal repairs")
    for name, idx in MIN_REPAIRS:
        flips = tuple(1 if i in idx else 0 for i in range(7))
        viol, order, orbs, rows, u = data[flips]
        print("")
        print("  --- %s   (flips=%s)" % (name, str(flips)))
        print("      alternator violations : %d  %s"
              % (viol, "(octonion)" if viol == 0 else "(NOT octonion)"))
        print("      perm-aut order %d  orbits %s" % (order, list(orbs)))
        show_chi_table(rows, "chi table")
        print("      unique 1+3 line : %s" % str(u))
        print("      chi table identical to the document's : %s"
              % (rows == data[DOC_ORIENT][3]))

    print("")
    print("[P3] reversing (2,4,6) changes the chi table?")
    f246 = tuple(1 if i == 2 else 0 for i in range(7))
    changed = data[f246][3] != data[DOC_ORIENT][3]
    print("     changed : %s" % changed)
    print("     P3 : %s" % ("PASS" if changed else "FAIL"))

    print("")
    print("[O5] section-13 sign-dependent items, per repair")
    print("     triplet overflow e3e5, e5e7, e3e7 and the su(2) bracket sign")
    print("     on (2,4,6).  Index-level content is orientation-free; only")
    print("     these signs move.")
    print("     %-26s %-10s %-10s %-10s %-12s"
          % ("table", "e3e5", "e5e7", "e3e7", "e2e4"))
    cand = [("document (flips=0)", DOC_ORIENT)]
    for name, idx in MIN_REPAIRS:
        cand.append((name, tuple(1 if i in idx else 0 for i in range(7))))
    for name, flips in cand:
        tab = table_from_orientation(flips)

        def sh(a, b):
            s, c = tab[(a, b)]
            return "%se%d" % ("+" if s > 0 else "-", c)

        print("     %-26s %-10s %-10s %-10s %-12s"
              % (name, sh(3, 5), sh(5, 7), sh(3, 7), sh(2, 4)))

    print("")
    print("=" * 76)


if __name__ == "__main__":
    main()
