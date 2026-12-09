#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
repair_branch_root_and_marked_point.py

WHY THIS EXISTS
    Follow-up to orientation_repair_consequence_table.py.  Three separate
    questions are measured here.

    (a) BRANCH STRUCTURE.  The four minimal repairs of the section-11
        orientation look like one root with three branches: the line
        (2,4,6) itself, and -- for each of its three points -- the other
        two lines through that point.  Checked by construction, not by
        eye, and then generalised over all non-alternative orientations.

    (b) THE EVEN SET AND THE MISSING 8.  {2,4,6} are the indices whose
        low bit is 0.  With 0 adjoined this is a 4-element subgroup of
        F_2^3, i.e. a quaternion index set.  The question "is there an
        8" is answered by measuring where an 8 could live: the even
        subgroup of F_2^n has 2^(n-1)-1 nonzero members, so 8 first
        appears at n=4, which is the sedenion level.  Sedenion
        alternativity is measured, not assumed.

    (c) SECTION 9 VERSUS SECTION 11.  Section 9 marks a point (the SC
        centre v0 = (111) = e_7, forced by the appendix-A exhaustion).
        Section 11 works on a bare Fano plane.  The symmetry groups of
        the two states are computed and compared, and then intersected:
        the joint symmetry of (octonion table) AND (marked centre e_7)
        is computed for every octonion orientation.

REGISTERED PREDICTIONS (falsification arm; a FAIL is reported plainly)
    Q1  the four minimal repairs are exactly {the line (2,4,6)} together
        with {the other two lines through p, for p in 2,4,6}
    Q2  every non-alternative orientation has a minimal-repair set of
        that same shape (one root line, three two-line branches)
    Q3  in an octonion table the stabiliser of e_7 inside the pure
        permutation automorphism group has order 3 and splits the
        remaining six units into two orbits of three, so a 7 = 1+3+3
        splitting reappears from the intersection of two structures
    Q4  the sedenions are not alternative

NOTE ON INDEPENDENCE
    Q3 matters only if the two inputs are independent.  The shared part
    is the F_2^3 index labelling; the marking of the centre and the sign
    convention of the multiplication are separate data.  This is stated
    so the reader can judge it, not asserted as settled.
"""

import sys
import itertools
from fractions import Fraction

sys.stdout.reconfigure(encoding='utf-8')

LINES = [(1, 2, 3), (1, 4, 5), (2, 4, 6), (2, 5, 7),
         (1, 6, 7), (3, 4, 7), (3, 5, 6)]
DOC_ORIENT = tuple([0] * 7)
ROOT_LINE = (2, 4, 6)


# ------------------------------------------------------------- algebra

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


def perm_aut_list(tab):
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
    return grp


def orbits_of(grp, pts=range(1, 8)):
    seen, orbs = set(), []
    for v in pts:
        if v in seen:
            continue
        o = tuple(sorted({p[v] for p in grp}))
        orbs.append(o)
        seen |= set(o)
    return tuple(orbs)


# ---------------------------------------------- (a) branch structure

def alternative_set():
    return [f for f in itertools.product((0, 1), repeat=7)
            if alternator_violations(table_from_orientation(f)) == 0]


ALT = alternative_set()
ALTSET = set(ALT)


def minimal_repairs(f):
    """repair = the set of line indices whose orientation is flipped."""
    best, out = None, []
    for a in ALT:
        d = tuple(i for i in range(7) if a[i] != f[i])
        if best is None or len(d) < best:
            best, out = len(d), [d]
        elif len(d) == best:
            out.append(d)
    return best, out


def lines_through(p):
    return [i for i, L in enumerate(LINES) if p in L]


def predicted_branches(root_line):
    ri = LINES.index(root_line)
    pred = [(ri,)]
    for p in root_line:
        pred.append(tuple(sorted(i for i in lines_through(p) if i != ri)))
    return sorted(pred)


def branch_shape_ok(repairs):
    """does the repair set have shape: one singleton root + the three
       two-line branches at that root's points?"""
    singles = [r for r in repairs if len(r) == 1]
    if len(singles) != 1:
        return False, None
    root_idx = singles[0][0]
    root = LINES[root_idx]
    return (sorted(repairs) == predicted_branches(root)), root


# ------------------------------------------- (b) even set / sedenions

def sedenion_table():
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

    n = 16
    tab = {}
    for a in range(n):
        for b in range(n):
            ea = [Fraction(0)] * n
            ea[a] = Fraction(1)
            eb = [Fraction(0)] * n
            eb[b] = Fraction(1)
            pr = mul(ea, eb)
            c = next(t for t, v in enumerate(pr) if v != 0)
            tab[(a, b)] = (int(pr[c]), c)
    return tab


def alternator_violations_n(tab, n):
    def vmb(a, b):
        v = [0] * n
        s, c = tab[(a, b)]
        v[c] = s
        return v

    def mvb(v, c):
        out = [0] * n
        for k in range(n):
            if v[k]:
                s, t = tab[(k, c)]
                out[t] += v[k] * s
        return out

    def bmv(a, v):
        out = [0] * n
        for k in range(n):
            if v[k]:
                s, t = tab[(a, k)]
                out[t] += v[k] * s
        return out

    def alt(a, b, c):
        return [l - r for l, r in zip(mvb(vmb(a, b), c), bmv(a, vmb(b, c)))]

    cnt = 0
    for a in range(n):
        for b in range(n):
            for c in range(n):
                A = alt(a, b, c)
                if any(x + y for x, y in zip(A, alt(b, a, c))):
                    cnt += 1
                if any(x + y for x, y in zip(A, alt(a, c, b))):
                    cnt += 1
    return cnt


def even_nonzero(n_bits):
    return [k for k in range(1, 2 ** n_bits) if k % 2 == 0]


def closed_under(tab, S):
    for a in S:
        for b in S:
            if tab[(a, b)][1] not in S:
                return False
    return True


# --------------------------------------------------------- report

def main():
    print("=" * 76)
    print("repair_branch_root_and_marked_point.py")
    print("=" * 76)

    # ---------------------------------------------------- (a)
    print("")
    print("[a] BRANCH STRUCTURE of the minimal repairs")
    d, reps = minimal_repairs(DOC_ORIENT)
    print("     document orientation, minimal repair size : %d" % d)
    print("     repairs (as line-index sets):")
    for r in sorted(reps):
        print("       %-10s = %s" % (str(r), [LINES[i] for i in r]))
    print("     predicted shape, root = %s :" % str(ROOT_LINE))
    for r in predicted_branches(ROOT_LINE):
        print("       %-10s = %s" % (str(r), [LINES[i] for i in r]))
    ok, root = branch_shape_ok(reps)
    print("     Q1 (root + three point-branches, root=(2,4,6)) : %s"
          % ("PASS" if (ok and root == ROOT_LINE) else "FAIL"))

    print("")
    print("[a2] Q2 -- same shape for every non-alternative orientation?")
    shapes = {}
    roots = {}
    bad = []
    for f in itertools.product((0, 1), repeat=7):
        if f in ALTSET:
            continue
        dd, rr = minimal_repairs(f)
        okk, rt = branch_shape_ok(rr)
        key = (dd, len(rr), okk)
        shapes[key] = shapes.get(key, 0) + 1
        if okk:
            roots[rt] = roots.get(rt, 0) + 1
        else:
            bad.append((f, dd, rr))
    print("     (min size, #repairs, branch-shape ok) -> count")
    for k in sorted(shapes):
        print("       %-22s %d" % (str(k), shapes[k]))
    print("     root line distribution over the 112 non-alternative:")
    for r in sorted(roots):
        print("       root %-12s : %d" % (str(r), roots[r]))
    q2 = (len(bad) == 0)
    print("     Q2 : %s" % ("PASS" if q2 else "FAIL"))
    if bad:
        print("     first counterexamples:")
        for f, dd, rr in bad[:3]:
            print("       flips=%s size=%d repairs=%s" % (str(f), dd, str(rr)))

    print("")
    print("[a3] is the alternative set an affine subspace of F_2^7?")
    base = ALT[0]
    diffs = set()
    for a in ALT:
        diffs.add(tuple(x ^ y for x, y in zip(a, base)))
    closed = all(tuple(x ^ y for x, y in zip(u, v)) in diffs
                 for u in diffs for v in diffs)
    print("     |A| = %d   translated set closed under XOR : %s"
          % (len(ALT), closed))
    if closed:
        wts = sorted({sum(dv) for dv in diffs})
        print("     it is a coset of a linear subspace of dim %d"
              % (len(ALT).bit_length() - 1))
        print("     weights occurring in that subspace : %s" % wts)

    # ---------------------------------------------------- (b)
    print("")
    print("[b] THE EVEN SET AND THE MISSING 8")
    print("     even nonzero indices, F_2^3 : %s   (count %d)"
          % (even_nonzero(3), len(even_nonzero(3))))
    print("     even nonzero indices, F_2^4 : %s   (count %d)"
          % (even_nonzero(4), len(even_nonzero(4))))
    print("     -> 8 first occurs at n = 4, i.e. at the 16-dim level")
    doc = table_from_orientation(DOC_ORIENT)
    print("     {0,2,4,6} closed under multiplication (document table) : %s"
          % closed_under(doc, [0, 2, 4, 6]))
    rep246 = table_from_orientation(tuple(1 if i == 2 else 0 for i in range(7)))
    print("     {0,2,4,6} closed under multiplication (repaired 246)   : %s"
          % closed_under(rep246, [0, 2, 4, 6]))
    print("     so the even set + 0 is a 4-dim subalgebra (H), and the")
    print("     next member is not a fourth even index but a doubling.")
    S = sedenion_table()
    sv = alternator_violations_n(S, 16)
    print("     Q4 -- sedenion alternator violations : %d" % sv)
    print("     Q4 (sedenions not alternative) : %s"
          % ("PASS" if sv > 0 else "FAIL"))

    # ---------------------------------------------------- (c)
    print("")
    print("[c] SECTION 9 (marked centre) VERSUS SECTION 11 (bare Fano)")
    full = PERMS
    stab7 = [p for p in full if p[7] == 7]
    print("     |GL(3,2)|                         = %d" % len(full))
    print("     |Stab_GL(3,2)(e_7)|               = %d" % len(stab7))
    print("     orbits of the full group on 7 pts = %s" % list(orbits_of(full)))
    print("     orbits of Stab(e_7) on 7 pts      = %s"
          % list(orbits_of(stab7)))
    inv_pair_full = all(p[1] == 1 or True for p in full)
    # invariant pairing test: is x -> x xor 7 commuting with every element?
    def commutes_with_sigma(g):
        return all(g[x ^ 7] == (g[x] ^ 7) for x in range(1, 8))
    n_full = sum(1 for p in full if commutes_with_sigma(p))
    n_st = sum(1 for p in stab7 if commutes_with_sigma(p))
    print("     sigma(x) = x xor 7 :")
    print("       elements of GL(3,2) commuting with sigma : %d / %d"
          % (n_full, len(full)))
    print("       elements of Stab(e_7) commuting with it  : %d / %d"
          % (n_st, len(stab7)))
    print("     -> sigma is an invariant pairing for the marked state,")
    print("        not for the bare Fano state.")

    print("")
    print("[c2] Q3 -- joint symmetry: octonion table AND marked centre e_7")
    print("     %-22s %-6s %-8s %s"
          % ("orientation", "|aut|", "|stab7|", "orbits of stab7"))
    q3_orders, q3_shapes = set(), {}
    for f in ALT:
        grp = perm_aut_list(table_from_orientation(f))
        st = [p for p in grp if p[7] == 7]
        orb = orbits_of(st)
        q3_orders.add(len(st))
        q3_shapes[tuple(len(o) for o in orb)] = \
            q3_shapes.get(tuple(len(o) for o in orb), 0) + 1
        if len(q3_shapes) <= 8:
            print("     %-22s %-6d %-8d %s"
                  % (str(f), len(grp), len(st), list(orb)))
    print("     stabiliser orders seen : %s" % sorted(q3_orders))
    print("     orbit-size shapes seen :")
    for k in sorted(q3_shapes):
        print("       %-16s count %d" % (str(k), q3_shapes[k]))
    q3 = (q3_orders == {3}) and all(k == (1, 3, 3) for k in q3_shapes)
    print("     Q3 : %s" % ("PASS" if q3 else "FAIL"))

    print("")
    print("[c3] for the CD table specifically, name the two orbits")
    cdf = None
    for f in ALT:
        t = table_from_orientation(f)
        grp = perm_aut_list(t)
        st = [p for p in grp if p[7] == 7]
        orb = orbits_of(st)
        if f == (0, 0, 0, 0, 1, 0, 1):
            cdf = (f, orb)
    if cdf:
        print("     CD orientation flips=%s" % str(cdf[0]))
        print("     orbits of Stab(e_7) : %s" % list(cdf[1]))
        print("     compare section 12's split [1][2,4,6][3,5,7]")

    print("")
    print("=" * 76)


if __name__ == "__main__":
    main()
