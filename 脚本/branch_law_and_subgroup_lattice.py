#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
branch_law_and_subgroup_lattice.py

WHY THIS EXISTS
    Two things are asked here.  First, verify the subgroup structure of
    the pure permutation automorphism group of a genuine octonion table
    (order 21) instead of quoting it.  Second, find the law the four
    branches obey: each octonion orientation, combined with the marked
    SC centre e_7, singles out one line, and the 16 orientations fall
    into four classes of four.

    A separate corpus section (mutual-coherence, "L_inf 3-choose-1")
    classifies the 7 Fano lines as 3 hub lines through e_7, 3 basis
    lines (two basis vectors plus one XOR), and 1 pure-XOR line, and
    states the choice of L_inf is 3-fold and NOT unique.  In SC labels
    the pure-XOR line is the three negative directions.  That section
    admits 3 candidates; the joint selector measured here admits 4.
    The difference is exactly the pure-XOR line, so it is isolated and
    reported rather than smoothed over.

WHAT IS MEASURED
    R1  the full subgroup lattice of Aut (order 21): every subgroup,
        its order, and whether the group is the Frobenius group
        C_7 : C_3
    R2  for a fixed octonion table, the map p -> L(p) sending each
        point to the line among the orbits of Stab_Aut(p); whether it
        is a bijection onto the 7 lines and whether p lies on L(p)
    R3  the branch table: all 16 octonion orientations, the line each
        selects with e_7 marked, and the SC type of that line
    R4  the trichotomy of the 7 lines in SC labels

REGISTERED PREDICTIONS (falsification arm; FAIL reported plainly)
    P1  Aut has exactly 1 subgroup of order 1, 7 of order 3, 1 of
        order 7, 1 of order 21, and no others (Frobenius C_7 : C_3)
    P2  p -> L(p) is a bijection from the 7 points onto the 7 lines,
        and p is NOT on L(p)
    P3  exactly 4 of the 16 orientations select the pure-XOR line, and
        for exactly those 4 the two non-singlet orbits are the three
        positive SC directions and the three negative SC directions
    P4  the 7 lines split as 3 hub + 3 (two-positive-one-negative) +
        1 (all-negative)
"""

import sys
import itertools

sys.stdout.reconfigure(encoding='utf-8')

LINES = [(1, 2, 3), (1, 4, 5), (2, 4, 6), (2, 5, 7),
         (1, 6, 7), (3, 4, 7), (3, 5, 6)]
LINESET = set(tuple(sorted(L)) for L in LINES)
SC = {1: "x+", 2: "y+", 3: "z-", 4: "z+", 5: "y-", 6: "x-", 7: "v0"}
POS = {1, 2, 4}          # x+, y+, z+
NEG = {3, 5, 6}          # z-, y-, x-
BASIS = {1, 2, 4}
MARK = 7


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


def vmb(tab, a, b):
    v = [0] * 8
    s, c = tab[(a, b)]
    v[c] = s
    return v


def mvb(tab, v, c):
    out = [0] * 8
    for k in range(8):
        if v[k]:
            s, t = tab[(k, c)]
            out[t] += v[k] * s
    return out


def bmv(tab, a, v):
    out = [0] * 8
    for k in range(8):
        if v[k]:
            s, t = tab[(a, k)]
            out[t] += v[k] * s
    return out


def alt(tab, a, b, c):
    return [l - r for l, r in
            zip(mvb(tab, vmb(tab, a, b), c), bmv(tab, a, vmb(tab, b, c)))]


def is_alternative(tab):
    for a in range(8):
        for b in range(8):
            for c in range(8):
                A = alt(tab, a, b, c)
                if any(x + y for x, y in zip(A, alt(tab, b, a, c))):
                    return False
                if any(x + y for x, y in zip(A, alt(tab, a, c, b))):
                    return False
    return True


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


def key(p):
    return tuple(p[v] for v in range(1, 8))


def compose(p, q):
    return {v: p[q[v]] for v in range(8)}


def orbits(grp, pts=range(1, 8)):
    seen, out = set(), []
    for v in pts:
        if v in seen:
            continue
        o = tuple(sorted({p[v] for p in grp}))
        out.append(o)
        seen |= set(o)
    return out


def generated(elts):
    """closure of a set of permutations under composition"""
    cur = {key(e): e for e in elts}
    ident = {v: v for v in range(8)}
    cur[key(ident)] = ident
    changed = True
    while changed:
        changed = False
        vals = list(cur.values())
        for a in vals:
            for b in vals:
                c = compose(a, b)
                if key(c) not in cur:
                    cur[key(c)] = c
                    changed = True
    return cur


def all_subgroups(grp):
    """enumerate every subgroup of a small group by closing subsets"""
    found = {}
    for r in range(0, 3):
        for combo in itertools.combinations(grp, r):
            H = generated(list(combo))
            found[frozenset(H.keys())] = list(H.values())
    # close again with one more generator until stable
    changed = True
    while changed:
        changed = False
        for kfs in list(found.keys()):
            for g in grp:
                H = generated(list(found[kfs]) + [g])
                fs = frozenset(H.keys())
                if fs not in found:
                    found[fs] = list(H.values())
                    changed = True
    return found


def line_orbit(grp_stab, p):
    """among the orbits of the stabiliser of p, which one is a Fano line"""
    obs = orbits(grp_stab)
    hits = [o for o in obs if len(o) == 3 and tuple(sorted(o)) in LINESET]
    return hits


def sc_type(L):
    s = set(L)
    if MARK in s:
        return "hub (SC axis)"
    npos = len(s & POS)
    nneg = len(s & NEG)
    if npos == 2 and nneg == 1:
        return "basis line (2 pos + 1 neg)"
    if npos == 0 and nneg == 3:
        return "pure-XOR line (all negative)"
    return "other pos=%d neg=%d" % (npos, nneg)


def main():
    print("=" * 76)
    print("branch_law_and_subgroup_lattice.py")
    print("=" * 76)

    ALT = [f for f in itertools.product((0, 1), repeat=7)
           if is_alternative(table_from_orientation(f))]

    # ---------------------------------------------------------- P4
    print("")
    print("[R4] trichotomy of the 7 lines in SC labels")
    counts = {}
    for L in LINES:
        t = sc_type(L)
        counts[t] = counts.get(t, 0) + 1
        print("     %-12s {%-14s}  %s"
              % (str(L), ", ".join(SC[v] for v in L), t))
    print("     counts : %s" % counts)
    print("     three positive directions {x+,y+,z+} = %s collinear? %s"
          % (str(tuple(sorted(POS))), tuple(sorted(POS)) in LINESET))
    p4 = (counts.get("hub (SC axis)") == 3
          and counts.get("basis line (2 pos + 1 neg)") == 3
          and counts.get("pure-XOR line (all negative)") == 1)
    print("     P4 : %s" % ("PASS" if p4 else "FAIL"))

    # ---------------------------------------------------------- P1
    print("")
    print("[R1] subgroup lattice of Aut for a genuine octonion table")
    CD = (0, 0, 0, 0, 1, 0, 1)
    A = perm_aut(table_from_orientation(CD))
    print("     using CD orientation flips=%s, |Aut| = %d" % (str(CD), len(A)))
    subs = all_subgroups(A)
    byorder = {}
    for fs, H in subs.items():
        byorder.setdefault(len(H), []).append(fs)
    for o in sorted(byorder):
        print("       subgroups of order %-3d : %d" % (o, len(byorder[o])))
    # Frobenius check: order 7 normal, order 3 self-normalising, no fixed
    # point for nonidentity elements outside the 7
    n7 = len(byorder.get(7, []))
    n3 = len(byorder.get(3, []))
    frob = (sorted(byorder.keys()) == [1, 3, 7, 21]
            and n7 == 1 and n3 == 7
            and len(byorder[1]) == 1 and len(byorder[21]) == 1)
    print("     P1 (1 / 7x order3 / 1x order7 / 1, i.e. C_7 : C_3) : %s"
          % ("PASS" if frob else "FAIL"))
    print("     the 7 order-3 subgroups are the 7 point stabilisers :")
    st = {}
    for v in range(1, 8):
        H = [p for p in A if p[v] == v]
        st[v] = frozenset(key(p) for p in H)
        print("       Stab(e%d) order %d" % (v, len(H)))
    print("     all 7 distinct : %s" % (len(set(st.values())) == 7))
    print("     they exhaust the order-3 subgroups : %s"
          % (set(st.values()) == set(byorder.get(3, []))))

    # ---------------------------------------------------------- P2
    print("")
    print("[R2] the map p -> L(p) for the CD table")
    print("     %-4s %-8s %-26s %-14s %s"
          % ("p", "SC", "orbits of Stab(p)", "L(p)", "p on L(p)?"))
    img, ok2 = [], True
    for v in range(1, 8):
        H = [p for p in A if p[v] == v]
        obs = orbits(H)
        hits = line_orbit(H, v)
        Lp = hits[0] if len(hits) == 1 else None
        if Lp is None:
            ok2 = False
        else:
            img.append(tuple(sorted(Lp)))
        print("     e%-3d %-8s %-26s %-14s %s"
              % (v, SC[v], str(obs), str(Lp),
                 (v in Lp) if Lp else "n/a"))
    bij = (len(set(img)) == 7 and set(img) == LINESET)
    nofix = all(v not in img[v - 1] for v in range(1, 8)) if bij else False
    print("     bijection onto the 7 lines : %s" % bij)
    print("     p never on L(p)            : %s" % nofix)
    print("     P2 : %s" % ("PASS" if (ok2 and bij and nofix) else "FAIL"))

    # ---------------------------------------------------------- P3
    print("")
    print("[R3] branch table -- all 16 octonion orientations, e_7 marked")
    print("     %-22s %-12s %-12s %s"
          % ("flips", "L_inf", "other orbit", "SC type of L_inf"))
    fam = {}
    purexor_cases = []
    for f in ALT:
        A2 = perm_aut(table_from_orientation(f))
        H = [p for p in A2 if p[MARK] == MARK]
        obs = [o for o in orbits(H) if len(o) == 3]
        hits = [o for o in obs if tuple(sorted(o)) in LINESET]
        other = [o for o in obs if tuple(sorted(o)) not in LINESET]
        L = hits[0] if len(hits) == 1 else None
        oth = other[0] if len(other) == 1 else None
        t = sc_type(L) if L else "??"
        fam.setdefault(L, []).append(f)
        print("     %-22s %-12s %-12s %s"
              % (str(f), str(L), str(oth), t))
        if L and set(L) == NEG:
            purexor_cases.append((f, L, oth))
    print("")
    print("     class sizes :")
    for L in sorted(fam):
        print("       %-12s %s  count %d"
              % (str(L), sc_type(L), len(fam[L])))
    print("")
    print("     orientations selecting the pure-XOR (all-negative) line : %d"
          % len(purexor_cases))
    allsplit = all(set(o) == POS for _, _, o in purexor_cases)
    for f, L, o in purexor_cases:
        print("       flips=%s  L_inf={%s}  other={%s}"
              % (str(f), ", ".join(SC[v] for v in L),
                 ", ".join(SC[v] for v in o)))
    print("     for those, the other orbit is exactly {x+,y+,z+} : %s"
          % allsplit)
    p3 = (len(purexor_cases) == 4 and allsplit)
    print("     P3 : %s" % ("PASS" if p3 else "FAIL"))

    # ---------------------------------------------------- doc branches
    print("")
    print("[R5] the document's own repair coset: weight -> resulting L_inf")
    DOC = tuple([0] * 7)
    rows = []
    for f in ALT:
        d = tuple(i for i in range(7) if f[i] != DOC[i])
        A2 = perm_aut(table_from_orientation(f))
        H = [p for p in A2 if p[MARK] == MARK]
        obs = [o for o in orbits(H) if len(o) == 3]
        hits = [o for o in obs if tuple(sorted(o)) in LINESET]
        rows.append((len(d), d, f, hits[0] if hits else None))
    rows.sort()
    print("     %-6s %-18s %-22s %-12s %s"
          % ("|rep|", "lines reversed", "flips", "L_inf", "SC type"))
    for w, d, f, L in rows:
        print("     %-6d %-18s %-22s %-12s %s"
              % (w, str([LINES[i] for i in d]) if w <= 2 else str(d),
                 str(f), str(L), sc_type(L) if L else "?"))

    print("")
    print("=" * 76)


if __name__ == "__main__":
    main()
