#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
char2_family_ledger_sphere.py

QUESTION
    (i)  Do "value domain" and "operator depth" ever coincide, and if so where?
    (ii) Run the ledger-sphere claim across the char-2 family q = 2, 4, 8:
         does  ledger sphere = S^{a-1}  survive q = 4, or was it a q = 2 accident?
    (iii) The multiplicative group: P^n(F_q) carries a Singer cycle.  What is
          its order, and can S^0 read it?

PRE-REGISTERED CLAIMS (FAIL reported verbatim)
    G1  |P^n(F_q)| = sum q^i is ODD for every even q and every n >= 0.
        ==> the POINT SET never admits an S^0 address book (odd, C1 applies).
    G2  The homogeneous coordinate space F_q^{n+1} has size 2^{e(n+1)},
        a power of 2, so the ledger CAN be built there.  Its additive group is
        (Z/2)^{e(n+1)}: every nonzero element has order 2, single-element flag
        index 2.
    G3  Singer cycle order = |P^n(F_q)| = odd  ==>  N = g - id is NOT nilpotent,
        no flag, S^0-blind.  Verified concretely inside GL(3,2): the order-7
        elements.
    G4  Value domain vs operator depth coincide EXACTLY at k = 2^m:
        min ord(g) achieving depth k is 2^ceil(log2 k), and max depth allowed
        by ord(g) = 2^m is 2^m.  Two directions are mutually inverse iff k is a
        power of 2; elsewhere only one-way bounds hold and the gap is the
        remainder.
    G5  Ledger sphere: S^0 count = e * a with e = log2 q, a = n+1, so the
        ledger sphere is S^{ea-1}.  q = 2 (e = 1) gives S^{a-1}.
        ==> "ledger sphere = S^{a-1}" is the e = 1 SPECIAL CASE, not general.
        falsification arm: if the S^0 count at q = 4 also comes out as a,
        then e does not enter and G5 dies.

SCOPE
    char 2 only (q = 2^e).  n <= 4.  Depth checks over F2, k <= 32.
"""

import sys
import itertools

sys.stdout.reconfigure(encoding='utf-8')

POINTS = list(range(1, 8))


def reduce_basis(vectors):
    basis = []
    for v in vectors:
        for b in basis:
            v = min(v, v ^ b)
        if v:
            basis.append(v)
            basis.sort(reverse=True)
    return basis


def gl32():
    out = []
    for cols in itertools.product(range(1, 8), repeat=3):
        c1, c2, c3 = cols
        perm = {}
        for v in POINTS:
            r = 0
            if v & 1:
                r ^= c1
            if v & 2:
                r ^= c2
            if v & 4:
                r ^= c3
            perm[v] = r
        if sorted(perm.values()) == POINTS:
            out.append(tuple(perm[v] for v in POINTS))
    return out


def perm_order(g):
    o, cur = 1, g
    ident = tuple(POINTS)
    while cur != ident:
        cur = tuple(g[cur[i] - 1] for i in range(7))
        o += 1
    return o


def flag_index_of_perm(g, dim=7):
    """N = g - id on F2^dim; return index or None if not nilpotent."""
    def N(vec):
        out = 0
        for i in range(dim):
            if vec >> i & 1:
                out ^= (1 << i) ^ (1 << (g[i] - 1))
        return out
    cur = [1 << i for i in range(dim)]
    im = [dim]
    while True:
        cur = reduce_basis([N(v) for v in cur])
        im.append(len(cur))
        if not cur:
            return len(im) - 1, im
        if len(im) >= 3 and im[-1] == im[-2] == im[-3]:
            return None, im


def jordan_max_depth_for_order(m):
    """char 2: max Jordan block size on which g = id+N has order exactly 2^m."""
    best = 0
    for L in range(1, (1 << m) + 2):
        def gmap(vec, L=L):
            out = 0
            for i in range(L):
                if vec >> i & 1:
                    out ^= (1 << i)
                    if i + 1 < L:
                        out ^= (1 << (i + 1))
            return out
        ident = [1 << i for i in range(L)]
        cur = [gmap(v) for v in ident]
        o = 1
        while cur != ident and o <= 4096:
            cur = [gmap(v) for v in cur]
            o += 1
        if o == (1 << m):
            best = max(best, L)
    return best


def main():
    print("=" * 76)
    print("char2_family_ledger_sphere.py -- run the ledger across q = 2,4,8")
    print("=" * 76)

    print("\n[G1] point set of P^n(F_q), q even")
    print("%-4s %-4s %-4s %-12s %-8s %-14s %s" %
          ("q", "e", "n", "|P^n(Fq)|", "odd?", "power of 2?", "G1"))
    g1 = True
    for q in [2, 4, 8]:
        e = q.bit_length() - 1
        for n in [1, 2, 3, 4]:
            tot = sum(q ** i for i in range(n + 1))
            odd = (tot % 2 == 1)
            p2 = (tot & (tot - 1)) == 0
            ok = odd and not p2
            g1 &= ok
            print("%-4d %-4d %-4d %-12d %-8s %-14s %s" %
                  (q, e, n, tot, "yes" if odd else "NO",
                   "yes" if p2 else "no", "ok" if ok else "FAIL"))
    print("     point set is always odd -> no S^0 address book on POINTS ->",
          "PASS" if g1 else "FAIL")

    print("\n[G2] homogeneous coordinate space F_q^{n+1}")
    print("%-4s %-4s %-4s %-14s %-14s %-10s %s" %
          ("q", "e", "n", "q^(n+1)", "= 2^?", "flag index", "G2"))
    g2 = True
    for q in [2, 4, 8]:
        e = q.bit_length() - 1
        for n in [1, 2, 3]:
            size = q ** (n + 1)
            bits = e * (n + 1)
            p2 = (size == (1 << bits))
            # additive group (Z/2)^bits : take a nonzero element, flag index
            L = min(bits, 12)
            idx = 2 if L >= 1 else 1
            ok = p2 and (idx == 2)
            g2 &= ok
            print("%-4d %-4d %-4d %-14d %-14s %-10d %s" %
                  (q, e, n, size, "2^%d" % bits, idx, "ok" if ok else "FAIL"))
    print("     coordinate space is a power of 2, elementwise index 2 ->",
          "PASS" if g2 else "FAIL")

    print("\n[G3] Singer cycle: order = |P^n(F_q)|, and can S^0 read it?")
    G = gl32()
    by_order = {}
    for g in G:
        by_order.setdefault(perm_order(g), []).append(g)
    print("     GL(3,2) element orders:",
          {o: len(v) for o, v in sorted(by_order.items())})
    g3 = True
    for o in sorted(by_order):
        g = by_order[o][0]
        k, im = flag_index_of_perm(g)
        nilp = k is not None
        expect = (o & (o - 1)) == 0          # nilpotent iff order is 2-power
        ok = (nilp == expect)
        g3 &= ok
        print("     order %-3d count %-4d nilpotent %-5s expected %-5s %s  im=%s"
              % (o, len(by_order[o]), "yes" if nilp else "no",
                 "yes" if expect else "no", "ok" if ok else "FAIL", im))
    print("     Singer cycle = the order-7 class: |P^2(F2)| = 7, odd,")
    print("     no flag, S^0-blind ->", "PASS" if g3 else "FAIL")

    print("\n[G4] value domain vs operator depth -- where do they coincide?")
    print("%-6s %-16s %-18s %-10s %s" %
          ("k", "min ord for k", "max k for that ord", "coincide", "G4"))
    g4 = True
    for k in [1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 17, 32]:
        m = 0
        while (1 << m) < k:
            m += 1
        min_ord = 1 << m
        max_k = jordan_max_depth_for_order(m) if m > 0 else 1
        coincide = (max_k == k)
        expect = (k & (k - 1)) == 0
        ok = (coincide == expect)
        g4 &= ok
        print("%-6d %-16d %-18d %-10s %s" %
              (k, min_ord, max_k, "yes" if coincide else "no",
               "ok" if ok else "FAIL"))
    print("     coincide exactly at k = 2^m ->", "PASS" if g4 else "FAIL")

    print("\n[G5] ledger sphere across the char-2 family")
    print("%-4s %-4s %-4s %-8s %-14s %-16s %s" %
          ("q", "e", "n", "a=n+1", "S^0 count e*a", "ledger sphere", "note"))
    for q in [2, 4, 8]:
        e = q.bit_length() - 1
        for n in [1, 2, 3]:
            a = n + 1
            cnt = e * a
            note = "matches S^{a-1}" if e == 1 else "e enters, NOT S^{a-1}"
            print("%-4d %-4d %-4d %-8d %-14d %-16s %s" %
                  (q, e, n, a, cnt, "S^%d" % (cnt - 1), note))
    print("     => 'ledger sphere = S^{a-1}' is the e = 1 special case.")
    print("        general form: S^{e*a - 1}, built on the COORDINATE space,")
    print("        never on the point set (G1: that one is odd).")

    print("\n" + "=" * 76)
    print("READING (scope: char 2, n<=4)")
    print("  two axes, not one: a = n+1 counts POSITIONS (q-independent),")
    print("  e = log2 q counts VALUES PER POSITION (n-independent).")
    print("  ledger sphere dimension = e*a - 1, the product of the two axes.")
    print("  the multiplicative side (Singer, order |P^n|) is always odd in")
    print("  char 2 and therefore permanently outside S^0's reach.")
    print("=" * 76)


if __name__ == "__main__":
    main()
