#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fano_ledger_units.py

QUESTION
    Section 1b.21 / 1b.27 record: on F2^7 under GL(3,F2), Hamming weight is an
    INCOMPLETE invariant -- w=3 and w=4 each split, 1 bit apiece.  What is that
    bit?  And is the Fano "7 = 4+3" ledger the same ledger as the Gorenstein
    parameter a = N - d?

PRE-REGISTERED CLAIMS (FAIL reported verbatim)
    F1  GL(3,2)-orbit size spectrum on F2^7 is {1,1,7,7,7,7,21,21,28,28}
        (independent recomputation of the value quoted in 1b.27), and the two
        splits sit exactly at w=3 (35 = 7+28) and w=4 (35 = 7+28).
    F2  The 4-dimensional invariant subspace (Hamming[7,4,3]) equals EXACTLY
        the union of the four SMALL orbits: {0} + (w=3, size 7) +
        (w=4, size 7) + {all-ones}.  1+7+7+1 = 16 = 2^4.
        ==> the missing bit at w=3 is "is this triple a Fano LINE";
            the missing bit at w=4 is "is this quadruple a line COMPLEMENT".
        falsification arm: if the code is not exactly that union, the reading
        dies and the bit is something else.
    F3  Two different partitions of 7, two different ledgers:
          cell ledger      7 = 1 + 2 + 4      -> 3 parts (powers of 2)
          hyperplane ledger 7 = 4 + 3         -> 2 parts (affine + P^1)
        and a = N - d for the polynomial ring in N=3 variables (d=0) is 3,
        matching the CELL count, not the hyperplane split.
        Checked over P^n(F_q) for several n,q.

SCOPE
    F2 coefficients, Fano plane. F3 is arithmetic over several (n,q).
"""

import sys
import itertools

sys.stdout.reconfigure(encoding='utf-8')

POINTS = list(range(1, 8))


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


G = gl32()


def act(g, mask):
    out = 0
    for v in POINTS:
        if mask >> (v - 1) & 1:
            out |= 1 << (g[v - 1] - 1)
    return out


def orbits_on_f2_7():
    seen, orbs = set(), []
    for m in range(128):
        if m in seen:
            continue
        o = frozenset(act(g, m) for g in G)
        orbs.append(o)
        seen |= o
    return orbs


def span(vectors):
    basis = []
    for v in vectors:
        for b in basis:
            v = min(v, v ^ b)
        if v:
            basis.append(v)
            basis.sort(reverse=True)
    sp = {0}
    for b in basis:
        sp |= {s ^ b for s in sp}
    return frozenset(sp), len(basis)


def main():
    print("=" * 74)
    print("fano_ledger_units.py -- what is the incomplete bit, and whose ledger")
    print("=" * 74)

    orbs = orbits_on_f2_7()
    sizes = sorted(len(o) for o in orbs)
    print("\n[F1] |GL(3,2)| =", len(G))
    print("     orbit size spectrum:", sizes)
    ok = (sizes == [1, 1, 7, 7, 7, 7, 21, 21, 28, 28])
    print("     matches 1b.27 quoted spectrum ->", "PASS" if ok else "FAIL")

    print("\n     by weight:")
    byw = {}
    for o in orbs:
        w = bin(next(iter(o))).count('1')
        byw.setdefault(w, []).append(len(o))
    split_ok = True
    for w in sorted(byw):
        parts = sorted(byw[w])
        tot = sum(parts)
        note = ""
        if len(parts) > 1:
            note = "  <-- SPLIT (%d bit)" % (len(parts) - 1)
        print("       w=%d  total %-3d  orbits %s%s" % (w, tot, parts, note))
    splits = {w for w in byw if len(byw[w]) > 1}
    split_ok = (splits == {3, 4})
    print("     splits occur exactly at w=3 and w=4 ->",
          "PASS" if split_ok else "FAIL got %s" % sorted(splits))

    # locate the 4-dim invariant subspace
    subs = {}
    for m in range(1, 128):
        sp, d = span([act(g, m) for g in G])
        subs.setdefault(d, set()).update([sp])
    code = None
    for sp in subs.get(4, []):
        code = sp
    print("\n[F2] 4-dimensional invariant subspace found:", code is not None)
    if code is None:
        print("     FAIL: no dim-4 invariant subspace, F2 dies")
        return
    print("     |code| =", len(code))
    small = set()
    for o in orbs:
        if len(o) in (1, 7):
            w = bin(next(iter(o))).count('1')
            if w in (0, 3, 4, 7):
                small |= set(o)
    print("     union of the four small orbits (w=0,3,4,7, sizes 1,7,7,1):",
          len(small))
    okF2 = (set(code) == small)
    print("     code == that union ->", "PASS" if okF2 else "FAIL")
    if okF2:
        w3 = sorted(v for v in code if bin(v).count('1') == 3)
        print("     the seven w=3 codewords, as point sets:")
        for v in w3:
            print("        ", sorted(p for p in POINTS if v >> (p - 1) & 1))
        lines = [(1, 2, 3), (1, 4, 5), (2, 4, 6), (2, 5, 7),
                 (1, 6, 7), (3, 4, 7), (3, 5, 6)]
        as_sets = sorted(tuple(sorted(p for p in POINTS if v >> (p - 1) & 1))
                         for v in w3)
        okL = (as_sets == sorted(tuple(sorted(t)) for t in lines))
        print("     these are exactly the 7 Fano lines ->",
              "PASS" if okL else "FAIL")

    print("\n[F3] two partitions of 7, two ledgers")
    print("%-6s %-4s %-10s %-22s %-16s %s" %
          ("n", "q", "|P^n(Fq)|", "cell ledger (n+1 parts)",
           "hyperplane (2)", "a = n+1"))
    for (n, q) in [(1, 2), (2, 2), (3, 2), (2, 3), (2, 4), (4, 2)]:
        cells = [q ** i for i in range(n + 1)]
        tot = sum(cells)
        aff = q ** n
        hyp = tot - aff
        print("%-6d %-4d %-10d %-22s %-16s %d" %
              (n, q, tot, "+".join(map(str, cells)),
               "%d+%d" % (aff, hyp), n + 1))
    print("\n     cell count = n+1 = a (polynomial ring, N=n+1 vars, d=0)")
    print("     hyperplane split always has 2 parts, independent of n")
    print("     => same object, two ledgers, different part counts:")
    print("        a counts CELLS; 7=4+3 counts POINTS on either side of a line")

    print("\n[LEDGER UNIT] 1b.27: (S^0)^{*j} = S^{j-1}")
    print("%-6s %-10s %-14s %s" % ("n", "a = n+1", "j = a", "ledger sphere"))
    for n in range(1, 5):
        print("%-6d %-10d %-14d S^%d" % (n, n + 1, n + 1, n))
    print("     => for P^2 the ledger sphere is S^2, i.e. three S^0 joined.")
    print("     NOT WELDED: this is a dimension match (a = n+1 = cells),")
    print("     no map has been constructed between the two sides.")

    print("\n" + "=" * 74)


if __name__ == "__main__":
    main()
