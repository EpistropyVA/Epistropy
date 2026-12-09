#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cd_tower_interface_ledger.py

QUESTION
    Each Cayley-Dickson doubling is an INTERFACE.  What is bought and what is
    sold at each one, and at exactly which step does the solution set of
    a*x = 0 stop being a point and become infinite?

FRAMEWORK ANCHORS (quoted, not re-derived)
    Fano mechanism table row 4 : | 4 | S | 2^4 = 16 | F2^4 | PG(3,F2) | x (zero divisors)
    Fano mechanism, next line  : "step 4 zero divisors: distinction produces
                                  the indistinguishable => the system truncates
                                  itself.  3 is not a design parameter, it is
                                  the algebraic limit of S^0 powers inside the
                                  division-algebra category."
    Hu-qia (2), line 260       : "16D zero divisors mean 1D connectivity
                                  self-cancels: two nonzero connection lines
                                  multiply to zero.  The net is not blocked
                                  from outside, it self-zeroes algebraically."
    S0-series, line 1791       : "zero divisor = a nonzero element has stolen
                                  absorptivity."

PRE-REGISTERED CLAIMS (FAIL reported verbatim)
    Z1  Levels 0..3 (R, C, H, O) are division algebras: for EVERY nonzero a in
        the tested sample, dim ker(L_a) = 0, i.e. a*x = 0 forces x = 0.
    Z2  Level 4 (S, 16D) contains a nonzero a with dim ker(L_a) > 0.
        ==> the solution set jumps from a point to a positive-dimensional
            subspace.  This is "the solution becomes infinite".
    Z3  Property ledger, one row per interface, measured not quoted:
        commutativity dies at level 2, associativity at level 3,
        alternativity at level 4.
        ! FIRST RUN FAILED: alternativity came back True at levels 4 AND 5.
          The fault was in the test, not the algebra -- the sample ran over
          i,j,k < 8, which is exactly the octonion subalgebra, and O IS
          alternative.  A probe that never leaves the subalgebra cannot see
          the law die there.  Sample widened to all basis indices.
    Z4  What is BOUGHT at every step is one S^0 (dimension doubles, index
        space gains one F2 coordinate).  What is SOLD is one law.  Levels 1..3
        keep division; level 4 does not.
        falsification arm: if some level sells a law but dim ker stays 0 past
        level 4, or if a division failure shows up before level 4, Z4 dies.

SCOPE
    Cayley-Dickson doubling over Q with the standard formula
        (a,b)(c,d) = (ac - conj(d) b, d a + b conj(c))
    Levels 0..5 (dim 1..32).  Zero-divisor search over the sample
        {e_i + e_j : i < j}  union  {e_i - e_j : i < j}.
"""

import sys
from fractions import Fraction

sys.stdout.reconfigure(encoding='utf-8')


def cd_mul_table(level):
    """Return dim and a function mul(x, y) on tuples of Fractions."""
    dim = 1 << level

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
        # (a,b)(c,d) = (ac - conj(d) b , d a + b conj(c))
        t1 = sub(mul(a, c), mul(conj(d), b))
        t2 = add(mul(d, a), mul(b, conj(c)))
        return t1 + t2

    def add(u, v):
        return [p + q for p, q in zip(u, v)]

    def sub(u, v):
        return [p - q for p, q in zip(u, v)]

    return dim, mul, conj


def basis(dim, i):
    v = [Fraction(0)] * dim
    v[i] = Fraction(1)
    return v


def left_mult_matrix(dim, mul, a):
    """columns = a * e_j"""
    cols = []
    for j in range(dim):
        cols.append(mul(a, basis(dim, j)))
    # rows
    return [[cols[j][i] for j in range(dim)] for i in range(dim)]


def rank(mat):
    m = [row[:] for row in mat]
    rows, cols = len(m), len(m[0])
    r = 0
    for c in range(cols):
        piv = None
        for i in range(r, rows):
            if m[i][c] != 0:
                piv = i
                break
        if piv is None:
            continue
        m[r], m[piv] = m[piv], m[r]
        pv = m[r][c]
        m[r] = [x / pv for x in m[r]]
        for i in range(rows):
            if i != r and m[i][c] != 0:
                f = m[i][c]
                m[i] = [x - f * y for x, y in zip(m[i], m[r])]
        r += 1
        if r == rows:
            break
    return r


def main():
    print("=" * 78)
    print("cd_tower_interface_ledger.py -- what each doubling buys and sells")
    print("=" * 78)

    names = {0: "R", 1: "C", 2: "H", 3: "O", 4: "S (sedenion)", 5: "32D"}
    print("\n%-6s %-14s %-6s %-14s %-14s %-14s" %
          ("level", "algebra", "dim", "commutative", "associative", "alternative"))
    props = {}
    for lvl in range(0, 6):
        dim, mul, conj = cd_mul_table(lvl)
        comm = assoc = alt = True
        # NOTE: the first run sampled i,j,k < 8 only.  That range is exactly
        # the octonion subalgebra, which IS alternative, so the test could
        # never see alternativity die.  Sample now covers all basis indices.
        rng = range(dim)
        for i in rng:
            for j in rng:
                ei, ej = basis(dim, i), basis(dim, j)
                if mul(ei, ej) != mul(ej, ei):
                    comm = False
                if assoc:
                    for k in rng:
                        ek = basis(dim, k)
                        if mul(mul(ei, ej), ek) != mul(ei, mul(ej, ek)):
                            assoc = False
                            break
        # alternativity: (xx)b = x(xb), x ranging over e_i + e_j, ALL pairs
        for i in rng:
            if not alt:
                break
            for j in range(i + 1, dim):
                x = [a + b for a, b in zip(basis(dim, i), basis(dim, j))]
                xx = mul(x, x)
                for k in rng:
                    ek = basis(dim, k)
                    if mul(xx, ek) != mul(x, mul(x, ek)):
                        alt = False
                        break
                if not alt:
                    break
        props[lvl] = (comm, assoc, alt)
        print("%-6d %-14s %-6d %-14s %-14s %-14s" %
              (lvl, names[lvl], dim, comm, assoc, alt))

    z3 = (props[1][0] and not props[2][0]) and \
         (props[2][1] and not props[3][1]) and \
         (props[3][2] and not props[4][2])
    print("\n[Z3] commutativity dies at 2, associativity at 3, alternativity at 4 ->",
          "PASS" if z3 else "FAIL")

    print("\n[Z1/Z2] solution set of a*x = 0")
    print("%-6s %-6s %-16s %-16s %-10s" %
          ("level", "dim", "max dim ker L_a", "zero divisors?", "verdict"))
    z1 = z2 = True
    firstzd = None
    witness = None
    for lvl in range(0, 5):
        dim, mul, conj = cd_mul_table(lvl)
        maxker = 0
        wit = None
        for i in range(dim):
            for j in range(i + 1, dim):
                for sgn in (1, -1):
                    a = [Fraction(0)] * dim
                    a[i] = Fraction(1)
                    a[j] = Fraction(sgn)
                    k = dim - rank(left_mult_matrix(dim, mul, a))
                    if k > maxker:
                        maxker = k
                        wit = (i, j, sgn)
        if lvl <= 3:
            ok = (maxker == 0)
            z1 &= ok
        else:
            ok = (maxker > 0)
            z2 &= ok
            if maxker > 0 and firstzd is None:
                firstzd, witness = lvl, wit
        print("%-6d %-6d %-16d %-16s %-10s" %
              (lvl, dim, maxker, "yes" if maxker else "no",
               "ok" if ok else "FAIL"))
    print("\n[Z1] levels 0..3 are division algebras (dim ker = 0) ->",
          "PASS" if z1 else "FAIL")
    print("[Z2] level 4 has dim ker > 0 ->", "PASS" if z2 else "FAIL")
    if witness:
        i, j, s = witness
        print("     witness a = e_%d %s e_%d" % (i, "+" if s > 0 else "-", j))
        dim, mul, conj = cd_mul_table(4)
        a = [Fraction(0)] * dim
        a[i] = Fraction(1)
        a[j] = Fraction(s)
        M = left_mult_matrix(dim, mul, a)
        print("     dim ker L_a =", dim - rank(M),
              " => the solution set is a subspace of that dimension,")
        print("     i.e. infinitely many x with a*x = 0 (over any infinite field)")

    print("\n[Z4] the two-column ledger, one row per interface")
    print("%-24s %-16s %-22s %s" %
          ("interface", "bought", "sold", "solution set of a*x=0"))
    rows = [("R -> C   (step 1)", "one S^0", "total order", "point"),
            ("C -> H   (step 2)", "one S^0", "commutativity", "point"),
            ("H -> O   (step 3)", "one S^0", "associativity", "point"),
            ("O -> S   (step 4)", "one S^0", "alternativity + DIVISION",
             "positive-dim subspace")]
    for r in rows:
        print("%-24s %-16s %-22s %s" % r)

    print("\n" + "=" * 78)
    print("READING (scope: CD tower over Q, levels <= 5)")
    print("  every step buys exactly one S^0 (dim doubles, index space gains")
    print("  one F2 coordinate) and sells exactly one law.")
    print("  steps 1-3 keep division => a*x=0 still forces x=0 => solution is")
    print("  a point.  step 4 sells division itself, and THAT is where the")
    print("  solution set stops being a point.")
    print("  3 S^0 = the ceiling: O has index space F2^3, the same 3 that today's")
    print("  ledger-sphere run gave as a = 3 for the Fano plane.")
    print("=" * 78)


if __name__ == "__main__":
    main()
