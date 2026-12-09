#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
closure_and_flag_existence.py

QUESTION
    A flag (= an address book) needs N = g - id to be nilpotent with a FINITE
    index k.  Two ways that can fail:
        (a) ord(g) has an odd prime factor   -- semisimple direction
        (b) ord(g) is infinite               -- the axis never closes
    Doc section 1b.26 records (a).  This script measures (b) and asks what
    exactly stops being askable on an open axis.

MODELS
    CLOSED  : F2[Z/n], g = generator.  n = 2^m  <=>  the axis closes after
              m cuts by S^0 (Z > 2Z > 4Z > ... > 2^m Z, each step index 2).
    OPEN    : a length-L window of Z, i.e. F2^L with N = (shift) - id.
              L is a viewing window, NOT a property of the object.

PRE-REGISTERED CLAIMS (FAIL reported verbatim)
    C1  On F2[Z/n], N is nilpotent  <=>  n is a power of 2.
    C2  When n = 2^m, the nilpotency index equals n exactly.
    C3  When n = 2^m * q with q odd > 1, im N^j stabilises at a NONZERO
        subspace; predicted stable dimension = n - 2^m.
        (falsification arm: if it stabilises at 0, N was nilpotent after all
         and C1 dies.)
    C4  RETRACTED, twice failed, and the second failure is the informative one.
        Attempt 1 sent the last basis vector to 0 -- a non-invertible map where
        a group element is required.  Attempt 2 truncated mult-by-(t-1) at the
        top degree, which does the same thing in different clothing.  The
        diagnosis is not "bad model": there is NO finite-dimensional model of an
        open axis carrying a nilpotent N whose index tracks a window.  Any such
        model IS a Jordan block, and a Jordan block already closes -- which is
        exactly C6.  Kept as C4' below in the form that does survive: the
        (t-1)-adic valuation.
        ! FIRST RUN USED A BROKEN MODEL and both C4 and C5 FAILED.  The first
          model sent the last basis vector to 0, i.e. fed a NON-INVERTIBLE map
          where a group element is required; measured im dims were constant
          [L,L,L] (N invertible, zero levels).  That is not "the open axis",
          that is "not an action at all".  The failed arm is kept on purpose:
          it is the reason C6 below got written.
    C5  REPLACED by C6.
    C6  Finite dimension forces closure: if a Z-action on a finite-dimensional
        F2 space has N nilpotent of index L, then g = id + N has FINITE order
        2^ceil(log2 L).  ==> an open axis cannot be read by a finite readout;
        the moment the readout is finite, Z has already collapsed to Z/2^m.

SCOPE
    F2 coefficients, cyclic objects, n <= 48, L <= 24.
"""

import sys

sys.stdout.reconfigure(encoding='utf-8')


def reduce_basis(vectors):
    basis = []
    for v in vectors:
        for b in basis:
            v = min(v, v ^ b)
        if v:
            basis.append(v)
            basis.sort(reverse=True)
    return basis


def flag(dim, perm, cap=4000):
    """N(x) = perm(x) - x on F2^dim; return (index_or_None, im_dims)."""
    def N(vec):
        out = 0
        for i in range(dim):
            if vec >> i & 1:
                j = perm[i]
                out ^= (1 << i)
                if j is not None:
                    out ^= (1 << j)
        return out

    cur = [1 << i for i in range(dim)]
    im = [dim]
    steps = 0
    while True:
        cur = reduce_basis([N(v) for v in cur])
        im.append(len(cur))
        steps += 1
        if len(cur) == 0:
            return steps, im
        if len(im) >= 3 and im[-1] == im[-2] == im[-3]:
            return None, im          # stabilised nonzero -> not nilpotent
        if steps > cap:
            return None, im


def remainder(dim, im, k):
    ker = [dim - d for d in im]
    return [ker[k - j] - im[j] for j in range(k + 1)]


def two_part(n):
    m = 0
    while n % 2 == 0:
        n //= 2
        m += 1
    return m, n            # n = 2^m * q, returns (m, q)


def main():
    print("=" * 78)
    print("closure_and_flag_existence.py -- does the axis close?")
    print("=" * 78)

    print("\n[CLOSED] F2[Z/n], N = g - id")
    print("%-6s %-8s %-10s %-8s %-12s %s" %
          ("n", "2^m*q", "nilpotent", "index", "stable dim", "C1/C2/C3"))
    c1 = c2 = c3 = True
    for n in list(range(2, 21)) + [24, 32, 48]:
        m, q = two_part(n)
        perm = {i: (i + 1) % n for i in range(n)}
        k, im = flag(n, perm)
        nilp = k is not None
        pow2 = (q == 1)
        ok1 = (nilp == pow2)
        c1 &= ok1
        note = "C1 " + ("ok" if ok1 else "FAIL")
        if pow2:
            ok2 = (k == n)
            c2 &= ok2
            note += " | C2 " + ("ok" if ok2 else "FAIL k=%s n=%s" % (k, n))
            stable = 0
        else:
            stable = im[-1]
            ok3 = (stable == n - (1 << m))
            c3 &= ok3
            note += " | C3 " + ("ok" if ok3 else
                                "FAIL got %d expected %d" % (stable, n - (1 << m)))
        print("%-6d %-8s %-10s %-8s %-12s %s" %
              (n, "2^%d*%d" % (m, q), "yes" if nilp else "no",
               str(k), str(stable), note))

    print("\n[C1] nilpotent <=> n is a power of 2 ->", "PASS" if c1 else "FAIL")
    print("[C2] index = n for n = 2^m ->", "PASS" if c2 else "FAIL")
    print("[C3] stable dim = n - 2^m for q > 1 ->", "PASS" if c3 else "FAIL")

    print("\n[C4 RETRACTED] see docstring. Replaced by the valuation measurement:")
    print("  F2[t], v(f) = largest j with (t-1)^j | f  ('which level is f on')")
    print("%-6s %-14s %-14s %s" % ("deg<=D", "max v(f)", "= D ?", "levels present"))
    c4 = True
    for D in [1, 2, 3, 4, 5, 6, 7, 8]:
        vals = set()
        for mask in range(1, 1 << (D + 1)):
            f = mask
            v = 0
            while f:
                # divide by (t-1) in F2[t] == synthetic division at root 1
                deg = f.bit_length() - 1
                if bin(f).count('1') % 2 != 0:
                    break               # f(1) != 0 -> not divisible
                q = 0
                carry = 0
                for i in range(deg, -1, -1):
                    carry ^= (f >> i) & 1
                    if i > 0:
                        q |= carry << (i - 1)
                f = q
                v += 1
            vals.add(v)
        mx = max(vals)
        ok = (mx == D)
        c4 &= ok
        print("%-6d %-14d %-14s %s" % (D, mx, "ok" if ok else "FAIL", sorted(vals)))
    print("\n[C4'] every element HAS a finite level; the maximum level equals")
    print("      the window D and grows without bound ->", "PASS" if c4 else "FAIL")


    print("\n[C6] finite dimension forces closure: g = id + N, N nilpotent")
    print("%-8s %-12s %-12s %s" % ("index L", "ord(g)", "2^ceil(log2 L)", "C6"))
    c6 = True
    for L in [1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 17]:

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
        order = 1
        while cur != ident and order <= 1024:
            cur = [gmap(v) for v in cur]
            order += 1
        exp = 1
        while exp < L:
            exp <<= 1
        ok = (order == exp)
        c6 &= ok
        print("%-8d %-12d %-12d %s" % (L, order, exp, "ok" if ok else "FAIL"))
    print("\n[C6] ord(g) = 2^ceil(log2 L) ->", "PASS" if c6 else "FAIL")

    print("\n[CONTRAST] closed vs open")
    print("  closed Z/16 : index = 16, fixed BY THE OBJECT")
    print("  open window : index = D+1, fixed by the WINDOW -- change D,")
    print("                change the answer, so it is not a property of Z")


    print("\n" + "=" * 78)
    print("READING (scope: F2, cyclic, n<=48, L<=24)")
    print("  m cuts by S^0 along one axis  ->  2^m elements")
    print("     => log2(size) counts CUTS, flag length counts BLOCKS,")
    print("        and blocks = 2^cuts.  That is where the exponential is.")
    print("  no closure => no finite k => the remainder has no definition,")
    print("     while the level of a single element still does.")
    print("     'which level am I on' survives; 'how many levels' does not.")
    print("  d.d = 0 forces k = 2: the shortest closure available.")
    print("=" * 78)


if __name__ == "__main__":
    main()
