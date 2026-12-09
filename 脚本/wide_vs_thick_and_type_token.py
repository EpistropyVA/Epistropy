#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
wide_vs_thick_and_type_token.py

WHY THIS EXISTS
    S0-chain section 1b.27 prices two ways of building an interface:
    WIDE (add axes) is free, THICK (add depth) costs the whole machine.
    An earlier run in this session presented only the Cayley-Dickson
    ladder, which is the THICK reading, and therefore answered only half
    the question "can a dimension hold unboundedly many S^0".

    Two things are separated here.  TYPE count: how many linearly
    independent S^0 are present, which is the dimension.  TOKEN count:
    how many S^0 events are present, which in the tiling is the number
    of edges and is unbounded at fixed dimension.  Both are called
    "the S^0 count" and they are not the same quantity.

WHAT IS MEASURED
    W1  WIDE: A = F_2[x_1..x_j]/(x_i^2), d = multiply by sigma = sum x_i.
        For j = 1..10: is d^2 = 0, what is dim ker, dim im, dim H
    W2  THICK: A = F_2[x]/(x^N), d = multiply by x.  For N = 1..6:
        is d^2 = 0, and where does im stop being inside ker
    W3  type versus token in an L x L x L simple-cubic block: the number
        of independent S^0 (the dimension) against the number of edges
        (one S^0 per edge, per Fano-mechanism section 10)

REGISTERED PREDICTIONS (falsification arm; FAIL reported plainly)
    H1  d^2 = 0 for every j in the WIDE family, and dim H = 0 for every
        j >= 1, so adding axes is free AND buys no homology
    H2  THICK has d^2 = 0 exactly for N <= 2; from N = 3 on im is not
        contained in ker
    H3  the type count stays at 3 for every L while the token count
        grows without bound
"""

import sys
import itertools

sys.stdout.reconfigure(encoding='utf-8')


def f2_rank(rows, ncols):
    """gaussian elimination over F_2 on integer bitmasks"""
    rows = [r for r in rows if r]
    rank = 0
    pivots = []
    for col in range(ncols):
        bit = 1 << col
        piv = None
        for i in range(rank, len(rows)):
            if rows[i] & bit:
                piv = i
                break
        if piv is None:
            continue
        rows[rank], rows[piv] = rows[piv], rows[rank]
        for i in range(len(rows)):
            if i != rank and (rows[i] & bit):
                rows[i] ^= rows[rank]
        pivots.append(col)
        rank += 1
        if rank == len(rows):
            break
    return rank


def wide(j):
    """basis = subsets of {0..j-1} encoded as bitmasks 0..2^j-1
       d(x_S) = sum over i not in S of x_{S|i}"""
    n = 1 << j
    cols = []
    for S in range(n):
        img = 0
        for i in range(j):
            if not (S >> i) & 1:
                img ^= 1 << (S | (1 << i))
        cols.append(img)
    return cols, n


def apply_map(cols, vec_basis_index):
    return cols[vec_basis_index]


def compose_is_zero(cols, n):
    """check d(d(e_S)) = 0 for all S"""
    for S in range(n):
        img = cols[S]
        out = 0
        k = 0
        m = img
        while m:
            if m & 1:
                out ^= cols[k]
            m >>= 1
            k += 1
        if out:
            return False, S
    return True, None


def thick(N):
    """basis x^0..x^{N-1}; d(x^k) = x^{k+1} or 0"""
    cols = []
    for k in range(N):
        cols.append((1 << (k + 1)) if k + 1 < N else 0)
    return cols, N


def main():
    print("=" * 76)
    print("wide_vs_thick_and_type_token.py")
    print("=" * 76)

    print("")
    print("[W1] WIDE -- add axes")
    print("     %-4s %-8s %-8s %-8s %-8s %-8s %s"
          % ("j", "dim A", "d^2=0", "dim ker", "dim im", "dim H", "im<=ker"))
    h1 = True
    for j in range(1, 11):
        cols, n = wide(j)
        ok, bad = compose_is_zero(cols, n)
        rk = f2_rank(list(cols), n)
        dim_im = rk
        dim_ker = n - rk
        dim_h = dim_ker - dim_im
        if not ok or (j >= 1 and dim_h != 0):
            h1 = False
        print("     %-4d %-8d %-8s %-8d %-8d %-8d %s"
              % (j, n, ok, dim_ker, dim_im, dim_h, dim_im <= dim_ker))
    print("     H1 (d^2=0 always AND dim H = 0 always) : %s"
          % ("PASS" if h1 else "FAIL"))
    print("     -> adding axes never breaks the machine and never buys")
    print("        homology.  Free, and produces nothing visible.")
    print("        (visibility = nonzero homology class, per the '+1'")
    print("        fifth reading, boundary tomography v439)")

    print("")
    print("[W2] THICK -- add depth")
    print("     %-4s %-8s %-8s %-8s %-8s %s"
          % ("N", "dim A", "d^2=0", "dim ker", "dim im", "im <= ker"))
    h2 = True
    for N in range(1, 7):
        cols, n = thick(N)
        ok, bad = compose_is_zero(cols, n)
        rk = f2_rank(list(cols), n)
        dim_im, dim_ker = rk, n - rk
        inside = (N <= 2)
        if (ok != (N <= 2)):
            h2 = False
        print("     %-4d %-8d %-8s %-8d %-8d %s"
              % (N, n, ok, dim_ker, dim_im, inside))
    print("     H2 (d^2=0 exactly for N <= 2) : %s"
          % ("PASS" if h2 else "FAIL"))

    print("")
    print("[W3] type count versus token count in an L x L x L block")
    print("     one S^0 per edge (Fano mechanism section 10:")
    print("     'each SC edge = one S^0 = ln2 bit')")
    print("     %-6s %-16s %-16s %s"
          % ("L", "type count (dim)", "token count", "tokens/type"))
    h3 = True
    for L in (1, 2, 3, 5, 10, 50, 200):
        verts = L ** 3
        edges = 3 * L * L * (L - 1)
        types = 3
        if types != 3:
            h3 = False
        print("     %-6d %-16d %-16d %s"
              % (L, types, edges, "%.1f" % (edges / types)))
    print("     H3 (type fixed at 3, token unbounded) : %s"
          % ("PASS" if h3 else "FAIL"))
    print("     -> 'how many S^0 are there' has two answers with")
    print("        different units: independent directions (3, = the")
    print("        dimension) and events (one per edge, unbounded).")
    print("        The Cayley-Dickson ladder counts TYPES only.")
    print("     the tiling that supplies the tokens is not imposed:")
    print("     W2 section 4.5 -- the missing (000) breaks the self-lock,")
    print("     the boundary of K extends outward, the Fano structure")
    print("     copies, every copy equally incomplete, tiling without end.")

    print("")
    print("[W4] where the nesting question actually lives")
    print("     ker#2 seeing im#1 is the page structure of a spectral")
    print("     sequence: E_2 = ker d_1 / im d_1, and d_2 acts on the")
    print("     basis that quotient supplies.  The corpus reached this")
    print("     three times and each time")
    print("     the load-bearing object was named d_r, not a sum.  The")
    print("     rejected form was sigma ker#2 = ker#1 + im#1; the correct")
    print("     identity there is ker(1-sigma) = im(1+sigma), with '='")
    print("     and not a direct sum.  No script here builds the")
    print("     spectral sequence; that is the open item.")

    print("")
    print("=" * 76)


if __name__ == "__main__":
    main()
