#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
flag_length_vs_log2n.py

QUESTION
    Is the length of the "address book" (flag / filtration length) equal to
    log2(n)?  And is the address length uniform across one level?

SETUP
    G = product of Z/2^{m_i},  n = |G| = 2^{sum m_i},  so log2(n) = sum m_i
        = total number of S^0 factors, however they are distributed.
    F2[G] = group algebra, I = augmentation ideal (span of g-1).
    Whole-group flag : I > I^2 > ... > I^t = 0,   t = t(G).
    Single-element flag : N = (mult by g) - id,  F^j = im N^j, index = flag len.
    Remainder (doc section 1b.26):
        rem_j = dim ker N^{k-j} - dim im N^j,   k = nilpotency index.
        rem == 0 for all j  <=>  all Jordan blocks equal size  <=> addresses
        of equal length.

PRE-REGISTERED CLAIMS (FAIL reported verbatim)
    Q1  t(G) = 1 + sum_i (2^{m_i} - 1)                      [doc 1b.26 table]
        ! FIRST RUN FAILED on every case, always by exactly -1.  Diagnosis:
          two conventions for "flag length".  (a) smallest t with I^t = 0;
          (b) number of nonzero graded levels, level 0 included.  The doc uses
          (b); the first run measured (a).  b = a + 1.  Q2 passed unchanged in
          that same run, which is what localised the error to the convention
          and not to the formula.  Convention (b) is used below; the failed
          arm is kept here on purpose.
    Q2  graded dims dim I^k/I^{k+1} = coefficients of
        prod_i (1 + x + ... + x^{2^{m_i}-1})                [doc 1b.26]
    Q3  pure series (one factor, m=M):  t = 2^M = n
        pure parallel (M factors, m_i=1): t = M + 1 = log2(n) + 1
        ==> flag length is NOT log2(n); the two extremes with the SAME log2(n)
            differ as 2^M vs M+1.
    Q4  single-element flag length = ord(g), so log2(flag length) = number of
        S^0 in series along that direction.
    Q5  On the free module F2[G] every Jordan block has size ord(g)
        ==> rem == 0 (addresses uniform).
        FALSIFICATION ARM: on F2[G] (+) F2[G/H] with H nontrivial inside <g>,
        blocks are unequal ==> rem != 0 must appear.  If rem stays 0 there,
        the remainder is not measuring block inequality and Q5 is vacuous.

SCOPE
    Abelian 2-groups, |G| <= 32, coefficients F2.
"""

import sys
import itertools
from functools import reduce

sys.stdout.reconfigure(encoding='utf-8')


# ---------- F2 linear algebra on bitmasks ----------

def reduce_basis(vectors):
    basis = []
    for v in vectors:
        for b in basis:
            v = min(v, v ^ b)
        if v:
            basis.append(v)
            basis.sort(reverse=True)
    return basis


def rank(vectors):
    return len(reduce_basis(vectors))


# ---------- group algebra ----------

def group_elements(ms):
    return list(itertools.product(*[range(1 << m) for m in ms]))


def make_mul_table(ms, elems):
    idx = {e: i for i, e in enumerate(elems)}
    n = len(elems)
    tab = [[0] * n for _ in range(n)]
    for i, a in enumerate(elems):
        for j, b in enumerate(elems):
            c = tuple((a[t] + b[t]) % (1 << ms[t]) for t in range(len(ms)))
            tab[i][j] = idx[c]
    return tab


def mul(x, y, tab, n):
    """multiply two F2[G] elements given as bitmasks over group elements"""
    out = 0
    for i in range(n):
        if x >> i & 1:
            row = tab[i]
            for j in range(n):
                if y >> j & 1:
                    out ^= 1 << row[j]
    return out


def order_of(e, ms):
    o = 1
    cur = e
    zero = tuple(0 for _ in ms)
    while cur != zero:
        cur = tuple((cur[t] + e[t]) % (1 << ms[t]) for t in range(len(ms)))
        o += 1
    return o


# ---------- whole-group I-adic filtration ----------

def i_adic(ms):
    elems = group_elements(ms)
    n = len(elems)
    tab = make_mul_table(ms, elems)
    one = 1 << elems.index(tuple(0 for _ in ms))
    gens = [(1 << i) ^ one for i in range(n) if (1 << i) != one]
    cur = reduce_basis(gens)
    dims = [n, len(cur)]
    while cur:
        nxt = reduce_basis([mul(x, g, tab, n) for x in cur for g in gens])
        if len(nxt) == len(cur):
            raise RuntimeError("filtration did not descend")
        cur = nxt
        dims.append(len(cur))
        if len(dims) > 200:
            raise RuntimeError("runaway")
    graded = [dims[k] - dims[k + 1] for k in range(1, len(dims) - 1)]
    graded = [n - dims[1]] + graded          # level 0 = F2 (the trivial part)
    t_zero = len(dims) - 2                   # smallest t with I^t = 0
    t_doc = len(graded)                      # doc convention: count of NONZERO
                                             # graded levels, level 0 included
    return t_doc, graded, dims, t_zero


def hilbert_coeffs(ms):
    poly = [1]
    for m in ms:
        f = [1] * (1 << m)
        new = [0] * (len(poly) + len(f) - 1)
        for i, a in enumerate(poly):
            for j, b in enumerate(f):
                new[i + j] += a * b
        poly = new
    return poly


# ---------- single-element flag and remainder ----------

def jordan_and_remainder(ms, e, extra_quotient=None):
    """N = (mult by e) - id acting on F2[G] (optionally (+) F2[G/H])."""
    elems = group_elements(ms)
    n = len(elems)
    idx = {x: i for i, x in enumerate(elems)}

    blocks = [list(range(n))]
    maps = [{i: idx[tuple((elems[i][t] + e[t]) % (1 << ms[t])
                          for t in range(len(ms)))] for i in range(n)}]
    off = n
    if extra_quotient is not None:
        # cosets of the subgroup generated by extra_quotient
        H = set()
        cur = tuple(0 for _ in ms)
        while cur not in H:
            H.add(cur)
            cur = tuple((cur[t] + extra_quotient[t]) % (1 << ms[t])
                        for t in range(len(ms)))
        cosets = []
        seen = set()
        for x in elems:
            if x in seen:
                continue
            c = frozenset(tuple((x[t] + h[t]) % (1 << ms[t])
                                for t in range(len(ms))) for h in H)
            cosets.append(c)
            seen |= c
        cidx = {c: off + i for i, c in enumerate(cosets)}
        cof = {}
        for c in cosets:
            img = frozenset(tuple((y[t] + e[t]) % (1 << ms[t])
                                  for t in range(len(ms))) for y in c)
            cof[cidx[c]] = cidx[img]
        blocks.append(list(cof.keys()))
        maps.append(cof)
        off += len(cosets)

    dim = off
    perm = {}
    for m in maps:
        perm.update(m)

    def N(vec):
        out = 0
        for i in range(dim):
            if vec >> i & 1:
                out ^= (1 << perm[i]) ^ (1 << i)
        return out

    basis = [1 << i for i in range(dim)]
    im_dims = [dim]
    cur = basis
    while True:
        cur = reduce_basis([N(v) for v in cur])
        im_dims.append(len(cur))
        if len(cur) == 0:
            break
        if len(im_dims) > 200:
            raise RuntimeError("runaway")
    k = len(im_dims) - 1                      # nilpotency index
    ker_dims = [dim - d for d in im_dims]     # dim ker N^j = dim - dim im N^j
    rem = [ker_dims[k - j] - im_dims[j] for j in range(k + 1)]
    return k, im_dims, rem


# ---------- run ----------

def fmt(ms):
    return " x ".join("Z/%d" % (1 << m) for m in ms)


def main():
    print("=" * 78)
    print("flag_length_vs_log2n.py -- address length vs log2(n)")
    print("=" * 78)

    cases = [(1,), (2,), (1, 1), (3,), (2, 1), (1, 1, 1),
             (4,), (3, 1), (2, 2), (2, 1, 1), (1, 1, 1, 1), (5,)]

    print("\n%-18s %5s %7s %5s %7s %-6s %s" %
          ("G", "n", "log2 n", "t(G)", "1+sum", "Q1", "graded dims"))
    q1_all = q2_all = True
    rows = []
    for ms in cases:
        n = 1 << sum(ms)
        t, graded, _, t0 = i_adic(ms)
        pred = 1 + sum((1 << m) - 1 for m in ms)
        hc = hilbert_coeffs(ms)
        q1 = (t == pred)
        q2 = (graded == hc)
        q1_all &= q1
        q2_all &= q2
        rows.append((ms, n, sum(ms), t, pred, graded, hc, q1, q2))
        print("%-18s %5d %7d %5d %7d %-6s %s" %
              (fmt(ms), n, sum(ms), t, pred, "PASS" if q1 else "FAIL", graded))

    print("\n[Q1] t(G) = 1 + sum(2^m_i - 1) ->", "PASS" if q1_all else "FAIL")
    print("[Q2] graded dims = Hilbert coefficients ->",
          "PASS" if q2_all else "FAIL")
    for ms, n, lg, t, pred, graded, hc, q1, q2 in rows:
        if not q2:
            print("      MISMATCH %s: got %s expected %s" % (fmt(ms), graded, hc))

    print("\n[Q3] same log2(n), two extremes:")
    print("%-8s %-14s %-8s %-14s %-8s" %
          ("log2 n", "series Z/2^M", "t", "parallel (Z/2)^M", "t"))
    q3 = True
    for M in range(1, 6):
        ts, _, _, _ = i_adic((M,))
        tp, _, _, _ = i_adic(tuple([1] * M))
        ok = (ts == (1 << M)) and (tp == M + 1)
        q3 &= ok
        print("%-8d %-14s %-8d %-14s %-8d %s" %
              (M, "Z/%d" % (1 << M), ts, "(Z/2)^%d" % M, tp,
               "PASS" if ok else "FAIL"))
    print("     series t = 2^M = n,  parallel t = M+1 = log2(n)+1 ->",
          "PASS" if q3 else "FAIL")

    print("\n[Q4] single-element flag length = ord(g), on F2[G]:")
    q4 = True
    for ms in [(3,), (2, 1), (1, 1, 1)]:
        elems = group_elements(ms)
        for e in elems:
            o = order_of(e, ms)
            k, im, rem = jordan_and_remainder(ms, e)
            ok = (k == o)
            q4 &= ok
            if e == elems[1] or o == max(order_of(x, ms) for x in elems):
                print("     %-14s g=%-10s ord=%-3d flaglen=%-3d log2(flaglen)=%s %s"
                      % (fmt(ms), str(e), o, k,
                         (len(bin(k)) - 3) if k and (k & (k - 1)) == 0 else "n/a",
                         "PASS" if ok else "FAIL"))
    print("     all elements of the tested groups ->", "PASS" if q4 else "FAIL")

    print("\n[Q5] remainder on the FREE module F2[G] (expect all zero):")
    q5a = True
    for ms in [(2,), (3,), (2, 1)]:
        elems = group_elements(ms)
        for e in elems:
            k, im, rem = jordan_and_remainder(ms, e)
            if any(rem):
                q5a = False
                print("     FAIL %s g=%s rem=%s" % (fmt(ms), e, rem))
    print("     free module rem == 0 ->", "PASS" if q5a else "FAIL")

    print("\n     FALSIFICATION ARM: F2[G] (+) F2[G/H], H = <g^2>, unequal blocks")
    ms = (2,)
    g = (1,)
    h = (2,)          # generates the order-2 subgroup of Z/4
    k, im, rem = jordan_and_remainder(ms, g, extra_quotient=h)
    print("     G=Z/4 g=(1) H=<(2)>: flaglen=%d im dims=%s rem=%s" % (k, im, rem))
    print("     rem != 0 as required ->", "PASS" if any(rem) else "FAIL (Q5 vacuous)")

    print("\n" + "=" * 78)
    print("READING (scope: abelian 2-groups, |G|<=32, F2)")
    print("  log2(n) = total S^0 count  -- invariant under series/parallel split")
    print("  flag length = LEVEL count  -- NOT invariant: 2^M (series) vs M+1")
    print("  => address length is exponential in the S^0 count along one")
    print("     direction, linear in the count across directions.")
    print("  => 'levels have equal n' is FALSE: graded dims are the Hilbert")
    print("     coefficients (e.g. 1,4,6,4,1), equal only in the pure-series case.")
    print("=" * 78)


if __name__ == "__main__":
    main()
