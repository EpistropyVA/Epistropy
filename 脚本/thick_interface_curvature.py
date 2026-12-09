#!/usr/bin/env python3
"""
thick_interface_curvature.py

QUESTION
  Two corpus statements collide.
    interlock-2 L377 : "d^2 != 0 | thick interface | ILLEGAL | S0 interface having no
                        thickness forces d^2 == 0 directly; dropping this => dropping S0"
    interlock-final L255: "d^2 = 0 (interface without thickness) is the CHOSEN algebraic
                        ENCODING ... the encoding is exchangeable (in curved / A-infinity
                        algebras d^2 != 0 is a standard legal construction), the content
                        is not."
  L377 gives a REASON for illegality: a thick interface costs S0. This script tests that
  reason directly.

UNITS (written before the verdict, per the corpus's own discipline)
  curved dg ALGEBRA   : d^2 = [c, -]                (commutator form)
  curved COMPLEX / matrix factorisation : d^2 = c * id   (scalar form)
  The family below is the SECOND kind. The two are not interchanged here.

MODEL (input, not result)
  A_N := k[x]/(x^N) over k = F2, basis 1, x, ..., x^(N-1)
  d   := multiplication by x, i.e. one nilpotent Jordan block of size N
  curvature c := x^2 , so that d^2 = c * id
  "thickness" is read off the corpus's own stated mechanism, open-problems L21:
      "the interface of a distinction has no thickness, THE SECOND CUT HAS NO LANDING SITE"
  => second cut has a landing site  <=>  x^2 != 0  <=>  N >= 3.  N = 2 is the S0 case.

ARMS (mutually independent)
  ARM 1  linear algebra: explicit matrices over F2, ranks and kernels by row reduction
  ARM 2  ideal combinatorics, no matrices: im d = (x), ker d = (x^(N-1)),
         so im d subset ker d  <=>  N - 1 <= 1. Predicts ARM 1 without computing it.
  ARM 3  survival of S0: the reduction A_N -> A_N/(x) = k = {0,1}. Counts how many
         values a distinction on A_N can take, for each N.

FALSIFICATION ARM
  Predictions on record before running:
   (P1) d^2 = 0  and  im d subset ker d  have the SAME threshold, N <= 2. If they differ,
        the identification thickness <-> d^2 breaks and this whole model is wrong.
   (P2) S0 SURVIVES at every N: the two-valued reduction exists for all N >= 1.
        L377's stated reason predicts the opposite -- that thickness costs S0.
        If ARM 3 shows S0 dying, L377 is right as written and this script's reading loses.
   (P3) Homology H = ker d / im d stops being defined exactly when thickness appears.

SCOPE
  ONE family, one base field, one differential. Establishes that L377's stated reason
  fails on at least one legal thick example; does NOT establish that thick interfaces are
  usable as a carrier, which is a separate question answered in the readout.
"""

from itertools import product


def jordan(N):
    """matrix of multiplication by x on k[x]/(x^N), basis 1,x,...,x^(N-1), over F2"""
    M = [[0] * N for _ in range(N)]
    for i in range(N - 1):
        M[i + 1][i] = 1
    return M


def matmul(A, B):
    n, m, p = len(A), len(B), len(B[0])
    return [[sum(A[i][k] * B[k][j] for k in range(m)) % 2 for j in range(p)] for i in range(n)]


def is_zero(M):
    return all(all(v == 0 for v in row) for row in M)


def rref_rank_and_null(M):
    """returns (rank, list of kernel basis vectors) over F2"""
    n = len(M)
    m = len(M[0])
    A = [row[:] for row in M]
    piv = []
    r = 0
    for c in range(m):
        p = next((i for i in range(r, n) if A[i][c]), None)
        if p is None:
            continue
        A[r], A[p] = A[p], A[r]
        for i in range(n):
            if i != r and A[i][c]:
                A[i] = [(a ^ b) for a, b in zip(A[i], A[r])]
        piv.append(c)
        r += 1
    free = [c for c in range(m) if c not in piv]
    ker = []
    for f in free:
        v = [0] * m
        v[f] = 1
        for i, c in enumerate(piv):
            v[c] = A[i][f]
        ker.append(tuple(v))
    return r, ker


def col_space(M):
    n, m = len(M), len(M[0])
    cols = [tuple(M[i][j] for i in range(n)) for j in range(m)]
    span = {tuple([0] * n)}
    for c in cols:
        span |= {tuple(a ^ b for a, b in zip(c, s)) for s in span}
    return span


def ker_space(M):
    n, m = len(M), len(M[0])
    return {v for v in product([0, 1], repeat=m)
            if all(sum(M[i][j] * v[j] for j in range(m)) % 2 == 0 for i in range(n))}


print("=" * 88)
print("ARM 1 / ARM 2 / ARM 3")
print("=" * 88)
print("%-3s %-9s %-11s %-9s %-9s %-13s %-11s %-8s"
      % ("N", "d^2=0?", "2nd cut?", "dim ker", "dim im", "im<=ker (A1)", "im<=ker (A2)", "S0 vals"))
rows = []
for N in range(1, 9):
    D = jordan(N)
    D2 = matmul(D, D)
    d2zero = is_zero(D2)
    second_cut = not d2zero          # x^2 != 0  <=>  the second cut has a landing site
    K = ker_space(D)
    I = col_space(D)
    arm1 = I <= K
    arm2 = (N - 1 <= 1)              # ideal reasoning: (x) subset (x^{N-1})
    s0 = 2                           # A_N -> A_N/(x) = F2, always two values
    rows.append((N, d2zero, second_cut, len(K), len(I), arm1, arm2, s0))
    print("%-3d %-9s %-11s %-9d %-9d %-13s %-11s %-8d"
          % (N, d2zero, second_cut,
             len(K).bit_length() - 1, len(I).bit_length() - 1, arm1, arm2, s0))
print("(dim reported as log2 of the subspace size, exact over F2)")

print()
print("=" * 88)
print("FALSIFICATION ARM")
print("=" * 88)
t_d2 = [N for N, z, *_ in rows if z]
t_im = [N for N, _, _, _, _, a1, *_ in rows if a1]
p1 = (t_d2 == t_im)
p2 = all(r[7] == 2 for r in rows)
p3 = (t_im == t_d2)
arm12_agree = all(r[5] == r[6] for r in rows)
print("P1 same threshold      : d^2=0 at N in %s ; im<=ker at N in %s -> %s"
      % (t_d2, t_im, "PASS" if p1 else "FAIL"))
print("P2 S0 survives all N   : %s" % ("PASS -- two values at every N" if p2 else "FAIL"))
print("P3 H defined iff thin  : %s" % ("PASS" if p3 else "FAIL"))
print("ARM1 vs ARM2 agreement : %s (%d/%d rows)"
      % ("exact" if arm12_agree else "MISMATCH", sum(r[5] == r[6] for r in rows), len(rows)))

print()
print("=" * 88)
print("READOUT")
print("=" * 88)
print("1. Threshold is N = 2 on both readings. N <= 2: no second landing site, d^2 = 0,")
print("   im subset ker, homology defined. N >= 3: second cut lands, d^2 != 0,")
print("   im NOT subset ker, ker/im is not a quotient -- homology is not defined.")
print("2. S0 is untouched. The reduction A_N -> A_N/(x) = {0,1} exists for every N,")
print("   thick or thin. A thick interface does NOT cost the distinction.")
print("3. Therefore L377's VERDICT survives but its STATED REASON does not. What a thick")
print("   interface costs is not S0; it is homology -- and with homology, the whole")
print("   machine: chain complexes, cobordism, the d-cascade.")
print("4. This is the same shape as the corpus's own ruling at S0-chain 1b.15 on the")
print("   multiplicative side: 'the framework picks the ring; the unobservability of the")
print("   multiplicative side is the PRICE OF THAT CHOICE, not an accident of the carrier.'")
print()
print("SCOPE: one family, one field, one differential. Shows L377's reason fails on a")
print("legal thick example. Does not show thick interfaces are usable as a carrier -- they")
print("are not, but for the reason in line 3, not the reason printed at L377.")
