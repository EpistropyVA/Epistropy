#!/usr/bin/env python3
"""
sphere_interfaces_join.py

QUESTION
  thick_interface_curvature.py measured one way of giving an interface internal content:
  raise the nilpotency depth of a single axis. That kills homology at depth 3.
  The counter-proposal on the table: content need not cost S0 at all -- use TWO S0 as two
  axes, or use S1 as the interface. This script puts both routes into the same machine and
  prices them, then asks what the general S^n interface is and what a small set can host.

TWO ROUTES (input, not result)
  THICK : A_N = F2[x]/(x^N)          , d = multiplication by x
          one axis, nilpotency depth N. "Thickness" = N - 2.
  WIDE  : B_j = F2[x_1..x_j]/(x_i^2) , d = multiplication by sigma = x_1 + ... + x_j
          j axes, i.e. j independent S0. Each axis stays depth 2.

ARMS (mutually independent)
  ARM 1  algebra: d^2, dim ker, dim im, whether im <= ker (homology defined), dim H
  ARM 2  topology, no algebra reused: the join of j copies of S0 built as an explicit
         simplicial complex (boundary of the j-dimensional cross-polytope), with reduced
         F2-Betti numbers computed from boundary matrices
  ARM 3  counting, no complex homology and no group action: f-vector of that join,
         #(k-1)-faces = C(j,k) * 2^k. Predicts the sphere dimension without any homology.

FALSIFICATION ARM
  Predictions on record before running:
   (P1) WIDE route: d^2 = 0 for EVERY j. If any j gives d^2 != 0, the counter-proposal
        fails and adding axes is just another way of thickening.
   (P2) THICK route: d^2 != 0 from N = 3 on. Control, re-measured here, not carried over.
   (P3) join of j copies of S0 is S^(j-1): reduced betti = 1 in degree j-1, 0 elsewhere.
   (P4) the two routes are NOT the same construction: their thresholds differ.
  Any of these failing is reported as-is.

SCOPE
  char 2 throughout; d is multiplication by the sum of all generators, other differentials
  not tested. Homology is over F2, so spheres are distinguished only up to F2-homology.
"""

from itertools import product, combinations


# ---------------- shared linear algebra over F2 ----------------

def gf2_rank(M):
    if not M or not M[0]:
        return 0
    A = [r[:] for r in M]
    n, m = len(A), len(A[0])
    r = 0
    for c in range(m):
        p = next((i for i in range(r, n) if A[i][c]), None)
        if p is None:
            continue
        A[r], A[p] = A[p], A[r]
        for i in range(n):
            if i != r and A[i][c]:
                A[i] = [a ^ b for a, b in zip(A[i], A[r])]
        r += 1
    return r


def rank_of(cols, n):
    """rank of the map whose k-th image vector is cols[k]; k-th column of the matrix"""
    M = [[cols[k][i] for k in range(n)] for i in range(n)]
    return gf2_rank(M)


# NOTE ON ARM INDEPENDENCE (recorded after a defect was found in the companion script
# thick_interface_curvature.py). "im d <= ker d" and "d^2 = 0" are the SAME statement,
# not two checks: y in im d means y = d(x), and d(y) = 0 for all such y is exactly
# d(d(x)) = 0 for all x. Reporting them side by side as agreeing arms is self-verification from a
# single source. Here only d^2 is measured; the containment is printed as a DERIVED
# column, explicitly labelled, and is not counted as an arm or as a prediction.


# ---------------- ARM 1 : the two algebraic routes ----------------

def thick(N):
    """basis x^0 .. x^(N-1) ; d = mult by x"""
    def d(v):
        out = [0] * N
        for i in range(N):
            if v[i] and i + 1 < N:
                out[i + 1] ^= 1
        return tuple(out)
    return N, d


def wide(j):
    """basis = subsets of {0..j-1} ; d = mult by x_0 + ... + x_(j-1)"""
    basis = [frozenset(s) for k in range(j + 1) for s in combinations(range(j), k)]
    idx = {b: i for i, b in enumerate(basis)}
    n = len(basis)

    def d(v):
        out = [0] * n
        for i, b in enumerate(basis):
            if v[i]:
                for g in range(j):
                    if g not in b:
                        out[idx[b | {g}]] ^= 1
        return tuple(out)
    return n, d


def price(n, d):
    e = [tuple(1 if i == k else 0 for i in range(n)) for k in range(n)]
    cols = [d(v) for v in e]
    zero = tuple([0] * n)
    d2zero = all(d(d(v)) == zero for v in e)
    r = rank_of(cols, n)
    dim_im = r
    dim_ker = n - r
    sub = d2zero                       # DERIVED, see note above: not an independent check
    return d2zero, dim_ker, dim_im, sub, (dim_ker - dim_im if sub else None)


print("=" * 90)
print("ARM 1 -- the two routes priced in the same machine")
print("=" * 90)
print("%-7s %-4s %-8s %-9s %-9s %-9s %-16s %-8s"
      % ("route", "par", "dim A", "d^2=0?", "dim ker", "dim im", "im<=ker (derived)", "dim H"))

thick_fail, wide_fail = [], []
for N in range(1, 7):
    n, d = thick(N)
    z, dk, di, sub, dH = price(n, d)
    if not z:
        thick_fail.append(N)
    print("%-7s %-4d %-8d %-9s %-9d %-9d %-16s %-8s"
          % ("THICK", N, n, z, dk, di, sub, dH if dH is not None else "undef"))
print()
for j in range(1, 6):
    n, d = wide(j)
    z, dk, di, sub, dH = price(n, d)
    if not z:
        wide_fail.append(j)
    print("%-7s %-4d %-8d %-9s %-9d %-9d %-16s %-8s"
          % ("WIDE", j, n, z, dk, di, sub, dH if dH is not None else "undef"))


# ---------------- ARM 2 / ARM 3 : the join of j copies of S^0 ----------------

def join_faces(j):
    """faces of (S^0)^{*j}: at most one vertex from each antipodal pair"""
    out = []
    for choice in product([None, 0, 1], repeat=j):
        out.append(frozenset((i, c) for i, c in enumerate(choice) if c is not None))
    return out


def reduced_betti_f2(faces):
    by_dim = {}
    for f in faces:
        by_dim.setdefault(len(f) - 1, []).append(f)      # empty face has dim -1
    dims = sorted(by_dim)
    idx = {k: {f: i for i, f in enumerate(sorted(by_dim[k], key=sorted))} for k in dims}
    rank = {}
    for k in dims:
        if k - 1 not in idx:
            rank[k] = 0
            continue
        M = [[0] * len(idx[k]) for _ in range(len(idx[k - 1]))]
        for f, col in idx[k].items():
            for v in f:
                M[idx[k - 1][f - {v}]][col] ^= 1
        rank[k] = gf2_rank(M)
    return {k: len(idx[k]) - rank[k] - rank.get(k + 1, 0) for k in dims if k >= 0}


print()
print("=" * 90)
print("ARM 2 / ARM 3 -- the join of j copies of S^0")
print("=" * 90)
print("%-4s %-11s %-28s %-26s %s"
      % ("j", "#vertices", "f-vector (ARM 3)", "reduced betti/F2 (ARM 2)", "is S^(j-1)?"))

join_fail = []
for j in range(1, 6):
    faces = join_faces(j)
    fv = [sum(1 for f in faces if len(f) == k) for k in range(1, j + 1)]
    predicted_fv = [len(list(combinations(range(j), k))) * (2 ** k) for k in range(1, j + 1)]
    b = {k: v for k, v in reduced_betti_f2(faces).items() if v}
    ok = (b == {j - 1: 1}) and (fv == predicted_fv)
    if not ok:
        join_fail.append(j)
    print("%-4d %-11d %-28s %-26s %s" % (j, 2 * j, str(fv), str(b), ok))

print()
print("=" * 90)
print("FALSIFICATION ARM")
print("=" * 90)
print("P1 WIDE d^2=0 for every j : %s" % ("PASS" if not wide_fail else "FAIL at j=%s" % wide_fail))
print("P2 THICK d^2!=0 from N=3  : %s"
      % ("PASS" if thick_fail == [3, 4, 5, 6] else "FAIL (%s)" % thick_fail))
print("P3 join = S^(j-1)         : %s" % ("PASS" if not join_fail else "FAIL at j=%s" % join_fail))
print("P4 routes differ          : %s"
      % ("PASS -- THICK breaks, WIDE never does" if thick_fail and not wide_fail else "FAIL"))

print()
print("=" * 90)
print("READOUT")
print("=" * 90)
print("1. Adding AXES is free: sigma^2 = sum of x_i^2 = 0 in char 2 for every j, so")
print("   d^2 = 0 survives and homology stays defined. Adding DEPTH on one axis is not")
print("   free: d^2 becomes nonzero at N = 3 and ker/im stops being a quotient.")
print("2. 'The interface carries content' therefore has two implementations at different")
print("   prices. Only one of them costs the machine.")
print("3. The join of j copies of S^0 is S^(j-1): boundary of the j-dimensional cross-")
print("   polytope, 2j vertices, f-vector C(j,k)*2^k. j=2 is the square = S^1; j=3 is the")
print("   octahedron = S^2.")
print("4. Hence an S^n interface IS n+1 copies of S^0 joined. Interface DIMENSION is a")
print("   COUNT of S^0, not a thickness. A set carrying k independent S^0 can host")
print("   interfaces S^0 ... S^(k-1) and no more: k kinds, one per number of S^0 used.")
print("5. The symmetry group of (S^0)^{*j} is the signed permutation group B_j, order")
print("   2^j * j! -- the same group used in the interface-orbit runs earlier today.")
print()
print("SCOPE: char 2; d = multiplication by the sum of all generators; F2 homology only.")
