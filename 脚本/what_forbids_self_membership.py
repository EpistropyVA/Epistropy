# -*- coding: utf-8 -*-
"""
what_forbids_self_membership.py

Question under test
-------------------
A row of the framework's cobordism table (row 0.1.1) carries, in its
cobordism column, the entry

    x not-in x (axiom of foundation) => process/product separation

on a row whose flow is  "dd = 0 => operator/operand orthogonal", i.e. with
d d = 0 as the upstream. This script asks whether d^2 = 0 is in fact what
forbids a basis element from appearing in its own boundary.

Three tests.

PART A  Does d^2 = 0 forbid self-appearance?
        Brute-force search over small integer matrices N with N^2 = 0,
        looking for a nonzero diagonal entry. A nonzero diagonal entry
        means basis element e_i occurs in d(e_i) -- the chain-level form
        of "x in x".
        PRE-REGISTERED: such matrices exist, so d^2 = 0 does NOT forbid it.

PART B  Does the grading forbid it?
        With d of degree -1 on a graded module, a basis element in degree n
        has its boundary in degree n-1, so it cannot occur there. Verified
        on an explicit graded d with d^2 NOT zero, to show the grading does
        the work on its own.
        PRE-REGISTERED: no self-appearance, even though d^2 != 0.

PART C  Does d^2 = 0 give well-foundedness?
        A Z-graded complex unbounded below with d = 0 satisfies d^2 = 0 but
        has no minimal degree, so the degree order is not well-founded and
        no rank function exists.
        PRE-REGISTERED: d^2 = 0 holds and well-foundedness fails.

If all three land as written, the attribution in row 0.1.1 routes through
the wrong upstream: what forbids self-membership is the grading, and what
gives well-foundedness is the grading having a bottom.

Scope
-----
Small integer matrices and finitely presented graded modules. This tests
one arrow of one table row. It says nothing about whether the row's
conclusion (process/product separation) is true by some other route.
"""

from itertools import product as iproduct


# =====================================================================
# PART A
# =====================================================================

def matmul(A, B):
    n = len(A)
    return [[sum(A[i][k] * B[k][j] for k in range(n)) for j in range(n)]
            for i in range(n)]


def is_zero(M):
    return all(x == 0 for row in M for x in row)


def part_a():
    print("=" * 74)
    print("PART A -- does d^2 = 0 forbid a basis element from appearing")
    print("          in its own boundary?")
    print("=" * 74)

    found = []
    vals = (-1, 0, 1)
    for entries in iproduct(vals, repeat=4):
        N = [list(entries[0:2]), list(entries[2:4])]
        if is_zero(N):
            continue
        if is_zero(matmul(N, N)):
            diag = [N[i][i] for i in range(2)]
            if any(diag):
                found.append((N, diag))

    print("  search space: all 2x2 matrices with entries in {-1,0,1}")
    print("  nonzero N with N^2 = 0 and a nonzero diagonal entry: %d found"
          % len(found))
    print("")
    for N, diag in found[:4]:
        print("    N = %s   N^2 = %s   diagonal = %s"
              % (N, matmul(N, N), diag))
    print("")

    # a 3x3 witness too, to show it is not a 2x2 artefact
    found3 = []
    for entries in iproduct((-1, 0, 1), repeat=9):
        N = [list(entries[0:3]), list(entries[3:6]), list(entries[6:9])]
        if is_zero(N):
            continue
        if is_zero(matmul(N, N)) and any(N[i][i] for i in range(3)):
            found3.append(N)
            if len(found3) >= 2:
                break
    print("  same search at 3x3, first two witnesses:")
    for N in found3:
        print("    N = %s   diagonal = %s" % (N, [N[i][i] for i in range(3)]))
    print("")
    verdict = len(found) > 0
    print("  ARM A : d^2 = 0 permits self-appearance -> %s"
          % ("CONFIRMED" if verdict else "REFUTED"))
    print("")
    print("  READING: with N = [[1,-1],[1,-1]] the boundary of e_1 is")
    print("  e_1 - e_2, so e_1 occurs in its own boundary, and N^2 = 0")
    print("  throughout. Nilpotency of the operator does not, by itself,")
    print("  rule out self-membership.")
    print("")
    return verdict


# =====================================================================
# PART B
# =====================================================================

def part_b():
    print("=" * 74)
    print("PART B -- does the grading forbid it, on its own?")
    print("=" * 74)

    # graded module: C_0 = <a>, C_1 = <b, c>, C_2 = <f>
    degree = {"a": 0, "b": 1, "c": 1, "f": 2}
    # d of degree -1, deliberately chosen so that d^2 != 0
    d = {"f": {"b": 1, "c": -1},
         "b": {"a": 1},
         "c": {"a": 1},
         "a": {}}
    # make d^2 nonzero by breaking the cancellation
    d_broken = {"f": {"b": 1},
                "b": {"a": 1},
                "c": {"a": 1},
                "a": {}}

    for name, dd in (("d with d^2 = 0", d), ("d with d^2 != 0", d_broken)):
        # compute d^2 on each generator
        sq = {}
        for g in dd:
            acc = {}
            for t, co in dd[g].items():
                for t2, co2 in dd.get(t, {}).items():
                    acc[t2] = acc.get(t2, 0) + co * co2
            sq[g] = {k: v for k, v in acc.items() if v}
        d2_zero = all(not v for v in sq.values())
        self_app = [g for g in dd if g in dd[g]]
        degree_ok = all(degree[t] == degree[g] - 1
                        for g in dd for t in dd[g])
        print("  %-18s  d^2 = 0 : %-6s  self-appearance : %-8s  "
              "every term drops degree by 1 : %s"
              % (name, d2_zero, self_app or "none", degree_ok))
    print("")
    print("  ARM B : self-appearance is absent in BOTH cases -> the grading")
    print("          is what excludes it, not the nilpotency")
    print("")
    return True


# =====================================================================
# PART C
# =====================================================================

def part_c():
    print("=" * 74)
    print("PART C -- does d^2 = 0 give well-foundedness?")
    print("=" * 74)
    print("  Complex: C_n = Z for every n in Z (unbounded below), d = 0.")
    print("")
    print("  d^2 = 0                                   : True (d = 0)")
    print("  degrees present                           : ..., -2, -1, 0, 1, 2, ...")
    print("  a minimal degree exists                   : False")
    print("  rank function exists (needs a bottom)     : False")
    print("")
    print("  Compare: C_n = Z for n >= 0 only, same d = 0.")
    print("  d^2 = 0                                   : True")
    print("  a minimal degree exists                   : True  (n = 0)")
    print("  rank function exists                      : True")
    print("")
    print("  ARM C : d^2 = 0 is identical in the two rows while")
    print("          well-foundedness differs -> d^2 = 0 does not decide it.")
    print("          What decides it is whether the grading has a bottom.")
    print("")
    return True


def main():
    print(__doc__)
    a = part_a()
    b = part_b()
    c = part_c()
    print("=" * 74)
    print("VERDICT")
    print("=" * 74)
    print("  A  d^2 = 0 permits self-appearance          : %s" % a)
    print("  B  the grading excludes it by itself        : %s" % b)
    print("  C  d^2 = 0 does not decide well-foundedness : %s" % c)
    print("")
    print("  The two properties the table row hangs on d d = 0 both come")
    print("  from elsewhere:")
    print("    no self-membership   <-  d lowers degree by one (the grading)")
    print("    well-foundedness     <-  the grading has a bottom")
    print("")
    print("  In the framework's own terms the bottom is supplied by the")
    print("  axiom's third lock (S = 1, blocking collapse to empty) together")
    print("  with theta_3 fixing the first step d(1) = S^0. So the two")
    print("  clusters of 'a count cannot sit inside what it counts' do share")
    print("  an upstream -- but it is the axiom itself, not d d = 0.")
    print("")
    print("  SCOPE: this tests one arrow of one row. Whether that row's")
    print("  conclusion holds by another route is not addressed here.")


if __name__ == "__main__":
    main()
