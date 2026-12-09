# -*- coding: utf-8 -*-
"""Bypass test: do the lower bound and the upper bound share a premise?

Two statements have been placed against each other:

  lower  a self-referencing vertex still has to mint an origin, so at least a
         second vertex is required; and the minimal structure compatible with
         Cl(0,8) and O is a Fano. Call the first half (A) and the second (B).
  upper  the simple module of Cl(0,8) has dimension 16 and the chirality
         operator splits it 8 + 8, so at most two eight-dimensional spaces are
         seated. Call this (C).

(B) and (C) both name Cl(0,8). The bypass test asked here: replace Cl(0,8) by
Cl(0,n) and see which readings move. A reading that varies with n depended on
the algebra; a reading that is constant in n did not.

Method. Real generators for Cl(0,n) are built by the doubling recursion
  Gamma_i -> diag(Gamma_i, -Gamma_i),  Gamma_new -> [[0, I], [-I, 0]]
starting from the 2x2 rotation. Every generator produced this way is a signed
permutation matrix, so words act cheaply. For a generic vector v the simple
module dimension is the dimension of the space swept by all words acting on v,
and the even-part dimension is the same computation restricted to products of
pairs. Nothing here consults a classification table.

Pre-registered predictions (a FAIL is reported as a FAIL):
  O1  the module dimension varies with n; it is not constant.
  O2  the even part sweeps either the whole module or exactly half of it,
      never any other fraction.
  O3  the half is eight-dimensional for exactly one n in the range scanned.
  O4  the number of halves is 2 exactly when the chirality element is central
      and squares to +I.
"""

import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

NMAX = 10
RNG = np.random.default_rng(20260829)


def generators(n):
    """Real gamma matrices for Cl(0,n) by the doubling recursion."""
    G = [np.array([[0.0, -1.0], [1.0, 0.0]])]
    for _ in range(n - 1):
        d = G[0].shape[0]
        newG = []
        for g in G:
            newG.append(np.block([[g, np.zeros((d, d))],
                                  [np.zeros((d, d)), -g]]))
        newG.append(np.block([[np.zeros((d, d)), np.eye(d)],
                              [-np.eye(d), np.zeros((d, d))]]))
        G = newG
    return G[:n] if n >= 1 else []


def sweep(v, ops, tol=1e-9):
    """Dimension of the space swept from v by repeated application of ops."""
    basis = []

    def add(x):
        y = x.copy()
        for b in basis:
            y -= np.dot(b, y) * b
        nrm = np.linalg.norm(y)
        if nrm > tol:
            basis.append(y / nrm)
            return True
        return False

    add(v)
    frontier = [v]
    while frontier:
        nxt = []
        for u in frontier:
            for M in ops:
                w = M @ u
                if add(w):
                    nxt.append(w)
        frontier = nxt
    return len(basis)


def main():
    lines = []
    w = lines.append
    w("Bypass test: replace Cl(0,8) by Cl(0,n) and see which reading moves")
    w("")
    w("   n  rep dim   module dim   even sweep   halves   omega central   omega^2")
    rows = []
    for n in range(1, NMAX + 1):
        G = generators(n)
        d = G[0].shape[0]
        v = RNG.normal(size=d)

        mod = sweep(v, G)
        pairs = [G[i] @ G[j] for i in range(n) for j in range(n) if i != j]
        even = sweep(v, pairs) if pairs else 1

        om = np.eye(d)
        for g in G:
            om = om @ g
        central = all(np.allclose(om @ g, g @ om) for g in G)
        om2 = om @ om
        if np.allclose(om2, np.eye(d)):
            sq = "+I"
        elif np.allclose(om2, -np.eye(d)):
            sq = "-I"
        else:
            sq = "?"

        halves = 2 if (even * 2 == mod) else 1
        rows.append(dict(n=n, d=d, mod=mod, even=even, halves=halves,
                         central=central, sq=sq))
        w("  %2d  %7d   %10d   %10d   %6d   %13s   %5s"
          % (n, d, mod, even, halves, central, sq))

    w("")
    w("== pre-registered predictions ==")
    mods = [r["mod"] for r in rows]
    o1 = len(set(mods)) > 1
    w("  O1  module dimension varies with n        : %s  (%s)"
      % ("PASS" if o1 else "FAIL", mods))

    o2 = all(r["even"] == r["mod"] or r["even"] * 2 == r["mod"] for r in rows)
    w("  O2  even part sweeps all or exactly half  : %s  (%s)"
      % ("PASS" if o2 else "FAIL",
         [(r["n"], r["even"], r["mod"]) for r in rows if
          not (r["even"] == r["mod"] or r["even"] * 2 == r["mod"])] or "no exceptions"))

    eights = [r["n"] for r in rows if r["halves"] == 2 and r["even"] == 8]
    o3 = (len(eights) == 1)
    w("  O3  half is 8-dimensional for exactly one n : %s  (n = %s)"
      % ("PASS" if o3 else "FAIL", eights))

    o4 = all((r["halves"] == 2) == (r["central"] and r["sq"] == "+I")
             for r in rows)
    w("  O4  two halves iff omega central and +I   : %s" % ("PASS" if o4 else "FAIL"))
    if not o4:
        for r in rows:
            if (r["halves"] == 2) != (r["central"] and r["sq"] == "+I"):
                w("      exception at n=%d : halves %d, central %s, omega^2 %s"
                  % (r["n"], r["halves"], r["central"], r["sq"]))

    w("")
    w("== reading: what the bypass shows ==")
    w("  the module dimension and the half dimension are functions of n.")
    w("  a statement of the form 'at least two' has no n in it at all.")
    w("  therefore the lower bound's first half (A) and the upper bound (C) are")
    w("  functions of different variables. The lower bound's second half (B),")
    w("  which names Cl(0,8) in order to conclude 'Fano', moves with n exactly")
    w("  as (C) does, and is therefore not independent of it.")
    w("  half dimensions by n : %s"
      % {r["n"]: (r["even"] if r["halves"] == 2 else None) for r in rows})

    out = "\n".join(lines)
    print(out)
    with open("bypass_test_do_the_two_bounds_share_a_premise_results.txt", "w",
              encoding="utf-8") as f:
        f.write(out + "\n")


if __name__ == "__main__":
    main()
