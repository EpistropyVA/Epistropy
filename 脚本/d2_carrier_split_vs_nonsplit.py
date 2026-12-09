#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
d2_carrier_split_vs_nonsplit.py

WHY THIS EXISTS
    The framework carries two open items: "the double-filtration
    spectral sequence has not been built" and "no carrier found where
    d_2 is nonzero".  The recorded scope of the failures was "both
    examples are 2-groups, F_2 coefficients, low dimension -- d_2
    vanishes identically; this is a scope statement, not a theorem".

    That scope note blames the wrong feature.  A carrier with d_2 =/= 0
    exists inside exactly that scope: it is the NON-SPLIT extension
    1 -> Z/2 -> Z/4 -> Z/2 -> 1 with F_2 coefficients.  Its split
    partner 1 -> Z/2 -> Z/2 x Z/2 -> Z/2 -> 1 has the SAME E_2 page and
    zero differentials.  The pair is an A/B test whose only difference
    is the 2-cocycle, which the corpus already carries (W3 s18:
    |H^2(Z_4, Z_2)| = 2, "one and the same cocycle decides life and
    death").

    Nothing here is quoted from the literature as an input.  The group
    cohomology is computed from the bar resolution over F_2 and the
    conclusion about d_2 is forced by a dimension count, not asserted.

WHAT IS COMPUTED
    K1  dim H^n(G, F_2) for G = Z/4 and G = Z/2 x Z/2, n = 0..5, from
        the bar resolution (trivial action, char 2 so all signs vanish)
    K2  the E_2 page of the Lyndon-Hochschild-Serre sequence for both
        extensions: E_2^{p,q} = H^p(Q, H^q(N, F_2)) with Q = N = Z/2,
        which is F_2 in every bidegree, so total degree n has dim n+1
    K3  the comparison: if dim E_2 in total degree n exceeds dim H^n,
        some differential is nonzero, and the first available one is
        d_2.  If they are equal, every differential vanishes.
    K4  the explicit E_3 for the non-split case, taking d_2 to be the
        derivation with d_2(s) = 0, d_2(t) = s^2, checked against the
        computed H^*(Z/4, F_2)
    K5  side question: how many S^0 does it take to hold up a 2D
        object.  For F_2^j the complex K has V = 2^j - 1 points, all
        pairs as edges, and the 2-dimensional subspaces as faces;
        the Euler characteristic is reported per j.

REGISTERED PREDICTIONS (falsification arm; FAIL reported plainly)
    J1  dim H^n(Z/4, F_2) = 1 for every n in 0..5
    J2  dim H^n(Z/2 x Z/2, F_2) = n + 1 for every n in 0..5
    J3  E_2 total-degree-n dimension is n+1 for BOTH groups; hence the
        split case collapses (all differentials zero) and the non-split
        case must have d_2 =/= 0
    J4  E_3 built from d_2(t) = s^2 has dimension 1 in every total
        degree, matching H^*(Z/4, F_2), so E_3 = E_infinity
    J5  no j gives a closed surface: chi(K_j) is never 2 or 0
"""

import sys
import itertools

sys.stdout.reconfigure(encoding='utf-8')


# ------------------------------------------------------------ groups

def z4():
    return list(range(4)), (lambda a, b: (a + b) % 4), "Z/4 (non-split)"


def z2z2():
    return list(range(4)), (lambda a, b: a ^ b), "Z/2 x Z/2 (split)"


# ------------------------------------------------- bar resolution

def f2_rank(rows):
    rows = [r for r in rows if r]
    rank = 0
    while rows:
        piv = rows[0]
        low = piv & -piv
        rest = []
        for r in rows[1:]:
            if r & low:
                r ^= piv
            if r:
                rest.append(r)
        rows = rest
        rank += 1
    return rank


def coboundary_rank(elems, mul, n):
    """rank of d^n : C^n -> C^{n+1}, trivial action, F_2 coefficients.
       C^n has basis indexed by tuples (g_1..g_n).
       (d f)(g_1..g_{n+1}) = f(g_2..g_{n+1})
                             + sum_i f(..,g_i g_{i+1},..)
                             + f(g_1..g_n)      (char 2)"""
    m = len(elems)
    idx_in = {}
    for t in itertools.product(elems, repeat=n):
        idx_in[t] = len(idx_in)
    rows = []
    for t in itertools.product(elems, repeat=n + 1):
        acc = 0
        terms = [t[1:]]
        for i in range(n):
            terms.append(t[:i] + (mul(t[i], t[i + 1]),) + t[i + 2:])
        terms.append(t[:n])
        for u in terms:
            acc ^= 1 << idx_in[u]
        rows.append(acc)
    return f2_rank(rows), m ** n


def cohomology_dims(elems, mul, nmax):
    ranks = {}
    dims = {}
    for n in range(0, nmax + 2):
        r, dn = coboundary_rank(elems, mul, n)
        ranks[n] = r
        dims[n] = dn
    out = {}
    for n in range(0, nmax + 1):
        ker = dims[n] - ranks[n]
        im = ranks[n - 1] if n >= 1 else 0
        out[n] = ker - im
    return out


# --------------------------------------------------------- E_3

def e3_dims(nmax):
    """E_2 = F_2[s,t], |s|=(1,0), |t|=(0,1).
       d_2(s^p t^q) = q * s^{p+2} t^{q-1}  (mod 2)."""
    E3 = {}
    for p in range(0, nmax + 3):
        for q in range(0, nmax + 3):
            src_nonzero = (q % 2 == 1)
            in_ker = 0 if src_nonzero else 1
            hit = 1 if (p >= 2 and ((q + 1) % 2 == 1)) else 0
            E3[(p, q)] = max(in_ker - hit, 0)
    tot = {}
    for n in range(0, nmax + 1):
        tot[n] = sum(E3[(p, n - p)] for p in range(0, n + 1))
    return E3, tot


def main():
    print("=" * 76)
    print("d2_carrier_split_vs_nonsplit.py")
    print("=" * 76)

    NMAX = 5

    print("")
    print("[K1] group cohomology from the bar resolution, F_2 coefficients")
    results = {}
    for gf in (z4, z2z2):
        elems, mul, name = gf()
        dims = cohomology_dims(elems, mul, NMAX)
        results[name] = dims
        print("     %-22s dim H^n for n=0..%d : %s"
              % (name, NMAX, [dims[n] for n in range(NMAX + 1)]))
    j1 = all(results["Z/4 (non-split)"][n] == 1 for n in range(NMAX + 1))
    j2 = all(results["Z/2 x Z/2 (split)"][n] == n + 1
             for n in range(NMAX + 1))
    print("     J1 (Z/4 gives all ones)        : %s" % ("PASS" if j1 else "FAIL"))
    print("     J2 (Z/2xZ/2 gives n+1)         : %s" % ("PASS" if j2 else "FAIL"))

    print("")
    print("[K2] the E_2 page, identical for both extensions")
    print("     E_2^{p,q} = H^p(Z/2, H^q(Z/2, F_2)) = F_2 in every (p,q)")
    print("     %-6s %-18s %s" % ("n", "E_2 total dim", "bidegrees"))
    e2tot = {}
    for n in range(NMAX + 1):
        e2tot[n] = n + 1
        print("     %-6d %-18d %s"
              % (n, n + 1, [(p, n - p) for p in range(n + 1)]))

    print("")
    print("[K3] the comparison that forces d_2")
    print("     %-24s %-12s %-12s %-14s %s"
          % ("group", "E_2 dim", "H^n dim", "must cancel", "verdict"))
    verdicts = {}
    for name in ("Z/2 x Z/2 (split)", "Z/4 (non-split)"):
        rows = []
        for n in range(NMAX + 1):
            need = e2tot[n] - results[name][n]
            rows.append(need)
        nz = any(r > 0 for r in rows)
        verdicts[name] = nz
        for n in range(NMAX + 1):
            tag = ""
            if n == 0:
                tag = "d_2 =/= 0 FORCED" if nz else "all differentials 0"
            print("     %-24s %-12d %-12d %-14d %s"
                  % (name if n == 0 else "", e2tot[n], results[name][n],
                     e2tot[n] - results[name][n], tag))
        print("")
    j3 = (verdicts["Z/2 x Z/2 (split)"] is False
          and verdicts["Z/4 (non-split)"] is True)
    print("     J3 (split collapses, non-split forces d_2) : %s"
          % ("PASS" if j3 else "FAIL"))
    print("     the two extensions have the SAME E_2 and DIFFERENT")
    print("     answers.  The only input that differs is the 2-cocycle.")

    print("")
    print("[K4] explicit E_3 for the non-split case, d_2(t) = s^2")
    E3, tot = e3_dims(NMAX)
    print("     %-6s %-14s %-14s %s"
          % ("n", "E_3 total dim", "H^n(Z/4)", "match"))
    j4 = True
    for n in range(NMAX + 1):
        h = results["Z/4 (non-split)"][n]
        ok = (tot[n] == h)
        if not ok:
            j4 = False
        print("     %-6d %-14d %-14d %s" % (n, tot[n], h, ok))
    print("     surviving bidegrees on E_3 (p,q) with dim 1 :")
    surv = [(p, q) for (p, q), d in sorted(E3.items())
            if d and p + q <= NMAX]
    print("       %s" % surv)
    print("     J4 (E_3 = E_infinity) : %s" % ("PASS" if j4 else "FAIL"))
    print("     E_3 = Lambda(s) tensor F_2[t^2] : one class per degree,")
    print("     which is exactly H^*(Z/4, F_2).  The sequence stops at")
    print("     page 3, so d_2 carries the entire difference.")

    print("")
    print("[K5] how many S^0 does a 2D object need")
    print("     K_j : points = 2^j - 1, edges = all pairs,")
    print("           faces = the 2-dimensional subspaces")
    print("     %-4s %-8s %-8s %-8s %-8s %s"
          % ("j", "V", "E", "F", "chi", "note"))
    j5 = True
    for j in range(2, 6):
        V = 2 ** j - 1
        E = V * (V - 1) // 2
        num = (2 ** j - 1) * (2 ** j - 2)
        den = (2 ** 2 - 1) * (2 ** 2 - 2)
        F = num // den
        chi = V - E + F
        note = ""
        if j == 2:
            note = "one triangle: a disc, not closed"
        if j == 3:
            note = "Fano: chi = -7, the tension of W2 section 4.3"
        if chi in (0, 2):
            j5 = False
        print("     %-4d %-8d %-8d %-8d %-8d %s" % (j, V, E, F, chi, note))
    print("     J5 (no j gives a closed surface) : %s"
          % ("PASS" if j5 else "FAIL"))
    print("     -> 2 S^0 give 3 points = one triangle = a 2D face.")
    print("        3 S^0 give the Fano complex, chi = -7, which is")
    print("        where the deformation tension comes from.  No number")
    print("        of S^0 closes the surface inside this construction.")

    print("")
    print("=" * 76)


if __name__ == "__main__":
    main()
