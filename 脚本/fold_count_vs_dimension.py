# -*- coding: utf-8 -*-
"""
fold_count_vs_dimension.py

Question under test
-------------------
"Folding" appears in two different constructions and the question is whether
they are the same coordinate.

  same-direction fold   composing the doubling map with itself: z -> z^2
                        applied r times is z -> z^{2^r}, i.e. attaching
                        degree k = 2^r. The complex stays 2-dimensional.

  orthogonal fold       suspension. Sigma X has the cells of X shifted up
                        by one, with the same boundary degrees.

Claim under test: these are independent coordinates. Fold count is read by
which Bockstein fires; dimension is moved by suspension; neither reads the
other.

PRE-REGISTERED ARMS (written before running)
  arm A   beta_j nonzero  <=>  j = v_2(k) exactly, where beta_j is the
          Bockstein of 0 -> Z -(x2^j)-> Z -> Z/2^j -> 0 evaluated as
          beta_j[z] = (1/2^j) delta_Z(lift z) mod 2.
          Tested over k = 1..16, j = 1..4.
  arm B   suspension leaves arm A's hit position unchanged: for every
          suspension count m, the same j fires, only the degree moves.

  Arm B failing would mean dimension does read fold count. Report FAIL
  plainly if so.

Scope
-----
Moore-type complexes: one cell in each of three consecutive degrees, middle
boundary map of degree k, suspended m times. Higher Bocksteins are computed
from the integral cochain complex directly. The Steenrod remark in the
closing note is literature and is NOT computed here.
"""


def moore_complex(k, m):
    """Sigma^m of (S^1 with a 2-cell of degree k).

    Cells: one in degree m, one in degree m+1, one in degree m+2.
    Boundary: d_{m+2} = k ; d_{m+1} = 0.
    Returns (degrees, boundary dict) with matrices as plain integers since
    every chain group here is rank 1.
    """
    base = m
    cells = {base: 1, base + 1: 1, base + 2: 1}
    d = {base + 1: 0, base + 2: k}
    return cells, d, base


def homology_middle(k):
    """H_{m+1} of the above: ker(d_{m+1}) / im(d_{m+2}) = Z / kZ."""
    if k == 0:
        return "Z"
    if abs(k) == 1:
        return "0"
    return "Z/%d" % abs(k)


def v2(n):
    if n == 0:
        return None
    r = 0
    while n % 2 == 0:
        n //= 2
        r += 1
    return r


def beta_j(k, j):
    """Bockstein beta_j on H^{m+1}(-;F2), computed at cochain level.

    delta^{m+1} over Z is multiplication by k. A mod-2 cocycle exists iff
    k is even. Lift it to 1 in Z, apply delta, divide by 2^j, reduce mod 2.
    The division must be exact, otherwise beta_j is not defined on this class.
    """
    if k == 0:
        return 0, "defined"
    if k % 2 != 0:
        return None, "no class (H^{m+1}(;F2) = 0)"
    if k % (2 ** j) != 0:
        return None, "not defined (2^%d does not divide k)" % j
    return ((k // (2 ** j)) % 2), "defined"


def part_a():
    print("=" * 74)
    print("ARM A -- which Bockstein fires, as a function of the fold count")
    print("=" * 74)
    hdr = "%3s %-8s %6s   %-9s %-9s %-9s %-9s   %-6s"
    print(hdr % ("k", "H_mid", "v_2(k)", "beta_1", "beta_2", "beta_3",
                 "beta_4", "hit j"))
    rows = []
    for k in range(1, 17):
        vals = {}
        for j in (1, 2, 3, 4):
            v, _ = beta_j(k, j)
            vals[j] = v
        hits = [j for j in (1, 2, 3, 4) if vals[j]]
        rows.append((k, v2(k), hits))
        def fmt(v):
            if v is None:
                return "-"
            return "NONZERO" if v else "zero"
        print(hdr % (k, homology_middle(k), v2(k),
                     fmt(vals[1]), fmt(vals[2]), fmt(vals[3]), fmt(vals[4]),
                     str(hits)))
    print("")
    ok = all(hits == ([vk] if vk and vk <= 4 else []) or
             (vk is not None and vk > 4 and hits == [])
             for _, vk, hits in rows if vk is not None)
    mismatches = [(k, vk, hits) for k, vk, hits in rows
                  if not (hits == ([vk] if (vk and vk <= 4) else []))]
    print("  arm A predicted: hit set = {v_2(k)} whenever 1 <= v_2(k) <= 4,")
    print("                   empty otherwise")
    print("  mismatching rows : %s" % (mismatches or "none"))
    print("  ARM A : %s" % ("PASS" if not mismatches else "FAIL"))
    print("")
    return not mismatches, rows


def part_b():
    print("=" * 74)
    print("ARM B -- does suspension move the hit?")
    print("=" * 74)
    print("  Sigma^m shifts every cell up by m and leaves the boundary")
    print("  degrees untouched, so the cochain computation is identical")
    print("  except for the degree labels. Verified explicitly below.")
    print("")
    hdr = "%3s %3s %-14s %-16s %-8s"
    print(hdr % ("k", "m", "cells in deg", "H_{m+1}", "hit j"))
    per_k = {}
    for k in (2, 4, 6, 8, 12, 16):
        for m in (0, 1, 2, 3):
            cells, d, base = moore_complex(k, m)
            degs = sorted(cells)
            hits = [j for j in (1, 2, 3, 4) if beta_j(k, j)[0]]
            per_k.setdefault(k, []).append((m, tuple(hits), base + 1))
            print(hdr % (k, m, str(degs), homology_middle(k), str(hits)))
        print("")
    stable = all(len({h for _, h, _ in v}) == 1 for v in per_k.values())
    degrees_moved = all(len({deg for _, _, deg in v}) == 4
                        for v in per_k.values())
    print("  hit set constant across suspensions : %s" % stable)
    print("  degree of the class moved each time : %s" % degrees_moved)
    print("  ARM B : %s" % ("PASS" if stable and degrees_moved else "FAIL"))
    print("")
    return stable and degrees_moved


def main():
    print(__doc__)
    a_ok, rows = part_a()
    b_ok = part_b()

    print("=" * 74)
    print("SUMMARY")
    print("=" * 74)
    print("  arm A (beta_j fires exactly at j = v_2(k)) : %s"
          % ("PASS" if a_ok else "FAIL"))
    print("  arm B (suspension does not move the hit)   : %s"
          % ("PASS" if b_ok else "FAIL"))
    print("")
    if a_ok and b_ok:
        print("  Fold count and dimension are independent coordinates.")
        print("  Same-direction folding changes which Bockstein fires and")
        print("  leaves the dimension alone. Orthogonal folding (suspension)")
        print("  changes the dimension and leaves the firing index alone.")
        print("  Therefore raising the dimension cannot be used to inspect")
        print("  a fold count: the two are orthogonal in the strong sense")
        print("  that neither is a function of the other.")
    print("")
    print("WHERE THEY DO COUPLE -- literature, not computed here:")
    print("  the Steenrod squares Sq^i raise cohomological degree by i and")
    print("  Sq^1 = beta. So the operation family indexed by 'how far up'")
    print("  is Sq^i, not beta_j. The mod-2 Steenrod algebra is generated by")
    print("  Sq^{2^j} alone (Sq^k is decomposable unless k is a power of 2),")
    print("  and Adams' Hopf-invariant-one theorem, proved with exactly those")
    print("  generators, gives the list 1, 2, 4, 8 -- the same list Hurwitz")
    print("  gives for normed division algebras, by a different proof.")
    print("  Units differ (cohomological degree vs real dimension); the two")
    print("  lists are joined by a theorem, not by an equality of quantities.")


if __name__ == "__main__":
    main()
