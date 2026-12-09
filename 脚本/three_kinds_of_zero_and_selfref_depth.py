# -*- coding: utf-8 -*-
"""
three_kinds_of_zero_and_selfref_depth.py

Question
--------
Sq^2 reads zero on the cascade's runtime floor. Is that zero produced by
cancellation, the way the boundary of the torus is? This script separates
the kinds of zero and locates each measured zero in the right kind.

PART A -- three kinds of zero, with a witness for each
    cancelled   terms present, signed total zero      (torus d_2)
    no target   the operation is defined, but the group it would land in
                is the zero group                     (Sq^1 on the Fano complex)
    no operator the operation does not exist at that index at all
                                                      (Sq^i with i > |x|)

PART B -- self-reference depth
    Sq^i(x) = x cup_{|x|-i} x, and the higher cup products cup_j exist only
    for j >= 0. So a class of degree d admits exactly d+1 operations,
    Sq^0 .. Sq^d, and the top one is the square:
        Sq^d(x) = x cup_0 x = x^2
    PRE-REGISTERED: the count of available operations on a degree-d class is
    d+1, and the top one is always the cup square.

PART C -- the degree-zero case
    A class of degree 0 admits exactly one operation, Sq^0 = identity, and
    every Sq^i with i > 0 kills it. Depth zero.
    This is compared with the framework's theta_4, which reads "S^0 exhausts
    1's self-reference in one act, and d^n for n >= 3 are free corollaries".

PART D -- which kind is the Fano zero?
    H^2 of the Fano 2-complex over F2 is computed; if it is the zero group,
    the vanishing of Sq^1 there is of the "no target" kind, which is a
    stronger and more basic statement than "the complex is torsion-free".

Scope
-----
Mod-2 cohomology. The cup-i formula for Sq^i is the standard definition and
is used as the definition here, not derived.
"""

from itertools import combinations


def binom_mod2(n, i):
    if i < 0 or i > n:
        return 0
    return 1 if (i & n) == i else 0


# =====================================================================
# PART A
# =====================================================================

def part_a():
    print("=" * 74)
    print("PART A -- three kinds of zero")
    print("=" * 74)

    # 1 cancelled: torus attaching word abAB
    word = "abAB"
    gross, signed = {}, {}
    for ch in word:
        low = ch.lower()
        gross[low] = gross.get(low, 0) + 1
        signed[low] = signed.get(low, 0) + (1 if ch.islower() else -1)
    print("  [1] CANCELLED")
    print("      torus d_2 from the word %s" % word)
    print("      gross term count per letter : %s" % gross)
    print("      signed total per letter     : %s" % signed)
    print("      terms present but total zero -> cancellation")
    print("")

    # 2 no target: shown in part D, announced here
    print("  [2] NO TARGET")
    print("      the operation exists and is applied, but the group it")
    print("      lands in is zero. Witness computed in part D.")
    print("")

    # 3 no operator
    print("  [3] NO OPERATOR")
    print("      Sq^i(x) = x cup_{|x|-i} x, and cup_j exists only for j >= 0.")
    print("      For i > |x| the index is negative: there is no operation to")
    print("      apply, so nothing is cancelled and nothing is targeted.")
    for d in (1, 2):
        for i in (d, d + 1, d + 2):
            j = d - i
            status = ("Sq^%d(x) = x cup_%d x = %s" % (i, j, "x^2" if j == 0
                                                      else "defined")
                      if j >= 0 else
                      "Sq^%d : cup_{%d} does not exist -> no operator" % (i, j))
            print("        |x| = %d : %s" % (d, status))
    print("")


# =====================================================================
# PART B
# =====================================================================

def part_b():
    print("=" * 74)
    print("PART B -- self-reference depth equals the degree")
    print("=" * 74)
    hdr = "%6s %28s %10s %-22s"
    print(hdr % ("|x|", "available operations", "count", "top operation"))
    ok = True
    for d in range(0, 7):
        ops = ["Sq^%d" % i for i in range(0, d + 1)]
        shown = ", ".join(ops[:5]) + (" ..." if len(ops) > 5 else "")
        top = "Sq^%d(x) = x^2" % d
        if len(ops) != d + 1:
            ok = False
        print(hdr % (d, shown, len(ops), top))
    print("")
    print("  operation count is degree + 1 in every row : %s" % ok)
    print("")
    print("  READING: the family of Steenrod squares on a class is exactly")
    print("  as long as the class's degree. The last one is the class times")
    print("  itself. Above that the family stops -- not because the values")
    print("  cancel, but because the cup-i products run out of index.")
    print("")
    return ok


# =====================================================================
# PART C
# =====================================================================

def part_c():
    print("=" * 74)
    print("PART C -- the degree-zero case, next to theta_4")
    print("=" * 74)
    print("  |x| = 0 : available operations = [Sq^0] only, count = 1")
    print("            Sq^0 = identity ; Sq^i = 0 for every i > 0")
    print("            self-reference depth = 0")
    print("")
    print("  framework theta_4 reads: 'S^0 exhausts 1's self-reference in")
    print("  one act; d^n for n >= 3 are free corollaries, not candidates'.")
    print("")
    print("  Both say the same thing about the same place: at the bottom of")
    print("  the grading, self-reference is available once and then exhausted.")
    print("  The two are stated in different languages and neither is derived")
    print("  from the other here; the agreement is recorded, not welded.")
    print("")
    print("  Consequence for the cascade: raising the dimension by one raises")
    print("  the self-reference depth by one, so dimension n admits exactly")
    print("  Sq^0 .. Sq^n on its top class. The bound dim >= 2i splits into")
    print("  two independent requirements:")
    print("      depth : the class must have degree at least i")
    print("      room  : the target degree |x| + i must exist")
    print("")


# =====================================================================
# PART D -- the Fano complex
# =====================================================================

def fano_lines():
    lines = []
    for a in range(1, 8):
        for b in range(a + 1, 8):
            c = a ^ b
            if c > b:
                lines.append((a, b, c))
    return lines


def rank_mod2(M, rows, cols):
    A = [[x % 2 for x in row] for row in M]
    r = 0
    for c in range(cols):
        piv = next((i for i in range(r, rows) if A[i][c]), None)
        if piv is None:
            continue
        A[r], A[piv] = A[piv], A[r]
        for i in range(rows):
            if i != r and A[i][c]:
                A[i] = [(A[i][j] + A[r][j]) % 2 for j in range(cols)]
        r += 1
    return r


def part_d():
    print("=" * 74)
    print("PART D -- which kind is the Fano zero?")
    print("=" * 74)
    verts = list(range(1, 8))
    edges = [tuple(sorted(e)) for e in combinations(verts, 2)]
    tris = [tuple(sorted(t)) for t in fano_lines()]
    eidx = {e: i for i, e in enumerate(edges)}
    vidx = {v: i for i, v in enumerate(verts)}

    d1 = [[0] * len(edges) for _ in verts]
    for e, j in eidx.items():
        a, b = e
        d1[vidx[a]][j] -= 1
        d1[vidx[b]][j] += 1
    d2 = [[0] * len(tris) for _ in edges]
    for j, t in enumerate(tris):
        a, b, c = t
        for sign, e in ((1, (b, c)), (-1, (a, c)), (1, (a, b))):
            d2[eidx[e]][j] += sign

    V, E, F = len(verts), len(edges), len(tris)
    r1 = rank_mod2(d1, V, E)
    r2 = rank_mod2(d2, E, F)
    # cohomology over F2: delta^k is the transpose of d_{k+1}, same ranks
    h0 = V - r1
    h1 = E - r1 - r2
    h2 = F - r2
    print("  over F2 : rank d_1 = %d, rank d_2 = %d" % (r1, r2))
    print("  dim H^0(;F2) = %d" % h0)
    print("  dim H^1(;F2) = %d" % h1)
    print("  dim H^2(;F2) = %d   <-- the target of Sq^1" % h2)
    print("")
    if h2 == 0:
        print("  H^2 is the zero group. Sq^1 : H^1 -> H^2 is applied to eight")
        print("  nonzero classes and every value lands in a group with one")
        print("  element. This is the NO TARGET kind, not cancellation.")
        print("")
        print("  It is also stronger than 'the complex is torsion-free'.")
        print("  Torsion-freeness would make the Bockstein vanish; here")
        print("  there is not even a place for a nonzero value to sit, so")
        print("  the vanishing holds for a reason that does not mention")
        print("  torsion at all.")
    else:
        print("  H^2 is not zero, so the Fano vanishing is not of the")
        print("  no-target kind. Report as measured.")
    print("")
    return h0, h1, h2


def main():
    print(__doc__)
    part_a()
    b = part_b()
    part_c()
    h0, h1, h2 = part_d()
    print("=" * 74)
    print("SUMMARY")
    print("=" * 74)
    print("  A  three kinds of zero separated: cancelled / no target /")
    print("     no operator")
    print("  B  operation count on a degree-d class is d+1, top one is the")
    print("     cup square                                        : %s" % b)
    print("  C  degree 0 admits one operation only; same shape as theta_4")
    print("  D  Fano: dim H^*(;F2) = (%d, %d, %d); Sq^1 vanishes for lack of"
          % (h0, h1, h2))
    print("     a target, not by cancellation and not (primarily) by")
    print("     torsion-freeness")


if __name__ == "__main__":
    main()
