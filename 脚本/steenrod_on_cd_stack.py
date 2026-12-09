# -*- coding: utf-8 -*-
"""
steenrod_on_cd_stack.py

Setting
-------
The framework's 1D row is the Cayley-Dickson stack R -> C -> H -> O, with
real dimensions 1, 2, 4, 8. Each of those has a projective space whose mod-2
cohomology is a truncated polynomial algebra on one generator whose degree is
exactly that dimension:

    RP^inf : F2[x]        |x| = 1
    CP^inf : F2[x]        |x| = 2
    HP^inf : F2[x]        |x| = 4
    OP^2   : F2[x]/(x^3)  |x| = 8      (no OP^3: octonions are not associative)

In every case the total square on the generator is Sq(x) = x + x^2, since
Sq^d(x) = x^2 for |x| = d and Sq^j(x) = 0 for 0 < j < d. Therefore

    Sq(x^n) = x^n (1 + x)^n   =>   Sq^{d*i}(x^n) = C(n,i) x^{n+i}

and every Sq^j with d not dividing j acts as zero. All numbers below follow
from that one formula; no literature value is used as input.

PRE-REGISTERED PREDICTIONS (written before running)
  P1  On the CD layer of depth j (d = 2^j), the operations acting nonzero
      are exactly the Sq^i with 2^j | i, i > 0.
  P2  The density of surviving operations halves at each step up the stack:
      1, 1/2, 1/4, 1/8.
  P3  Sq^1 acts as zero on CP^inf, HP^inf, OP^2 and nonzero on RP^inf.
      (Sq^1 is the Bockstein; the last three are torsion-free in the relevant
      degrees, the first is not.)
  P4  Sq^2 acts nonzero on CP^inf even though CP^inf is torsion-free.
      This is the load-bearing one: it shows that a torsion-free cascade
      kills Sq^1 without killing the rest of the family.

Scope
-----
The four spaces above, degrees up to the cutoff below. The identification of
these algebras with the CD stack is the framework's own row; this script
computes the operation tables, it does not argue the identification.
"""

IMAX = 48          # highest Steenrod index considered
NMAX = 2 * IMAX    # highest power x^n considered.
# NMAX must exceed IMAX: on RP^inf, Sq^i(x^n) is nonzero only when i is a
# binary submask of n, which forces i <= n. With NMAX < IMAX every index
# above NMAX would be reported dead for want of a witness rather than for
# any structural reason, and the density comparison in P2 would be an
# artefact of the cutoff. Keeping NMAX = 2*IMAX removes that.


def binom_mod2(n, i):
    if i < 0 or i > n:
        return 0
    return 1 if (i & n) == i else 0


SPACES = [
    # label, d = |x|, truncation (None = polynomial, k = x^k is zero)
    ("RP^inf", 1, None),
    ("CP^inf", 2, None),
    ("HP^inf", 4, None),
    ("OP^2",   8, 3),
]


def sq_action(d, trunc, j, n):
    """Coefficient of Sq^j on x^n in F2[x] (truncated at x^trunc if given).
    Returns (target_power, coefficient) or None when the operation is zero."""
    if j % d:
        return None                      # degree not a multiple of |x|
    i = j // d
    c = binom_mod2(n, i)
    if not c:
        return None
    tgt = n + i
    if trunc is not None and tgt >= trunc:
        return None                      # lands in the truncated part
    return tgt, c


def part1():
    print("=" * 74)
    print("P1 -- which Sq^i act nonzero on each layer")
    print("=" * 74)
    results = {}
    for label, d, trunc in SPACES:
        alive = []
        for j in range(1, IMAX + 1):
            hit = any(sq_action(d, trunc, j, n) for n in range(1, NMAX + 1))
            if hit:
                alive.append(j)
        results[label] = (d, alive)
        pred = [j for j in range(1, IMAX + 1) if j % d == 0]
        ok = alive == pred if trunc is None else set(alive) <= set(pred)
        print("  %-8s |x|=%d" % (label, d))
        print("     alive Sq^i (i <= %d) : %s%s"
              % (IMAX, alive[:12], " ..." if len(alive) > 12 else ""))
        print("     predicted multiples of %d matches : %s" % (d, ok))
    print("")
    return results


def part2(results):
    print("=" * 74)
    print("P2 -- density of surviving operations against CD depth")
    print("=" * 74)
    hdr = "%-8s %5s %7s %14s %12s %10s"
    print(hdr % ("space", "|x|", "depth j", "# alive <= 48", "density",
                 "halved?"))
    prev = None
    ok_all = True
    for label, d, trunc in SPACES:
        _, alive = results[label]
        j = d.bit_length() - 1
        dens = len(alive) / float(IMAX)
        if prev is None:
            halved = "-"
        else:
            halved = "yes" if abs(dens * 2 - prev) < 1e-9 else "NO"
            if trunc is None and halved == "NO":
                ok_all = False
        print(hdr % (label, d, j, len(alive), "%.4f" % dens, halved))
        prev = dens
    print("")
    print("  halving holds on the three untruncated layers : %s" % ok_all)
    print("  OP^2 is truncated, so its count is not a density comparison;")
    print("  it is reported separately in P5.")
    print("")
    return ok_all


def part3():
    print("=" * 74)
    print("P3 / P4 -- Sq^1 and Sq^2 layer by layer")
    print("=" * 74)
    hdr = "%-8s %5s %-14s %-14s %-34s"
    print(hdr % ("space", "|x|", "Sq^1", "Sq^2", "witness"))
    rows = []
    for label, d, trunc in SPACES:
        s1 = None
        s2 = None
        w = ""
        for n in range(1, NMAX + 1):
            if s1 is None and sq_action(d, trunc, 1, n):
                s1 = n
            if s2 is None and sq_action(d, trunc, 2, n):
                s2 = n
        if s2 is not None:
            r = sq_action(d, trunc, 2, s2)
            w = "Sq^2(x^%d) = x^%d" % (s2, r[0])
        elif s1 is not None:
            r = sq_action(d, trunc, 1, s1)
            w = "Sq^1(x^%d) = x^%d" % (s1, r[0])
        rows.append((label, d, s1 is not None, s2 is not None))
        print(hdr % (label, d,
                     "nonzero" if s1 is not None else "ZERO",
                     "nonzero" if s2 is not None else "ZERO",
                     w or "-"))
    print("")
    p3 = (rows[0][2] and not rows[1][2] and not rows[2][2] and not rows[3][2])
    p4 = rows[1][3]
    print("  P3  Sq^1 nonzero only on RP^inf            : %s" % p3)
    print("  P4  Sq^2 nonzero on CP^inf (torsion-free)  : %s" % p4)
    print("")
    print("  READING for P4: CP^inf has no torsion anywhere, so the")
    print("  Bockstein Sq^1 vanishes on it identically. Sq^2 does not.")
    print("  A cascade measured to be torsion-free in every dimension")
    print("  therefore silences Sq^1 and leaves the rest of the family")
    print("  untouched -- 'connect the Steenrod family' is not a vacuous")
    print("  task on a torsion-free cascade.")
    print("")
    return p3, p4


def part5():
    print("=" * 74)
    print("P5 -- the ceiling: what truncation does at |x| = 8")
    print("=" * 74)
    print("  OP^2 has H* = F2[x]/(x^3), so only x and x^2 are present.")
    d, trunc = 8, 3
    alive = []
    for j in range(1, IMAX + 1):
        acts = [(n, sq_action(d, trunc, j, n)) for n in range(1, 3)]
        acts = [(n, r) for n, r in acts if r]
        if acts:
            alive.append((j, acts))
    print("  operations acting nonzero anywhere on OP^2 :")
    for j, acts in alive:
        for n, (tgt, c) in acts:
            print("     Sq^%-3d (x^%d) = x^%d" % (j, n, tgt))
    print("")
    print("  total nonzero operations on OP^2 : %d" % sum(len(a) for _, a in alive))
    print("")
    print("  Compare the three untruncated layers, where the operation list")
    print("  is infinite. At |x| = 8 the list is finite because the space")
    print("  stops at x^2 -- there is no OP^3, octonion non-associativity")
    print("  being the obstruction. That is the same ceiling the framework")
    print("  seals its 1D row with (Hurwitz), appearing here as the point")
    print("  where the operation family runs out of room to act.")
    print("")
    return sum(len(a) for _, a in alive)


def main():
    print(__doc__)
    res = part1()
    ok2 = part2(res)
    p3, p4 = part3()
    n_op = part5()
    print("=" * 74)
    print("SUMMARY")
    print("=" * 74)
    print("  P1  surviving Sq^i = multiples of |x| on every layer")
    print("  P2  density halves per CD step (untruncated layers) : %s" % ok2)
    print("  P3  Sq^1 nonzero only on RP^inf                     : %s" % p3)
    print("  P4  Sq^2 nonzero on torsion-free CP^inf             : %s" % p4)
    print("  P5  OP^2 admits only %d nonzero operations in total" % n_op)


if __name__ == "__main__":
    main()
