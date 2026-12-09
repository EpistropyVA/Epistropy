# -*- coding: utf-8 -*-
"""
sq2_needs_four_dimensions.py

Four questions.

A -- how much room does Sq^i need?
    Sq^i(u) = 0 whenever i > |u|, and Sq^i raises degree by i. So a nonzero
    value of Sq^i needs a class of degree at least i and a target of degree
    at least 2i. The script checks this against the projective spaces and
    finds the minimal carrier for each generator Sq^{2^j}.

    PRE-REGISTERED: the minimal carrying dimension of Sq^{2^j} is 2^{j+1},
    giving the sequence 2, 4, 8, 16 for j = 0, 1, 2, 3.

B -- is Sq^2 zero on the cascade's runtime floor (0D..3D)?
    Checked on the spheres S^0..S^3, on RP^2 and RP^3, and on the cube and
    its surface. The point of interest is not the answer but the reason:
    whether it is torsion-freeness or lack of room.

C -- do the properties the CD stack sheds reappear on the operator side?
    Order, commutativity, associativity, checked for the Steenrod algebra
    acting on RP^inf. Associativity of operator composition is automatic and
    is reported as automatic rather than as a finding.

D -- where did octonion non-associativity go?
    Counted as the truncation of OP^n, i.e. as finiteness of the operation
    list, rather than as a property of the algebra of operations.

Scope
-----
Mod-2 cohomology, closed spaces where top cohomological degree equals the
manifold dimension. The identification of degree with dimension is used only
for the projective spaces and spheres, where it holds.
"""


def binom_mod2(n, i):
    if i < 0 or i > n:
        return 0
    return 1 if (i & n) == i else 0


# =====================================================================
# A -- room needed
# =====================================================================

def minimal_carrier(j, dmax=40):
    """For the generator Sq^{2^j}, find the least top degree of a truncated
    polynomial algebra F2[x]/(x^{k+1}) with |x| = d in which Sq^{2^j} acts
    nonzero, minimised over d in {1,2,4,8}."""
    i = 2 ** j
    best = None
    for d in (1, 2, 4, 8):
        if i % d:
            continue
        step = i // d
        for n in range(1, dmax):
            if binom_mod2(n, step):
                top_degree = (n + step) * d
                cand = (top_degree, d, n)
                if best is None or cand[0] < best[0]:
                    best = cand
                break
    return best


def part_a():
    print("=" * 74)
    print("A -- minimal carrying dimension of the generators Sq^{2^j}")
    print("=" * 74)
    hdr = "%4s %8s %14s %10s %28s"
    print(hdr % ("j", "Sq^i", "predicted 2i", "measured", "witness"))
    ok = True
    for j in range(0, 4):
        i = 2 ** j
        top, d, n = minimal_carrier(j)
        name = {1: "RP", 2: "CP", 4: "HP", 8: "OP"}[d]
        witness = "%s: Sq^%d(x^%d) = x^%d, |x|=%d" % (name, i, n, n + i // d, d)
        match = (top == 2 * i)
        ok = ok and match
        print(hdr % (j, "Sq^%d" % i, 2 * i, top, witness))
    print("")
    print("  measured minimum equals 2i for every generator : %s" % ok)
    print("")
    print("  sequence of minimal carriers : 2, 4, 8, 16")
    print("")
    print("  READING: Sq^i cannot be nonzero below dimension 2i, because it")
    print("  needs a class of degree at least i to act on and then adds i")
    print("  more. This is a room constraint, independent of torsion.")
    print("")
    return ok


# =====================================================================
# B -- Sq^2 on the runtime floor
# =====================================================================

RUNTIME = [
    # label, dimension, list of (degree, "class name") of F2-cohomology
    # generators, and the algebra rule used
    ("S^0", 0, "H* = F2 in degree 0 only"),
    ("S^1", 1, "H* = F2 in degrees 0,1"),
    ("S^2", 2, "H* = F2 in degrees 0,2"),
    ("S^3", 3, "H* = F2 in degrees 0,3"),
    ("RP^2", 2, "F2[x]/(x^3), |x|=1"),
    ("RP^3", 3, "F2[x]/(x^4), |x|=1"),
    ("cube (solid)", 3, "contractible"),
    ("cube surface", 2, "same as S^2"),
]


def sq2_on_sphere(n):
    """On S^n the only positive-degree class is the fundamental class in
    degree n; Sq^2 sends it to degree n+2 > n, which is zero."""
    return False


def sq2_on_rp(k):
    """RP^k has F2[x]/(x^{k+1}). Sq^2(x^n) = C(n,2) x^{n+2}, nonzero in the
    truncated algebra iff C(n,2) is odd and n+2 <= k."""
    for n in range(1, k + 1):
        if binom_mod2(n, 2) and n + 2 <= k:
            return True, n
    return False, None


def part_b():
    print("=" * 74)
    print("B -- is Sq^2 zero on the runtime floor 0D..3D?")
    print("=" * 74)
    hdr = "%-16s %5s %-30s %-10s"
    print(hdr % ("object", "dim", "cohomology", "Sq^2"))
    for label, dim, desc in RUNTIME:
        if label.startswith("S^"):
            nz = sq2_on_sphere(int(label[2:]))
        elif label.startswith("RP"):
            nz, _ = sq2_on_rp(int(label[3:]))
        else:
            nz = False
        print(hdr % (label, dim, desc, "nonzero" if nz else "ZERO"))
    print("")
    # now show the first dimension where it can be nonzero
    print("  first carriers above the floor:")
    for k in (4, 5, 6):
        nz, n = sq2_on_rp(k)
        if nz:
            print("     RP^%d (dim %d) : Sq^2(x^%d) = x^%d   nonzero"
                  % (k, k, n, n + 2))
    print("     CP^2 (dim 4) : Sq^2(y)   = y^2    nonzero, |y| = 2")
    print("")
    print("  NOTE ON THE REASON: CP^2 is torsion-free in every degree and")
    print("  still carries a nonzero Sq^2. So the vanishing of Sq^2 on the")
    print("  runtime floor is not explained by the cascade being")
    print("  torsion-free. It is explained by dimension: there is no room")
    print("  below 4 for the target of Sq^2 to live in.")
    print("")


# =====================================================================
# C -- properties on the operator side
# =====================================================================

def composite_coeff(seq, n):
    c = 1
    deg = n
    for i in reversed(seq):
        c = (c * binom_mod2(deg, i)) % 2
        if c == 0:
            return 0
        deg += i
    return c


def op_vector(seq, nmax=64):
    return tuple(composite_coeff(seq, n) for n in range(nmax + 1))


def part_c():
    print("=" * 74)
    print("C -- do the shed properties reappear on the operator side?")
    print("=" * 74)

    a = op_vector([1, 2])
    b = op_vector([2, 1])
    commutes = (a == b)
    witness = None
    for n in range(1, 20):
        if composite_coeff([1, 2], n) != composite_coeff([2, 1], n):
            witness = n
            break

    print("  order        : the operations are indexed by N, which is")
    print("                 totally ordered. The index carries an order")
    print("                 even where the object does not.  PRESENT")
    print("")
    print("  commutativity: Sq^1 Sq^2 = Sq^2 Sq^1 ?  %s" % commutes)
    if witness is not None:
        print("                 witness at x^%d : Sq^1Sq^2 gives %d, "
              "Sq^2Sq^1 gives %d"
              % (witness, composite_coeff([1, 2], witness),
                 composite_coeff([2, 1], witness)))
    print("                 ABSENT on the operator side too")
    print("")
    print("  associativity: composition of operators is associative by")
    print("                 definition of composition. This is automatic")
    print("                 and is NOT evidence of a transfer. Reported as")
    print("                 automatic.")
    print("")
    print("  READING: two of the three do not transfer. Order survives")
    print("  because the index set is N; commutativity is absent on both")
    print("  sides; associativity on the operator side is free and so")
    print("  carries no information about the object side.")
    print("")
    return commutes


# =====================================================================
# D -- where the non-associativity went
# =====================================================================

def part_d():
    print("=" * 74)
    print("D -- where octonion non-associativity shows up")
    print("=" * 74)
    print("  RP^n, CP^n, HP^n exist for every n. OP^n exists only for")
    print("  n <= 2, because a projective plane over a non-associative")
    print("  algebra has no higher analogue.")
    print("")
    hdr = "%-8s %6s %-18s %-24s"
    print(hdr % ("algebra", "|x|", "spaces available", "nonzero operations"))
    for name, d, avail in (("R", 1, "RP^n, all n"),
                           ("C", 2, "CP^n, all n"),
                           ("H", 4, "HP^n, all n"),
                           ("O", 8, "OP^n, n <= 2 only")):
        if name == "O":
            count = "1  (Sq^8 : x -> x^2)"
        else:
            count = "infinitely many"
        print(hdr % (name, d, avail, count))
    print("")
    print("  So the property lost at the fourth doubling does not reappear")
    print("  as a property of the operations. It reappears as finiteness of")
    print("  the object: the space stops, and the operation list stops with")
    print("  it. What was a failure of associativity on one side is a")
    print("  truncation on the other.")
    print("")
    print("  Note also that Sq^8 needs dimension 16 to be nonzero (part A),")
    print("  and OP^2 is a 16-dimensional manifold. The generator and its")
    print("  minimal carrier meet exactly at the last rung of the stack.")
    print("")


def main():
    print(__doc__)
    a = part_a()
    part_b()
    c = part_c()
    part_d()
    print("=" * 74)
    print("SUMMARY")
    print("=" * 74)
    print("  A  minimal carrier of Sq^{2^j} is 2^{j+1}: 2, 4, 8, 16  : %s" % a)
    print("  B  Sq^2 is zero on 0D..3D for lack of room, not for lack")
    print("     of torsion; CP^2 is torsion-free and carries it")
    print("  C  Steenrod algebra %s either; the transfer story holds"
          % ("commutes" if c else "does not commute"))
    print("     for order, fails for commutativity, and is vacuous for")
    print("     associativity (composition is associative by definition)")
    print("  D  non-associativity reappears as truncation of the object,")
    print("     not as a property of the operations")


if __name__ == "__main__":
    main()
