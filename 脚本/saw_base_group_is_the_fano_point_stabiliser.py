# -*- coding: utf-8 -*-
"""Is the SAW channel base group the same S_4 that stabilises v0 in the Fano
labelling of the SC closed neighbourhood?

Background measured elsewhere: the blocking-channel counts of self-avoiding
walks on the simple-cubic lattice are all divisible by 24, and the determinant
+1 subgroup of O_h (order 24) acts simply transitively on the 24 based directed
unit squares. Abstractly that group is S_4. This file asks which S_4 it is.

Two candidate descriptions of an order-24 group acting on the six lattice
directions:

  A  the rotation subgroup of O_h, i.e. the determinant +1 signed axis
     permutations, acting on the six directions.

  B  the stabiliser of v0 = (1,1,1) inside GL(3, F_2), acting on the six
     nonzero vectors other than (1,1,1), transported to directions through the
     labelling fixed in the framework: x+ = 100, y+ = 010, z+ = 001,
     x- = 011, y- = 101, z- = 110, v0 = 111.

The labelling is taken as given; it is not re-derived here.

Also tested: whether the central inversion of O_h is linear in this labelling
or only affine, and whether the full O_h maps into AGL(3, F_2).

Tetrahedral reading. S_4 is the rotation group of the cube acting on its four
body diagonals, and it is the FULL symmetry group of the tetrahedron, whose
rotation group is only A_4 of order 12. Which of the two is realised here is
decided by whether the 24 elements act with determinant +1 on R^3, so the test
below reports the determinant split explicitly rather than asserting either.

Pre-registered predictions (written before the run):
  Q1  A and B are the same subgroup of Sym(6), not merely isomorphic.
  Q2  the central inversion -I is NOT in the linear group B; it acts on labels
      as v -> v + (1,1,1), an affine translation.
  Q3  A acts transitively on the six directions, and the induced action on the
      three axes is the full S_3.
  Q4  the four objects permuted faithfully by A are the four body diagonals of
      the cube; the kernel of A -> S_3 (axes) has order 4.

A FAIL is reported as a FAIL.
"""

import sys
from itertools import permutations, product

sys.stdout.reconfigure(encoding="utf-8")

DIRS = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
DIR_INDEX = {d: i for i, d in enumerate(DIRS)}

# framework labelling of the SC closed neighbourhood, Fano mechanism section 9
LABEL = {
    0: (1, 0, 0),   # x+
    1: (0, 1, 1),   # x-
    2: (0, 1, 0),   # y+
    3: (1, 0, 1),   # y-
    4: (0, 0, 1),   # z+
    5: (1, 1, 0),   # z-
}
V0 = (1, 1, 1)
LABEL_INV = {v: k for k, v in LABEL.items()}


def det3(M):
    a, b, c = M[0]
    d, e, f = M[1]
    g, h, i = M[2]
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def group_A():
    """Rotation subgroup of O_h as permutations of the six directions."""
    perms = set()
    signed = []
    for p in permutations(range(3)):
        for s in product((1, -1), repeat=3):
            M = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
            for a in range(3):
                M[p[a]][a] = s[p[a]]
            signed.append(M)
    rot = [M for M in signed if det3(M) == 1]
    for M in rot:
        img = []
        for d in DIRS:
            w = tuple(sum(M[r][c] * d[c] for c in range(3)) for r in range(3))
            img.append(DIR_INDEX[w])
        perms.add(tuple(img))
    return perms, rot, signed


def apply_f2(M, v):
    return tuple(sum(M[r][c] * v[c] for c in range(3)) % 2 for r in range(3))


def group_B():
    """Stabiliser of (1,1,1) in GL(3,F_2), as permutations of the six
    directions via the framework labelling."""
    perms = set()
    mats = []
    for bits in product((0, 1), repeat=9):
        M = [list(bits[0:3]), list(bits[3:6]), list(bits[6:9])]
        # invertible over F_2: the three columns must span
        cols = [tuple(M[r][c] for r in range(3)) for c in range(3)]
        span = set()
        for coef in product((0, 1), repeat=3):
            span.add(tuple(sum(coef[j] * cols[j][r] for j in range(3)) % 2
                           for r in range(3)))
        if len(span) != 8:
            continue
        if apply_f2(M, V0) != V0:
            continue
        mats.append(M)
        img = []
        for i in range(6):
            img.append(LABEL_INV[apply_f2(M, LABEL[i])])
        perms.add(tuple(img))
    return perms, mats


def main():
    lines = []
    w = lines.append
    w("SAW channel base group vs the Fano point stabiliser")
    w("")

    A, rot, signed = group_A()
    B, matsB = group_B()

    w("== reading 1: the two groups as permutation groups on the six directions ==")
    w("  |O_h| signed axis maps            = %d" % len(signed))
    w("  |A| = rotation subgroup, det = +1 = %d   distinct perms = %d"
      % (len(rot), len(A)))
    w("  |B| = Stab_GL(3,F_2) of (1,1,1)   = %d   distinct perms = %d"
      % (len(matsB), len(B)))

    w("")
    w("== pre-registered predictions ==")

    q1 = (A == B)
    w("  Q1  A and B are the SAME subgroup of Sym(6) : %s" % ("PASS" if q1 else "FAIL"))
    if not q1:
        w("      |A and B| = %d   |A only| = %d   |B only| = %d"
          % (len(A & B), len(A - B), len(B - A)))

    # inversion
    inv_perm = tuple(DIR_INDEX[tuple(-x for x in d)] for d in DIRS)
    q2 = inv_perm not in B
    lab_shift = all(
        LABEL_INV[tuple((LABEL[i][j] + V0[j]) % 2 for j in range(3))] == inv_perm[i]
        for i in range(6))
    w("  Q2  inversion is not linear, acts as v -> v+(1,1,1) : %s"
      % ("PASS" if (q2 and lab_shift) else "FAIL"))
    w("      inversion in B ? %s    matches the translation by (1,1,1) ? %s"
      % ("yes" if not q2 else "no", "yes" if lab_shift else "no"))

    # transitivity of A on six directions, and induced action on axes
    orbit = {0}
    changed = True
    while changed:
        changed = False
        for p in A:
            for o in list(orbit):
                if p[o] not in orbit:
                    orbit.add(p[o])
                    changed = True
    AXIS = {0: 0, 1: 0, 2: 1, 3: 1, 4: 2, 5: 2}
    axis_perms = set()
    for p in A:
        ap = tuple(AXIS[p[2 * a]] for a in range(3))
        axis_perms.add(ap)
    q3 = (len(orbit) == 6 and len(axis_perms) == 6)
    w("  Q3  A transitive on 6 directions and full S_3 on axes : %s"
      % ("PASS" if q3 else "FAIL"))
    w("      orbit of x+ has size %d ; induced axis permutations = %d"
      % (len(orbit), len(axis_perms)))

    # kernel of A -> S_3
    ker = [p for p in A if tuple(AXIS[p[2 * a]] for a in range(3)) == (0, 1, 2)]
    # action on the four body diagonals of the cube
    DIAG = []
    for s in product((1, -1), repeat=3):
        if s[0] == 1:
            DIAG.append(s)
    diag_perms = set()
    for M in rot:
        img = []
        for dg in DIAG:
            v = tuple(sum(M[r][c] * dg[c] for c in range(3)) for r in range(3))
            if v[0] == -1:
                v = tuple(-x for x in v)
            img.append(DIAG.index(v))
        diag_perms.add(tuple(img))
    q4 = (len(ker) == 4 and len(diag_perms) == 24 and len(DIAG) == 4)
    w("  Q4  kernel(A -> axes) has order 4 and A is faithful on the 4 body diagonals : %s"
      % ("PASS" if q4 else "FAIL"))
    w("      |kernel| = %d ; body diagonals = %d ; distinct diagonal perms = %d"
      % (len(ker), len(DIAG), len(diag_perms)))

    w("")
    w("== reading 2: which S_4 this is, cube or tetrahedron ==")
    w("  every element of A has det +1 on R^3, so on the cube A is the")
    w("  orientation-preserving rotation group.")
    w("  the tetrahedron's rotation group has order 12 (A_4), not 24, so the")
    w("  order-24 group is the tetrahedron's FULL symmetry group T_d, whose")
    w("  odd elements are reflections in R^3 but rotations of the cube.")
    w("  measured: |A| = %d, all det +1 = %s"
      % (len(rot), all(det3(M) == 1 for M in rot)))
    w("  the four permuted objects are the four body diagonals; each body")
    w("  diagonal is a pair {v, v+(1,1,1)} of cube vertices, so the four")
    w("  objects are the cosets of the subgroup {000, 111} in F_2^3.")
    ncos = len(set(frozenset([v, tuple((v[i] + 1) % 2 for i in range(3))])
                   for v in product((0, 1), repeat=3)))
    w("  measured coset count of {000,111} in F_2^3 = %d" % ncos)

    w("")
    w("== reading 3: full O_h and the affine group ==")
    full_perms = set()
    for M in signed:
        img = []
        for d in DIRS:
            v = tuple(sum(M[r][c] * d[c] for c in range(3)) for r in range(3))
            img.append(DIR_INDEX[v])
        full_perms.add(tuple(img))
    w("  |image of full O_h in Sym(6)| = %d" % len(full_perms))
    w("  generated by A together with inversion ? %s"
      % ("yes" if full_perms == {tuple(p[inv_perm[i]] for i in range(6))
                                 for p in A} | A else "no"))

    out = "\n".join(lines)
    print(out)
    with open("saw_base_group_is_the_fano_point_stabiliser_results.txt", "w",
              encoding="utf-8") as f:
        f.write(out + "\n")


if __name__ == "__main__":
    main()
