"""The complete classification of transitive PSL(2,7)-sets, and which of the
tree's coincidences it settles.

Context.  Every combinatorial object attached to the Klein quartic is a set
acted on by Aut = PSL(2,7) = GL(3,2), order 168.  So the complete list of
transitive actions IS the subgroup lattice up to conjugacy, and a size n admits
exactly one transitive action up to isomorphism precisely when the subgroups of
order 168/n form a single conjugacy class.

Tonight that lemma was used once, for n = 8: subgroups of order 21 are the
Sylow 7 normalisers, one class, so every transitive 8-set is G/F21.  This run
computes the whole table at once, because the tree is full of numbers that are
indices of this group and several of them are registered as 撞脸 with no
verdict:

  互洽（二）:288  "SAME-84": 84 zero-divisor configurations and the 84 edges of
                 the Klein quartic, claimed isomorphic as PSL(2,7)-sets with
                 stabiliser Z_2.
  维度树 H.7     the 56 faces split into 8 coset copies under a subgroup of
                 order 21 -- the same 8 as tonight's geometric 8.
  S⁰串联:3148    "56 撞脸": the 56 spreads of PG(3,2), the 56 faces of the
                 Klein quartic, and two more 56s, registered unwelded.
  同名登记 §9    "24 三个", three different 24s.

Predictions registered before the run.
  P1  Index 8 (order 21): one class.  Already established tonight; it appears
      here as a consistency check of the enumerator.
  P2  Index 84 (order 2): one class, because all involutions of PSL(2,7) are
      conjugate.  That would UPGRADE the SAME-84 claim from an assertion to a
      consequence, given transitivity and stabiliser order 2.
  P3  Index 56 (order 3): one class (Sylow 3), so the 56s that are transitive
      G-sets with stabiliser of order 3 must be isomorphic.
  P4  Index 7 (order 24): TWO classes.  PSL(2,7) has two conjugacy classes of
      S_4, and they are exchanged by the outer automorphism.  So there are two
      non-isomorphic transitive 7-sets -- the points and the lines of the Fano
      plane.  This is the same point/line duality measured earlier tonight, now
      appearing as a subgroup-lattice fact.  Failure would be one class, which
      would contradict the whole evening.
  P5  Index 42 (order 4): more than one class, since cyclic 4 and Klein four
      are not conjugate.  So a bare "42" does NOT determine the object.

GATE G1 (measure).  All subgroups of GL(3,2), enumerated by closure, grouped
into conjugacy classes.

GATE G2 (measure).  For each index n, the number of conjugacy classes of
subgroups of order 168/n; n is a "rigid" size when that number is 1.

GATE G3 (control, must break).  The enumerator must reproduce known facts: the
total subgroup count of PSL(2,7) is 179, in 15 conjugacy classes, and the two
classes of order 24 must appear.  If the enumerator misses them, every verdict
below is void.

GATE G4 (measure).  The verdict table for the numbers the tree actually uses:
7, 8, 14, 21, 24, 28, 42, 56, 84.

GATE G5 (measure).  For the two classes of order 24, whether the outer
automorphism (inverse transpose) exchanges them -- the mechanism behind the
point/line duality.

Scope.  GL(3,2) as 3x3 invertible matrices over F2; exact enumeration.
"""

import sys

sys.stdout.reconfigure(encoding="utf-8")

OUT = []


def say(s=""):
    OUT.append(str(s))
    print(s)


def mat_mul(A, B):
    return tuple(tuple(sum(A[i][k] * B[k][j] for k in range(3)) % 2
                       for j in range(3)) for i in range(3))


def mat_inv(A):
    M = [list(A[i]) + [1 if i == j else 0 for j in range(3)] for i in range(3)]
    r = 0
    for c in range(3):
        piv = next((i for i in range(r, 3) if M[i][c]), None)
        if piv is None:
            return None
        M[r], M[piv] = M[piv], M[r]
        for i in range(3):
            if i != r and M[i][c]:
                M[i] = [(M[i][k] + M[r][k]) % 2 for k in range(6)]
        r += 1
    return tuple(tuple(M[i][3:]) for i in range(3))


def transpose(A):
    return tuple(tuple(A[j][i] for j in range(3)) for i in range(3))


MATS = []
for bits in range(512):
    A = tuple(tuple((bits >> (3 * i + j)) & 1 for j in range(3)) for i in range(3))
    if mat_inv(A) is not None:
        MATS.append(A)
ID = tuple(tuple(1 if i == j else 0 for j in range(3)) for i in range(3))
G = set(MATS)


def sigma(A):
    return transpose(mat_inv(A))


def closure(gens):
    S = {ID}
    frontier = [ID]
    gl = list(gens)
    while frontier:
        nxt = []
        for a in frontier:
            for g in gl:
                b = mat_mul(a, g)
                if b not in S:
                    S.add(b)
                    nxt.append(b)
        frontier = nxt
    return frozenset(S)


say("=" * 74)
say("EVERY TRANSITIVE SET OF THE KLEIN GROUP")
say("=" * 74)
say("  G = GL(3,2) = PSL(2,7) = Aut(Klein quartic), order %d" % len(MATS))

say()
say("-" * 74)
say("GATE G1 (measure): enumerate all subgroups")
say("-" * 74)
subs = {frozenset([ID])}
frontier = {frozenset([ID])}
while frontier:
    new = set()
    for H in frontier:
        for g in MATS:
            if g in H:
                continue
            K = closure(list(H) + [g])
            if K not in subs:
                new.add(K)
    subs |= new
    frontier = new
say("  total subgroups found : %d" % len(subs))

# conjugacy classes of subgroups
classes = []
seen = set()
for H in subs:
    if H in seen:
        continue
    orb = set()
    for g in MATS:
        gi = mat_inv(g)
        orb.add(frozenset(mat_mul(mat_mul(g, h), gi) for h in H))
    classes.append((len(next(iter([H]))), sorted(orb, key=lambda s: sorted(s))[0], orb))
    seen |= orb
say("  conjugacy classes of subgroups : %d" % len(classes))

say()
say("-" * 74)
say("GATE G3 (control, must break): known facts about PSL(2,7)")
say("-" * 74)
say("  total subgroups : %d  (literature: 179)" % len(subs))
say("  conjugacy classes : %d  (literature: 15)" % len(classes))
from collections import Counter
by_order = Counter()
for order, rep, orb in classes:
    by_order[order] += 1
say("  classes of order 24 : %d  (literature: 2, the two classes of S_4)"
    % by_order.get(24, 0))
ok = (len(subs) == 179 and len(classes) == 15 and by_order.get(24, 0) == 2)
say("  => %s" % ("rejected : the enumerator reproduces all three known facts"
                 if ok else "ENUMERATOR DISAGREES WITH LITERATURE, verdicts void"))

say()
say("-" * 74)
say("GATE G2 + G4 (measure): the verdict table")
say("-" * 74)
say("  index n   subgroup order   classes   transitive n-set unique?")
tree_numbers = [7, 8, 14, 21, 24, 28, 42, 56, 84, 168]
for n in tree_numbers:
    if 168 % n:
        continue
    o = 168 // n
    c = by_order.get(o, 0)
    verdict = ("UNIQUE" if c == 1 else
               ("%d NON-ISOMORPHIC" % c if c > 1 else "no subgroup of that order"))
    say("  %6d   %14d   %7d   %s" % (n, o, c, verdict))
say()
say("  all orders present, for completeness:")
for o in sorted(by_order):
    say("    order %3d : %d class(es)   -> index %s"
        % (o, by_order[o], 168 // o if 168 % o == 0 else "-"))

say()
say("-" * 74)
say("GATE G5 (measure): does the outer automorphism exchange the two 24s")
say("-" * 74)
c24 = [(rep, orb) for order, rep, orb in classes if order == 24]
if len(c24) == 2:
    A, B = c24[0][1], c24[1][1]
    imgA = frozenset(sigma(h) for h in next(iter(A)))
    say("  class A contains %d subgroups, class B contains %d"
        % (len(A), len(B)))
    say("  sigma of a member of A lands in : %s"
        % ("A" if imgA in A else ("B" if imgA in B else "neither")))
    say("  => %s"
        % ("the outer automorphism EXCHANGES the two classes: that is exactly"
           " the point/line duality, appearing here as a fact about subgroups"
           if imgA in B else "the outer automorphism preserves the classes"))
else:
    say("  expected 2 classes of order 24, found %d" % len(c24))

say()
say("=" * 74)
say("READING")
say("=" * 74)
say("  A size n admits ONE transitive action up to isomorphism exactly when the")
say("  subgroups of order 168/n form a single conjugacy class.  The table above")
say("  is therefore a verdict machine for every coincidence in the tree whose")
say("  two sides are transitive PSL(2,7)-sets of the same size: same size plus")
say("  rigid index means the same object, no map needs constructing.")
say("  Where the index is NOT rigid, equality of size proves nothing and the")
say("  registration must stay unwelded.")

with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(OUT) + "\n")
