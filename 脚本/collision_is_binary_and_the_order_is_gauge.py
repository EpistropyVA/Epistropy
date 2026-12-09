"""
collision_is_binary_and_the_order_is_gauge.py

Two claims are put under test.  Both are structural proposals about where the
datum that a chain complex lacks actually comes from.

  CLAIM A.  The extra datum is not injected from outside the set.  It is
  produced by elements of the set meeting each other.  Translated: the
  boundary operator is UNARY (one cell in, its faces out) while the cup
  product is BINARY (two cochains in, one out).  If that is right then the
  content of the cup product must be invariant under the choice that makes
  the binary operation writable at chain level -- the total order on the
  vertices -- and that choice must be gauge, not content.

  CLAIM B.  The order datum cannot be carried by the axis-S^0's of the join
  (S^0)^{*j} = S^{j-1} of S0串联 1b.27, because it is pairwise, not per-axis.

Registered predictions, written before the run:

  P4  ORDER IS GAUGE, PAIRING RANK IS CONTENT.  Sweeping every total order on
      the vertices of a fixed triangulation, the Alexander-Whitney cup
      product matrix on H^1 changes, but its rank does not.  FAIL if any
      ordering gives a different rank.

  P5  THE MATRIX REALLY DOES MOVE.  More than one distinct matrix occurs in
      the sweep.  If exactly one occurs, the order was never a choice here
      and P4 is vacuous -- an empty gate.  This is the anti-vacuity arm and
      it is reported whatever it says.

  P6  THE ORDER DATUM IS PAIRWISE AND NOT LINEAR.  log2(j!) > j for j >= 4,
      so j axis-bits cannot address it; and the set of consistent pairwise
      assignments (transitive tournaments) is neither an F_2-subspace nor a
      coset of one inside F_2^{C(j,2)}.  Either half failing refutes P6.

The pairing ranks 2 (torus) and 0 (wedge) are ALREADY in the corpus
(S0串联 1b.27, v489).  They are reproduced here as a control, not offered as
a second witness.  The new measurement is the sweep over orderings.

Ground field F_2 throughout.
"""

import sys
import io
import itertools
from math import factorial, log2

sys.stdout.reconfigure(encoding='utf-8')

OUT = []


def say(s=""):
    print(s)
    OUT.append(s)


# ---------------------------------------------------------------- F_2 linear algebra
def rref(rows):
    basis = []
    for r in rows:
        for b in basis:
            r = min(r, r ^ b)
        if r:
            basis.append(r)
            basis.sort(reverse=True)
    return basis


def dim(rows):
    return len(rref(rows))


def reduce_by(v, basis):
    for b in basis:
        v = min(v, v ^ b)
    return v


def kernel(vectors, nbits):
    """vectors[i] = image of basis vector i, as a bitmask.  Returns a basis of
    the kernel, as bitmasks over the source index set."""
    # augmented elimination: track combinations
    rows = [(vectors[i], 1 << i) for i in range(nbits)]
    piv = []
    ker = []
    for img, comb in rows:
        for pimg, pcomb in piv:
            if min(img, img ^ pimg) != img:
                img, comb = img ^ pimg, comb ^ pcomb
        # re-reduce properly
        cur_i, cur_c = img, comb
        for pimg, pcomb in piv:
            if cur_i ^ pimg < cur_i:
                cur_i, cur_c = cur_i ^ pimg, cur_c ^ pcomb
        if cur_i == 0:
            ker.append(cur_c)
        else:
            piv.append((cur_i, cur_c))
            piv.sort(key=lambda t: -t[0])
    return rref(ker)


# ---------------------------------------------------------------- complexes
def torus_7():
    """The 7-vertex minimal triangulation of T^2 (Moebius).  f = (7, 21, 14)."""
    faces = set()
    for i in range(7):
        faces.add(tuple(sorted(((i) % 7, (i + 1) % 7, (i + 3) % 7))))
        faces.add(tuple(sorted(((i) % 7, (i + 2) % 7, (i + 3) % 7))))
    return 7, sorted(faces)


def wedge_S1_S1_S2():
    """S^1 v S^1 v S^2 as a simplicial complex, all three wedged at vertex 0.
    Two triangle-circles (0,1,2) and (0,3,4) as 1-cycles, plus the boundary of
    the tetrahedron on (0,5,6,7)."""
    faces = [tuple(sorted(t)) for t in
             [(0, 5, 6), (0, 5, 7), (0, 6, 7), (5, 6, 7)]]
    return 8, sorted(set(faces))


def edges_of(nv, faces, extra_edges=()):
    E = set()
    for f in faces:
        for a, b in itertools.combinations(f, 2):
            E.add((a, b))
    for e in extra_edges:
        E.add(tuple(sorted(e)))
    return sorted(E)


# ---------------------------------------------------------------- cochain complex
def cochain_data(nv, faces, extra_edges=()):
    E = edges_of(nv, faces, extra_edges)
    ei = {e: i for i, e in enumerate(E)}
    fi = {f: i for i, f in enumerate(faces)}

    # delta^0 : C^0 -> C^1,  (df)(a,b) = f(a) + f(b)     (order-free over F_2)
    d0 = []
    for v in range(nv):
        m = 0
        for e, i in ei.items():
            if v in e:
                m |= 1 << i
        d0.append(m)

    # delta^1 : C^1 -> C^2,  (da)(v0v1v2) = a(v0v1)+a(v0v2)+a(v1v2)
    d1 = []
    for e in E:
        m = 0
        for f, j in fi.items():
            if e[0] in f and e[1] in f:
                m |= 1 << j
        d1.append(m)

    return E, ei, faces, fi, d0, d1


def cohomology_basis(nv, E, ei, faces, fi, d0, d1):
    Z1 = kernel(d1, len(E))
    B1 = rref(d0)
    H1 = []
    cur = list(B1)
    for z in Z1:
        if reduce_by(z, cur) != 0:
            H1.append(z)
            cur = rref(cur + [z])
    B2 = rref(d1)
    H2dim = len(faces) - dim(B2)
    return Z1, B1, H1, B2, H2dim


# ---------------------------------------------------------------- AW cup product
def cup_matrix(order, ei, faces, H1, B2):
    """AW: (a cup b)[v0v1v2] = a(v0v1) * b(v1v2), vertices of each face sorted
    by the given order.

    Returns a pair (chain, klass):
      chain -- the raw 2-cochains a cup b, one per (a,b), BEFORE quotienting.
               This is the chain-level object and it is what the ordering can
               move.
      klass -- the same entries read in H^2, i.e. modulo im delta^1.  This is
               the cohomology class.
    """
    cut = []
    for j, f in enumerate(faces):
        v0, v1, v2 = sorted(f, key=lambda v: order[v])
        cut.append((ei[tuple(sorted((v0, v1)))], ei[tuple(sorted((v1, v2)))]))
    chain, klass = [], []
    for a in H1:
        crow, krow = [], []
        for b in H1:
            m = 0
            for j, (e01, e12) in enumerate(cut):
                if (a >> e01 & 1) and (b >> e12 & 1):
                    m |= 1 << j
            crow.append(m)
            krow.append(1 if reduce_by(m, B2) != 0 else 0)
        chain.append(tuple(crow))
        klass.append(tuple(krow))
    return tuple(chain), tuple(klass)


def f2_rank(mat):
    return dim([sum(v << i for i, v in enumerate(r)) for r in mat])


# ================================================================ run
say("=" * 76)
say("collision_is_binary_and_the_order_is_gauge.py -- measured output")
say("=" * 76)
say()

say("-" * 76)
say("SETUP -- the two complexes, rebuilt here from their face lists")
say("-" * 76)
cases = []
for name, builder, extra in (("T^2 (7-vertex minimal)", torus_7, ()),
                             ("S^1 v S^1 v S^2", wedge_S1_S1_S2,
                              ((0, 1), (0, 2), (1, 2), (0, 3), (0, 4), (3, 4)))):
    nv, faces = builder()
    E, ei, faces, fi, d0, d1 = cochain_data(nv, faces, extra)
    Z1, B1, H1, B2, H2dim = cohomology_basis(nv, E, ei, faces, fi, d0, d1)
    chi = nv - len(E) + len(faces)
    say()
    say("  %s" % name)
    say("    f-vector      : (%d, %d, %d)   chi = %d" % (nv, len(E), len(faces), chi))
    say("    dim H^1 (F_2) : %d" % len(H1))
    say("    dim H^2 (F_2) : %d" % H2dim)
    cases.append((name, nv, E, ei, faces, fi, d0, d1, B2, H1, H2dim))

say()
say("  Control: both carry dim H^1 = 2 and dim H^2 = 1 over F_2, so the")
say("  additive ledger cannot tell them apart.  That is the corpus reading of")
say("  S0串联 1b.27 and it is reproduced, not re-witnessed.")
say()

# ---------------------------------------------------------------- P4 / P5
say("-" * 76)
say("P4 / P5  SWEEP EVERY TOTAL ORDER ON THE VERTICES")
say("-" * 76)
say("For each of the n! orderings the AW cut is recomputed from scratch and")
say("the H^1 x H^1 -> H^2 matrix is read off.  Nothing about invariance is")
say("assumed; the ranks are collected and counted.")
say()
say("  Two things are counted separately and this separation is the point:")
say("    CHAIN level -- the raw 2-cochain a cup b, one per pair of H^1 reps")
say("    CLASS level -- the same thing read modulo im delta^1")
say()
say("  complex                     orderings   distinct chain   distinct class   ranks")
p4 = True
fibres = {}
for (name, nv, E, ei, faces, fi, d0, d1, B2, H1, H2dim) in cases:
    chains, klasses = {}, {}
    for perm in itertools.permutations(range(nv)):
        order = [0] * nv
        for pos, v in enumerate(perm):
            order[v] = pos
        c, k = cup_matrix(order, ei, faces, H1, B2)
        chains[c] = chains.get(c, 0) + 1
        klasses[k] = klasses.get(k, 0) + 1
    ranks = sorted({f2_rank(k) for k in klasses})
    say("  %-26s %10d %16d %16d   %s"
        % (name, factorial(nv), len(chains), len(klasses), ranks))
    if len(klasses) != 1:
        p4 = False
    fibres[name] = (factorial(nv), chains, len(klasses))
say()
say("  verdict P4 : %s" % ("PASS -- the class, and so the rank, is constant"
                           if p4 else "FAIL -- the class moves with the ordering"))
say()
say("  verdict P5, reported PER COMPLEX because a single AND would hide the")
say("  reason one of the arms is flat:")
for name, (tot, chains, nk) in fibres.items():
    if len(chains) > 1:
        say("    %-26s PASS -- %d chain-level values over %d orderings"
            % (name, len(chains), tot))
    else:
        say("    %-26s VACUOUS -- one chain value over %d orderings; the cup"
            % (name, tot))
        say("    %-26s product is identically zero at chain level here, so"
            % "")
        say("    %-26s there is nothing for the ordering to move." % "")
say()
say("  Note on gate design: an earlier version of this script compared only")
say("  the class level and found one matrix over 5040 orderings.  That is a")
say("  PASS with zero discriminating power -- the quantity being checked for")
say("  invariance had no way to vary.  The chain-level count is the arm that")
say("  makes the invariance statement carry content.")
say()
say("-" * 76)
say("THE FIBRES -- is the map 'ordering -> chain-level value' regular")
say("-" * 76)
say("If the orderings that give the same chain-level cochain formed the")
say("cosets of a subgroup of S_n, every fibre would have the same size and")
say("that size would divide n!.  The sizes are counted, not assumed.")
for name, (tot, chains, nk) in fibres.items():
    if len(chains) < 2:
        continue
    sizes = {}
    for v in chains.values():
        sizes[v] = sizes.get(v, 0) + 1
    say()
    say("  %s   (n! = %d, distinct values = %d)" % (name, tot, len(chains)))
    say("    fibre size   how many fibres   size x count")
    for s in sorted(sizes):
        say("    %10d %16d %14d" % (s, sizes[s], s * sizes[s]))
    say("    sum = %d   (must equal n! = %d) : %s"
        % (sum(s * c for s, c in sizes.items()), tot,
           sum(s * c for s, c in sizes.items()) == tot))
    uniform = len(sizes) == 1
    divides = all(tot % s == 0 for s in sizes)
    say("    all fibres the same size : %s" % uniform)
    say("    every fibre size divides n! : %s" % divides)
    say("    n! / (number of values) = %.4f  -- an integer : %s"
        % (tot / len(chains), tot % len(chains) == 0))
    say("    verdict : %s"
        % ("REGULAR -- consistent with a subgroup quotient" if uniform else
           "IRREGULAR -- the fibres are not all the same size, so the"
           " orderings that agree are not the cosets of a subgroup"))
say()
say("  Reading: the total order is what makes the binary operation writable")
say("  at chain level.  If it moves the chain and not the class, it is gauge.")
say("  Then the datum a chain complex lacks is not the ordering -- the")
say("  ordering is the coordinate.  The datum is that a binary operation")
say("  exists at all: two elements meeting, not one element decaying.")
say()

# ---------------------------------------------------------------- arity count
say("-" * 76)
say("ARITY -- how much data a unary and a binary operation can hold")
say("-" * 76)
say("On a set of n elements: a unary map is one of n^n; a binary one of")
say("n^(n^2).  The exponent is the count of INPUT SLOTS, so the gap between")
say("the two ledgers is not a constant, it grows with the set.")
say()
say("   n     log2(#unary)     log2(#binary)      ratio")
for n in (2, 3, 4, 5, 6, 7, 8):
    u = n * log2(n)
    b = n * n * log2(n)
    say("  %2d  %14.2f %17.2f %10.1f" % (n, u, b, b / u))
say()
say("  Reading: binary/unary = n exactly.  Nothing is added from outside the")
say("  set; the second slot is filled by the set itself.")
say()

# ---------------------------------------------------------------- P6
say("-" * 76)
say("P6  IS THE ORDER DATUM CARRIABLE BY THE JOIN'S AXIS-S^0's")
say("-" * 76)
say("(S^0)^{*j} = S^{j-1} spends one S^0 per axis, so it offers j bits.")
say("A total order on j elements costs log2(j!) bits and is presented by")
say("C(j,2) pairwise bits.  Both numbers are counted, not asserted.")
say()
say("   j    axis bits j    log2(j!)     pairwise C(j,2)    j! fits in j bits")
p6a = True
for j in range(2, 9):
    lb = log2(factorial(j))
    fits = lb <= j
    if j >= 4 and fits:
        p6a = False
    say("  %2d %12d %12.2f %17d %20s" % (j, j, lb, j * (j - 1) // 2, fits))
say()
say("  first j where log2(j!) exceeds j : %d"
    % next(j for j in range(2, 20) if log2(factorial(j)) > j))
say()
say("Linearity of the consistent pairwise assignments.  A pairwise assignment")
say("is a tournament: one bit per unordered pair.  It globalises to a total")
say("order exactly when it is transitive.  Question: do the transitive ones")
say("form an F_2-subspace of F_2^{C(j,2)}, or a coset of one?")
say()
say("   j   tournaments   transitive = j!   XOR-closed   coset of a subspace")
p6b = True
for j in (3, 4, 5):
    pairs = list(itertools.combinations(range(j), 2))
    npair = len(pairs)
    trans = []
    for perm in itertools.permutations(range(j)):
        pos = {v: i for i, v in enumerate(perm)}
        m = 0
        for k, (a, b) in enumerate(pairs):
            if pos[a] < pos[b]:
                m |= 1 << k
        trans.append(m)
    trans = sorted(set(trans))
    closed = all((x ^ y) in set(trans) for x in trans for y in trans)
    base = trans[0]
    shifted = set(x ^ base for x in trans)
    is_coset = all((x ^ y) in shifted for x in shifted for y in shifted)
    if closed or is_coset:
        p6b = False
    say("  %2d %13d %17d %12s %21s"
        % (j, 1 << npair, len(trans), closed, is_coset))
say()
say("  verdict P6 : %s"
    % ("PASS -- pairwise, over budget for j>=4, and not linear"
       if (p6a and p6b) else
       "FAIL -- %s" % ("budget arm failed" if not p6a else "linearity arm failed")))
say()

say("-" * 76)
say("THE IRREGULAR PART -- what the failure set looks like")
say("-" * 76)
say("Tournaments that do NOT globalise are exactly those containing a")
say("3-cycle.  Their count and their share are measured below, together with")
say("the check that they are not a subspace either (0 is transitive, so the")
say("failure set cannot contain 0 and cannot be a subspace by that alone --")
say("the sizes are reported so the shape is visible).")
say()
say("   j   total     globalise   fail      fail share   is fail a power of 2")
for j in (3, 4, 5, 6):
    pairs = list(itertools.combinations(range(j), 2))
    tot = 1 << len(pairs)
    good = factorial(j)
    bad = tot - good
    pow2 = (bad & (bad - 1)) == 0 if bad else True
    say("  %2d %8d %12d %8d %13.4f %19s"
        % (j, tot, good, bad, bad / tot, pow2))
say()
say("  Reading: the globalising set has size j!, which is not a power of 2")
say("  for j >= 3.  A subspace or coset of F_2^{C(j,2)} has size a power of")
say("  2.  So the consistent pairwise data is not an F_2-linear object, and")
say("  cannot be a set of independent axis-S^0's.  The kernel of 'pairwise")
say("  data -> global order' is not a subgroup; it is irregular.")
say()

say("=" * 76)
say("NOT SETTLED HERE")
say("=" * 76)
say("- P4 says the rank survives every reordering of THESE two complexes at")
say("  degree (1,1).  It is not a proof of order-independence of the cup")
say("  product, which is a standard theorem; the sweep is a check that the")
say("  implementation agrees with it, plus a measurement of how much the")
say("  chain-level matrix moves.")
say("- P6 shows the order datum is not carriable by j independent axis-S^0's.")
say("  It does NOT construct what does carry it, and it does not identify")
say("  the AW front/back S^0 with any object in the join.  The open item of")
say("  S0串联 1b.27 stays open; what changes is that one candidate answer")
say("  (same object as an axis-S^0) is now excluded with a mechanism.")
say("- 'elements colliding' is modelled here as 'the operation is binary'.")
say("  No dynamics, no time and no evaluation order enter the computation.")
say("- The arity table counts operations on a bare set.  It is a budget, not")
say("  a claim that the cup product uses all of it.")

with io.open("collision_is_binary_and_the_order_is_gauge_results.txt", "w",
             encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
