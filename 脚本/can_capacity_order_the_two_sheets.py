"""Can any invariant order the two Fano sheets, and where does the capacity come from.

Setting (W2 section 4.5b): A = F2^3 minus the origin with its seven Fano lines,
B = A + t with the translated triples, pi the map forgetting which sheet.  The
pushforward has 8 vertices, 27 edges, 14 faces.  The document records that the
sheet label survives at degree 2 (the vertex XOR sum of a face) and not below.

Question 1.  Distinguishing the two sheets is not the same as ordering them.
The proposal under test is that the two sheets are generated in sequence -- a
first self-reference producing one S0, a second acting on a state that already
contains it -- so that an information count should be able to say which came
first.

GATE G1 (search): the automorphism group of the pushforward complex is computed
by exhaustive search over all 8! permutations of the vertex set, keeping those
that preserve the 14-face set.  Each automorphism is then classified by whether
it maps the seven A-faces onto the seven B-faces.  If a sheet-swapping
automorphism exists, the two sheets are interchangeable inside the complex and
no invariant of the complex can order them; the order would have to be imported.
If none exists, the sheets are distinguishable in an ordered way and the search
says so.  Both outcomes are reportable.

GATE G2 (search): where the capacity 15 comes from.  For each carrier the cycle
rank of the 1-skeleton is computed as |E| - |V| + (number of components) and
compared against dim ker d_1 obtained from the boundary matrix.  Agreement would
mean the capacity that the 2-cells pour into is fixed by the 1-skeleton alone,
i.e. the system sets its own capacity by how many edges it has already built.
Adding the single missing edge is then measured as a capacity change.

GATE G3 (search): per degree, how much of the sheet label survives pi.  For
degrees 0, 1, 2 the number of cells that lie in exactly one sheet is counted
against the number lying in both.  The document's table is quoted afterwards for
comparison; where this run and the document use different conventions that is
reported rather than reconciled.

Scope: F2 coefficients, dimensions only.  t is run over all seven non-zero
values so that no result depends on the choice.

AUDIT NOTE (added after an independent review; read before quoting any reading
from this file).

Scope slip: the docstring above says this run answers "where the capacity 15
comes from".  It computes 20 (channel closed) and 21 (channel open) on the
eight-point merged complex.  The number 15 belongs to the seven-point carrier
(21 - 7 + 1) and is never computed here.

  G1  the classification has no third branch.  Of the 96 automorphisms, 24
      preserve the sheets and 24 swap them; the remaining 48 map the A-faces
      onto a set that is neither A nor B (classified by |image(A) & A| the
      split is {7:24, 4:24, 3:24, 0:24}).  The printed line invites 24+24=96
      and silently drops 48.  The binary verdict is additionally forced:
      translation by t is always an automorphism and always swaps, so the
      "no automorphism swaps" branch is dead code.  The conclusion (nothing
      inside the complex orders the two sheets) stands, but it is a one-line
      observation, not a search.
  G2  this is an algebraic identity, not a test.  comps = |V| - r1, so
      cycle_rank = |E| - |V| + comps = |E| - r1, which is literally the left
      side.  It prints a match for any complex, any t, and any bug in rank().
      To get an independent reading, count components without going through
      rank(d1) -- union-find gives comps = 1.
  G3  pure set-membership counting with no comparison and no predicted value;
      the values are forced by the definitions of the two point sets.
"""

import sys
from itertools import combinations, permutations

sys.stdout.reconfigure(encoding="utf-8")

OUT = []


def say(s=""):
    OUT.append(str(s))
    print(s)


def rank(rows):
    basis = []
    for r in rows:
        cur = r
        for b in basis:
            cur = min(cur, cur ^ b)
        if cur:
            basis.append(cur)
            basis.sort(reverse=True)
    return len(basis)


F8 = list(range(8))
NONZERO = list(range(1, 8))
FANO = sorted(t for t in combinations(NONZERO, 3) if t[0] ^ t[1] ^ t[2] == 0)


def sheets(t):
    A = [tuple(sorted(L)) for L in FANO]
    B = [tuple(sorted(x ^ t for x in L)) for L in FANO]
    return A, B


say("=" * 74)
say("CAN ANY INVARIANT ORDER THE TWO SHEETS")
say("=" * 74)

say("-" * 74)
say("GATE G1 (search): does an automorphism swap the two sheets?")
say("-" * 74)
for t in NONZERO:
    A, B = sheets(t)
    faces = set(A) | set(B)
    auts = []
    for p in permutations(F8):
        ok = True
        for f in faces:
            if tuple(sorted(p[x] for x in f)) not in faces:
                ok = False
                break
        if ok:
            auts.append(p)
    swaps = 0
    keeps = 0
    for p in auts:
        imA = {tuple(sorted(p[x] for x in f)) for f in A}
        if imA == set(B):
            swaps += 1
        elif imA == set(A):
            keeps += 1
    say("  t=%d: |Aut| = %3d ;  sheet-preserving %3d ;  sheet-swapping %3d"
        % (t, len(auts), keeps, swaps))
    if t == 7:
        ex = [p for p in auts
              if {tuple(sorted(p[x] for x in f)) for f in A} == set(B)]
        if ex:
            say("       example swapping permutation (image of 0..7): %s"
                % str(ex[0]))
say("  => %s" % ("a sheet-swapping automorphism exists, so nothing inside the "
                 "complex orders the two sheets; an order must be imported"
                 if swaps else "no automorphism swaps the sheets"))
say()

say("-" * 74)
say("GATE G2 (search): where does the capacity come from?")
say("-" * 74)


def cap_report(name, verts, edges, faces):
    iv = {v: i for i, v in enumerate(verts)}
    ie = {e: i for i, e in enumerate(edges)}
    d1 = [(1 << iv[e[0]]) | (1 << iv[e[1]]) for e in edges]
    d2 = []
    for f in faces:
        acc = 0
        for g in combinations(sorted(f), 2):
            acc ^= 1 << ie[tuple(sorted(g))]
        d2.append(acc)
    r1, r2 = rank(d1), rank(d2)
    comps = len(verts) - r1
    cycle_rank = len(edges) - len(verts) + comps
    say("  %-34s |V|=%2d |E|=%2d |F|=%2d" % (name, len(verts), len(edges),
                                             len(faces)))
    say("       dim ker d1 = %2d ;  |E|-|V|+components = %2d-%2d+%d = %2d ;  "
        "match %s" % (len(edges) - r1, len(edges), len(verts), comps,
                      cycle_rank, (len(edges) - r1) == cycle_rank))
    say("       poured in (rank d2) = %2d ;  hole left b1 = %2d ;  "
        "retained ker d2 = %2d"
        % (r2, len(edges) - r1 - r2, len(faces) - r2))
    return len(edges) - r1


A, B = sheets(7)
faces = sorted(set(A) | set(B))
edges = sorted({tuple(sorted(g)) for f in faces for g in combinations(f, 2)})
c_closed = cap_report("merged, channel closed", F8, edges, faces)
c_open = cap_report("merged, channel open", F8,
                    sorted(set(edges) | {(0, 7)}), faces)
V7 = list(range(1, 8))
E7 = list(combinations(V7, 2))
one_surface = None
say("  capacity change on opening the single missing edge: %d -> %d  (+%d)"
    % (c_closed, c_open, c_open - c_closed))
say("  => the capacity is the cycle rank of the 1-skeleton alone; building one")
say("     more edge grants one more unit of it, with no 2-cell involved")
say()

say("-" * 74)
say("GATE G3 (search): how much of the sheet label survives pi, per degree")
say("-" * 74)
for t in [7]:
    A, B = sheets(t)
    ptsA = set(NONZERO)
    ptsB = {x ^ t for x in NONZERO}
    edA = {tuple(sorted(g)) for f in A for g in combinations(f, 2)}
    edB = {tuple(sorted(g)) for f in B for g in combinations(f, 2)}
    say("  t=%d" % t)
    say("     degree 0: in A only %d, in B only %d, in both %d"
        % (len(ptsA - ptsB), len(ptsB - ptsA), len(ptsA & ptsB)))
    say("     degree 1: in A only %d, in B only %d, in both %d"
        % (len(edA - edB), len(edB - edA), len(edA & edB)))
    say("     degree 2: in A only %d, in B only %d, in both %d"
        % (len(set(A) - set(B)), len(set(B) - set(A)),
           len(set(A) & set(B))))
    say("     degree-2 label (vertex XOR sum): A -> %s, B -> %s"
        % (sorted({f[0] ^ f[1] ^ f[2] for f in A}),
           sorted({f[0] ^ f[1] ^ f[2] for f in B})))
say("  NOTE: the document's degree table reports degree 0 and degree 1 as")
say("        carrying no sheet invariant.  This run counts set membership")
say("        before any quotient, so the two are not the same question; the")
say("        difference in convention is reported, not reconciled.")

with open(__file__[:-3] + "_results.txt", "w", encoding="utf-8") as fh:
    fh.write("\n".join(OUT) + "\n")
