"""
Action of Aut(D_4) on the three nonzero classes of D_4*/D_4.

SCOPE
  Exact rational arithmetic.  Aut(D_4) is generated explicitly and its induced
  action on {[v], [s], [c]} is censused.  No literature value is assumed; the
  group order and the kernel size are outputs, not inputs.

RECORDED FAILURE PATHS (kept deliberately -- three probes that could not
possibly detect the target, each for a different structural reason)

  F1  Conjugation x -> u x u^{-1} by a unit Hurwitz quaternion of order 3.
      Structurally incapable: conjugation fixes the real axis pointwise, and
      the representative of [v] is (1,0,0,0), which lies on it.  [v] can never
      move, so no 3-cycle can ever be seen.  The accompanying control
      (conjugation by i) was equally degenerate: it also fixed everything, so
      it could not expose the defect either.

  F2  Search over P * T, P an EVEN signed permutation, T the half-integer
      orthogonal matrix.  Structurally incapable: W(D_4) * T is a single coset
      lying over a transposition of S_3, so every element of that coset
      induces a transposition or the identity, never a 3-cycle.

  F3  Generating set {even signed permutations, T}.  Produces a group of order
      384, index 3 in Aut(D_4).  Odd sign changes DO preserve D_4 (flipping one
      coordinate changes the coordinate sum by an even number), and excluding
      them removed exactly the part of the group that carries triality.

  Common shape of F1-F3: the probe was chosen from whatever object was already
  in hand, without first checking that the target lies in the probe's range.
  A probe that cannot fire and a target that is absent give the same reading.

PRE-REGISTERED
  Q1  |Aut(D_4)| = 1152.
  Q2  The induced action on {[v],[s],[c]} is the full S_3.
  Q3  The kernel has order 1152/6 = 192 = |W(D_4)|.
  Q4  Some element of order exactly 3 induces a 3-cycle.
"""

from fractions import Fraction as F
from itertools import permutations, product

half = F(1, 2)
T = tuple(tuple(x) for x in [[half, half, half, half],
                             [half, half, -half, -half],
                             [half, -half, half, -half],
                             [half, -half, -half, half]])
I = tuple(tuple(F(1 if i == j else 0) for j in range(4)) for i in range(4))


def mmul(A, B):
    return tuple(tuple(sum(A[i][k] * B[k][j] for k in range(4))
                       for j in range(4)) for i in range(4))


def app(M, v):
    return tuple(sum(M[i][j] * F(v[j]) for j in range(4)) for i in range(4))


def in_D4(v):
    return all(F(x).denominator == 1 for x in v) and sum(F(x) for x in v) % 2 == 0


REPS = {'v': (F(1), F(0), F(0), F(0)),
        's': (half,) * 4,
        'c': (-half, half, half, half)}


def which(v):
    for k, r in REPS.items():
        if in_D4(tuple(F(a) - F(b) for a, b in zip(v, r))):
            return k
    return '?'


def signed_perms(even_only):
    out = []
    for p in permutations(range(4)):
        for sg in product((1, -1), repeat=4):
            if even_only and sg.count(-1) % 2:
                continue
            P = [[F(0)] * 4 for _ in range(4)]
            for i in range(4):
                P[i][p[i]] = F(sg[i])
            out.append(tuple(tuple(r) for r in P))
    return out


def closure(gens):
    G = {I}
    frontier = [I]
    while frontier:
        nf = []
        for X in frontier:
            for g in gens:
                Y = mmul(X, g)
                if Y not in G:
                    G.add(Y)
                    nf.append(Y)
        frontier = nf
    return G


def order(M):
    X, k = M, 1
    while X != I:
        X = mmul(X, M)
        k += 1
        if k > 64:
            return None
    return k


def sep(t):
    print()
    print("=" * 70)
    print(t)
    print("=" * 70)


sep("F3 (recorded failure) -- generating set missing the odd sign changes")
G_bad = closure([T] + signed_perms(even_only=True))
print(f"  |<W(D_4), T>| = {len(G_bad)}   index in Aut(D_4) = {1152 // len(G_bad)}")
cen_bad = {}
for M in G_bad:
    cen_bad[tuple(which(app(M, REPS[n])) for n in 'vsc')] = \
        cen_bad.get(tuple(which(app(M, REPS[n])) for n in 'vsc'), 0) + 1
print(f"  distinct induced permutations reachable : {len(cen_bad)}  (of 6)")
print("  => a 3-cycle is not reachable from this generating set at all")


sep("Full Aut(D_4) and its action on D_4*/D_4")
G = closure([T] + signed_perms(even_only=False))
print(f"  |Aut(D_4)| = {len(G)}          [Q1 expects 1152]")
census = {}
for M in G:
    key = tuple(which(app(M, REPS[n])) for n in 'vsc')
    census[key] = census.get(key, 0) + 1
print()
print("  induced permutation of (v, s, c) -> element count")
for k in sorted(census):
    print(f"    {k}   {census[k]}")
print()
print(f"  distinct permutations : {len(census)}      [Q2 expects 6 = |S_3|]")
kernel = census.get(('v', 's', 'c'), 0)
print(f"  kernel size           : {kernel}    [Q3 expects 192 = |W(D_4)|]")
print(f"  orbit-stabiliser      : {len(census)} x {kernel} = {len(census)*kernel}")

tri = [M for M in G if tuple(which(app(M, REPS[n])) for n in 'vsc') == ('s', 'c', 'v')]
ords = sorted({order(M) for M in tri})
o3 = [M for M in tri if order(M) == 3]
print()
print(f"  elements inducing the 3-cycle v->s->c->v : {len(tri)}")
print(f"  orders occurring among them              : {ords}")
print(f"  of order exactly 3                       : {len(o3)}    [Q4]")
if o3:
    print("  one such isometry (rows):")
    for r in o3[0]:
        print("      " + str(tuple(str(x) for x in r)))


sep("Isometry control")
bad = 0
for M in list(G)[:300]:
    for r in REPS.values():
        if sum(x * x for x in r) != sum(x * x for x in app(M, r)):
            bad += 1
print(f"  norm violations over 300 sampled elements : {bad}   (expected 0)")
print("  a matrix set that failed to preserve norms would not be Aut(D_4)")


sep("Pre-registered results")
checks = {
    "Q1 |Aut(D_4)| = 1152": len(G) == 1152,
    "Q2 induced action is full S_3": len(census) == 6,
    "Q3 kernel = 192 = |W(D_4)|": kernel == 192,
    "Q4 an order-3 element induces the 3-cycle": len(o3) > 0,
}
for k, v in checks.items():
    print(f"  {'PASS' if v else 'FAIL'}   {k}")
print()
print(f"  all held : {all(checks.values())}")
print()
print("  READING.  The three nonzero classes of D_4*/D_4 all carry q = 1 and")
print("  are permuted transitively by Aut(D_4); no class is distinguished by")
print("  the lattice alone.  Distinguishing one of them requires data the")
print("  lattice does not carry -- which is the same statement as the")
print("  unimodularity defect being stored on the boundary rather than in")
print("  the form.")
