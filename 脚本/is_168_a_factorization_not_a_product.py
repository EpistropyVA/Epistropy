"""Is 168 = 8 x 21 a factorization of the group, not just an arithmetic product?

Context.  Three retrieval passes over the framework put the same two numbers in
every row of the table: 8 and 21.  The tree records them separately.

  21 = 168/8, and "Borel = Sylow 2, index 21 (flags)"      同名登记:195
  Stab(edge) = D_8 of order 8, and W^2 has 21 edges         维度树:199, :193
  8 = |PSL(2,7)| / |C_7 : C_3| = 168/21, the Klein copies   维度树 H.7:269
  the transitive 8-set is unique, index 7 splits into two

Those are four statements about two subgroups: the Borel B, of order 8, which is
a Sylow 2-subgroup, and the normaliser N of a Sylow 7-subgroup, of order 21.
The orders and the indices are swapped: |B| = 8 = [G:N] and |N| = 21 = [G:B].
If B and N meet trivially then every element of G factors uniquely as b times n,
and 168 = 8 x 21 stops being an arithmetic coincidence and becomes an exact
factorisation of the group, with the two coset spaces G/B and G/N being the 21
and the 8 the framework keeps meeting.

This run checks that, and checks which framework objects sit on which coset
space, so the two axes can be named rather than inferred.

SCOPE.  F2, G = GL(3,2), order 168.  B = upper unitriangular matrices.  N = the
normaliser of a Sylow 7-subgroup.  All statements are checked by exhaustion over
the 168 elements; nothing here rests on a citation.

Predictions registered before the run.
  Y1  |B| = 8, B is a Sylow 2-subgroup, and B is the stabiliser of a complete
      flag, so [G:B] = 21 is the number of complete flags in F2^3.
  Y2  |N| = 21 and N is the normaliser of a Sylow 7-subgroup, so [G:N] = 8 is
      the number of Sylow 7-subgroups.
  Y3  B and N intersect trivially, and the product map B x N -> G is a
      bijection: every element factors uniquely.  168 = 8 x 21 is exact.
  Y4  the 21 edges of the Fano carrier -- the unordered pairs of Fano points --
      form a G-set isomorphic to G/B, so edges and flags are the same G-set.
      This is the weld listed as open: "21 = |E(K_7)| and 21 =
      point pairs, the equality is not written out".
  Y5  the 8-element G-set of Sylow 7-subgroups is G/N, and the permutation
      module on it is P(1), already measured in an earlier run.  Here only the
      G-set half is rechecked.
  Y6  CONTROL, MUST BREAK.  the 7 Fano points do NOT form a G-set isomorphic to
      G/B or to G/N -- their stabiliser has order 24, index 7.  If the
      isomorphism test accepts that pairing the test is vacuous.
  Y7  FALSIFICATION ARM.  N is NOT normal in G, so the factorisation is not a
      semidirect product in the usual direction; and B is not normal either, so
      G is a Zappa-Szep product of the two and neither factor is a quotient.
      Open in the sense that one of them being normal would make the picture
      much simpler and is worth ruling out by measurement.

GATE G1 (measure)  orders, Sylow status, indices.
GATE G2 (search)   the product map B x N -> G, injective and surjective.
GATE G3 (search)   G-set isomorphism edges = flags = G/B, by explicit
                   equivariant bijection search.
GATE G4 (search)   G-set isomorphism Sylow-7 set = G/N.
GATE G5 (control, MUST BREAK)  the 7 points must not match either.
GATE G6 (measure)  normality of B and of N.
"""

import sys

sys.stdout.reconfigure(encoding="utf-8")

OUT = []


def say(s=""):
    OUT.append(str(s))
    print(s, flush=True)


def mat_mul3(A, B):
    return tuple(tuple(sum(A[i][k] * B[k][j] for k in range(3)) % 2
                       for j in range(3)) for i in range(3))


def mat_apply(A, v):
    x = [(v >> 0) & 1, (v >> 1) & 1, (v >> 2) & 1]
    y = [sum(A[i][k] * x[k] for k in range(3)) % 2 for i in range(3)]
    return y[0] | (y[1] << 1) | (y[2] << 2)


def mat_inv3(A):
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


MATS = []
for bits in range(512):
    A = tuple(tuple((bits >> (3 * i + j)) & 1 for j in range(3)) for i in range(3))
    if mat_inv3(A) is not None:
        MATS.append(A)
ID3 = tuple(tuple(1 if i == j else 0 for j in range(3)) for i in range(3))
assert len(MATS) == 168


def order3(A):
    k, X = 1, A
    while X != ID3:
        X = mat_mul3(X, A)
        k += 1
    return k


B = [A for A in MATS
     if all(A[i][j] == 0 for i in range(3) for j in range(i))
     and all(A[i][i] == 1 for i in range(3))]

SYL7 = set()
for A in MATS:
    if order3(A) == 7:
        S, X = [ID3], A
        while X != ID3:
            S.append(X)
            X = mat_mul3(X, A)
        SYL7.add(frozenset(S))
SYL7 = sorted(SYL7, key=lambda s: sorted(s))
P7SUB = SYL7[0]
N = [A for A in MATS
     if frozenset(mat_mul3(mat_mul3(A, s), mat_inv3(A)) for s in P7SUB) == P7SUB]

say("=" * 74)
say("GATE G1 (measure): the two subgroups")
say("=" * 74)
say("  |G| = %d" % len(MATS))
say("  B = upper unitriangular, |B| = %d, index %d" % (len(B), 168 // len(B)))
say("  B is a 2-group: %s" % all(order3(A) in (1, 2, 4, 8) for A in B))
say("  N = normaliser of a Sylow 7-subgroup, |N| = %d, index %d"
    % (len(N), 168 // len(N)))
say("  number of Sylow 7-subgroups = %d (= [G:N]: %s)"
    % (len(SYL7), len(SYL7) == 168 // len(N)))
say("  element orders in B: %s" % sorted({order3(A) for A in B}))
say("  element orders in N: %s" % sorted({order3(A) for A in N}))

# flags: chains 0 < L1 < L2 < F2^3, L1 a point, L2 a plane containing it
FLAGS = []
for p in range(1, 8):
    for q in range(1, 8):
        if q == p:
            continue
        plane = frozenset({0, p, q, p ^ q})
        fl = (p, plane)
        if fl not in FLAGS:
            FLAGS.append(fl)
FLAGS = sorted(set(FLAGS), key=lambda f: (f[0], sorted(f[1])))
say("  complete flags in F2^3: %d" % len(FLAGS))
stab_flag = [A for A in MATS
             if mat_apply(A, FLAGS[0][0]) == FLAGS[0][0]
             and frozenset(mat_apply(A, v) for v in FLAGS[0][1]) == FLAGS[0][1]]
say("  stabiliser of one flag has order %d, and equals B up to conjugacy: %s"
    % (len(stab_flag),
       any(sorted(frozenset(mat_mul3(mat_mul3(g, s), mat_inv3(g))
                            for s in stab_flag)) == sorted(B) for g in MATS)))

say()
say("=" * 74)
say("GATE G2 (search): does every element factor as b times n")
say("=" * 74)
inter = [A for A in B if A in N]
say("  B intersect N = %s (order %d)" % ("trivial" if inter == [ID3] else inter,
                                         len(inter)))
prod = {}
clash = 0
for b in B:
    for n in N:
        g = mat_mul3(b, n)
        if g in prod:
            clash += 1
        prod[g] = (b, n)
say("  products b.n computed: %d, distinct: %d, collisions: %d"
    % (len(B) * len(N), len(prod), clash))
say("  covers all of G: %s" % (len(prod) == 168))
say("  => 168 = 8 x 21 is an exact factorisation: %s"
    % (clash == 0 and len(prod) == 168))

say()
say("=" * 74)
say("GATE G3/G4 (search): which G-set is which coset space")
say("=" * 74)


def gset_from_cosets(H):
    cos = []
    seen = set()
    for A in MATS:
        C = frozenset(mat_mul3(A, h) for h in H)
        if C not in seen:
            seen.add(C)
            cos.append(C)
    return cos, lambda A, C: frozenset(mat_mul3(A, c) for c in C)


def gset_iso(pts1, act1, pts2, act2):
    """Search an equivariant bijection by propagating one assignment."""
    if len(pts1) != len(pts2):
        return False
    i1 = {p: i for i, p in enumerate(pts1)}
    i2 = {p: i for i, p in enumerate(pts2)}
    for start in range(len(pts2)):
        f = {0: start}
        ok = True
        frontier = [0]
        while frontier and ok:
            nxt = []
            for a in frontier:
                for A in MATS:
                    ia = i1[act1(A, pts1[a])]
                    ib = i2[act2(A, pts2[f[a]])]
                    if ia in f:
                        if f[ia] != ib:
                            ok = False
                            break
                    else:
                        f[ia] = ib
                        nxt.append(ia)
                if not ok:
                    break
            frontier = nxt
        if ok and len(f) == len(pts1) and len(set(f.values())) == len(pts1):
            return True
    return False


cosB, actB = gset_from_cosets(B)
cosN, actN = gset_from_cosets(N)
EDGES = [frozenset((a, b)) for a in range(1, 8) for b in range(a + 1, 8)]
act_edge = lambda A, e: frozenset(mat_apply(A, v) for v in e)
act_flag = lambda A, f: (mat_apply(A, f[0]),
                         frozenset(mat_apply(A, v) for v in f[1]))
act_syl = lambda A, S: frozenset(mat_mul3(mat_mul3(A, s), mat_inv3(A)) for s in S)
POINTS7 = list(range(1, 8))
act_pt = lambda A, p: mat_apply(A, p)

say("  |G/B| = %d, |edges| = %d, |flags| = %d" % (len(cosB), len(EDGES), len(FLAGS)))
e_b = gset_iso(EDGES, act_edge, cosB, actB)
f_b = gset_iso(FLAGS, act_flag, cosB, actB)
e_f = gset_iso(EDGES, act_edge, FLAGS, act_flag)
say("  edges  = G/B : %s" % e_b)
say("  flags  = G/B : %s" % f_b)
say("  edges  = flags : %s" % e_f)
say("  |G/N| = %d, |Sylow 7-subgroups| = %d" % (len(cosN), len(SYL7)))
s_n = gset_iso(SYL7, act_syl, cosN, actN)
say("  Sylow-7 set = G/N : %s" % s_n)

say()
say("=" * 74)
say("GATE G5 (control, MUST BREAK): the seven points")
say("=" * 74)
p_b = gset_iso(POINTS7, act_pt, cosB, actB)
p_n = gset_iso(POINTS7, act_pt, cosN, actN)
stab_pt = [A for A in MATS if mat_apply(A, 1) == 1]
say("  stabiliser of a point has order %d, index %d" % (len(stab_pt), 168 // len(stab_pt)))
say("  points = G/B : %s (must be False)" % p_b)
say("  points = G/N : %s (must be False)" % p_n)
say("  control: %s" % ("OK" if not p_b and not p_n else "TEST IS VACUOUS"))

say()
say("=" * 74)
say("GATE G6 (measure): is either factor normal")
say("=" * 74)
nb = all(frozenset(mat_mul3(mat_mul3(g, b), mat_inv3(g)) for b in B) == frozenset(B)
         for g in MATS)
nn = all(frozenset(mat_mul3(mat_mul3(g, n), mat_inv3(g)) for n in N) == frozenset(N)
         for g in MATS)
say("  B normal in G: %s" % nb)
say("  N normal in G: %s" % nn)
say("  => the factorisation is %s"
    % ("a semidirect product" if (nb or nn)
       else "a Zappa-Szep product: neither factor is a quotient"))

say()
say("=" * 74)
say("PREDICTION LEDGER")
say("=" * 74)
say("  Y1 |B| = 8, Sylow 2, index 21 = flags : %s"
    % ("PASS" if len(B) == 8 and len(FLAGS) == 21 and len(stab_flag) == 8 else "FAIL"))
say("  Y2 |N| = 21, index 8 = Sylow 7 count  : %s"
    % ("PASS" if len(N) == 21 and len(SYL7) == 8 else "FAIL"))
say("  Y3 exact factorisation G = B.N        : %s"
    % ("PASS" if clash == 0 and len(prod) == 168 else "FAIL"))
say("  Y4 edges = flags = G/B                : %s"
    % ("PASS" if e_b and f_b and e_f else "FAIL"))
say("  Y5 Sylow-7 set = G/N                  : %s" % ("PASS" if s_n else "FAIL"))
say("  Y6 control: points match neither      : %s"
    % ("PASS" if not p_b and not p_n else "FAIL"))
say("  Y7 neither factor normal              : %s"
    % ("PASS" if not nb and not nn else "FAIL"))

with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
