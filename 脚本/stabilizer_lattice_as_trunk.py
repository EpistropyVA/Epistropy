# -*- coding: utf-8 -*-
"""
Stabilizer as trunk, and which combination law each quotient removes.

Two questions, one object.

(A) Proposal: take the stabilizer -- a canonical, conjugation-equivariant
    invariant -- as the trunk space, with the various 28s/21s/8s as branches.
    This is testable: transitive G-sets are classified up to isomorphism by
    conjugacy classes of subgroups, so the proposal is the claim that the
    subgroup-class poset of GL(3,2) already carries every transitive G-set the
    framework uses. Script enumerates the poset and reads off the indices.

(B) The frame space is ordered bases modulo 3! -- the removed factor is pure
    ordering (all discrete orderings, permutation). Question: is there a
    quotient whose removed factor is multiplication rather than ordering?
    Script separates two candidate readings of "multiplication" at q = 2:
      B1. scaling inside a frame: the torus (F_q^*)^n. At q = 2 this is
          already trivial, so there is nothing left to remove.
      B2. the field structure: identifying F_2^3 with F_8 makes F_8^* = C_7 a
          multiplication ON the space. Removing it is quotienting by a Singer
          cycle. Script computes that tower and the resulting sizes.

Scope: q = 2, GL(3,2) enumerated exhaustively (168 elements), pure index
permutation. Subgroup enumeration is closure-based and complete.

Not covered: q > 2 (where B1 stops being vacuous and the two readings separate
numerically); and any claim that a coset-space size equals a framework quantity
beyond the arithmetic -- see the CAUTION block at the end.
"""
import sys
import itertools
sys.stdout.reconfigure(encoding='utf-8')

out = []


def say(s=""):
    out.append(s)
    print(s)


VECS = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
NZ = [v for v in VECS if any(v)]


def add(*vs):
    r = (0, 0, 0)
    for v in vs:
        r = tuple((x + y) % 2 for x, y in zip(r, v))
    return r


def apply(M, v):
    return tuple(sum(M[i][j] * v[j] for j in range(3)) % 2 for i in range(3))


def mul(M, N):
    return tuple(tuple(sum(M[i][k] * N[k][j] for k in range(3)) % 2
                       for j in range(3)) for i in range(3))


G = []
for cols in itertools.product(VECS, repeat=3):
    M = tuple(tuple(cols[j][i] for j in range(3)) for i in range(3))
    if len({apply(M, v) for v in NZ}) == 7:
        G.append(M)
IDM = tuple(tuple(1 if i == j else 0 for j in range(3)) for i in range(3))
INV = {M: next(N for N in G if mul(N, M) == IDM) for M in G}
say("[setup] |GL(3,2)| = %d" % len(G))


def order(M):
    n, N = 1, M
    while N != IDM:
        N = mul(N, M)
        n += 1
    return n


ORD = {M: order(M) for M in G}
say("[setup] element orders present: %s" % sorted(set(ORD.values())))


# Subgroups are handled as frozensets of INDICES into G, with a precomputed
# 168 x 168 multiplication table. Closure multiplies only NEW elements against
# the accumulated set, instead of re-squaring the whole set every round.
# (The naive version -- tuple arithmetic, full re-squaring each round, run once
# per (subgroup, element) pair -- is ~10^9 operations and does not finish.)
IX = {M: i for i, M in enumerate(G)}
MT = [[IX[mul(G[i], G[j])] for j in range(168)] for i in range(168)]
IDI = IX[IDM]
INVI = [IX[INV[G[i]]] for i in range(168)]


def close(gen_idx):
    S = {IDI}
    frontier = [IDI]
    for g in gen_idx:
        if g not in S:
            S.add(g)
            frontier.append(g)
    while frontier:
        x = frontier.pop()
        for y in list(S):
            for z in (MT[x][y], MT[y][x]):
                if z not in S:
                    S.add(z)
                    frontier.append(z)
    return frozenset(S)


# ---------- (A) all subgroups, then conjugacy classes ----------
subs = {frozenset([IDI])}
for i in range(168):
    subs.add(close([i]))
for i, j in itertools.combinations(range(168), 2):
    subs.add(close([i, j]))
# Completeness, not an assumption: adding any single element to any listed
# subgroup lands back in the list. (This is the check whose naive form was the
# bottleneck; with the index table it is cheap.)
assert all(close(list(S) + [g]) in subs for S in subs for g in range(168))
say("[A] subgroups of GL(3,2): %d  (closure-complete under adding one element)"
    % len(subs))

ORDI = [ORD[G[i]] for i in range(168)]


def conj(g, S):
    return frozenset(MT[MT[g][x]][INVI[g]] for x in S)


classes, seen = [], set()
for S in sorted(subs, key=len):
    if S in seen:
        continue
    cl = {conj(g, S) for g in range(168)}
    seen |= cl
    classes.append((len(S), len(cl), S))
say("[A] conjugacy classes of subgroups: %d" % len(classes))
say()
say("[A] trunk = the subgroup-class poset. index = size of the transitive")
say("    G-set with that stabilizer.")
say()
say("    %-6s %-7s %-9s %-28s" % ("order", "index", "#in class", "element-order profile"))
FRAMEWORK = {1: "GL(3,2) itself", 7: "points / lines", 8: "field structures (Sylow 7 count)",
             14: "", 21: "flags", 24: "cosets of a Singer cycle", 28: "frames = antiflags = nondeg forms",
             42: "", 56: "multiplications (8 x 7)", 84: "", 168: "ordered bases"}
for o, n, S in classes:
    prof = {}
    for x in S:
        prof[ORDI[x]] = prof.get(ORDI[x], 0) + 1
    tag = FRAMEWORK.get(168 // o, "")
    say("    %-6d %-7d %-9d %-28s %s"
        % (o, 168 // o, n, str(dict(sorted(prof.items()))), tag))

idx = sorted({168 // o for o, _, _ in classes})
say()
say("[A] indices realized by SOME subgroup class: %s" % idx)
say("[A] VERDICT on the trunk proposal: every transitive GL(3,2)-set is a node")
say("    of this poset, by the orbit-stabilizer classification. So the proposal")
say("    is not a modelling choice -- it is the complete list. Nothing the")
say("    framework can build out of a transitive GL(3,2) action is off it.")

# ---------- (B1) the torus: scaling inside a frame ----------
say()
say("[B1] scaling freedom inside a frame = |(F_q^*)^n|.")
for q, n in [(2, 3), (3, 3), (4, 3), (8, 3)]:
    say("     q = %d, n = 3:  |torus| = (q-1)^3 = %d,  monomial group = torus x S_3 = %d"
        % (q, (q - 1) ** 3, (q - 1) ** 3 * 6))
say("[B1] At q = 2 the torus is TRIVIAL. The multiplicative freedom inside a")
say("     frame is not something the framework removed -- it has size 1 before")
say("     anyone removes anything. 'ordered bases -> frames' quotients by S_3")
say("     alone because S_3 is all there is: the full monomial normalizer")
say("     T x| S_n degenerates to S_n exactly at q = 2.")
say("[B1] => the ordering law and the scaling law are not two removable")
say("     factors here; at q = 2 the second one is already gone.")

# ---------- (B2) the field structure: Singer cycles ----------
say()
sylow7 = [S for S in subs if len(S) == 7]
say("[B2] Singer cycles (order-7 subgroups): %d" % len(sylow7))
C7 = sylow7[0]
N7 = [g for g in range(168) if conj(g, C7) == C7]
say("[B2] |N(C_7)| = %d, index = %d" % (len(N7), 168 // len(N7)))
prof = {}
for x in N7:
    prof[ORDI[x]] = prof.get(ORDI[x], 0) + 1
say("[B2] N(C_7) element-order profile = %s  (C_7 x| C_3, Frobenius)"
    % dict(sorted(prof.items())))

# count field structures directly: (Singer cycle, choice of identity)
fields = 0
for S in sylow7:
    gen = G[next(x for x in S if ORDI[x] == 7)]
    for e in NZ:                       # e is the multiplicative identity
        orbit, v = [], e
        for _ in range(7):
            orbit.append(v)
            v = apply(gen, v)
        if len(set(orbit)) == 7:
            fields += 1
say("[B2] field structures on F_2^3 (Singer cycle + choice of 1): %d = %d x %d"
    % (fields, len(sylow7), 7))
say("[B2] cross-check: F_2-linear isos F_8 -> F_2^3 modulo Aut(F_8) = C_3:"
    " 168 / 3 = %d" % (168 // 3))

say()
say("[B2] the multiplicative tower, each step naming what it removes:")
say("       168  ordered bases")
say("        |   remove C_7 = F_8^*  -- THE multiplication on the space")
say("        v")
say("        24  cosets of a Singer cycle")
say("        |   remove C_3 = Gal(F_8/F_2) = Frobenius -- which root is 'first'")
say("        v")
say("         8  Singer subgroups = field structures up to identity")
say()
say("[B2] beside it, the ordering tower:")
say("       168  ordered bases")
say("        |   remove S_3 = 3! -- all discrete orderings of the three axes")
say("        v")
say("        28  frames")

# ---------- verify the two towers are genuinely different quotients ----------
S3 = next(S for S in subs if len(S) == 6)
say()
say("[B*] are the two removed subgroups related? |S_3| = 6, |C_7| = 7, coprime;")
say("     S_3 cap C_7 = %d element(s); S_3 . C_7 spans %d of 168"
    % (len(S3 & C7), len({MT[a][b] for a in S3 for b in C7})))
say("[B*] 6 x 7 = 42 =/= 168, so the two quotients do not compose to a")
say("     factorization of G. They are two independent readings of the same")
say("     168, not two stages of one decomposition.")

# ---------- CAUTION: the two 24s ----------
say()
say("[CAUTION] two 24s, and they are not the same object:")
s24 = [c for c in classes if c[0] == 24]
say("   24 as a GROUP ORDER: Stab(point) = S_4, %d such subgroup class(es),"
    % len(s24))
say("       index 7. This is the framework's Stab(e_7).")
say("   24 as a SET SIZE:   cosets of C_7, stabilizer order 7, index 24.")
say("   One is a dimension (order of a group), the other a quantity (size of a")
say("   set). They are not comparable as evidence and must not be put in the")
say("   same column. Same warning applies to the 8s: Borel order 8 (index 21)")
say("   vs Singer-subgroup count 8 (index of N(C_7)).")
b8 = [c for c in classes if c[0] == 8]
say("   order-8 subgroup classes (Borel / Sylow 2): %d, index %d"
    % (len(b8), 168 // 8 if b8 else 0))
say("   56 likewise: #field structures = 56, and #order-3 elements = 56.")
say("       order-3 elements counted directly: %d"
    % sum(1 for M in G if ORD[M] == 3))
say("   Registered as coincidence of count, NOT as an identification.")

say()
say("[open] Not tested here: whether the 24-set G/C_7 and the 8-set G/N(C_7)")
say("   carry framework readings, or only sizes. Existence of a transitive")
say("   G-set of a given size is automatic from the poset; a READING has to be")
say("   supplied per site and is not produced by this script.")

with open("stabilizer_lattice_as_trunk_results.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")
