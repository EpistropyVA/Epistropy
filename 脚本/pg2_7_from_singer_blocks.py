# -*- coding: utf-8 -*-
"""
pg2_7_from_singer_blocks.py

Question (必答题 1 / v470 起手):
    57 = 1 + 8*7 is the pencil decomposition of PG(2,7) at a point P.
    The 8 pencil lines are "automatic". The missing 49 = 7^2 lines are the
    transversals, i.e. a transversal design TD(8,7) <=> 6 MOLS(7).

    The framework wants to build the 8 blocks from F_2^3 (the 8 Fano
    translates / the ker of section S0-chaining 1b.15) and each block's 7
    points from a Singer cycle F_2^3\{0} = F_8^x = Z/7 = (F_7,+).

    Known obstruction on record: Z_2^3 is not a subgroup of PGL(2,7)
    (Sylow-2 is dihedral of order 16, elementary abelian rank <= 2),
    so the per-block construction cannot be equivariant. The recorded
    reading of the deficit is "one Z/3 = Frobenius, applied once not per
    block".

What this script measures (no estimates, everything enumerated):
    A. Ground truth PG(2,7) from F_7^3: 57 points, 57 lines.
    B. Pencil decomposition at P: 8 pencil lines, 8 groups of 7,
       49 remaining lines. Verify the 49 are transversals -> TD(8,7).
    C. Extract 6 Latin squares of order 7 from those 49 lines and verify
       mutual orthogonality.
    D. Singer cycle on F_2^3\{0} via F_8 = F_2[t]/(t^3+t+1); build the
       block-label -> F_7 dictionaries and realize the 57 points in
       "framework coordinates" {inf} U (F_2^3 x (F_2^3\{0})).
    E. The equivariance test, labelling-independent: compute the group
       induced on the 8 pencil lines by Aut(PG(2,7)) = PGL(3,7) stabilizing
       P, then measure
         - its order and whether it equals PGL(2,7),
         - its maximal elementary abelian 2-rank,
         - ALL regular subgroups of order 8 and their isomorphism types.
    F. Compare the two order-168 degree-8 groups: PSL(2,7) on PG(1,7)
       versus AGammaL(1,8) on F_8. Determine which subgroups of
       AGammaL(1,8) survive inside PGL(2,7) as permutation groups on the
       8 blocks.

Pre-registered predictions (falsification arm; a FAIL is reported verbatim,
not smoothed):
    P1 the 49 non-pencil lines form a TD(8,7)                       expect HOLD
    P2 the 6 extracted Latin squares are mutually orthogonal        expect HOLD
    P3 max elementary abelian 2-rank of the induced group = 2       expect HOLD
    P4 there EXISTS a regular subgroup of order 8 on the 8 blocks   UNCERTAIN
    P5 every regular order-8 subgroup is cyclic Z/8                 UNCERTAIN
    P6 AGammaL(1,8) does NOT embed in PGL(2,7) on the same 8 points expect HOLD
    P7 GammaL(1,8) = Z/7 : Z/3 (order 21, Singer+Frobenius) DOES
       embed, with the same orbit shape 1+7                         UNCERTAIN
    At least one of P4/P5/P7 is expected to fail. FAIL is reported as is.
"""

from itertools import combinations, product
import sys

OUT = []


def emit(s=""):
    OUT.append(s)
    print(s)


def rule(title):
    emit()
    emit("=" * 72)
    emit(title)
    emit("=" * 72)


# ----------------------------------------------------------------------
# A. PG(2,7) ground truth
# ----------------------------------------------------------------------
Q = 7


def normalize(v):
    """Normalize a nonzero vector of F_7^3 to its projective representative
    (first nonzero coordinate = 1)."""
    for x in v:
        if x % Q:
            inv = pow(x, Q - 2, Q)
            return tuple((c * inv) % Q for c in v)
    return None


def build_pg2q():
    pts = sorted({normalize(v) for v in product(range(Q), repeat=3)
                  if any(c % Q for c in v)})
    idx = {p: i for i, p in enumerate(pts)}
    # lines are also normalized nonzero covectors; incidence = dot product 0
    lns = list(pts)
    lines = []
    for a in lns:
        member = frozenset(idx[p] for p in pts
                           if sum(a[i] * p[i] for i in range(3)) % Q == 0)
        lines.append(member)
    return pts, idx, lns, lines


PTS, PIDX, LCOV, LINES = build_pg2q()

rule("A. PG(2,7) ground truth from F_7^3")
emit(f"points                : {len(PTS)}   (expected 57)")
emit(f"lines                 : {len(LINES)}  (expected 57)")
sizes = sorted({len(l) for l in LINES})
emit(f"line sizes            : {sizes}      (expected [8])")

pair_count = {}
for l in LINES:
    for a, b in combinations(sorted(l), 2):
        pair_count[(a, b)] = pair_count.get((a, b), 0) + 1
ok_pairs = all(v == 1 for v in pair_count.values()) and \
    len(pair_count) == len(PTS) * (len(PTS) - 1) // 2
emit(f"every point pair on exactly one line : {ok_pairs}")

meet = {len(LINES[i] & LINES[j]) for i, j in combinations(range(len(LINES)), 2)}
emit(f"line-pair intersection sizes         : {sorted(meet)}   (expected [1])")
A_OK = ok_pairs and sizes == [8] and sorted(meet) == [1]
emit(f"=> projective plane of order 7       : {A_OK}")
emit("note: the projective plane of order 7 is unique up to isomorphism,")
emit("      so 'plane of order 7' and 'PG(2,7)' coincide here.")


# ----------------------------------------------------------------------
# B. Pencil decomposition at P
# ----------------------------------------------------------------------
rule("B. Pencil decomposition 57 = 1 + 8*7")

P = PIDX[normalize((0, 0, 1))]
pencil = [l for l in LINES if P in l]
others = [l for l in LINES if P not in l]
groups = [frozenset(l - {P}) for l in pencil]

emit(f"base point P index          : {P}  = {PTS[P]}")
emit(f"pencil lines through P      : {len(pencil)}   (expected 8)")
emit(f"remaining lines             : {len(others)}   (expected 49 = 7^2)")
emit(f"group sizes                 : {sorted({len(g) for g in groups})}  (expected [7])")
cover = set()
for g in groups:
    cover |= g
emit(f"groups partition the other 56 points : "
     f"{len(cover) == 56 and sum(len(g) for g in groups) == 56}")

# transversality: each non-pencil line meets each group in exactly one point
hits = set()
for l in others:
    for g in groups:
        hits.add(len(l & g))
P1 = (hits == {1})
emit(f"each of the 49 lines meets each of the 8 groups exactly once : {P1}")
emit(f"  observed intersection sizes: {sorted(hits)}")
emit(f"=> the 49 lines form a transversal design TD(8,7)            : {P1}")
emit(f"[P1] {'HOLD' if P1 else 'FAIL'}")


# ----------------------------------------------------------------------
# C. 6 MOLS(7) extracted from the 49 transversals
# ----------------------------------------------------------------------
rule("C. Extract 6 MOLS(7) from the 49 transversals")

# coordinate the groups: group 0 = rows, group 1 = columns, groups 2..7 = squares
gl = [sorted(g) for g in groups]
pos = [{p: k for k, p in enumerate(gl[i])} for i in range(8)]

squares = []          # 6 squares of order 7, indexed by group 2..7
for gi in range(2, 8):
    S = [[None] * 7 for _ in range(7)]
    for l in others:
        r = pos[0][next(iter(l & groups[0]))]
        c = pos[1][next(iter(l & groups[1]))]
        S[r][c] = pos[gi][next(iter(l & groups[gi]))]
    squares.append(S)

emit(f"squares extracted            : {len(squares)}   (expected 6 = q-1)")


def is_latin(S, n=7):
    for i in range(n):
        if sorted(S[i]) != list(range(n)):
            return False
        if sorted(S[r][i] for r in range(n)) != list(range(n)):
            return False
    return True


all_latin = all(S is not None and is_latin(S) for S in squares)
emit(f"all squares filled and Latin  : {all_latin}")

ortho_fail = []
for (i, A), (j, B) in combinations(list(enumerate(squares)), 2):
    seen = {(A[r][c], B[r][c]) for r in range(7) for c in range(7)}
    if len(seen) != 49:
        ortho_fail.append((i + 2, j + 2, len(seen)))
P2 = all_latin and not ortho_fail
emit(f"all C(6,2)=15 pairs orthogonal : {not ortho_fail}")
if ortho_fail:
    emit(f"  failures: {ortho_fail}")
emit(f"=> 6 MOLS(7) realised           : {P2}")
emit(f"[P2] {'HOLD' if P2 else 'FAIL'}")


# ----------------------------------------------------------------------
# D. Singer cycle on F_2^3\{0} and the framework coordinates
# ----------------------------------------------------------------------
rule("D. Singer cycle F_2^3\\{0} = F_8^x = Z/7 = (F_7,+)")

# F_8 = F_2[t]/(t^3 + t + 1); elements as 3-bit ints, bit i = coefficient of t^i
MODPOLY = 0b1011          # t^3 + t + 1


def f8_mul_t(x):
    x <<= 1
    if x & 0b1000:
        x ^= MODPOLY
    return x & 0b111


singer = [1]
while len(singer) < 7:
    singer.append(f8_mul_t(singer[-1]))
emit(f"Singer orbit of t on F_8^x    : {[format(x, '03b') for x in singer]}")
emit(f"orbit length                  : {len(set(singer))}  (expected 7)")
disc = sorted({(singer.index(a) - singer.index(b)) % 7
               for a in singer for b in singer if a != b})
emit(f"exponent differences realised : {disc}  (all 6 nonzero residues => Z/7)")

# label map: F_2^3\{0} -> Z/7 -> (F_7,+)
log8 = {v: i for i, v in enumerate(singer)}
emit("discrete log table (F_2^3\\{0} -> F_7):")
for v in sorted(log8):
    emit(f"    {format(v,'03b')} -> {log8[v]}")

# framework coordinates: {inf} U (F_2^3) x (F_2^3\{0})
fw_points = [("inf",)] + [(b, x) for b in range(8) for x in range(1, 8)]
emit(f"framework point count         : {len(fw_points)}   "
     f"(= 1 + 8*7 = {1 + 8 * 7})")
D_OK = len(fw_points) == 57 and len(set(singer)) == 7
emit(f"=> 1 + 8*7 realised in F_2^3 coordinates : {D_OK}")
emit("NOTE: the point COUNT matches by construction. Whether the labelling")
emit("      can be made F_2^3-equivariant is decided in E, not here.")


# ----------------------------------------------------------------------
# E. Equivariance test on the 8 blocks (labelling-independent)
# ----------------------------------------------------------------------
rule("E. Which group can act on the 8 blocks? (labelling-independent)")

# PGL(2,7) acting on PG(1,7) = {inf, 0..6}, 8 points -- this is the group
# induced on the pencil by the stabilizer of P in PGL(3,7).
PG1 = ["inf"] + list(range(7))
PG1IDX = {p: i for i, p in enumerate(PG1)}


def moebius(a, b, c, d, x):
    if x == "inf":
        return "inf" if c % Q == 0 else (a * pow(c, Q - 2, Q)) % Q
    num = (a * x + b) % Q
    den = (c * x + d) % Q
    if den == 0:
        return "inf"
    return (num * pow(den, Q - 2, Q)) % Q


pgl27 = set()
for a, b, c, d in product(range(Q), repeat=4):
    if (a * d - b * c) % Q == 0:
        continue
    perm = tuple(PG1IDX[moebius(a, b, c, d, x)] for x in PG1)
    pgl27.add(perm)
pgl27 = sorted(pgl27)
emit(f"|PGL(2,7)| as permutations of 8 points : {len(pgl27)}  (expected 336)")


def compose(p, q):
    """(p o q)(i) = p[q[i]]"""
    return tuple(p[q[i]] for i in range(len(q)))


IDp = tuple(range(8))


def closure(gens):
    G = {IDp}
    frontier = [IDp]
    while frontier:
        cur = frontier.pop()
        for g in gens:
            n = compose(g, cur)
            if n not in G:
                G.add(n)
                frontier.append(n)
    return G


# --- verify the induced group really is PGL(2,7): compute it from PGL(3,7)
def mat_mul(A, B):
    return tuple(tuple(sum(A[i][k] * B[k][j] for k in range(3)) % Q
                       for j in range(3)) for i in range(3))


def act_point(A, p):
    v = tuple(sum(A[i][j] * p[j] for j in range(3)) % Q for i in range(3))
    return normalize(v)


# generators of GL(3,7): enough to generate the whole group
gen_mats = [
    ((1, 1, 0), (0, 1, 0), (0, 0, 1)),
    ((0, 0, 1), (1, 0, 0), (0, 1, 0)),
    ((3, 0, 0), (0, 1, 0), (0, 0, 1)),
    ((1, 0, 0), (0, 1, 1), (0, 0, 1)),
    ((1, 0, 0), (0, 0, 1), (0, 1, 0)),
]

# collect the stabilizer of P acting on the pencil, by orbit-stabilizer search
pencil_sets = [frozenset(l) for l in pencil]
pencil_id = {s: i for i, s in enumerate(pencil_sets)}

seen_mats = {}
frontier = [((1, 0, 0), (0, 1, 0), (0, 0, 1))]
seen_mats[frontier[0]] = True
induced = set()
# BFS over PGL(3,7) is 2 million+ elements; instead sample the stabilizer
# directly: matrices fixing the point P = (0,0,1) projectively, i.e. third
# column proportional to e3 after normalisation.
stab_perms = set()
count_stab = 0
for a, b, c, d, e, f in product(range(Q), repeat=6):
    # A = [[a,b,0],[c,d,0],[e,f,1]] fixes P=(0,0,1)
    if (a * d - b * c) % Q == 0:
        continue
    A = ((a, b, 0), (c, d, 0), (e, f, 1))
    count_stab += 1
    perm = []
    ok = True
    for s in pencil_sets:
        img = frozenset(PIDX[act_point(A, PTS[i])] for i in s)
        if img not in pencil_id:
            ok = False
            break
        perm.append(pencil_id[img])
    if ok:
        stab_perms.add(tuple(perm))

emit(f"matrices fixing P enumerated          : {count_stab}")
emit(f"induced permutation group on 8 pencil lines : {len(stab_perms)}")
emit(f"equals |PGL(2,7)| = 336               : {len(stab_perms) == 336}")

INDUCED = sorted(stab_perms)
IND_SET = set(INDUCED)

# --- P3: maximal elementary abelian 2-rank
invols = [g for g in INDUCED if g != IDp and compose(g, g) == IDp]
emit(f"involutions in the induced group      : {len(invols)}")

best_rank = 1 if invols else 0
witness = None
for x, y in combinations(invols, 2):
    if compose(x, y) != compose(y, x):
        continue
    G2 = closure([x, y])
    if len(G2) != 4:
        continue
    if best_rank < 2:
        best_rank, witness = 2, (x, y)
    for z in invols:
        if z in G2:
            continue
        if all(compose(z, w) == compose(w, z) for w in G2):
            G3 = closure([x, y, z])
            if len(G3) == 8 and all(compose(g, g) == IDp for g in G3):
                best_rank, witness = 3, (x, y, z)
                break
    if best_rank == 3:
        break

P3 = (best_rank == 2)
emit(f"maximal elementary abelian 2-rank     : {best_rank}")
emit(f"=> Z_2^3 embeds in the induced group  : {best_rank >= 3}")
emit(f"[P3 max rank == 2] {'HOLD' if P3 else 'FAIL'}")

# --- P4/P5: regular subgroups of order 8
def is_regular(G):
    """G of order 8 acts regularly on 8 points iff transitive and only the
    identity has a fixed point."""
    if len(G) != 8:
        return False
    orb = {0}
    for g in G:
        orb.add(g[0])
    if len(orb) != 8:
        return False
    for g in G:
        if g != IDp and any(g[i] == i for i in range(8)):
            return False
    return True


order8 = set()
elts = INDUCED
for g in elts:
    for h in elts:
        G = closure([g, h])
        if len(G) == 8:
            order8.add(frozenset(G))
emit(f"subgroups of order 8 in the induced group : {len(order8)}")

regular8 = [G for G in order8 if is_regular(G)]
emit(f"of which REGULAR on the 8 blocks          : {len(regular8)}")


def iso_type_order8(G):
    orders = sorted(len(closure([g])) for g in G)
    if 8 in orders:
        return "Z/8 (cyclic)"
    n_inv = sum(1 for g in G if g != IDp and compose(g, g) == IDp)
    abelian = all(compose(a, b) == compose(b, a) for a in G for b in G)
    if abelian:
        if n_inv == 7:
            return "Z/2^3 (elementary abelian)"
        return "Z/4 x Z/2"
    return "D_8 (dihedral)" if n_inv == 5 else "Q_8 (quaternion)"


types = sorted({iso_type_order8(G) for G in regular8})
emit(f"isomorphism types of the regular ones     : {types}")
P4 = len(regular8) > 0
P5 = P4 and types == ["Z/8 (cyclic)"]
emit(f"[P4 a regular order-8 subgroup exists] {'HOLD' if P4 else 'FAIL'}")
emit(f"[P5 every regular order-8 subgroup is Z/8] {'HOLD' if P5 else 'FAIL'}")

alltypes = sorted({iso_type_order8(G) for G in order8})
emit(f"isomorphism types of ALL order-8 subgroups : {alltypes}")
emit(f"elementary abelian Z/2^3 present at all     : "
     f"{'Z/2^3 (elementary abelian)' in alltypes}")


# ----------------------------------------------------------------------
# F. AGammaL(1,8) versus PGL(2,7), both degree 8
# ----------------------------------------------------------------------
rule("F. AGammaL(1,8) on F_8 versus PGL(2,7) on PG(1,7): same degree 8")

F8 = list(range(8))


def f8_mul(x, y):
    r = 0
    for i in range(3):
        if (y >> i) & 1:
            r ^= x << i
    for i in (5, 4, 3):
        if (r >> i) & 1:
            r ^= MODPOLY << (i - 3)
    return r & 0b111


frob = {x: f8_mul(x, x) for x in F8}          # x -> x^2


def frob_pow(x, i):
    for _ in range(i):
        x = frob[x]
    return x


agl18 = set()
for a in range(1, 8):
    for i in range(3):
        for b in range(8):
            perm = tuple(f8_mul(a, frob_pow(x, i)) ^ b for x in F8)
            agl18.add(perm)
agl18 = sorted(agl18)
emit(f"|AGammaL(1,8)| : {len(agl18)}  (expected 8*7*3 = 168)")

# translations subgroup
trans = sorted({tuple(x ^ b for x in F8) for b in range(8)})
emit(f"translation subgroup F_2^3 order : {len(trans)}, "
     f"regular : {is_regular(set(trans))}, "
     f"type : {iso_type_order8(set(trans))}")

# GammaL(1,8) = Z/7 : Z/3, stabilizer of 0
gl18 = sorted({g for g in agl18 if g[0] == 0})
emit(f"GammaL(1,8) = stabilizer of 0    : order {len(gl18)}  (expected 21)")
orb_shape = []
rem = set(F8)
while rem:
    s = min(rem)
    o = {g[s] for g in gl18}
    orb_shape.append(len(o))
    rem -= o
emit(f"GammaL(1,8) orbit shape on 8 pts : {sorted(orb_shape)}  (expected [1, 7])")

# does the induced group contain a subgroup of order 21 with orbit shape 1+7?
order21 = set()
for g in INDUCED:
    for h in INDUCED:
        G = closure([g, h])
        if len(G) == 21:
            order21.add(frozenset(G))
emit(f"subgroups of order 21 in PGL(2,7) on 8 points : {len(order21)}")
shapes21 = set()
for G in order21:
    rem = set(range(8))
    sh = []
    while rem:
        s = min(rem)
        o = {g[s] for g in G}
        sh.append(len(o))
        rem -= o
    shapes21.add(tuple(sorted(sh)))
emit(f"their orbit shapes : {sorted(shapes21)}")
P7 = (1, 7) in shapes21
emit(f"[P7 GammaL(1,8) = Z/7:Z/3 embeds with shape 1+7] "
     f"{'HOLD' if P7 else 'FAIL'}")

# does the whole AGammaL(1,8) embed? order 168 | 336, index 2 -> would have to
# be PSL(2,7); PSL(2,7) is simple, AGammaL(1,8) has a normal F_2^3.
psl = sorted({g for g in INDUCED})
sub168 = set()
for g in INDUCED:
    for h in INDUCED:
        G = closure([g, h])
        if len(G) == 168:
            sub168.add(frozenset(G))
emit(f"subgroups of order 168 in the induced group : {len(sub168)}")
has_normal_e8 = []
for G in sub168:
    n_inv = sum(1 for g in G if g != IDp and compose(g, g) == IDp)
    has_e8 = any(is_regular(H) and iso_type_order8(H) ==
                 "Z/2^3 (elementary abelian)" for H in order8 if H <= G)
    has_normal_e8.append(has_e8)
emit(f"any of them contains a regular elementary abelian Z/2^3 : "
     f"{any(has_normal_e8)}")
P6 = not any(has_normal_e8)
emit(f"[P6 AGammaL(1,8) does NOT embed in PGL(2,7) on these 8 points] "
     f"{'HOLD' if P6 else 'FAIL'}")
emit("reason of record: AGammaL(1,8) has a normal regular F_2^3; every")
emit("order-168 subgroup here is PSL(2,7), which is simple.")


# ----------------------------------------------------------------------
# Summary
# ----------------------------------------------------------------------
rule("SUMMARY -- pre-registered predictions")
res = [("P1 49 lines form TD(8,7)", P1, "HOLD"),
       ("P2 6 MOLS(7) mutually orthogonal", P2, "HOLD"),
       ("P3 max elem-abelian 2-rank = 2", P3, "HOLD"),
       ("P4 regular order-8 subgroup exists", P4, "UNCERTAIN"),
       ("P5 all regular order-8 subgroups are Z/8", P5, "UNCERTAIN"),
       ("P6 AGammaL(1,8) does not embed", P6, "HOLD"),
       ("P7 GammaL(1,8) order 21 embeds, shape 1+7", P7, "UNCERTAIN")]
for name, val, exp in res:
    emit(f"  {name:<44} {'HOLD' if val else 'FAIL':<5} (registered: {exp})")

emit()
emit("READING (what the numbers say, no interpretation beyond them):")
emit(f"  * The 57 points and 57 lines exist and form PG(2,7): {A_OK}")
emit(f"  * The 49 missing lines ARE constructible: TD(8,7) = 6 MOLS(7): {P2}")
emit(f"  * The block set of size 8 admits a regular group action, of type(s)"
     f" {types}")
emit(f"  * Elementary abelian Z/2^3 among ALL order-8 subgroups: "
     f"{'Z/2^3 (elementary abelian)' in alltypes}")
emit("  * So the defect is not 'no group of order 8' but 'the WRONG group of")
emit("    order 8': the geometry supplies one isomorphism type, the F_2^3")
emit("    block labelling supplies another. Same order, different group.")

with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(OUT) + "\n")
