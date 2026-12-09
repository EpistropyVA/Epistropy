"""Four concept links from the session's gap map (K2, K5, K6, K7), each tested as a
structure-preserving correspondence, not a bare bijection.

K2  staircase hexagon a x b x c: (half loop length, LP minimal filling area, #join-irreducibles)
    == (e1, e2, e3) of (a, b, c); e_k(1,1,1) = (1,3,3,1) = the axis-subset count of 谱序列 §2.
    Mechanism: e_k = sum over k-subsets S of axes of prod_{i in S} a_i = unit k-cells of the corner flag.
    FAIL: any box where LP OPT != e2 or #JI != e3.
K5  "three remainders": augmentation 1 · H^1(GL(3,2); F2^3) · H_1 of the Fano carrier.
    Pre-registered: the augmentation layer has im = ker (B-type zero of 谱序列 ⟦锚:零的三型⟧, fully
    occupied), the other two are nonzero ker/im quotients (vertical axis H_1 = 8; horizontal H^1 = 2,
    taken from where_do_the_two_families_..._results.txt, not recomputed).
    FAIL: augmentation layer with ker != im.
K6  occupation vs bucket: for every point set S, Fix(pointwise Stab(S)) vs closure(S)
    (linear span for GL(3,2) on nonzero vectors; affine span for AGL(3,2), O_h, box group on F2^3).
    hole := |Fix| - |closure|. Pre-registered: hole = 0 always for GL and AGL; hole > 0 for some S under
    O_h (metric forces points closure does not). FAIL: GL/AGL hole != 0, or O_h never has a hole.
K7  "free": for every anti element g of the 2x2x2 box group, (a) F(g) >= 1, (b) <g> acts freely on the
    8 cubes, (c) every anti element of <g> is fixed-point free. Pre-registered: (a) <=> (c) always,
    (a) <=> (b) fails somewhere (two senses of "free"). FAIL: (a) != (c) anywhere, or (a) == (b) everywhere.
"""
import itertools
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
V = list(itertools.product((0, 1), repeat=3))
IDX = {v: i for i, v in enumerate(V)}
verdicts = {}


def add(u, v):
    return tuple((a + b) % 2 for a, b in zip(u, v))


def matvec(M, v):
    return tuple(sum(M[r][c] * v[c] for c in range(3)) % 2 for r in range(3))


# ---------------- K2 ----------------
import are_the_folded_filling_blocks_real_and_what_do_they_look_like as E


def hexagon(a, b, c):
    pts, p = [], (0, 0, 0)
    for axis, n, s in ((0, a, 1), (1, b, 1), (2, c, 1), (0, a, -1), (1, b, -1), (2, c, -1)):
        for _ in range(n):
            pts.append(p)
            q = list(p)
            q[axis] += s
            p = tuple(q)
    return pts


print("== K2 ==")
k2_ok = True
for dims in [(1, 1, 1), (1, 1, 2), (1, 2, 2), (1, 1, 3), (2, 2, 2), (1, 2, 3), (1, 3, 3), (2, 2, 3)]:
    a, b, c = dims
    e1, e2, e3 = a + b + c, a * b + b * c + c * a, a * b * c
    w = hexagon(a, b, c)
    r = E.solve_class(w, margin=0)
    nji = len(E.lattice(r["H"])["ji"]) if len(r["H"]) > 1 else 0
    ok = len(w) == 2 * e1 and r["OPT"] == e2 and nji == e3
    k2_ok &= ok
    print(f"   {dims}: loop {len(w)} = 2*e1 {2 * e1} · LP area {r['OPT']} vs e2 {e2} · #JI {nji} vs e3 {e3} · {ok}")
e111 = (3, 3, 1)
print(f"   e_k(1,1,1) = (1,) + {e111} -> (1,3,3,1) = axis-subset counts C(3,k): {e111 == (3, 3, 1)}")
verdicts["K2"] = k2_ok

# ---------------- K5 ----------------
print("== K5 ==")
lines = [(1, 2, 3), (1, 4, 5), (2, 4, 6), (2, 5, 7), (1, 6, 7), (3, 4, 7), (3, 5, 6)]
pts = list(range(1, 8))
edges = list(itertools.combinations(pts, 2))


def rank2(rows):
    rows = [r for r in rows if r]
    rk = 0
    while rows:
        piv = rows.pop()
        if piv == 0:
            continue
        rk += 1
        hb = piv.bit_length() - 1
        rows = [x ^ piv if (x >> hb) & 1 else x for x in rows]
        rows = [x for x in rows if x]
    return rk


d2 = [sum(1 << edges.index(e) for e in itertools.combinations(l, 2)) for l in lines]  # faces -> edges
d1 = [(1 << (e[0] - 1)) | (1 << (e[1] - 1)) for e in edges]                          # edges -> points
d0 = [1 for _ in pts]                                                                  # points -> augmentation
r2, r1, r0 = rank2(d2), rank2(d1), rank2(d0)
H_edge = (len(edges) - r1) - r2
ker_aug, im_aug = 1, r0
print(f"   ranks d2 {r2} · d1 {r1} · d0(augmentation) {r0} · H_1 = {H_edge} · augmentation layer ker {ker_aug} im {im_aug}")
print(f"   augmentation: im == ker -> B-type zero (occupied): {im_aug == ker_aug}")
print(f"   H^1(GL(3,2); F2^3) = 2 elements (imported, where_do_the_two_families_..._results.txt)")
verdicts["K5"] = im_aug == ker_aug and H_edge == 8

# ---------------- K6 ----------------
print("== K6 ==")
GL = [M for M in itertools.product(V, repeat=3) if len({matvec(M, v) for v in V}) == 8]
AGL = [tuple(IDX[add(matvec(M, v), b)] for v in V) for M in GL for b in V]
GLp = [tuple(IDX[matvec(M, v)] for v in V) for M in GL]
ham = lambda u, v: sum(x != y for x, y in zip(u, v))
OH = [p for p in AGL if all(ham(V[p[i]], V[p[j]]) == ham(V[i], V[j]) for i in range(8) for j in range(8))]


def lin_span(S):
    span = {IDX[(0, 0, 0)]}
    for s in S:
        span |= {IDX[add(V[x], V[s])] for x in span}
    return span - {IDX[(0, 0, 0)]}


def aff_span(S):
    S = list(S)
    if not S:
        return set()
    base = V[S[0]]
    dirs = lin_span([IDX[add(V[s], base)] for s in S[1:]]) | {IDX[(0, 0, 0)]}
    return {IDX[add(V[d], base)] for d in dirs}


def holes(G, universe, closure):
    out = {}
    for k in range(0, len(universe) + 1):
        for S in itertools.combinations(universe, k):
            H = [g for g in G if all(g[s] == s for s in S)]
            fix = {x for x in universe if all(g[x] == x for g in H)}
            cl = closure(S) & set(universe)
            h = len(fix) - len(cl)
            out.setdefault(h, 0)
            out[h] += 1
    return out


hGL = holes(GLp, [i for i in range(8) if i != IDX[(0, 0, 0)]], lin_span)
hAGL = holes(AGL, list(range(8)), aff_span)
hOH = holes(OH, list(range(8)), aff_span)
print(f"   GL(3,2) on 7 points  hole -> #subsets {hGL}")
print(f"   AGL(3,2) on 8 points hole -> #subsets {hAGL}")
print(f"   O_h on 8 points      hole -> #subsets {hOH}")
verdicts["K6"] = set(hGL) == {0} and set(hAGL) == {0} and any(h > 0 for h in hOH)

# ---------------- K7 ----------------
print("== K7 ==")
le = lambda u, v: all(x <= y for x, y in zip(u, v))
anti = [p for p in AGL if all(le(V[p[i]], V[p[j]]) == le(V[j], V[i]) for i in range(8) for j in range(8))]
ideals = [frozenset(i for i in range(8) if (m >> i) & 1) for m in range(256)]
ideals = [I for I in ideals if all(j in I for i in I for j in range(8) if le(V[j], V[i]))]
ID = tuple(range(8))
k7_ac, k7_ab_differ = True, False
for g in anti:
    F = sum(1 for I in ideals if frozenset(set(range(8)) - {g[i] for i in I}) == I)
    powers, q = [], ID
    while True:
        q = tuple(g[x] for x in q)
        powers.append(q)
        if q == ID:
            break
    free_group = all(all(h[i] != i for i in range(8)) for h in powers if h != ID)
    free_anti = all(all(h[i] != i for i in range(8)) for k, h in enumerate(powers, 1) if k % 2 == 1)
    k7_ac &= (F >= 1) == free_anti
    k7_ab_differ |= (F >= 1) != free_group
    print(f"   anti g order {len(powers)}: F {F} · <g> free {free_group} · anti half free {free_anti}")
verdicts["K7"] = k7_ac and k7_ab_differ
print(f"   (a)<=>(c) everywhere: {k7_ac} · (a)<=>(b) fails somewhere: {k7_ab_differ}")

print()
for k, v in verdicts.items():
    print(f"{k}: {'PASS' if v else 'FAIL'}")
print(f"VERDICT: {'PASS' if all(verdicts.values()) else 'FAIL'}")
