"""
which_difference_class_does_each_heegaard_side_take.py

What it computes
  Continues does_the_seven_vertex_torus_split_the_cyclic_polytope_into_two_kernels.py.
  The 7-vertex torus T (A = {i,i+1,i+3}, B = {i,i+2,i+3}, i in Z/7) lies in dC(7,4)
  for exactly one labelling; T splits dC(7,4) into two sides of 7 tetrahedra.
  Every tetrahedron carries one A-triangle and one B-triangle, which share one edge of T.
  In the original Z/7 labelling each edge {u, u+d} has a difference class d in {1,2,3}
  (7 edges per class).
  Readouts:
    R1  per side: multiset of difference classes of the shared edges of its 7 tetrahedra;
    R2  per side: phi_s evaluated on the three 7-cycles C_d = (0, d, 2d, ..., 6d), d = 1,2,3,
        i.e. which difference-class cycle is killed on which side.

Prediction written before running (one arm, falsifiable):
  P1  each side takes exactly one whole difference class; the third class is left over.
  P2  the cycle killed on a side is a C_d (for some d), i.e. phi_s(C_d) = 0 for one d.

Scope
  One carrier dC(7,4), Z coefficients, exact integer arithmetic.
"""
from itertools import combinations, permutations
from math import gcd
from sympy import Matrix

n = 7

def gale(S):
    S = set(S)
    out = [x for x in range(n) if x not in S]
    return all(sum(1 for s in S if i < s < j) % 2 == 0 for i, j in combinations(out, 2))

facets = [tuple(S) for S in combinations(range(n), 4) if gale(S)]
cyc_tris = {t for f in facets for t in combinations(f, 3)}

A0 = [tuple(sorted((i % n, (i + 1) % n, (i + 3) % n))) for i in range(n)]
B0 = [tuple(sorted((i % n, (i + 2) % n, (i + 3) % n))) for i in range(n)]

hits = []
for p in permutations(range(n)):
    A = {tuple(sorted(p[x] for x in t)) for t in A0}
    B = {tuple(sorted(p[x] for x in t)) for t in B0}
    if all(t in cyc_tris for t in A | B):
        hits.append((p, A, B))
# keep one labelling per (A,B) pair (Aut(T) gives several p for the same pair)
uniq = {}
for p, A, B in hits:
    uniq.setdefault((frozenset(A), frozenset(B)), p)

def boundary(k_simp, km1_simp):
    idx = {s: i for i, s in enumerate(km1_simp)}
    M = Matrix.zeros(len(km1_simp), len(k_simp))
    for j, s in enumerate(k_simp):
        for r in range(len(s)):
            M[idx[s[:r] + s[r + 1:]], j] += (-1) ** r
    return M

def faces_of(tops, k):
    return sorted({c for s in tops for c in combinations(s, k + 1)})

def cocycle(tets):
    E1, T2 = faces_of(tets, 1), faces_of(tets, 2)
    d2 = boundary(T2, E1)
    z = (d2.T).nullspace()
    assert len(z) >= 1
    # H^1 = Z for a solid torus: the cocycle space mod coboundaries has rank 1;
    # pick any cocycle that is non-zero on some cycle and make it primitive on cycles.
    V0 = [v[0] for v in faces_of(tets, 0)]
    d1 = boundary(E1, [(v,) for v in V0])
    cob_rank = d1.rank()
    for vec in z:
        den = 1
        for x in vec:
            den = den * x.q // gcd(den, x.q)
        c = [int(x * den) for x in vec]
        M = d1.T.col_insert(d1.rows, Matrix(c))
        if M.rank() > cob_rank:           # not a coboundary
            return {e: c[i] for i, e in enumerate(E1)}
    raise RuntimeError("no non-trivial cocycle")

def eval_cycle(c, walk):
    tot = 0
    for i in range(len(walk)):
        a, b = walk[i], walk[(i + 1) % len(walk)]
        e = tuple(sorted((a, b)))
        tot += c[e] * (1 if e == (a, b) else -1)
    return tot

for (A, B), p in uniq.items():
    T = A | B
    comp, cid = {}, 0
    for f in facets:
        if f in comp:
            continue
        stack = [f]; comp[f] = cid
        while stack:
            g = stack.pop()
            for t in combinations(g, 3):
                if t in T:
                    continue
                for h in facets:
                    if h not in comp and t in combinations(h, 3):
                        comp[h] = cid; stack.append(h)
        cid += 1
    sides = [[f for f in facets if comp[f] == s] for s in range(cid)]
    pinv = {p[x]: x for x in range(n)}
    print(f"labelling p = {p}  (A pair as found)")
    for s, tets in enumerate(sides):
        classes = []
        for f in tets:
            ta = [t for t in combinations(f, 3) if t in A]
            tb = [t for t in combinations(f, 3) if t in B]
            assert len(ta) == 1 and len(tb) == 1
            shared = set(ta[0]) & set(tb[0])
            assert len(shared) == 2
            u, v = (pinv[x] for x in shared)
            d = (u - v) % n
            classes.append(min(d, n - d))
        c = cocycle(tets)
        vals = {}
        for d in (1, 2, 3):
            walk = [p[(k * d) % n] for k in range(n)]
            vals[d] = eval_cycle(c, walk)
        print(f"  side {s}: shared-edge classes = {sorted(classes)}   phi(C_1,C_2,C_3) = {vals[1]}, {vals[2]}, {vals[3]}")
