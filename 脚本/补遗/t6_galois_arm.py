# -*- coding: utf-8 -*-
"""Second rank arm (galois, signed boundaries, F2 and F3) on the new cells of t1/t5.
Cells: (a) twin v11 configs with beta2=1; (b) control config with beta2=3;
(c) 8D base + edge (8,12); (d) + edge (7,12); (e) best exclude-x witness over the 126 paths (beta2=3).
"""
import numpy as np, galois
from itertools import combinations

def boundary(hi, lo):
    idx = {s: i for i, s in enumerate(lo)}
    M = np.zeros((len(lo), len(hi)), dtype=int)
    for j, s in enumerate(hi):
        for k in range(len(s)):
            f = s[:k] + s[k + 1:]
            M[idx[f], j] = (-1) ** k
    return M

def betti(p, nV, E, F, T):
    GF = galois.GF(p)
    E = sorted(set(E)); F = sorted(set(F)); T = sorted(set(T))
    V = [(i,) for i in range(nV)]
    def rk(M):
        if M.size == 0:
            return 0
        return int(np.linalg.matrix_rank(GF(M % p)))
    r1 = rk(boundary(E, V)); r2 = rk(boundary(F, E)); r3 = rk(boundary(T, F)) if T else 0
    return (nV - r1, len(E) - r1 - r2, len(F) - r2 - r3, len(T) - r3)

cube = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count('1') == 1]
E0 = set(cube) | {(i, 8) for i in range(8)}
F0 = {tuple(sorted((a, b, 8))) for a, b in cube}
def cone(E, F, T, v, S):
    E = set(E); F = set(F); T = set(T); S = sorted(S)
    for s in S:
        E.add(tuple(sorted((s, v))))
    for a, b in combinations(S, 2):
        if (a, b) in E:
            F.add(tuple(sorted((a, b, v))))
    for a, b, c in combinations(S, 3):
        if (a, b, c) in F:
            T.add(tuple(sorted((a, b, c, v))))
    return E, F, T
def base(v11, v12):
    E, F, T = set(E0), set(F0), set()
    for v, S in ((9, (3, 5, 6)), (10, (1, 2, 4, 9)), (11, v11), (12, v12)):
        E, F, T = cone(E, F, T, v, S)
    return E, F, T
cases = {
 'a1 v11=1249 v12=excl{0,7,8}': base((1, 2, 4, 9), (1, 2, 3, 4, 5, 6, 9, 10, 11)),
 'a2 v11=35610 v12=excl{0,7,8}': base((3, 5, 6, 10), (1, 2, 3, 4, 5, 6, 9, 10, 11)),
 'b  v11=0356 v12=excl{7,8}': base((0, 3, 5, 6), (0, 1, 2, 3, 4, 5, 6, 9, 10, 11)),
}
for k, (E, F, T) in cases.items():
    print(k, 'F2', betti(2, 13, E, F, T), 'F3', betti(3, 13, E, F, T), 'E,F,T', len(E), len(F), len(T))

E, F, T = cases['b  v11=0356 v12=excl{7,8}']
def add_edges(add):
    E2 = set(E) | set(add); F2 = set(F)
    for a, b in add:
        for c in range(13):
            if c in (a, b):
                continue
            if tuple(sorted((a, c))) in E2 and tuple(sorted((b, c))) in E2:
                F2.add(tuple(sorted((a, b, c))))
    T2 = {t for t in combinations(range(13), 4) if all(f in F2 for f in combinations(t, 3))}
    return E2, F2, T2
for add in ([(8, 12)], [(7, 12)], [(7, 12), (8, 12)]):
    e, f, t = add_edges(add)
    print(add, 'F2', betti(2, 13, e, f, t), 'F3', betti(3, 13, e, f, t), 'tets', len(t))
