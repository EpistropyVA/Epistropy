# -*- coding: utf-8 -*-
"""Triage trial 1 (exact F2, bitset ranks).
A. L19: for all 12 v11 choices (10 with b1=8, 2 with b1=9), exhaust 4095 v12 subsets.
B. L62: 8D base (v11->{0,3,5,6}, v12->{0..6,9,10,11}); add non-edges one at a time / in pairs,
   filling induced triangles and tetrahedra (flag of the added edge), read b2.
Rank arm here: bitset elimination only. Second arm (galois, F2 and F3) lives in t6_galois_arm.py.
"""
import sys, time
from itertools import combinations

def rank_bits(cols):
    piv = {}
    r = 0
    for c in cols:
        while c:
            h = c.bit_length() - 1
            if h in piv:
                c ^= piv[h]
            else:
                piv[h] = c
                r += 1
                break
    return r

def betti(V, E, F, T=()):
    E = sorted(set(E)); F = sorted(set(F)); T = sorted(set(T))
    ei = {e: i for i, e in enumerate(E)}
    fi = {f: i for i, f in enumerate(F)}
    d1 = []
    for (a, b) in E:
        d1.append((1 << a) | (1 << b))
    d2 = []
    for (a, b, c) in F:
        d2.append((1 << ei[(a, b)]) | (1 << ei[(a, c)]) | (1 << ei[(b, c)]))
    d3 = []
    for t in T:
        m = 0
        for f in combinations(t, 3):
            m |= 1 << fi[f]
        d3.append(m)
    r1 = rank_bits(d1); r2 = rank_bits(d2); r3 = rank_bits(d3)
    return (V - r1, len(E) - r1 - r2, len(F) - r2 - r3, len(T) - r3)

cube = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count('1') == 1]
E0 = set(cube) | {(i, 8) for i in range(8)}
F0 = {tuple(sorted((a, b, 8))) for a, b in cube}
for n in (3, 5, 6):
    E0.add((n, 9))
for n in (1, 2, 4, 9):
    E0.add((n, 10))

def add_cone(E, F, v, S):
    E = set(E); F = set(F)
    for s in S:
        E.add(tuple(sorted((s, v))))
    for a, b in combinations(sorted(S), 2):
        if (a, b) in E:
            F.add(tuple(sorted((a, b, v))))
    return E, F

t0 = time.time()
print('A. all v11 with b1 in {8,9}')
rows = []
for mask in range(1, 1 << 11):
    S = [i for i in range(11) if mask >> i & 1]
    E, F = add_cone(E0, F0, 11, S)
    b = betti(12, E, F)
    if b[1] >= 8:
        rows.append((b[1], S, E, F))
rows.sort(key=lambda r: (r[0], r[1]))
print(' count', len(rows))
for b1, S, E, F in rows:
    res = []
    for mask in range(1, 1 << 12):
        T = [i for i in range(12) if mask >> i & 1]
        E2, F2 = add_cone(E, F, 12, T)
        b = betti(13, E2, F2)
        if b[1] == 0 and b[0] == 1:
            res.append((b[2], T))
    res.sort()
    print(' v11->', S, 'b1=', b1, 'closing S count', len(res), 'b2 values', [r[0] for r in res],
          'min-b2 S', res[0][1] if res else None, 'excl', sorted(set(range(12)) - set(res[0][1])) if res else None)
print(' time', round(time.time() - t0, 1))

print('B. 8D base single/pair edge additions (fill induced triangles and tetrahedra)')
E, F = add_cone(E0, F0, 11, [0, 3, 5, 6])
E, F = add_cone(E, F, 12, [0, 1, 2, 3, 4, 5, 6, 9, 10, 11])
print(' base', betti(13, E, F), len(E), len(F))
non = [p for p in combinations(range(13), 2) if p not in E]
print(' non-edges', len(non))

def with_edges(add):
    E2 = set(E) | set(add)
    F2 = set(F)
    for (a, b) in add:
        for c in range(13):
            if c in (a, b):
                continue
            x = tuple(sorted((a, c))); y = tuple(sorted((b, c)))
            if x in E2 and y in E2:
                F2.add(tuple(sorted((a, b, c))))
    T = set()
    for t in combinations(range(13), 4):
        if all(f in F2 for f in combinations(t, 3)):
            T.add(t)
    return betti(13, E2, F2, T), len(T)

single = []
for p in non:
    b, nt = with_edges([p])
    single.append((b[2], b, nt, p))
single.sort()
for s in single[:6]:
    print(' ', s)
print(' single-edge b2 distribution', sorted({s[0] for s in single}))
print(' single-edge with b1=0,b2=0:', [s[3] for s in single if s[1][1] == 0 and s[1][2] == 0])
pairs = []
for p, q in combinations(non, 2):
    b, nt = with_edges([p, q])
    if b[1] == 0 and b[2] == 0:
        pairs.append(((p, q), b, nt))
print(' pairs total', len(non) * (len(non) - 1) // 2, 'with b1=b2=0:', len(pairs))
print(' pairs not containing (8,12):', [x for x in pairs if (8, 12) not in x[0]][:10])
print(' v12 extra subsets:')
for add in ([(7, 12)], [(8, 12)], [(7, 12), (8, 12)]):
    print('  ', add, with_edges(add))
print(' time', round(time.time() - t0, 1))
