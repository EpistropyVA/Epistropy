"""Cube embedding of F_2^m is fooled by extra subsets whose barycenter has denominators | 2 but which are not affine.
Q1 (m=3): are the extras exactly complements of {x, x+111}? Which simplex-code functionals expose them?
    Prediction: exposers = the 3 even-weight functionals {011,101,110} = annihilator of e7=111 = one line of the dual Fano.
    FAIL cell: exposer set differs, or is not closed under + (not a dual line).
Q2 (m=4): classify the cube-embedding extras by barycenter: body center (1/2)*1 vs elsewhere; and for each extra, is the
    exposing functional set contained in the annihilator of 1111? No prediction; reported.
"""
from fractions import Fraction as F
from itertools import combinations, product
from collections import Counter

def vecs(m): return list(product([0, 1], repeat=m))
def dot(a, v): return sum(x * y for x, y in zip(a, v)) % 2
def add(u, v): return tuple((x + y) % 2 for x, y in zip(u, v))

def is_affine(S):
    Ss = set(S)
    return len(S) & (len(S) - 1) == 0 and all(add(add(x, y), z) in Ss for x in S for y in S for z in S)

def half_ok(S, fs):
    k = len(S)
    return all(F(sum(dot(a, v) for v in S), k).denominator in (1, 2) for a in fs)

for m in (3, 4):
    pts = vecs(m)
    coord = [tuple(1 if j == i else 0 for j in range(m)) for i in range(m)]
    allf = [a for a in pts if any(a)]
    one = tuple([1] * m)
    extras = []
    for k in range(1, len(pts) + 1):
        for S in combinations(pts, k):
            if half_ok(S, coord) and not is_affine(S):
                extras.append(S)
    print(f"m={m}: cube-embedding extras {len(extras)}")
    bc = Counter()
    exposers_all = Counter()
    in_ann = 0
    for S in extras:
        b = tuple(F(sum(v[i] for v in S), len(S)) for i in range(m))
        bc["body center" if all(x == F(1, 2) for x in b) else "elsewhere"] += 1
        exp = frozenset(a for a in allf if not half_ok(S, [a]))
        exposers_all[exp] += 1
        if all(dot(a, one) == 0 for a in exp):
            in_ann += 1
    print("   barycenter:", dict(bc))
    print(f"   extras whose exposers all annihilate 1..1: {in_ann}/{len(extras)}")
    if m == 3:
        for S in extras:
            comp = [v for v in pts if v not in S]
            print("   extra complement:", comp, "pair differs by", add(comp[0], comp[1]) if len(comp) == 2 else None)
        print("   exposer sets:", [sorted(e) for e in exposers_all])
        (E,) = exposers_all.keys()
        assert E == frozenset({(0, 1, 1), (1, 0, 1), (1, 1, 0)}), "FAIL Q1 exposers"
        assert all(add(a, b) in E for a, b in combinations(E, 2)), "FAIL Q1 not a dual line"
        assert all(len(S) == 6 and add(*[v for v in pts if v not in S]) == one for S in extras), "FAIL Q1 not complements of 111-pairs"
    else:
        print("   sizes:", dict(Counter(len(S) for S in extras)))
print("done")
