"""Does the Fano plane read the rim of the hole (im N, ker N) rather than the S^0 inside it?

Involution sigma of F2^3, N = sigma + 1, N^2 = 0. Hole H = ker N / im N (dim 1, one S^0).
Rim: point p = im N (dim 1), line L = ker N (dim 2), written as its normal l (L = l^perp).
Pre-registered:
    F1  sigma -> (p, l) is a bijection from the 21 involutions onto the 21 flags {p.l = 0}
    F2  in each of the 14 Klein groups {sigma, tau, sigma tau}: the three rim points are either
        all equal, or distinct with p1 ^ p2 = p3; same for the three normals l
    F3  the two Klein types (42 / 42 pairs in what_happens_when_two_holes_are_joined) are:
        one with a common point and three lines through it, one with a common line and three points on it
EDA: print the counts per type.
"""
import itertools

import numpy as np

I = np.eye(3, dtype=int)


def vec2int(v):
    return int(v[0]) << 2 | int(v[1]) << 1 | int(v[2])


def colspace(M):
    return {vec2int(M @ np.array(x) % 2) for x in itertools.product((0, 1), repeat=3)} - {0}


def kernel(M):
    return {vec2int(np.array(x)) for x in itertools.product((0, 1), repeat=3) if not (M @ np.array(x) % 2).any()} - {0}


def dot(a, b):
    return bin(a & b).count("1") % 2


def normal_of(plane):
    ns = [l for l in range(1, 8) if all(dot(l, x) == 0 for x in plane)]
    assert len(ns) == 1
    return ns[0]


mats = [np.array(e).reshape(3, 3) for e in itertools.product((0, 1), repeat=9)]
mats = [M for M in mats if round(abs(np.linalg.det(M))) % 2 == 1]
invol = [M for M in mats if ((M @ M) % 2 == I).all() and not (M == I).all()]
assert len(invol) == 21

rim = []
for s in invol:
    N = (s + I) % 2
    im, ker = colspace(N), kernel(N)
    assert len(im) == 1 and len(ker) == 3 and im <= ker
    p = next(iter(im))
    l = normal_of(ker)
    rim.append((p, l))
flags = {(p, l) for p in range(1, 8) for l in range(1, 8) if dot(p, l) == 0}
print(f"F1 rim is a flag for all 21: {all(dot(p, l) == 0 for p, l in rim)} · bijection onto 21 flags: {set(rim) == flags and len(set(rim)) == 21}")

klein = set()
for i, j in itertools.combinations(range(21), 2):
    s, t = invol[i], invol[j]
    if ((s @ t) % 2 == (t @ s) % 2).all():
        st = (s @ t) % 2
        k = next(m for m in range(21) if (invol[m] == st).all())
        klein.add(frozenset((i, j, k)))
print(f"Klein groups: {len(klein)}")
types = {}
f2 = 0
for K in klein:
    ps = [rim[m][0] for m in K]
    ls = [rim[m][1] for m in K]

    def shape(xs):
        if len(set(xs)) == 1:
            return "same"
        if len(set(xs)) == 3 and xs[0] ^ xs[1] == xs[2]:
            return "a^b=c"
        return "other"

    sp, sl = shape(ps), shape(ls)
    f2 += sp != "other" and sl != "other"
    types[(sp, sl)] = types.get((sp, sl), 0) + 1
print(f"F2 points and normals each 'same' or 'a^b=c'   {f2}/{len(klein)}")
print("F3 types (points, normals): ", types)
