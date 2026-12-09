"""Second arm for are_octonion_tables_the_baer_subplanes_disjoint_from_the_fano.py (M3).

Scope: q = 4, F4 = {0,1,w,w^2} coded as 0,1,2,3 with w^2 = w+1; one Fano A = PG(2,2) inside PG(2,4).
Different route: instead of enumerating all Baer subplanes, take the 2^7 = 128 ways of choosing one of the
two outside points on each extended line of A, keep the choices that form a Baer subplane (every line of
PG(2,4) meets the set in 1 or 3 points), convert each choice to a line orientation through
[p + w q] <-> cyclic (p, q, p+q), and compare with the octonionic set from is_octonionic_the_same_as_torus_extendable.py.
"""
import itertools

ADD = [[0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]]
MUL = [[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]]


def vadd(u, v):
    return tuple(ADD[a][b] for a, b in zip(u, v))


def smul(c, v):
    return tuple(MUL[c][a] for a in v)


def normal(v):  # canonical representative of the projective point
    for x in v:
        if x:
            inv = {1: 1, 2: 3, 3: 2}[x]
            return smul(inv, v)


PTS = sorted({normal(v) for v in itertools.product(range(4), repeat=3) if any(v)})
assert len(PTS) == 21
LINES = []
for a, b in itertools.combinations(PTS, 2):
    L = frozenset(normal(vadd(smul(s, a), smul(t, b))) for s in range(4) for t in range(4) if s or t)
    if L not in LINES:
        LINES.append(L)
assert len(LINES) == 21

FANO = [(1, 2, 3), (1, 4, 5), (2, 4, 6), (2, 5, 7), (1, 6, 7), (3, 4, 7), (3, 5, 6)]
bits = lambda n: tuple((n >> k) & 1 for k in (2, 1, 0))
W = 2


def phi(p, q):  # [p + w q]
    return normal(vadd(bits(p), smul(W, bits(q))))


# the two outside points on each extended Fano line, each tagged with the cyclic orientation it encodes
choices = []
for (a, b, c) in FANO:
    fwd = phi(a, b)          # encodes cyclic (a, b, c)
    rev = phi(b, a)          # encodes cyclic (b, a, c) = reversed
    assert fwd != rev and fwd == phi(b, c) == phi(c, a)
    choices.append(((fwd, 0), (rev, 1)))

import numpy as np


def mult_table(oriented):
    M = np.zeros((8, 8, 8))
    for x in range(8):
        M[0, x, x] = M[x, 0, x] = 1
    for x in range(1, 8):
        M[x, x, 0] = -1
    for x, y, z in oriented:
        for p, q, r in ((x, y, z), (y, z, x), (z, x, y)):
            M[p, q, r] = 1
            M[q, p, r] = -1
    return M


def octonionic(oriented):
    M = mult_table(oriented)
    E = np.eye(8)
    mul = lambda u, v: np.einsum('i,j,ijk->k', u, v, M)
    for i, j, k in itertools.product(range(8), repeat=3):
        a = mul(mul(E[i], E[j]), E[k]) - mul(E[i], mul(E[j], E[k]))
        b = mul(mul(E[j], E[i]), E[k]) - mul(E[j], mul(E[i], E[k]))
        c = mul(mul(E[i], E[k]), E[j]) - mul(E[i], mul(E[k], E[j]))
        if not (np.allclose(a + b, 0) and np.allclose(a + c, 0)):
            return False
    return True


baer_flips, oct_flips = set(), set()
for flips in itertools.product((0, 1), repeat=7):
    S = {choices[i][f][0] for i, f in enumerate(flips)}
    if all(len(S & L) in (1, 3) for L in LINES):
        baer_flips.add(flips)
    oriented = [(a, c, b) if f else (a, b, c) for (a, b, c), f in zip(FANO, flips)]
    if octonionic(oriented):
        oct_flips.add(flips)
print("choices forming a Baer subplane:", len(baer_flips))
print("octonionic orientations:", len(oct_flips))
print("set equality:", baer_flips == oct_flips)
