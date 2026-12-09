"""Join two F2 holes laterally.

Hole of an involution sigma on F2^3: H_sigma = ker(N)/im(N), N = sigma + 1 (N^2 = 0 in char 2).
`S⁰串联` involution census: dim H_sigma = 1 for all 21 involutions of GL(3,2) (one S^0 each).
Lateral join of sigma, tau: D = (sigma+1) + (tau+1) = sigma + tau.
    J0 (identity, pre-registered): D^2 = 0  <=>  sigma tau = tau sigma
    EDA: for every ordered pair of distinct involutions, D^2 = 0 or not, and dim H(D) when D^2 = 0;
         also whether H(D) meets the two original holes (as subquotients: compare ker D with ker N_sigma ∩ ker N_tau).
Two arms for every F2 rank: hand bitmask elimination, galois.
"""
import itertools

import numpy as np
import galois

GF = galois.GF(2)


def rank_bits(rows):
    rows = [r for r in rows if r]
    r = 0
    rows = list(rows)
    for bit in reversed(range(8)):
        piv = next((i for i in range(r, len(rows)) if rows[i] >> bit & 1), None)
        if piv is None:
            continue
        rows[r], rows[piv] = rows[piv], rows[r]
        for i in range(len(rows)):
            if i != r and rows[i] >> bit & 1:
                rows[i] ^= rows[r]
        r += 1
    return r


def to_bits(M):
    return [int("".join(str(int(x)) for x in row), 2) for row in M]


def rank_both(M):
    a = rank_bits(to_bits(M))
    b = int(np.linalg.matrix_rank(GF(M)))
    assert a == b, (M, a, b)
    return a


mats = []
for entries in itertools.product((0, 1), repeat=9):
    M = np.array(entries, dtype=int).reshape(3, 3)
    if rank_both(M) == 3:
        mats.append(M)
assert len(mats) == 168
I = np.eye(3, dtype=int)
invol = [M for M in mats if ((M @ M) % 2 == I).all() and not (M == I).all()]
assert len(invol) == 21


def homology_dim(D):
    r = rank_both(D)
    return (3 - r) - r  # dim ker - dim im


holes = [homology_dim((s + I) % 2) for s in invol]
print(f"single holes: dim H_sigma over 21 involutions = {sorted(set(holes))} (count {len(holes)})")

j0 = j0t = 0
table = {}
for i, s in enumerate(invol):
    for j, t in enumerate(invol):
        if i == j:
            continue
        D = (s + t) % 2
        D2zero = ((D @ D) % 2 == 0).all()
        commute = ((s @ t) % 2 == (t @ s) % 2).all()
        j0t += 1
        j0 += D2zero == commute
        if D2zero:
            Ns, Nt = (s + I) % 2, (t + I) % 2
            hd = homology_dim(D)
            # ker D vs ker Ns ∩ ker Nt : dim of intersection = 3 - rank([Ns; Nt])
            common = 3 - rank_both(np.vstack([Ns, Nt]))
            kerD = 3 - rank_both(D)
            st = (s @ t) % 2
            st_is_invol = ((st @ st) % 2 == I).all()
            key = (hd, kerD, common, rank_both(D))
            table[key] = table.get(key, 0) + 1
print(f"J0 D^2=0 <=> commute   {j0}/{j0t}")
print("joined pairs with D^2 = 0 (ordered, distinct):")
print("  dim H(D) | dim ker D | dim(ker N_s ∩ ker N_t) | rank D | #pairs")
for k, v in sorted(table.items()):
    print(f"  {k[0]:8d} | {k[1]:9d} | {k[2]:22d} | {k[3]:6d} | {v}")
print(f"non-commuting pairs: {j0t - sum(table.values())}")
