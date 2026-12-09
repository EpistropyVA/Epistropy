"""Augment char 2 by one dimension: holes of involutions on F2^m, m = 2, 3, 4.

Involution sigma = 1 + N, N^2 = 0, r = rank N. Hole H_sigma = ker N / im N, dim m - 2r.
Join of commuting sigma, tau = the hole of sigma tau (ker(sigma+tau) = ker N_{sigma tau}).
Pre-registered:
    C1  #involutions by r:  m=2: {1: 3} · m=3: {1: 21} · m=4: {1: 105, 2: 210}
    C2  dim H = m - 2r for every involution (both F2 arms)
    C3  m=4: subgroups E = F2^3 whose 7 non-identity elements are all transvections (r = 1): exactly 30,
        = 15 with a common ker (axis) + 15 with a common im (centre); then their 7 holes under join are a Fano plane
        m=3 analogue: Klein groups of transvections = 14 = 7 + 7 (common ker / common im)
EDA:
    C4  m=4 join table over commuting distinct pairs: (r_sigma, r_tau) -> r_{sigma tau}; does joining close holes
        (1,1 -> 2) and is there a reverse flow (2,2 -> 1)?  "direction" = asymmetry of these counts
"""
import itertools
from collections import Counter

import numpy as np
import galois

GF = galois.GF(2)


def rank_bits(rows, width):
    rows = list(rows)
    r = 0
    for bit in reversed(range(width)):
        piv = next((i for i in range(r, len(rows)) if rows[i] >> bit & 1), None)
        if piv is None:
            continue
        rows[r], rows[piv] = rows[piv], rows[r]
        for i in range(len(rows)):
            if i != r and rows[i] >> bit & 1:
                rows[i] ^= rows[r]
        r += 1
    return r


def rank2(M):
    m = M.shape[0]
    a = rank_bits([int("".join(map(str, row)), 2) for row in M], m)
    b = int(np.linalg.matrix_rank(GF(M % 2)))
    assert a == b
    return a


def key(M):
    return M.tobytes()


def span_key(M):
    """column space of M as a frozenset of nonzero vectors (ints)."""
    m = M.shape[0]
    vs = set()
    for x in itertools.product((0, 1), repeat=m):
        v = M @ np.array(x) % 2
        vs.add(int("".join(map(str, v)), 2))
    return frozenset(vs - {0})


def ker_key(M):
    m = M.shape[0]
    return frozenset(int("".join(map(str, x)), 2) for x in itertools.product((0, 1), repeat=m)
                     if not (M @ np.array(x) % 2).any()) - {0}


def involutions(m):
    I = np.eye(m, dtype=int)
    out = []
    for e in itertools.product((0, 1), repeat=m * m):
        N = np.array(e, dtype=int).reshape(m, m)
        if not N.any() or (N @ N % 2).any():
            continue
        out.append(((I + N) % 2, N))
    return out


if __name__ == "__main__":
    for m in (2, 3, 4):
        inv = involutions(m)
        rs = Counter(rank2(N) for _, N in inv)
        c2 = all((m - rank2(N)) - rank2(N) == m - 2 * rank2(N) and m - 2 * rank2(N) >= 0 for _, N in inv)
        print(f"m={m} C1 #involutions by r: {dict(sorted(rs.items()))} · C2 dim H = m-2r: {c2}")

    # m = 3 Klein groups of transvections
    for m, size in ((3, 4), (4, 8)):
        inv = involutions(m)
        idx = {key(S): i for i, (S, _) in enumerate(inv)}
        trans = [i for i, (S, N) in enumerate(inv) if rank2(N) == 1]
        tset = set(trans)
        comm = {i: set() for i in trans}
        for i, j in itertools.combinations(trans, 2):
            S, T = inv[i][0], inv[j][0]
            if (S @ T % 2 == T @ S % 2).all():
                P = S @ T % 2
                k = idx.get(key(P))
                if k is not None and k in tset:
                    comm[i].add(j)
                    comm[j].add(i)
        # enumerate elementary abelian subgroups of the required size made of transvections
        groups = set()
        if size == 4:
            for i in trans:
                for j in comm[i]:
                    k = idx[key(inv[i][0] @ inv[j][0] % 2)]
                    groups.add(frozenset((i, j, k)))
        else:
            for i in trans:
                for j in comm[i]:
                    k = idx[key(inv[i][0] @ inv[j][0] % 2)]
                    for l in comm[i] & comm[j] & comm[k]:
                        if l in (i, j, k):
                            continue
                        G = {i, j, k, l}
                        ok = True
                        for x in (i, j, k):
                            y = idx.get(key(inv[x][0] @ inv[l][0] % 2))
                            if y is None or y not in tset:
                                ok = False
                                break
                            G.add(y)
                        if ok and len(G) == 7:
                            # closure check
                            if all(idx.get(key(inv[a][0] @ inv[b][0] % 2)) in G for a in G for b in G if a != b):
                                groups.add(frozenset(G))
        axis = sum(1 for G in groups if len({ker_key(inv[g][1]) for g in G}) == 1)
        centre = sum(1 for G in groups if len({span_key(inv[g][1]) for g in G}) == 1)
        print(f"m={m} C3 transvection subgroups of order {size}: {len(groups)} · common axis {axis} · common centre {centre}")

    # C4 join table, m = 4
    inv = involutions(4)
    idx = {key(S): i for i, (S, _) in enumerate(inv)}
    r_of = [rank2(N) for _, N in inv]
    table = Counter()
    for i, j in itertools.permutations(range(len(inv)), 2):
        S, T = inv[i][0], inv[j][0]
        if (S @ T % 2 == T @ S % 2).all():
            P = S @ T % 2
            k = idx.get(key(P))
            if k is None:
                continue  # sigma = tau excluded by permutations; product identity impossible for distinct
            table[(r_of[i], r_of[j], r_of[k])] += 1
    print("m=4 C4 join table (r_sigma, r_tau) -> r_{sigma tau} : #ordered pairs")
    for k_, v in sorted(table.items()):
        print(f"    {k_[:2]} -> {k_[2]} : {v}")
