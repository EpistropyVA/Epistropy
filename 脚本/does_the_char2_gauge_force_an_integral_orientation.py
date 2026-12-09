"""char 2 builds in 2D; does Z (not char 2) then find a canonical orientation for free?

Two Fano planes F, G on the same 7 points with no common line: every pair of points lies in one
line of each, so the 14 triangles close mod 2 (each edge twice). Mod 2 cannot tell torus from Klein
bottle (both chi = 0, H2(F2) = F2). Orientability is a Z statement.
Pre-registered:
    T1  each Fano plane has exactly 8 line-disjoint partners; 30 * 8 / 2 = 120 pairs
    T2  all 120 unions are closed surfaces and all are tori: rank_Q ker d2 = 1, H1 torsion-free (rank_F2 = rank_Q of d1, d2)
    X1  control: 6-vertex RP^2 -> H2(F2) = F2 but H2(Q) = 0 (detector must call it non-orientable)
EDA:
    O1  orient F's lines by the torus orientation; build e_a e_b = s e_c (cyclic, e_i^2 = -1);
        is the 8-dim algebra alternative (= an octonion table)? count over 120 pairs (both F and G sides)
F2 ranks: hand bitmask and galois; Q ranks: sympy.
"""
import itertools
import random

import numpy as np
import sympy
import galois

GF = galois.GF(2)
STD = [(0, 1, 3), (1, 2, 4), (2, 3, 5), (3, 4, 6), (4, 5, 0), (5, 6, 1), (6, 0, 2)]


def norm(lines):
    return frozenset(frozenset(l) for l in lines)


fanos = {norm([[p[x] for x in l] for l in STD]) for p in itertools.permutations(range(7))}
fanos = list(fanos)
assert len(fanos) == 30


def rank_bits(M):
    rows = [int("".join(map(str, r)), 2) for r in M]
    r = 0
    width = len(M[0]) if M else 0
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


def complex_of(faces, nv):
    faces = [tuple(sorted(f)) for f in faces]
    edges = sorted({e for f in faces for e in itertools.combinations(f, 2)})
    eidx = {e: i for i, e in enumerate(edges)}
    d1 = np.zeros((nv, len(edges)), dtype=int)
    for j, (a, b) in enumerate(edges):
        d1[a, j], d1[b, j] = -1, 1
    d2 = np.zeros((len(edges), len(faces)), dtype=int)
    for j, (a, b, c) in enumerate(faces):
        d2[eidx[(b, c)], j] += 1
        d2[eidx[(a, c)], j] -= 1
        d2[eidx[(a, b)], j] += 1
    return faces, edges, d1, d2


def is_surface(faces, nv):
    for v in range(nv):
        link = [tuple(x for x in f if x != v) for f in faces if v in f]
        deg = {}
        for a, b in link:
            deg[a] = deg.get(a, 0) + 1
            deg[b] = deg.get(b, 0) + 1
        if any(d != 2 for d in deg.values()):
            return False
        # connected single cycle
        adj = {}
        for a, b in link:
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)
        start = link[0][0]
        seen, stack = {start}, [start]
        while stack:
            x = stack.pop()
            for y in adj[x]:
                if y not in seen:
                    seen.add(y)
                    stack.append(y)
        if len(seen) != len(deg):
            return False
    return True


def ranks(d):
    rq = sympy.Matrix(d.tolist()).rank()
    m2 = (d % 2).tolist()
    r2a = rank_bits(m2)
    r2b = int(np.linalg.matrix_rank(GF(d % 2)))
    assert r2a == r2b
    return rq, r2a


def homology(faces, nv):
    faces, edges, d1, d2 = complex_of(faces, nv)
    r1q, r12 = ranks(d1)
    r2q, r22 = ranks(d2)
    H2q = len(faces) - r2q
    H22 = len(faces) - r22
    torsion_free = (r1q == r12) and (r2q == r22)
    return H2q, H22, torsion_free, faces, d2


def orientation(faces, d2):
    """the integral 2-cycle (coefficients +-1 on each face, normalised first = +1)."""
    ns = sympy.Matrix(d2.tolist()).nullspace()
    assert len(ns) == 1
    v = ns[0] / ns[0][0]
    assert all(abs(x) == 1 for x in v)
    return [int(x) for x in v]


def cyclic_orders(faces, coeffs, which):
    """face (a<b<c) with coefficient +1 means cyclic order a->b->c; -1 means a->c->b."""
    out = {}
    for f, s in zip(faces, coeffs):
        if frozenset(f) in which:
            a, b, c = f
            out[frozenset(f)] = (a, b, c) if s == 1 else (a, c, b)
    return out


def alternative(orders):
    # basis 0 = 1, 1..7 = e_0..e_6
    T = np.zeros((8, 8, 8), dtype=int)
    T[0, 0, 0] = 1
    for i in range(1, 8):
        T[0, i, i] = T[i, 0, i] = 1
        T[i, i, 0] = -1
    for (a, b, c) in orders.values():
        for (x, y, z) in ((a, b, c), (b, c, a), (c, a, b)):
            T[x + 1, y + 1, z + 1] = 1
            T[y + 1, x + 1, z + 1] = -1

    def mul(u, v):
        return np.einsum("i,j,ijk->k", u, v, T)

    rng = np.random.default_rng(0)
    for _ in range(20):
        x, y = rng.integers(-3, 4, 8), rng.integers(-3, 4, 8)
        if (mul(mul(x, x), y) != mul(x, mul(x, y))).any() or (mul(mul(y, x), x) != mul(y, mul(x, x))).any():
            return False
    return True


if __name__ == "__main__":
    partners = {i: [j for j in range(30) if not (fanos[i] & fanos[j])] for i in range(30)}
    t1 = all(len(v) == 8 for v in partners.values())
    pairs = [(i, j) for i in range(30) for j in partners[i] if i < j]
    print(f"T1 every Fano has 8 line-disjoint partners: {t1} · pairs {len(pairs)}")

    t2 = surf = 0
    o1 = {"F": 0, "G": 0}
    for i, j in pairs:
        faces = [tuple(l) for l in fanos[i]] + [tuple(l) for l in fanos[j]]
        if is_surface(faces, 7):
            surf += 1
        H2q, H22, tf, fs, d2 = homology(faces, 7)
        if H2q == 1 and H22 == 1 and tf:
            t2 += 1
            co = orientation(fs, d2)
            o1["F"] += alternative(cyclic_orders(fs, co, fanos[i]))
            o1["G"] += alternative(cyclic_orders(fs, co, fanos[j]))
    print(f"T2 closed surfaces {surf}/{len(pairs)} · tori (H2_Q = Z, H1 torsion-free) {t2}/{len(pairs)}")

    rp2 = [(0, 1, 3), (0, 1, 5), (0, 2, 4), (0, 2, 5), (0, 3, 4), (1, 2, 3), (1, 2, 4), (1, 4, 5), (2, 3, 5), (3, 4, 5)]
    assert is_surface(rp2, 6)
    H2q, H22, tf, _, _ = homology(rp2, 6)
    print(f"X1 RP^2_6: surface True · H2(Q) = {H2q} · H2(F2) = {H22} · torsion-free {tf}")

    print(f"O1 torus orientation on F's lines gives an alternative (octonion) table: {o1['F']}/{t2} · on G's lines: {o1['G']}/{t2}")
    # control for O1: random orientations of the same 7 lines
    rnd = random.Random(1)
    hits = 0
    for _ in range(200):
        ords = {}
        for l in fanos[0]:
            a, b, c = sorted(l)
            ords[l] = (a, b, c) if rnd.random() < 0.5 else (a, c, b)
        hits += alternative(ords)
    print(f"O1 control: random orientations of one Fano that are alternative {hits}/200 (expect 16/128 = 1/8)")


# 补出处（v643）：一张 Fano（fanos[0]）的 128 种线定向中交错（八元数表）的有几种；8 个线不交伙伴 × 整体 ±1 诱导的定向有几种、是否恰为那一组（原存档手附段，出自 _b1.py）
if __name__ == "__main__":
    # 预注册：存档手附段逐字值（运行前写入，不随读数改）
    EXPECT_B1 = [
        "B1 alternative orientations of one Fano (exhaustive 128): 16",
        "B1 induced by 8 partners x 2 signs: 16 distinct · equal to the alternative set: True",
    ]
    F0 = fanos[0]
    lines0 = sorted(F0, key=sorted)
    all_alt = set()
    for bits in itertools.product((0, 1), repeat=7):
        ords = {}
        for l, s in zip(lines0, bits):
            a, b, c = sorted(l)
            ords[l] = (a, b, c) if s == 0 else (a, c, b)
        if alternative(ords):
            all_alt.add(tuple(ords[l] for l in lines0))
    induced = set()
    for j in partners[0]:
        faces = [tuple(l) for l in F0] + [tuple(l) for l in fanos[j]]
        _, _, _, fs, d2 = homology(faces, 7)
        co = orientation(fs, d2)
        for sgn in (1, -1):
            o = cyclic_orders(fs, [sgn * c for c in co], F0)
            induced.add(tuple(o[l] for l in lines0))
    got_B1 = [
        f"B1 alternative orientations of one Fano (exhaustive 128): {len(all_alt)}",
        f"B1 induced by {len(partners[0])} partners x 2 signs: {len(induced)} distinct · equal to the alternative set: {induced == all_alt}",
    ]
    for got, want in zip(got_B1, EXPECT_B1):
        print(got)
        print("   补出处 " + ("MATCH" if got == want else f"MISMATCH 预期 {want!r} 实得 {got!r}"))
