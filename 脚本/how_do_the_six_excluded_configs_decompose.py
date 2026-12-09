"""Hub = body subdivision of T = F ∪ m(F) (label-free; `which_diagonals_make_the_parity_pair_unique`): 6 sign configs fail to embed.
How does 6 decompose — 2×3, 1×6, 1+2+2+1?
Cells (pre-registered):
    S1 phi (Frobenius = cyclic bit rotation of K coordinates) maps the hub-body triangulation onto itself — FAIL cell: not invariant
       (then phi is no symmetry of this object and orbit counts below are void)
    S2 orbits of the 6 under <phi, x4 flip>: sizes — 2×3 predicts one free orbit of size 6
    S3 locality: in each failing config, every intersecting triangle pair contains the odd face centre (the one opposite to body)
       — FAIL cell: a failing pair avoiding it
"""
import itertools

import numpy as np

import which_diagonals_make_the_parity_pair_unique as W

R = W.R
HUB_B = tuple(0 if W.kind(W.cuts_of(f)[0]) == "B" else 1 for f in W.N2)
rot = lambda k: ((k << 1) | (k >> 2)) & 7                      # cyclic shift of the 3 coordinate bits
crot = lambda c: (c[2], c[0], c[1])
body = R.CENTRES.index(next(c for c in R.CENTRES if R.cell_dim(c) == 3))


def relabel(x):
    if isinstance(x, int):
        return rot(x)
    return ("c", R.CENTRES.index(crot(R.CENTRES[x[1]])))


def failing_pairs(signs):
    V, tris = W.build(signs, HUB_B)
    Vf = {k: np.array([float(x) for x in v]) for k, v in V.items()}
    out = []
    for t1, t2 in itertools.combinations(tris, 2):
        if len(set(t1) & set(t2)) < 3 and (R.M.bad_pair(Vf, t1, t2) or R.M.bad_pair(Vf, t2, t1)):
            out.append((t1, t2))
    return out


if __name__ == "__main__":
    # S1 — try both rotation directions (bit order vs K order is a convention)
    _, tris = W.build((1, 1, 1, 1), HUB_B)
    T = {frozenset(t) for t in tris}
    s1 = {frozenset(map(relabel, t)) for t in tris} == T
    print(f"S1 phi maps the hub-body triangulation onto itself: {s1} · body centre fixed: {relabel(('c', body)) == ('c', body)}")
    assert s1
    S = list(itertools.product((1, -1), repeat=4))
    fails = [s for s in S if failing_pairs(s)]
    j = lambda s: sum(1 for i in range(4) if i != body and s[i] != s[body])
    print(f"failing configs {len(fails)} · their j (#faces opposite body) {sorted(j(s) for s in fails)}")
    # S2 orbits; phi acts on configs by permuting centre slots
    perm = [R.CENTRES.index(crot(c)) for c in R.CENTRES]          # slot i -> slot perm[i]
    act = lambda s: tuple(s[perm.index(i)] for i in range(4))
    left, orbits = set(fails), []
    while left:
        s = left.pop()
        orb, frontier = {s}, [s]
        while frontier:
            x = frontier.pop()
            for y in (act(x), tuple(-v for v in x)):
                if y not in orb:
                    orb.add(y)
                    frontier.append(y)
        left -= orb
        orbits.append(orb)
    print(f"S2 orbits under <phi, flip>: sizes {sorted(len(o) for o in orbits)}")
    # S3 locality
    s3 = True
    for s in fails:
        odd = next(i for i in range(4) if i != body and s[i] != s[body])
        prs = failing_pairs(s)
        hit = sum(1 for t1, t2 in prs if ("c", odd) in t1 or ("c", odd) in t2)
        s3 &= hit == len(prs)
        print(f"   {s}: odd face slot {odd} · failing pairs {len(prs)} · containing the odd centre {hit} · "
              f"containing body centre {sum(1 for t1, t2 in prs if ('c', body) in t1 or ('c', body) in t2)}")
    print(f"S3 locality (every failing pair touches the odd face centre): {s3}")


# 补出处（v643）：(+;+,+,-) 唯一失败对的精确交点——哪两块三角形、R^4 交点、交点在中三角形上的重心坐标（Fraction 精确解 ＋ LP 解对照）
if __name__ == "__main__":
    from fractions import Fraction as Fr

    from scipy.optimize import linprog

    h = Fr(1, 2)
    # 预注册：存档手附段逐字值（中三角形 F(½,½,1), F(½,1,½), F(1,½,½) · 扇三角形 ½·111, (1,1,1), (0,1,1) · 交点 · 重心坐标）
    EXP = {
        "pairs": 1,
        "middle": ((h, h, 1), (h, 1, h), (1, h, h)),
        "fan": frozenset({(h, h, h), (1, 1, 1), (0, 1, 1)}),
        "point": (Fr(3, 5), Fr(7, 10), Fr(7, 10), Fr(3, 10)),
        "bary": (Fr(2, 5), Fr(2, 5), Fr(1, 5)),
    }
    s = [0] * 4
    s[body] = 1
    for i, v in zip([i for i in range(4) if i != body], (1, 1, -1)):      # (+;+,+,-): body +, face slots in CENTRES order
        s[i] = v
    s = tuple(s)
    V, _ = W.build(s, HUB_B)
    prs = failing_pairs(s)
    xyz = lambda x: tuple(Fr(c) for c in V[x][:3])
    t_mid, t_fan = next(((a, b) if all(not isinstance(x, int) for x in a) else (b, a)) for a, b in prs[:1])
    mid_v = sorted(t_mid, key=xyz)                                     # middle triangle vertices in coordinate order
    P = [list(map(Fr, V[x])) for x in mid_v]
    fan_sorted = sorted(t_fan, key=lambda x: (isinstance(x, int), [-c for c in xyz(x)]))   # centre first, then vertices
    Q = [list(map(Fr, V[x])) for x in fan_sorted]
    # exact: sum l_i P_i - sum m_j Q_j = 0 (4 rows), sum l = 1, sum m = 1 — 6x6, Gauss-Jordan over Q
    A = [[P[i][d] for i in range(3)] + [-Q[j][d] for j in range(3)] + [Fr(0)] for d in range(4)]
    A += [[Fr(1)] * 3 + [Fr(0)] * 3 + [Fr(1)], [Fr(0)] * 3 + [Fr(1)] * 3 + [Fr(1)]]
    rank = 0
    for c in range(6):
        piv = next((r for r in range(rank, 6) if A[r][c] != 0), None)
        if piv is None:
            continue
        A[rank], A[piv] = A[piv], A[rank]
        A[rank] = [x / A[rank][c] for x in A[rank]]
        for r in range(6):
            if r != rank and A[r][c] != 0:
                A[r] = [x - A[r][c] * y for x, y in zip(A[r], A[rank])]
        rank += 1
    assert rank == 6, f"intersection system singular (rank {rank}): not a single point"
    lm = [A[r][6] for r in range(6)]
    point = tuple(sum(lm[i] * P[i][d] for i in range(3)) for d in range(4))
    inside = all(x >= 0 for x in lm)
    # LP cross-check: same equality system, zero objective (feasible set = the intersection; unique point when rank 6)
    Aeq = np.zeros((6, 6))
    beq = np.zeros(6)
    for d in range(4):
        Aeq[d, :3] = [float(p[d]) for p in P]
        Aeq[d, 3:] = [-float(q[d]) for q in Q]
    Aeq[4, :3], Aeq[5, 3:], beq[4], beq[5] = 1, 1, 1, 1
    res = linprog(np.zeros(6), A_eq=Aeq, b_eq=beq, bounds=[(0, None)] * 6, method="highs")
    lp_ok = res.status == 0 and np.allclose(res.x, [float(x) for x in lm], atol=1e-7)
    fmt = lambda c: "(" + ",".join("½" if x == h else str(x) for x in c) + ")"
    got = {"pairs": len(prs), "middle": tuple(xyz(x) for x in mid_v), "fan": frozenset(xyz(x) for x in t_fan),
           "point": point, "bary": tuple(lm[:3])}
    print(f"— 补出处（v643）：failing pair (code, exact Fraction solve + LP x): for (+;+,+,-) = {s} intersecting pairs {len(prs)}: "
          f"middle triangle ({', '.join('F' + fmt(xyz(x)) for x in mid_v)})")
    print(f"  × fan triangle ({', '.join(fmt(xyz(x)) for x in fan_sorted)}); intersection point ({', '.join(map(str, point))}), "
          f"barycentric {', '.join(map(str, lm[:3]))} on the middle triangle (fan side {', '.join(map(str, lm[3:]))}) · "
          f"inside both: {inside} · LP x = exact: {lp_ok}")
    bad = [k for k in EXP if EXP[k] != got[k]]
    print("    MATCH (pairs, middle, fan, point, barycentric)" if not bad and inside and lp_ok
          else f"    MISMATCH 预期 {[(k, EXP[k]) for k in bad]} 实得 {[(k, got[k]) for k in bad]} · inside {inside} · LP {lp_ok}")
