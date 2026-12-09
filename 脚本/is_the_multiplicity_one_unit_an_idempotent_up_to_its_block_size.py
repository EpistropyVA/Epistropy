# -*- coding: utf-8 -*-
"""重数 1 的单位（Steiner 系 S(t , t+1 , t+5)）在线性代数里是什么：一个差一个标量的幂等元。

问：谱序列 `⟦锚:成对闭合三级⟧` 的单位（把低一维的胞各盖恰一次的一族胞）对应的算子 P := M Mᵀ
    （M ＝ t-点子集 × 块 的包含矩阵）满足什么关系；该关系在 𝔽₂ 上逐级读作幂等还是幂零。

对象（各取标准的一个）：t = 0 一点一块 · t = 1 六点上的完美配对 · t = 2 Fano 七线 · t = 3 AG(3,2) 的 14 张 2-平面。
预注册（由「每行恰一个 1」推 MᵀM = (t+1)·I ⟹ P² = (t+1)·P）：
  G1 每个 t-点子集恰在一块里（行和恒 1）               四级全过
  G2 MᵀM = (t+1)·I                                      四级全过
  G3 P² = (t+1)·P（整数）                               四级全过
  G4 𝔽₂ 上 : t 偶 ⟹ P² = P（幂等） , t 奇 ⟹ P² = 0（幂零）
  G5 带号版 : D := 块的边界限制到单位上 , DᵀD = (t+1)·I , (DDᵀ)² = (t+1)·DDᵀ
  G6 t = 1 的 P = I + σ（σ ＝ 配对对换）
证伪格：把 Fano 的一条线换成一个非线三元组（重数不再恒 1）⟹ G1 G2 G3 应同时 FAIL。
几何格：8 点取立方体顶点 {0,1}³ 时 14 张 2-平面的体积——预期 12 张共面（体积 0）、2 张为四面体。
辖域：只测上述四个标准对象；关系 P² = (t+1)P 对任何 S(t , t+1 , v) 由同一行推导成立。全整数精确。
运行：python is_the_multiplicity_one_unit_an_idempotent_up_to_its_block_size.py
"""
from itertools import combinations
from fractions import Fraction
import io
import os


def matmul(A, B):
    n, m, p = len(A), len(B), len(B[0])
    return [[sum(A[i][k] * B[k][j] for k in range(m)) for j in range(p)] for i in range(n)]


def transpose(A):
    return [list(r) for r in zip(*A)]


def scal(c, A):
    return [[c * x for x in r] for r in A]


def eq(A, B):
    return all(a == b for ra, rb in zip(A, B) for a, b in zip(ra, rb))


def mod(A, m):
    return [[x % m for x in r] for r in A]


def is_zero(A):
    return all(x == 0 for r in A for x in r)


def ident(n):
    return [[1 if i == j else 0 for j in range(n)] for i in range(n)]


def unit(t):
    if t == 0:
        return [0], [(0,)]
    if t == 1:
        return list(range(6)), [(0, 1), (2, 3), (4, 5)]
    if t == 2:
        pts = list(range(1, 8))
        return pts, [b for b in combinations(pts, 3) if b[0] ^ b[1] ^ b[2] == 0]
    pts = list(range(8))
    return pts, [b for b in combinations(pts, 4) if b[0] ^ b[1] ^ b[2] ^ b[3] == 0]


def matrices(t, pts, blocks):
    rows = list(combinations(pts, t))
    M = [[1 if set(r) <= set(b) else 0 for b in blocks] for r in rows]
    D = []
    for r in rows:
        line = []
        for b in blocks:
            if set(r) <= set(b):
                missing = [i for i, x in enumerate(b) if x not in r][0]
                line.append((-1) ** missing)
            else:
                line.append(0)
        D.append(line)
    return rows, M, D


def gates(t, pts, blocks):
    rows, M, D = matrices(t, pts, blocks)
    Mt = transpose(M)
    P = matmul(M, Mt)
    P2 = matmul(P, P)
    g1 = all(sum(r) == 1 for r in M)
    g2 = eq(matmul(Mt, M), scal(t + 1, ident(len(blocks))))
    g3 = eq(P2, scal(t + 1, P))
    p2m = mod(P2, 2)
    g4 = eq(p2m, mod(P, 2)) if t % 2 == 0 else is_zero(p2m)
    Dt = transpose(D)
    L = matmul(D, Dt)
    g5 = eq(matmul(Dt, D), scal(t + 1, ident(len(blocks)))) and eq(matmul(L, L), scal(t + 1, L))
    return rows, P, (g1, g2, g3, g4, g5)


def det3(a, b, c):
    return (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0]))


def main():
    out = []
    ok_all = True
    for t in range(4):
        pts, blocks = unit(t)
        rows, P, g = gates(t, pts, blocks)
        tr = sum(P[i][i] for i in range(len(P)))
        out.append("t=%d  S(%d,%d,%d)  t-点子集 %d · 块 %d · tr P = %d · P 在 ℚ 上的秩 = 块数 %d（P/(t+1) 为秩 %d 的投影）"
                   % (t, t, t + 1, len(pts), len(rows), len(blocks), tr, len(blocks), len(blocks)))
        out.append("     G1 重数恒 1 %s · G2 MᵀM=(t+1)I %s · G3 P²=%d·P %s · G4 𝔽₂ 上%s %s · G5 带号版 %s"
                   % (g[0], g[1], t + 1, g[2], "幂等" if t % 2 == 0 else "幂零", g[3], g[4]))
        ok_all = ok_all and all(g)
        if t == 3:
            out.append("     mod 4 : P² ≡ 0 %s ; mod 8 : P² ≡ 0 %s" % (is_zero(mod(matmul(P, P), 4)), is_zero(mod(matmul(P, P), 8))))
        if t == 1:
            sigma = [[1 if {i, j} in [set(b) for b in blocks] else 0 for j in range(6)] for i in range(6)]
            g6 = eq(P, [[ident(6)[i][j] + sigma[i][j] for j in range(6)] for i in range(6)])
            out.append("     G6 P = I + σ %s" % g6)
            ok_all = ok_all and g6
    out.append("四级预注册 G1–G6 → %s" % ("PASS" if ok_all else "FAIL"))
    # 证伪格
    pts, blocks = unit(2)
    bad = [b for b in blocks if b != (1, 2, 3)] + [(1, 2, 4)]
    _, _, g = gates(2, pts, bad)
    out.append("证伪格（Fano 一线换成非线三元组）: G1 %s · G2 %s · G3 %s → %s"
               % (g[0], g[1], g[2], "开火" if not (g[0] or g[1] or g[2]) else "未全开火"))
    # 几何格
    pts, blocks = unit(3)
    coord = {p: ((p >> 2) & 1, (p >> 1) & 1, p & 1) for p in pts}
    flat, solid = 0, 0
    for b in blocks:
        a = coord[b[0]]
        v = [tuple(coord[x][i] - a[i] for i in range(3)) for x in b[1:]]
        d = det3(*v)
        if d == 0:
            flat += 1
        else:
            solid += 1
    out.append("几何格（8 点 = 立方体顶点）: 14 张 2-平面中共面（体积 0）%d 张 · 非退化四面体 %d 张 → %s"
               % (flat, solid, "PASS" if (flat, solid) == (12, 2) else "FAIL"))
    text = "\n".join(out) + "\n"
    print(text)
    here = os.path.dirname(os.path.abspath(__file__))
    with io.open(os.path.join(here, "is_the_multiplicity_one_unit_an_idempotent_up_to_its_block_size_results.txt"),
                 "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


if __name__ == "__main__":
    main()
