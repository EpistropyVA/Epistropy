# -*- coding: utf-8 -*-
"""
four_planes_at_1d2d_interface.py

算什么
------
L_{e_a} 把 8D 分成 4 个不变 2-平面（cupsquare_and_fano_trace.py 已测）。
本脚本问：这 4 个平面在「1D∩2D 界面」上能否被区分。
界面按「只有 7 点、不考虑 7 线」取，其对称群相应地从 PGL(3,2)（阶 168）
放大到 S_7（阶 5040）——线一旦不计，点之间就没有内禀标签。

判别方式
--------
「可区分」取操作定义：在给定对称群下，该对象的轨道为单点（即被群固定）。
轨道 = 单点 => 群无法把它换成别的 => 有内禀标签 => 可区分。
轨道 > 单点 => 群把它送到同类的其他成员 => 无内禀标签 => 不可区分。

辖域
----
- 八元数乘法表由带定向 Fano 七线生成，整数精确（cupsquare_and_fano_trace.py 同一张表）。
- 不变平面由 L_{e_a} 在基向量上的作用直接读出，不做数值特征分解。
- PGL(3,2) 实现为 F_2 上 3x3 可逆矩阵（阶 168），作用在 7 个非零向量上。
- 「1D∩2D 界面」的形式化取「点集 + 全对称群 S_7」；这是对
  「在 1D∩2D 的界面上不考虑 7 线」（v472）的一个操作化，**非框架已有定义**。

预注册（跑之前写死，不改）
--------------------------
P30  L_{e_a} 的 4 个不变 2-平面 = {e_0, e_a} 一个，
       加上「过点 a 的 3 条 Fano 线各自的另两点」三个
P31  4 个平面里含实单位 e_0 的恰 1 个 => 该平面靠 e_0 即可辨认；
       其余 3 个的标签只有「哪两点配对」
P32  6 个虚点配成 3 对的方式共 15 种。
       在 S_7 的点稳定子（阶 720）下这 15 种构成**单一轨道** => 不可区分；
       在 PGL(3,2) 的点稳定子（阶 24）下正确配对为**不动点** => 可区分。
       => 区分能力恰由 7 线提供，不由 7 点提供。
P33  PGL(3,2) 的点稳定子阶 = 168/7 = 24，其在过 a 的 3 条线上的像 = 全 S_3（阶 6）
       => 3 条线两两等价，故 3 个平面即便在有线的情形也**互相之间**无序，
          只是作为一个集合被定住。
"""

import sys
from itertools import combinations, permutations, product

try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

FANO_LINES = [(1, 2, 3), (1, 4, 5), (1, 7, 6),
              (2, 4, 6), (2, 5, 7), (3, 4, 7), (3, 6, 5)]


def octonion_table():
    mul = [[None] * 8 for _ in range(8)]
    for i in range(8):
        mul[0][i] = (1, i)
        mul[i][0] = (1, i)
    for i in range(1, 8):
        mul[i][i] = (-1, 0)
    for (a, b, c) in FANO_LINES:
        for (x, y, z) in ((a, b, c), (b, c, a), (c, a, b)):
            mul[x][y] = (1, z)
            mul[y][x] = (-1, z)
    return mul


def invariant_planes(mul, a):
    """L_{e_a} 作用下的不变 2-平面，以基向量下标对表示。
    e_a * e_j = +-e_k；若 e_a * e_k = -+e_j，则 {j,k} 张成不变平面。"""
    planes = set()
    for j in range(8):
        _, k = mul[a][j]
        _, back = mul[a][k]
        if back == j and j != k:
            planes.add(frozenset((j, k)))
    return sorted(planes, key=lambda s: sorted(s))


def lines_through(p):
    return [L for L in FANO_LINES if p in L]


# ---------------------------------------------------------------- 群

def PGL32():
    """F_2 上 3x3 可逆矩阵，阶 168。点标号：非零向量 v -> 1..7 按二进制值。"""
    def det3(M):
        return (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
                - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
                + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])) % 2
    els = []
    for entries in product((0, 1), repeat=9):
        M = [list(entries[0:3]), list(entries[3:6]), list(entries[6:9])]
        if det3(M) == 1:
            els.append(M)
    return els


def perm_from_matrix(M):
    """M 诱导的 7 个非零向量上的置换，标号 = 二进制值 1..7。"""
    def vec(n):
        return [(n >> 0) & 1, (n >> 1) & 1, (n >> 2) & 1]
    def num(v):
        return v[0] | (v[1] << 1) | (v[2] << 2)
    p = {}
    for n in range(1, 8):
        v = vec(n)
        w = [sum(M[i][j] * v[j] for j in range(3)) % 2 for i in range(3)]
        p[n] = num(w)
    return p


def all_pairings(points):
    """把 points（偶数个）配成对的全部方式，返回 frozenset of frozenset。"""
    pts = sorted(points)
    if not pts:
        return [frozenset()]
    a = pts[0]
    res = []
    for i in range(1, len(pts)):
        b = pts[i]
        rest = [x for x in pts[1:] if x != b]
        for sub in all_pairings(rest):
            res.append(frozenset({frozenset((a, b))} | set(sub)))
    return res


def orbit(obj, perms, act):
    seen = {obj}
    frontier = [obj]
    while frontier:
        cur = frontier.pop()
        for p in perms:
            nxt = act(cur, p)
            if nxt not in seen:
                seen.add(nxt)
                frontier.append(nxt)
    return seen


def act_pairing(pairing, perm):
    return frozenset(frozenset(perm[x] for x in pr) for pr in pairing)


# ---------------------------------------------------------------- 主流程

def main():
    out = []
    def P(s=''):
        out.append(s)
        try:
            print(s)
        except UnicodeEncodeError:
            print(s.encode('utf-8', 'replace').decode('utf-8', 'replace'))

    P('=' * 78)
    P('four_planes_at_1d2d_interface : 4 个 2 轴在 1D∩2D 界面能否区分 · P30-P33')
    P('=' * 78)

    mul = octonion_table()
    a = 1
    planes = invariant_planes(mul, a)
    P()
    P('取 a = %d。L_{e_%d} 的不变 2-平面（基下标对）:' % (a, a))
    for pl in planes:
        s = sorted(pl)
        tag = '含实单位 e_0' if 0 in s else '过点 %d 的线 %s 的另两点' % (
            a, next((L for L in lines_through(a)
                     if set(s) <= set(L)), None))
        P('    {e_%d, e_%d}   %s' % (s[0], s[1], tag))

    lt = lines_through(a)
    expect = [frozenset((0, a))] + [frozenset(set(L) - {a}) for L in lt]
    p30 = (set(planes) == set(expect) and len(planes) == 4)
    P()
    P('P30 4 个平面 = {e_0,e_a} + 过 a 的 3 条线的另两点')
    P('    过点 %d 的 Fano 线: %s' % (a, lt))
    P('    实测平面集合与预期一致 = %s   平面数 = %d  -> %s'
      % (set(planes) == set(expect), len(planes), 'HELD' if p30 else 'DEAD'))

    with_e0 = [pl for pl in planes if 0 in pl]
    p31 = (len(with_e0) == 1)
    P()
    P('P31 含 e_0 的平面恰 1 个（可靠 e_0 辨认），其余 3 个只剩「哪两点配对」')
    P('    含 e_0 的平面数 = %d  -> %s' % (len(with_e0), 'HELD' if p31 else 'DEAD'))

    others = sorted(a for a in range(1, 8) if a != 1)   # 6 个虚点（去掉 a=1）
    pairs_all = all_pairings(others)
    true_pairing = frozenset(frozenset(set(L) - {a}) for L in lt)
    P()
    P('    6 个虚点 = %s' % others)
    P('    配对方式总数 = %d' % len(pairs_all))
    P('    真实配对（由 7 线给出） = %s'
      % sorted(tuple(sorted(pr)) for pr in true_pairing))

    # S_7 的点 a 稳定子：固定 a，其余 6 点全排列，阶 720
    S7_stab = []
    for pm in permutations(others):
        d = {a: a}
        d.update(dict(zip(others, pm)))
        S7_stab.append(d)
    orb_S7 = orbit(true_pairing, S7_stab, act_pairing)

    # PGL(3,2) 的点 a 稳定子
    G = PGL32()
    perms = [perm_from_matrix(M) for M in G]
    perms = [{k: v for k, v in p.items()} for p in perms]
    PG_stab = [p for p in perms if p[a] == a]
    orb_PG = orbit(true_pairing, PG_stab, act_pairing)

    p32 = (len(orb_S7) == len(pairs_all) and len(orb_PG) == 1)
    P()
    P('P32 轨道判别（轨道 = 单点 <=> 有内禀标签 <=> 可区分）')
    P('    |PGL(3,2)| = %d   点稳定子阶 = %d' % (len(perms), len(PG_stab)))
    P('    |S_7 点稳定子| = %d' % len(S7_stab))
    P('    真实配对在 S_7 稳定子下的轨道大小 = %d  （共 %d 种配对）'
      % (len(orb_S7), len(pairs_all)))
    P('    真实配对在 PGL(3,2) 稳定子下的轨道大小 = %d' % len(orb_PG))
    P('    -> %s' % ('HELD' if p32 else 'DEAD'))
    P('    => 只有点（S_7）：15 种配对同属一个轨道 => **不可区分**')
    P('    => 有线（PGL(3,2)）：真实配对是不动点 => **可区分**')
    P('    => 区分能力由 7 线提供，7 点一点不提供')

    # 稳定子在 3 条线上的作用像
    # ⚠ v472 修：初版对 img 先做了 sorted，置换信息被抹平，idx 恒为 (0,1,2)。
    # base 必须保持与 lt 相同的顺序，img 逐条对位查表，不得排序。
    base = [tuple(sorted(set(L) - {a})) for L in lt]
    line_perms = set()
    for p in PG_stab:
        idx = tuple(base.index(tuple(sorted(p[x] for x in (set(L) - {a}))))
                    for L in lt)
        line_perms.add(idx)
    p33 = (len(PG_stab) == 24 and len(line_perms) == 6)
    P()
    P('P33 点稳定子阶 = 24，其在 3 条线上的像 = 全 S_3（阶 6）')
    P('    稳定子阶 = %d   线置换像的大小 = %d  -> %s'
      % (len(PG_stab), len(line_perms), 'HELD' if p33 else 'DEAD'))
    P('    => 3 条线两两等价 => 那 3 个平面**作为集合**被定住，')
    P('       但**彼此之间仍无序**。可区分的是「这一组」，不是「哪一个」')

    P()
    P('=' * 78)
    res = [('P30', p30), ('P31', p31), ('P32', p32), ('P33', p33)]
    P('汇总  ' + '  '.join('%s=%s' % (k, 'HELD' if v else 'DEAD') for k, v in res))
    P('=' * 78)
    P()
    P('读数：4 个 2-平面在 1D∩2D 界面（只有点）上的可区分度 = 1/4。')
    P('      唯一可辨的是含实单位 e_0 的那个；其余 3 个需要 7 线才能挑出，')
    P('      且即使有 7 线，也只能定住「这三个」，定不住「哪一个是哪一个」。')

    with open('four_planes_at_1d2d_interface_results.txt', 'w',
              encoding='utf-8') as f:
        f.write('\n'.join(out) + '\n')


if __name__ == '__main__':
    main()
