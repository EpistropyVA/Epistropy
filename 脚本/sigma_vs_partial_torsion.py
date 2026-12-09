# -*- coding: utf-8 -*-
"""
sigma_vs_partial_torsion.py

算什么
------
测两件事：
  (A) 「反复 -1 能退多远」是否可作为「阻力」的度量。
  (B) sigma（对径对合）是否满足「链不变、核变」——即 sigma 与 partial 对易，
      C_* 与 partial 都不改，而挠出现在商上。

辖域
----
- 单纯复形，整系数与 F2 系数，同调由 Smith 标准形给出（精确整数运算，无浮点）。
- 对象四件：
    icosa      正二十面体边界 = S^2 的 sigma-等变三角剖分（12 顶 30 边 20 面）
    rp2        icosa / 对径 = RP^2（6 顶 15 边 10 面）
    s1vs2      S^1 v S^2（四面体边界 + 一条三角圈），作为「同 mod-2 读数但无挠」的对照臂
    Z4 / Z2^2  阶 4 的两个群，作为 -1 轨道长度的对照臂
- 不做：上同调 Bockstein 的直接实现；本脚本用 UCT 的挠项作等价读数。

预注册（跑之前写死，不改）
--------------------------
P1  rp2 与 s1vs2 的 mod-2 Betti 数完全相同，均为 (1, 1, 1)
P2  整系数下两者不同：rp2 的 H_1 含 Z/2 挠，s1vs2 全自由
P3  两者的「回退层数上限」相同（均为链长 2），与挠无关
      => 若 HELD，「退多远」不是阻力的度量
P4  对径 sigma 与 partial 对易（sigma 是链自同构），icosa 的 C_* 与 partial 不因 sigma 改变；
      icosa 无挠而其 sigma-商 rp2 有 2-挠
P5  Z/4 中反复 -1 的轨道长度 = 4（遍历全体），(Z/2)^2 中 = 2
      => 若 HELD，有挠的那个反而走得更远，「有挠 => 走不动」这个方向被证伪

P3 与 P5 是预期会杀掉「阻力 = 走不远」这条读法的两臂。
"""

from fractions import Fraction
from itertools import combinations

# ---------------------------------------------------------------- 整数线性代数

def smith_normal_form(mat):
    """整数矩阵的 Smith 标准形对角元（非零部分），返回 (rank, [d1, d2, ...])。
    d_i 为不变因子，d1 | d2 | ...。输入为行列表，不被修改。"""
    A = [row[:] for row in mat]
    m = len(A)
    n = len(A[0]) if m else 0
    divisors = []
    r = 0
    while r < m and r < n:
        # 找当前子块中绝对值最小的非零元作 pivot
        piv = None
        best = None
        for i in range(r, m):
            for j in range(r, n):
                v = A[i][j]
                if v != 0 and (best is None or abs(v) < best):
                    best = abs(v)
                    piv = (i, j)
        if piv is None:
            break
        pi, pj = piv
        A[r], A[pi] = A[pi], A[r]
        for row in A:
            row[r], row[pj] = row[pj], row[r]
        # 用 pivot 消去同行同列，直到干净
        while True:
            changed = False
            for i in range(r + 1, m):
                if A[i][r] != 0:
                    q = A[i][r] // A[r][r]
                    for j in range(r, n):
                        A[i][j] -= q * A[r][j]
                    if A[i][r] != 0:
                        A[r], A[i] = A[i], A[r]
                        changed = True
            for j in range(r + 1, n):
                if A[r][j] != 0:
                    q = A[r][j] // A[r][r]
                    for i in range(r, m):
                        A[i][j] -= q * A[i][r]
                    if A[r][j] != 0:
                        for row in A:
                            row[r], row[j] = row[j], row[r]
                        changed = True
            if not changed:
                break
        divisors.append(abs(A[r][r]))
        r += 1
    # 修正整除链
    for i in range(len(divisors)):
        for j in range(i + 1, len(divisors)):
            a, b = divisors[i], divisors[j]
            if a and b % a != 0:
                g = gcd(a, b)
                l = a * b // g
                divisors[i], divisors[j] = g, l
    return r, divisors


def gcd(a, b):
    while b:
        a, b = b, a % b
    return abs(a)


def rank_mod2(mat):
    """F2 上的秩，位运算消元。"""
    if not mat or not mat[0]:
        return 0
    n = len(mat[0])
    rows = [sum(((v % 2) & 1) << j for j, v in enumerate(r)) for r in mat]
    rank = 0
    for col in range(n):
        bit = 1 << col
        piv = None
        for i in range(rank, len(rows)):
            if rows[i] & bit:
                piv = i
                break
        if piv is None:
            continue
        rows[rank], rows[piv] = rows[piv], rows[rank]
        for i in range(len(rows)):
            if i != rank and (rows[i] & bit):
                rows[i] ^= rows[rank]
        rank += 1
    return rank


# ---------------------------------------------------------------- 单纯复形

class Complex:
    """由顶点排序诱导定向的单纯复形。simplices[k] 为 k-单形（排序元组）列表。"""

    def __init__(self, name, top_faces):
        self.name = name
        dim = max(len(f) for f in top_faces) - 1
        cells = [set() for _ in range(dim + 1)]
        for f in top_faces:
            f = tuple(sorted(f))
            for k in range(len(f)):
                for s in combinations(f, k + 1):
                    cells[k].add(s)
        self.simplices = [sorted(c) for c in cells]
        self.index = [{s: i for i, s in enumerate(lv)} for lv in self.simplices]
        self.dim = dim

    def boundary(self, k):
        """partial_k : C_k -> C_{k-1}，返回行 = C_{k-1} 基，列 = C_k 基。"""
        if k <= 0 or k > self.dim:
            return [[0] * len(self.simplices[k])] if 0 <= k <= self.dim else [[0]]
        rows = len(self.simplices[k - 1])
        cols = len(self.simplices[k])
        M = [[0] * cols for _ in range(rows)]
        for j, s in enumerate(self.simplices[k]):
            for t, v in enumerate(s):
                face = s[:t] + s[t + 1:]
                M[self.index[k - 1][face]][j] += (-1) ** t
        return M

    def homology_Z(self):
        """返回每维 (自由秩, 挠系数列表)。"""
        out = []
        for k in range(self.dim + 1):
            nk = len(self.simplices[k])
            Bk = self.boundary(k)
            rk_k = smith_normal_form(Bk)[0] if k >= 1 else 0
            if k + 1 <= self.dim:
                Bk1 = self.boundary(k + 1)
                rk_k1, divs = smith_normal_form(Bk1)
            else:
                rk_k1, divs = 0, []
            free = nk - rk_k - rk_k1
            torsion = [d for d in divs if d > 1]
            out.append((free, torsion))
        return out

    def betti_F2(self):
        out = []
        for k in range(self.dim + 1):
            nk = len(self.simplices[k])
            rk_k = rank_mod2(self.boundary(k)) if k >= 1 else 0
            rk_k1 = rank_mod2(self.boundary(k + 1)) if k + 1 <= self.dim else 0
            out.append(nk - rk_k - rk_k1)
        return out


# ---------------------------------------------------------------- 对象构造

def icosahedron():
    """正二十面体边界，顶点为 (0,+-1,+-phi) 的循环轮换，对径闭合。
    返回 (面列表, 顶点坐标字典, 对径置换)。"""
    phi = Fraction(0)  # 用精确判据代替浮点：以整数坐标 (0,+-1,+-P) 的符号模式建图
    # 用符号坐标：以 golden ratio 的整数代理无法保距，故此处直接用浮点求最近邻，
    # 但只用于「谁与谁相邻」这一离散判定，阈值间隔极大，判定稳健。
    import math
    g = (1 + math.sqrt(5)) / 2
    pts = []
    for s1 in (1, -1):
        for s2 in (1, -1):
            pts.append((0.0, s1 * 1.0, s2 * g))
            pts.append((s1 * 1.0, s2 * g, 0.0))
            pts.append((s2 * g, 0.0, s1 * 1.0))
    pts = sorted(set(pts))
    assert len(pts) == 12, len(pts)

    def d2(a, b):
        return sum((x - y) ** 2 for x, y in zip(a, b))

    edge_len = min(d2(a, b) for a, b in combinations(pts, 2))
    adj = {i: set() for i in range(12)}
    for i, j in combinations(range(12), 2):
        if abs(d2(pts[i], pts[j]) - edge_len) < 1e-9:
            adj[i].add(j)
            adj[j].add(i)
    faces = []
    for i, j, k in combinations(range(12), 3):
        if j in adj[i] and k in adj[i] and k in adj[j]:
            faces.append((i, j, k))
    assert len(faces) == 20, len(faces)

    anti = {}
    for i, p in enumerate(pts):
        neg = tuple(-x for x in p)
        anti[i] = min(j for j, q in enumerate(pts) if d2(q, neg) < 1e-12)
    assert all(anti[anti[i]] == i and anti[i] != i for i in range(12))
    return faces, pts, anti


def quotient_by_antipodal(faces, anti):
    """对径商：把 i 与 anti[i] 认同，取每对的较小者作代表。"""
    rep = {i: min(i, anti[i]) for i in anti}
    qfaces = set()
    for f in faces:
        qfaces.add(tuple(sorted(rep[v] for v in f)))
    return sorted(qfaces)


def s1_wedge_s2():
    """四面体边界（顶点 0-3）+ 三角圈（0-4-5-0），在顶点 0 处楔合。"""
    faces = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]
    loop = [(0, 4), (4, 5), (0, 5)]
    return faces + loop


def sigma_commutes(cx, anti):
    """检验 sigma 诱导的链映射与 partial 对易：sigma . partial == partial . sigma。
    返回 (是否对易, 各维最大偏差)。"""
    def sig_simplex(s):
        img = tuple(sorted(anti[v] for v in s))
        # 定向符号 = 顶点重排的置换符号
        mapped = [anti[v] for v in s]
        order = sorted(range(len(mapped)), key=lambda t: mapped[t])
        perm = [order.index(t) for t in range(len(mapped))]
        sign = 1
        seen = [False] * len(perm)
        for st in range(len(perm)):
            if seen[st]:
                continue
            L = 0
            x = st
            while not seen[x]:
                seen[x] = True
                x = perm[x]
                L += 1
            if L % 2 == 0:
                sign = -sign
        return img, sign

    devs = []
    ok = True
    for k in range(1, cx.dim + 1):
        nk = len(cx.simplices[k])
        Bk = cx.boundary(k)
        Sk = [[0] * nk for _ in range(nk)]
        for j, s in enumerate(cx.simplices[k]):
            img, sg = sig_simplex(s)
            Sk[cx.index[k][img]][j] = sg
        nkm = len(cx.simplices[k - 1])
        Skm = [[0] * nkm for _ in range(nkm)]
        for j, s in enumerate(cx.simplices[k - 1]):
            img, sg = sig_simplex(s)
            Skm[cx.index[k - 1][img]][j] = sg
        # partial . sigma
        A = [[sum(Bk[a][t] * Sk[t][b] for t in range(nk)) for b in range(nk)]
             for a in range(nkm)]
        # sigma . partial
        B = [[sum(Skm[a][t] * Bk[t][b] for t in range(nkm)) for b in range(nk)]
             for a in range(nkm)]
        dev = max((abs(A[a][b] - B[a][b]) for a in range(nkm) for b in range(nk)),
                  default=0)
        devs.append(dev)
        if dev != 0:
            ok = False
    return ok, devs


def minus_one_orbit(group):
    """反复施加 -1（即减去生成元）自 identity 出发的轨道长度。
    group: 'Z4' 或 'Z2xZ2'。"""
    if group == 'Z4':
        cur, gen, mod = 0, 1, 4
        seen = []
        while cur not in seen:
            seen.append(cur)
            cur = (cur - gen) % mod
        return len(seen), seen
    if group == 'Z2xZ2':
        cur, gen = (0, 0), (1, 0)
        seen = []
        while cur not in seen:
            seen.append(cur)
            cur = ((cur[0] - gen[0]) % 2, (cur[1] - gen[1]) % 2)
        return len(seen), seen
    raise ValueError(group)


# ---------------------------------------------------------------- 主流程

def fmt_h(h):
    parts = []
    for k, (free, tor) in enumerate(h):
        s = 'Z^%d' % free if free else '0'
        if tor:
            s += ' + ' + ' + '.join('Z/%d' % t for t in tor)
        parts.append('H_%d = %s' % (k, s))
    return ' | '.join(parts)


def main():
    lines = []
    def P(s=''):
        lines.append(s)
        print(s)

    P('=' * 72)
    P('sigma vs partial : 挠从哪里来 · 五臂预注册')
    P('=' * 72)

    faces, pts, anti = icosahedron()
    icosa = Complex('icosa (S^2)', faces)
    rp2 = Complex('rp2 = icosa / antipodal', quotient_by_antipodal(faces, anti))
    s1s2 = Complex('S^1 v S^2', s1_wedge_s2())

    for cx in (icosa, rp2, s1s2):
        P()
        P('[%s]' % cx.name)
        P('  单形计数        : %s  (chi = %d)'
          % ([len(l) for l in cx.simplices],
             sum((-1) ** k * len(l) for k, l in enumerate(cx.simplices))))
        P('  H_*(-; Z)       : %s' % fmt_h(cx.homology_Z()))
        P('  Betti(-; F2)    : %s' % cx.betti_F2())

    P()
    P('-' * 72)
    P('P1  rp2 与 S^1vS^2 的 mod-2 Betti 相同，均为 (1,1,1)')
    b_rp2, b_w = rp2.betti_F2(), s1s2.betti_F2()
    p1 = (b_rp2 == [1, 1, 1] and b_w == [1, 1, 1])
    P('    rp2 = %s   S^1vS^2 = %s   -> %s' % (b_rp2, b_w, 'HELD' if p1 else 'DEAD'))

    P()
    P('P2  整系数下两者不同：rp2 含 Z/2 挠，S^1vS^2 全自由')
    h_rp2, h_w = rp2.homology_Z(), s1s2.homology_Z()
    tor_rp2 = [t for _, t in h_rp2 if t]
    tor_w = [t for _, t in h_w if t]
    p2 = (tor_rp2 == [[2]] and tor_w == [])
    P('    rp2 挠 = %s   S^1vS^2 挠 = %s   -> %s'
      % (tor_rp2, tor_w, 'HELD' if p2 else 'DEAD'))

    P()
    P('P3  两者「回退层数上限」相同（= 链长 2），与挠无关')
    d_rp2, d_w = rp2.dim, s1s2.dim
    p3 = (d_rp2 == d_w == 2)
    P('    链长 rp2 = %d   S^1vS^2 = %d   -> %s'
      % (d_rp2, d_w, 'HELD' if p3 else 'DEAD'))
    P('    读数：回退深度由链长封顶，两臂同为 2，而挠一有一无')
    P('    => 「退多远」与挠正交，不可作阻力的度量')

    P()
    P('P4  sigma 与 partial 对易；icosa 无挠而其 sigma-商 rp2 有 2-挠')
    ok, devs = sigma_commutes(icosa, anti)
    tor_ic = [t for _, t in icosa.homology_Z() if t]
    p4 = ok and tor_ic == [] and tor_rp2 == [[2]]
    P('    sigma.partial - partial.sigma 各维最大偏差 = %s   对易 = %s'
      % (devs, ok))
    P('    icosa 挠 = %s   商 rp2 挠 = %s' % (tor_ic, tor_rp2))
    P('    C_* 计数 icosa = %s   商 = %s'
      % ([len(l) for l in icosa.simplices], [len(l) for l in rp2.simplices]))
    P('    -> %s' % ('HELD' if p4 else 'DEAD'))

    P()
    P('P5  Z/4 中反复 -1 的轨道长 = 4；(Z/2)^2 中 = 2')
    n4, o4 = minus_one_orbit('Z4')
    n2, o2 = minus_one_orbit('Z2xZ2')
    p5 = (n4 == 4 and n2 == 2)
    P('    Z/4     轨道 = %s  长度 %d' % (o4, n4))
    P('    (Z/2)^2 轨道 = %s  长度 %d' % (o2, n2))
    P('    -> %s' % ('HELD' if p5 else 'DEAD'))
    P('    读数：有 2-挠的 Z/4 走满全体，无挠的 (Z/2)^2 两步折返')
    P('    => 「有挠 => 退不动」方向被证伪')

    P()
    P('=' * 72)
    res = [('P1', p1), ('P2', p2), ('P3', p3), ('P4', p4), ('P5', p5)]
    P('汇总  ' + '  '.join('%s=%s' % (k, 'HELD' if v else 'DEAD') for k, v in res))
    P('=' * 72)

    with open('sigma_vs_partial_torsion_results.txt', 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
