# -*- coding: utf-8 -*-
"""
cupsquare_and_fano_trace.py

算什么
------
A 段  「把一轴当两轴使用」是否真发生：F_2 系数杯积平方 x ∪ x。
       RP^2（sigma 自由商的产物）与环面（同为闭曲面、同系数）作配对臂，
       两者 H^1 均非零，区分力全在平方是否为零。
B 段  乘法由 Fano 7 点 7 线提供时，单个轴 e_a 的左乘算子 L_{e_a} 的
       迹、本征角、不变平面分解。检验「迹落在最大等分角」这一读法：
       本征角在 +-90 度（半圆等分）=> cos 抵消 => tr = 0。
C 段  「平方 = -I」判据三处对账：八元数 L_{e_a} · 2O · O_h。
       W3:125 已登记「O_h 无元素平方 = -I」，此处独立复算。

辖域
----
- A 段用单纯复形与 Alexander-Whitney 公式，F_2 系数，顶点全序由整数标号给出。
    RP^2 取正二十面体的对径商（与 sigma_vs_partial_torsion.py 同一构造）。
    环面取 7 顶点 Csaszar 剖分：三角形 {i,i+1,i+3} 与 {i,i+2,i+3} (mod 7)。
    两者先由整系数同调自验身份，再做杯积。
- B 段八元数乘法表由带定向的 Fano 七线生成，整数精确（元素为 0,+-1）。
- C 段 O_h 为带符号置换矩阵，2O 为单位四元数（键取 6 位）。
- 不做：Sq^1 与框架 partial-级联算子的同一性。§1b.9 标注「仅同形，非同一算子，未证」，
  本脚本不跨这条线，只算 Sq^1 = x ∪ x 本身。

预注册（跑之前写死，不改）
--------------------------
P25  RP^2: dim H^1(F_2) = 1，其生成元 x 满足 x ∪ x != 0 于 H^2
P26  环面: dim H^1(F_2) = 2，**每个** H^1 类都满足 x ∪ x = 0
       => 同维同系数，平方一有一无，区分力全在挠
P27  八元数 L_{e_a} (a=1..7)：tr = 0 全部 7 个；L^2 = -I 全部 7 个
P28  L_{e_a} 把 8D 分成 4 个不变 2-平面，每个平面上转角恒为 90 度
       => 「最大等分角」的字面读数：本征角 +-90，cos 抵消，迹为 0
P29  「平方 = -I」三处对账：八元数 L_{e_a} 有 · 2O 有 · O_h 无
       （O_h 那条为对 W3:125 已登记结论的独立复算，非新结果）
"""

import sys
from itertools import combinations, permutations, product

try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass


# ================================================================ A 段 工具

def rank_mod2(rows_bits, ncols):
    rows = list(rows_bits)
    rank = 0
    for col in range(ncols):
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
    return rank, rows[:rank]


class SC:
    """单纯复形，顶点为整数，单形以升序元组存储（诱导全序）。"""

    def __init__(self, name, top_faces):
        self.name = name
        dim = max(len(f) for f in top_faces) - 1
        lv = [set() for _ in range(dim + 1)]
        for f in top_faces:
            f = tuple(sorted(f))
            for k in range(len(f)):
                for s in combinations(f, k + 1):
                    lv[k].add(s)
        self.S = [sorted(x) for x in lv]
        self.I = [{s: i for i, s in enumerate(l)} for l in self.S]
        self.dim = dim

    def d_mat(self, k):
        """partial_k 的整数矩阵，行 = S[k-1]，列 = S[k]。"""
        if k <= 0 or k > self.dim:
            return []
        M = [[0] * len(self.S[k]) for _ in range(len(self.S[k - 1]))]
        for j, s in enumerate(self.S[k]):
            for t in range(len(s)):
                M[self.I[k - 1][s[:t] + s[t + 1:]]][j] += (-1) ** t
        return M

    def betti_Z_signature(self):
        """整系数：用 Smith 形给出各维 (自由秩, 挠)。用于自验对象身份。"""
        def smith(mat):
            if not mat or not mat[0]:
                return []
            A = [r[:] for r in mat]
            m, n = len(A), len(A[0])
            d, r = [], 0
            while r < m and r < n:
                piv = best = None
                for i in range(r, m):
                    for j in range(r, n):
                        if A[i][j] and (best is None or abs(A[i][j]) < best):
                            best, piv = abs(A[i][j]), (i, j)
                if piv is None:
                    break
                pi, pj = piv
                A[r], A[pi] = A[pi], A[r]
                for row in A:
                    row[r], row[pj] = row[pj], row[r]
                while True:
                    ch = False
                    for i in range(r + 1, m):
                        if A[i][r]:
                            q = A[i][r] // A[r][r]
                            for j in range(r, n):
                                A[i][j] -= q * A[r][j]
                            if A[i][r]:
                                A[r], A[i] = A[i], A[r]
                                ch = True
                    for j in range(r + 1, n):
                        if A[r][j]:
                            q = A[r][j] // A[r][r]
                            for i in range(r, m):
                                A[i][j] -= q * A[i][r]
                            if A[r][j]:
                                for row in A:
                                    row[r], row[j] = row[j], row[r]
                                ch = True
                    if not ch:
                        break
                d.append(abs(A[r][r]))
                r += 1
            return d
        out = []
        for k in range(self.dim + 1):
            nk = len(self.S[k])
            rk = len(smith(self.d_mat(k))) if k >= 1 else 0
            dd = smith(self.d_mat(k + 1)) if k + 1 <= self.dim else []
            out.append((nk - rk - len(dd), [x for x in dd if x > 1]))
        return out

    # ---- F_2 上同调
    def delta_bits(self, k):
        """delta^k : C^k -> C^{k+1}，返回按 C^k 基的列（作为 bit 行）。"""
        nk1 = len(self.S[k + 1])
        cols = []
        for i in range(len(self.S[k])):
            v = 0
            s_i = self.S[k][i]
            for j, t in enumerate(self.S[k + 1]):
                cnt = 0
                for p in range(len(t)):
                    if t[:p] + t[p + 1:] == s_i:
                        cnt += 1
                if cnt % 2:
                    v |= (1 << j)
            cols.append(v)
        return cols, nk1

    def H1_gens(self):
        """返回 H^1(F_2) 的一组代表 1-上链（bit 表示，按 S[1] 基）。"""
        n1 = len(self.S[1])
        # Z^1 = ker delta^1
        cols2, n2 = self.delta_bits(1)
        # 解 sum x_i cols2[i] = 0：对 cols2 做 F_2 消元求零空间
        basis = []
        piv = {}
        red = []
        for i, c in enumerate(cols2):
            v, comb = c, (1 << i)
            for b, (vb, cb) in piv.items():
                if v & (1 << b):
                    v ^= vb
                    comb ^= cb
            if v == 0:
                basis.append(comb)
            else:
                low = (v & -v).bit_length() - 1
                piv[low] = (v, comb)
        Z1 = basis
        # B^1 = im delta^0
        cols1, _ = self.delta_bits(0)
        Brank, Brows = rank_mod2(cols1, n1)
        # 在 Z1 中挑出模 B^1 无关者
        out, cur = [], list(Brows)
        for z in Z1:
            r, rows = rank_mod2(cur + [z], n1)
            if r > len(cur):
                out.append(z)
                cur = rows
        return out, Brows, n1

    def cup11(self, x_bits, y_bits):
        """Alexander-Whitney: (x ∪ y)(v0v1v2) = x(v0v1) * y(v1v2)，F_2。"""
        res = 0
        for j, t in enumerate(self.S[2]):
            a = self.I[1][(t[0], t[1])]
            b = self.I[1][(t[1], t[2])]
            if (x_bits >> a) & 1 and (y_bits >> b) & 1:
                res |= (1 << j)
        return res

    def is_coboundary2(self, c_bits):
        """判断 2-上链是否为 delta^1 的像。"""
        cols, n2 = self.delta_bits(1)
        r0, rows = rank_mod2(cols, n2)
        r1, _ = rank_mod2(list(rows) + [c_bits], n2)
        return r1 == r0


# ================================================================ 对象

def icosahedron_quotient_rp2():
    import math
    g = (1 + math.sqrt(5)) / 2
    pts = []
    for s1 in (1, -1):
        for s2 in (1, -1):
            pts.append((0.0, s1 * 1.0, s2 * g))
            pts.append((s1 * 1.0, s2 * g, 0.0))
            pts.append((s2 * g, 0.0, s1 * 1.0))
    pts = sorted(set(pts))
    d2 = lambda a, b: sum((x - y) ** 2 for x, y in zip(a, b))
    el = min(d2(a, b) for a, b in combinations(pts, 2))
    adj = {i: set() for i in range(12)}
    for i, j in combinations(range(12), 2):
        if abs(d2(pts[i], pts[j]) - el) < 1e-9:
            adj[i].add(j)
            adj[j].add(i)
    faces = [(i, j, k) for i, j, k in combinations(range(12), 3)
             if j in adj[i] and k in adj[i] and k in adj[j]]
    anti = {}
    for i, p in enumerate(pts):
        neg = tuple(-x for x in p)
        anti[i] = min(j for j, q in enumerate(pts) if d2(q, neg) < 1e-12)
    rep = {i: min(i, anti[i]) for i in anti}
    relabel = {v: n for n, v in enumerate(sorted(set(rep.values())))}
    return sorted({tuple(sorted(relabel[rep[v]] for v in f)) for f in faces})


def torus_csaszar():
    F = []
    for i in range(7):
        F.append(tuple(sorted(((i) % 7, (i + 1) % 7, (i + 3) % 7))))
        F.append(tuple(sorted(((i) % 7, (i + 2) % 7, (i + 3) % 7))))
    return sorted(set(F))


# ================================================================ B/C 段

FANO_LINES = [(1, 2, 3), (1, 4, 5), (1, 7, 6),
              (2, 4, 6), (2, 5, 7), (3, 4, 7), (3, 6, 5)]


def octonion_table():
    """返回 mul[i][j] = (sign, index)，i,j in 0..7（0 为实单位）。"""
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
    for i in range(8):
        for j in range(8):
            assert mul[i][j] is not None, (i, j)
    return mul


def left_mult_matrix(mul, a):
    """L_{e_a} 在基 e_0..e_7 上的矩阵（列 = 像）。"""
    M = [[0] * 8 for _ in range(8)]
    for j in range(8):
        s, k = mul[a][j]
        M[k][j] = s
    return M


def mat_mul_n(A, B, n):
    return [[sum(A[i][k] * B[k][j] for k in range(n)) for j in range(n)]
            for i in range(n)]


def is_neg_identity(M, n):
    return all(M[i][j] == (-1 if i == j else 0) for i in range(n) for j in range(n))


def make_Oh_elements():
    els = []
    for perm in permutations(range(3)):
        for signs in product((1, -1), repeat=3):
            M = [[0] * 3 for _ in range(3)]
            for i in range(3):
                M[i][perm[i]] = signs[i]
            els.append(tuple(tuple(r) for r in M))
    return els


def make_2O_elements():
    import math
    s = 1.0 / math.sqrt(2.0)
    key = lambda q: tuple(0.0 if abs(v) < 1e-6 else round(v, 6) for v in q)
    raw = {}
    for i in range(4):
        for sg in (1.0, -1.0):
            v = [0.0] * 4
            v[i] = sg
            raw[key(tuple(v))] = tuple(v)
    for sgs in product((0.5, -0.5), repeat=4):
        raw[key(sgs)] = sgs
    for a in range(4):
        for b in range(a + 1, 4):
            for sa in (s, -s):
                for sb in (s, -s):
                    v = [0.0] * 4
                    v[a] = sa
                    v[b] = sb
                    raw[key(tuple(v))] = tuple(v)
    return list(raw.values()), key


# ================================================================ 主流程

def main():
    out = []
    def P(s=''):
        out.append(s)
        try:
            print(s)
        except UnicodeEncodeError:
            print(s.encode('utf-8', 'replace').decode('utf-8', 'replace'))

    P('=' * 78)
    P('cupsquare_and_fano_trace : 一轴当两轴 + Fano 迹 · P25-P29 预注册')
    P('=' * 78)

    # ---------------- A 段
    P()
    P('【A 段】F_2 杯积平方')
    objs = [('RP^2 (icosa/对径)', SC('rp2', icosahedron_quotient_rp2())),
            ('T^2 (Csaszar 7 顶点)', SC('t2', torus_csaszar()))]
    a_res = {}
    for label, X in objs:
        sig = X.betti_Z_signature()
        gens, Brows, n1 = X.H1_gens()
        P()
        P('  [%s]  单形计数 %s  chi=%d'
          % (label, [len(l) for l in X.S],
             sum((-1) ** k * len(l) for k, l in enumerate(X.S))))
        P('    H_*(-;Z) = %s' % ' | '.join(
            '%s%s' % (('Z^%d' % f) if f else '0',
                      ('+' + '+'.join('Z/%d' % t for t in tt)) if tt else '')
            for f, tt in sig))
        P('    dim H^1(F_2) = %d' % len(gens))
        nz = []
        for idx, g in enumerate(gens):
            sq = X.cup11(g, g)
            zero_in_H2 = X.is_coboundary2(sq)
            nz.append(not zero_in_H2)
            P('      生成元 %d : x∪x 是否为上边界 = %s  => 在 H^2 中%s'
              % (idx, zero_in_H2, '为零' if zero_in_H2 else '**非零**'))
        # 对全部非零类逐个验（H^1 维数小，可穷举）
        allcls = []
        for m in range(1, 2 ** len(gens)):
            v = 0
            for b in range(len(gens)):
                if (m >> b) & 1:
                    v ^= gens[b]
            allcls.append(v)
        allzero = all(X.is_coboundary2(X.cup11(c, c)) for c in allcls)
        P('    全部 %d 个非零 H^1 类的平方是否都为零: %s'
          % (len(allcls), allzero))
        a_res[label] = dict(dimH1=len(gens), any_nonzero=any(nz),
                            all_zero=allzero, sig=sig)

    rp2 = a_res['RP^2 (icosa/对径)']
    t2 = a_res['T^2 (Csaszar 7 顶点)']
    p25 = (rp2['dimH1'] == 1 and rp2['any_nonzero'])
    p26 = (t2['dimH1'] == 2 and t2['all_zero'])
    P()
    P('P25 RP^2: dim H^1 = 1 且 x∪x != 0   -> %s' % ('HELD' if p25 else 'DEAD'))
    P('P26 T^2 : dim H^1 = 2 且全部类平方为 0 -> %s' % ('HELD' if p26 else 'DEAD'))
    P('    => 同为闭曲面、同系数、H^1 皆非零，区分力全在平方')

    # ---------------- B 段
    P()
    P('【B 段】Fano 七线给出的乘法：L_{e_a} 的迹与本征角')
    mul = octonion_table()
    traces, sqs, angles = [], [], []
    for a in range(1, 8):
        L = left_mult_matrix(mul, a)
        tr = sum(L[i][i] for i in range(8))
        L2 = mat_mul_n(L, L, 8)
        neg = is_neg_identity(L2, 8)
        traces.append(tr)
        sqs.append(neg)
        # L^2 = -I 且 L 实正交 => 本征值 +-i => 每个不变 2-平面转角 90 度
        angles.append(90 if neg else None)
        P('  a=%d  tr(L)=%2d   L^2 = -I : %-5s   不变 2-平面数 = %s   转角 = %s'
          % (a, tr, neg, 8 // 2 if neg else '?',
             '90°' if neg else '?'))
    p27 = (all(t == 0 for t in traces) and all(sqs))
    p28 = all(x == 90 for x in angles)
    P()
    P('P27 全部 7 个 L_{e_a}: tr = 0 且 L^2 = -I   -> %s'
      % ('HELD' if p27 else 'DEAD'))
    P('    迹集合 = %s' % sorted(set(traces)))
    P('P28 本征角恒 +-90°（半圆最大等分），cos 抵消 => tr = 0  -> %s'
      % ('HELD' if p28 else 'DEAD'))
    P('    读数：L^2 = -I + L 实矩阵 => 极小多项式 x^2+1 => 本征值 +-i')
    P('          => 8D 分成 4 个不变 2-平面，每平面转 90°')
    P('          => tr = 4*(cos90 + cos(-90))*... = 0，「最大等分角」即此')

    # ---------------- C 段
    P()
    P('【C 段】「平方 = -I」三处对账')
    oct_has = all(sqs)
    O2, qkey = make_2O_elements()
    def qmul(x, y):
        w1, x1, y1, z1 = x
        w2, x2, y2, z2 = y
        return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)
    negq = qkey((-1.0, 0.0, 0.0, 0.0))
    n_2O = sum(1 for q in O2 if qkey(qmul(q, q)) == negq)
    Oh = make_Oh_elements()
    negI3 = tuple(tuple(-1 if i == j else 0 for j in range(3)) for i in range(3))
    def m3(A, B):
        return tuple(tuple(sum(A[i][k] * B[k][j] for k in range(3))
                           for j in range(3)) for i in range(3))
    n_Oh = sum(1 for g in Oh if m3(g, g) == negI3)
    P('  八元数 L_{e_a} (a=1..7) 平方 = -I 的个数 : %d / 7' % sum(sqs))
    P('  2O   中平方 = -1 的元素个数            : %d / 48' % n_2O)
    P('  O_h  中平方 = -I 的元素个数            : %d / 48  [W3:125 已登记]' % n_Oh)
    p29 = (oct_has and n_2O > 0 and n_Oh == 0)
    P('P29 三处对账：八元数有 · 2O 有 · O_h 无  -> %s' % ('HELD' if p29 else 'DEAD'))
    P('    ⚠ O_h 那条为对 W3:125 已登记结论的独立复算，非新结果')

    P()
    P('=' * 78)
    res = [('P25', p25), ('P26', p26), ('P27', p27), ('P28', p28), ('P29', p29)]
    P('汇总  ' + '  '.join('%s=%s' % (a, 'HELD' if b else 'DEAD') for a, b in res))
    P('=' * 78)

    with open('cupsquare_and_fano_trace_results.txt', 'w', encoding='utf-8') as f:
        f.write('\n'.join(out) + '\n')


if __name__ == '__main__':
    main()
