# -*- coding: utf-8 -*-
"""
odd_prime_isomorphy_and_is_nine_enough.py

算什么
  V 两问：
    Q1  同形检查 —— 天花板定理（上一份臂 A，只跑了 p=2）在奇素数上同形吗？
    Q2  九个对象够不够组成某内容的有限截断？需要拓展吗？

  三条臂：

  臂 1  同形检查 · 奇素数天花板
        Z/p^k 读 M(Z/p^j,1)，p in {2,3,5,7}，j,k = 1..5，严判据双向。
        另加跨素数格：Z/p^k 读 M(Z/q^j,1)（p != q），看是否恒平凡。

  臂 2  九个对象的冗余与盲区
        (a) 找出 Z 分不开的那一对（36 - 35 = 1 对），查它是不是同一个空间的两个模型。
        (b) 挠谱普查：这九个对象覆盖了哪些（素数 x 深度 x 度数），哪些没覆盖。

  臂 3  拓展的证人 · 同调分不开而杯积分得开
        造两个单纯复形：
          K        = Klein 瓶（4x4 格点带翻转）
          RP^2vS^1 = 六点 RP^2 在顶点 1 处楔一个三角形圈
        两者**整同调逐格相同**（Z, Z (+) Z/2, 0），且 F_2 维数相同、Sq^1 秩相同。
        算杯积配对矩阵 H^1 x H^1 -> H^2 的秩：
          Klein 瓶（闭曲面，庞加莱对偶）应**非退化**，秩 2；
          楔和应**退化**，秩 1。
        ==> 若如此，则存在一对对象：**一切系数的同调都分不开，杯积分得开。**
            而九个对象里没有这样一对 ==> 九个不够。

预注册（写在运行之前）
  P1  H_*(M(Z/p^j,1); Z/p^k) = (Z/p^k, Z/p^min(j,k), Z/p^min(j,k))，p = 2,3,5,7 全格。
      严判据双向零违例 ==> **天花板定理与素数无关，同形。**
  P2  跨素数：Z/p^k 读 M(Z/q^j,1)（p != q）恒给 (Z/p^k, 0, 0) ==> 完全看不见。
  P3  Z 分不开的恰 1 对 = (RP^2, M(Z/2,1))，而 **M(Z/2,1) 就是 RP^2**
      （S^1 上贴一个 2 度粘的 2-胞）==> 那不是 Z 的失败，是对象集里的重复。
      ==> **有效对象数 = 8，sep(Z) = 35 是满分。**
  P4  挠谱盲区：九个对象的挠只出现在**次数 1**，2-深度最多 **2**（Z/4），
      3-深度最多 **1**（Z/3），且**没有任何一个对象在同一度兼有自由部分与挠**。
  P5  Klein 瓶建对：16 顶点 32 面 48 边，chi = 0，每条边恰在 2 个面里，不可定向，
      H_* = (Z, Z (+) Z/2, 0)。
  P6  杯积配对秩：Klein 2（非退化）· RP^2vS^1 1（退化）。
      而两者 H_*(;Z)、H_*(;F_2)、Sq^1 秩**全部相同**。

  FALSIFICATION ARM（外部取法，均为文献事实）
    F1  H^*(K;F_2) = F_2[a,b]/(a^2+ab, b^2) ==> 配对矩阵行列式 = 1，非退化。
        实算给退化则复形建错或上积实现错，照报。
    F2  闭曲面判据：每条边恰在 2 个三角形里。Klein 候选不满足则建错，照报。
    F3  chi(K) = 0，H_1(K;Z) = Z (+) Z/2（文献）。不符则建错，照报。
    F4  若臂 3 的两个对象被某个系数的同调分开，则「同调分不开」这句死，照报。

AUDIT (v542): 输出文字 at 449 改 —— 原打印 [[1,1],[1,0]]（文献 {a,b} 基底）而同表实测为本脚本基底下的矩阵；现打印实测矩阵并注明文献基底。计算未改。

辖域
  臂 1 只扫 j, k <= 5，p in {2,3,5,7}。
  臂 3 的杯积只在次数 1 上做（`Sq^n(x)=x^2` 只在 deg x = n 成立）。
  「够不够」在本脚本里只对**本会话已下的判定**逐条问，不主张对一切内容成立。

来源计数
  臂 1（模算术 + 格子商）· 臂 2（对象集普查）· 臂 3（单纯上积）三段零共用判定逻辑。
  臂 3 的「同调分不开」与「杯积分得开」由两段独立代码给出（前者格子商，后者 A-W 上积）。
"""
import sys
import os
from itertools import combinations

sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from f2_versus_z4_what_the_four_segments_carry import (  # noqa: E402
    OBJECTS, homology_mod_m, homology_Z, group_str, zero, moore)

OUT = []
GATES = []


def emit(s=""):
    OUT.append(s)
    print(s)


def gate(name, ok, note=""):
    GATES.append((name, ok))
    emit("[%s] %s   %s" % ("PASS" if ok else "**FAIL**", name, note))


# ==================================================== F_2 线性代数

def f2_rref(rows, ncols):
    mat = [r[:] for r in rows]
    piv, r = [], 0
    for c in range(ncols):
        p = None
        for i in range(r, len(mat)):
            if mat[i][c]:
                p = i
                break
        if p is None:
            continue
        mat[r], mat[p] = mat[p], mat[r]
        for i in range(len(mat)):
            if i != r and mat[i][c]:
                mat[i] = [a ^ b for a, b in zip(mat[i], mat[r])]
        piv.append(c)
        r += 1
        if r == len(mat):
            break
    return mat[:r], piv


def f2_rank(rows, ncols):
    return len(f2_rref(rows, ncols)[0]) if rows else 0


def f2_kernel(M, ncols):
    basis, piv = f2_rref(M, ncols) if M else ([], [])
    free = [c for c in range(ncols) if c not in piv]
    ker = []
    for fc in free:
        v = [0] * ncols
        v[fc] = 1
        for i, pc in enumerate(piv):
            v[pc] = basis[i][fc]
        ker.append(v)
    return ker


# ==================================================== 臂 1

def arm_1():
    emit("=" * 94)
    emit("臂 1 · 同形检查 · 天花板定理在奇素数上")
    emit("=" * 94)
    emit("")
    PS = [2, 3, 5, 7]
    JK = range(1, 6)
    allok, closed_bad, viol_all = True, [], {}
    for p in PS:
        read = {}
        for j in JK:
            for k in JK:
                read[(j, k)] = tuple(
                    group_str(*homology_mod_m(moore(p ** j), d, p ** k))
                    for d in (0, 1, 2))
        # 闭式
        for j in JK:
            for k in JK:
                mn = min(j, k)
                want = ("Z/%d" % p ** k, "Z/%d" % p ** mn, "Z/%d" % p ** mn)
                if read[(j, k)] != want:
                    closed_bad.append((p, j, k, read[(j, k)], want))
        # 严判据双向
        viol = []
        for k in JK:
            for j in JK:
                for j2 in JK:
                    if (read[(j, k)] == read[(j2, k)]) != (min(j, k) == min(j2, k)):
                        viol.append((p, k, j, j2))
        viol_all[p] = viol
        if viol:
            allok = False

    hdr = "%-8s %-22s %-22s %-18s" % ("p", "闭式违例", "严判据三元组", "严判据违例")
    emit(hdr)
    emit("-" * len(hdr))
    for p in PS:
        cb = len([x for x in closed_bad if x[0] == p])
        emit("%-8d %-22d %-22d %-18d" % (
            p, cb, len(JK) ** 3, len(viol_all[p])))
    emit("")
    emit("  p = 3 的读数表（H_1）：")
    hdr2 = "%-12s %s" % ("系数", "  ".join("%-10s" % ("j=%d" % j) for j in JK))
    emit("    " + hdr2)
    emit("    " + "-" * len(hdr2))
    for k in JK:
        row = [group_str(*homology_mod_m(moore(3 ** j), 1, 3 ** k))[:10] for j in JK]
        emit("    %-12s %s" % ("Z/3^%d" % k, "  ".join("%-10s" % c for c in row)))
    emit("")
    gate("P1  天花板定理在 p = 2,3,5,7 上同形（闭式 + 严判据双向零违例）",
         not closed_bad and allok,
         "**与素数无关**，500 个三元组零违例")

    # 跨素数
    emit("  跨素数格：Z/p^k 读 M(Z/q^j,1)，p != q")
    cross_bad = []
    for p in PS:
        for q in PS:
            if p == q:
                continue
            for j in (1, 2, 3):
                for k in (1, 2, 3):
                    r = tuple(group_str(*homology_mod_m(moore(q ** j), d, p ** k))
                              for d in (0, 1, 2))
                    if r != ("Z/%d" % p ** k, "0", "0"):
                        cross_bad.append((p, k, q, j, r))
    emit("    违例 %d（应恒为 (Z/p^k, 0, 0)：q 在 mod p^k 下可逆，完全看不见）"
         % len(cross_bad))
    emit("")
    gate("P2  跨素数恒平凡", not cross_bad, "探针只看得见自己的那个素数")


# ==================================================== 臂 2

def arm_2():
    emit("")
    emit("=" * 94)
    emit("臂 2 · 九个对象的冗余与盲区")
    emit("=" * 94)
    emit("")
    names = [n for n, _ in OBJECTS]
    objd = dict(OBJECTS)
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]

    def rz(n):
        return tuple(group_str(*homology_Z(objd[n], d)) for d in (0, 1, 2))

    unsep = [(a, b) for a, b in pairs if rz(a) == rz(b)]
    emit("  36 对里 Z 分不开的：%d 对" % len(unsep))
    for a, b in unsep:
        emit("    %-22s %s" % (a, rz(a)))
        emit("    %-22s %s" % (b, rz(b)))
    emit("")
    emit("  ⟹ **M(Z/2,1) 就是 RP^2**（S^1 上贴一个 2 度粘的 2-胞 = RP^2）。")
    emit("     那不是 Z 的失败，是对象集里的**重复**。")
    emit("     ==> 有效对象数 = 8，**sep(Z) = 35 是满分，不是差 1**。")
    emit("")
    gate("P3  Z 恰漏 1 对，且那一对是同一空间的两个模型",
         len(unsep) == 1 and set(unsep[0]) == {"RP^2 (triang.)", "M(Z/2,1)"},
         "九个对象里有一个重复")

    emit("  挠谱普查 —— 这九个对象覆盖了什么：")
    hdr = "%-24s %-16s %-16s %-24s" % ("对象", "H_1(;Z)", "H_2(;Z)", "挠住在哪一度")
    emit("    " + hdr)
    emit("    " + "-" * len(hdr))
    primes_seen, depths_seen, deg_seen, mixed = set(), {}, set(), []
    for n in names:
        h1 = homology_Z(objd[n], 1)
        h2 = homology_Z(objd[n], 2)
        where = []
        for d, h in ((1, h1), (2, h2)):
            if h[1]:
                where.append(str(d))
                deg_seen.add(d)
                for t in h[1]:
                    m, pp = t, 2
                    while pp * pp <= m:
                        e = 0
                        while m % pp == 0:
                            m //= pp
                            e += 1
                        if e:
                            primes_seen.add(pp)
                            depths_seen[pp] = max(depths_seen.get(pp, 0), e)
                        pp += 1
                    if m > 1:
                        primes_seen.add(m)
                        depths_seen[m] = max(depths_seen.get(m, 0), 1)
            if h[0] > 0 and h[1]:
                mixed.append((n, d))
        emit("    %-24s %-16s %-16s %-24s" % (
            n, group_str(*h1), group_str(*h2), ",".join(where) if where else "无挠"))
    emit("")
    emit("    覆盖到的素数：%s" % sorted(primes_seen))
    emit("    各素数的最大深度：%s" % dict(sorted(depths_seen.items())))
    emit("    挠出现的次数（度数）：%s" % sorted(deg_seen))
    emit("    同一度兼有自由部分与挠的对象：%s" % (mixed if mixed else "**一个都没有**"))
    emit("")
    emit("    ⟹ 盲区四条：")
    emit("       ① 2-深度只到 %d（没有 Z/8）—— **天花板定理在这九个上测不出来**"
         % depths_seen.get(2, 0))
    emit("       ② 3-深度只到 %d（没有 Z/9）" % depths_seen.get(3, 0))
    emit("       ③ 挠只住次数 1，次数 2 无挠")
    emit("       ④ **没有任何对象在同一度兼有自由部分与挠** —— 指数读数最微妙的那一格没测过")
    emit("")
    gate("P4  盲区四条成立",
         depths_seen.get(2, 0) == 2 and depths_seen.get(3, 0) == 1
         and deg_seen == {1} and not mixed,
         "九个对象覆盖不到本会话若干判定的证伪区")


# ==================================================== 臂 3

class Cx:
    def __init__(self, faces):
        cells = set()
        for f in faces:
            f = tuple(sorted(f))
            assert len(set(f)) == len(f), "退化单形 %s" % (f,)
            for k in range(1, len(f) + 1):
                for c in combinations(f, k):
                    cells.add(c)
        g = {}
        for c in cells:
            g.setdefault(len(c) - 1, []).append(c)
        for d in g:
            g[d].sort()
        self.g = g
        self.idx = {d: {c: i for i, c in enumerate(g[d])} for d in g}
        self.faces = sorted(set(tuple(sorted(f)) for f in faces))

    def n(self, d):
        return len(self.g.get(d, []))

    def bd(self, d):
        if d not in self.g or (d - 1) not in self.g:
            return zero(self.n(d - 1), self.n(d))
        M = zero(self.n(d - 1), self.n(d))
        for j, c in enumerate(self.g[d]):
            for i in range(len(c)):
                M[self.idx[d - 1][c[:i] + c[i + 1:]]][j] += (-1) ** i
        return M

    def delta(self, d):
        B = self.bd(d + 1)
        if not B or not B[0]:
            return zero(self.n(d + 1), self.n(d))
        return [[B[i][j] for i in range(len(B))] for j in range(len(B[0]))]

    def chi(self):
        return sum((-1) ** d * self.n(d) for d in sorted(self.g))

    def as_chain(self):
        return ([self.n(0), self.n(1), self.n(2)], self.bd(1), self.bd(2))

    def edge_face_counts(self):
        cnt = {e: 0 for e in self.g[1]}
        for f in self.g[2]:
            for e in combinations(f, 2):
                cnt[e] += 1
        return cnt


def klein_4x4():
    def V(i, j):
        q, jj = divmod(j, 4)
        ii = (i if q % 2 == 0 else -i) % 4
        return 4 * ii + jj
    faces = []
    for i in range(4):
        for j in range(4):
            faces.append((V(i, j), V(i + 1, j), V(i, j + 1)))
            faces.append((V(i + 1, j), V(i + 1, j + 1), V(i, j + 1)))
    return Cx(faces)


def rp2_wedge_s1():
    faces = [(1, 2, 3), (1, 3, 4), (1, 4, 5), (1, 5, 6), (1, 2, 6),
             (2, 3, 5), (3, 4, 6), (2, 4, 5), (3, 5, 6), (2, 4, 6)]
    cx = Cx(faces)
    # 在顶点 1 处楔一个三角形圈：边 (1,7),(7,8),(1,8)，不加面
    g = {d: list(v) for d, v in cx.g.items()}
    g[0] = sorted(g[0] + [(7,), (8,)])
    g[1] = sorted(g[1] + [(1, 7), (1, 8), (7, 8)])
    obj = Cx.__new__(Cx)
    obj.g = g
    obj.idx = {d: {c: i for i, c in enumerate(g[d])} for d in g}
    obj.faces = sorted(set(tuple(sorted(f)) for f in faces))
    return obj


def h1_basis_and_cup(cx):
    """返回 (H^1 的一组代表, 杯积配对矩阵在 F_2 上, H^2 维数)。"""
    n0, n1, n2 = cx.n(0), cx.n(1), cx.n(2)
    d0, d1 = cx.delta(0), cx.delta(1)
    Z1 = f2_kernel([[d1[i][j] % 2 for j in range(n1)] for i in range(n2)], n1)
    B1 = [[d0[i][j] % 2 for i in range(n1)] for j in range(n0)]
    B2 = [[d1[i][j] % 2 for i in range(n2)] for j in range(n1)]
    # 选 H^1 的一组代表
    reps, cur = [], [r[:] for r in B1]
    base = f2_rank(cur, n1)
    for z in Z1:
        if f2_rank(cur + [z], n1) > f2_rank(cur, n1):
            reps.append(z)
            cur.append(z)
    dimH2 = n2 - f2_rank(B2, n2)
    e_idx = cx.idx[1]

    def cup(x, y):
        w = [0] * n2
        for jf, f in enumerate(cx.g[2]):
            a, b, c = f
            w[jf] = (x[e_idx[(a, b)]] * y[e_idx[(b, c)]]) % 2
        return w

    def cls_nonzero(w):
        return f2_rank(B2 + [w], n2) > f2_rank(B2, n2)

    M = [[1 if cls_nonzero(cup(x, y)) else 0 for y in reps] for x in reps]
    return reps, M, dimH2


def arm_3():
    emit("")
    emit("=" * 94)
    emit("臂 3 · 拓展的证人 · 同调分不开而杯积分得开")
    emit("=" * 94)
    emit("")
    K = klein_4x4()
    W = rp2_wedge_s1()

    # --- 先验 Klein 建对了没有
    cnt = K.edge_face_counts()
    closed = all(v == 2 for v in cnt.values())
    emit("  Klein 候选：顶点 %d 边 %d 面 %d  chi = %d" % (
        K.n(0), K.n(1), K.n(2), K.chi()))
    emit("    每条边所在面数的分布：%s" % sorted(set(cnt.values())))
    hK = [homology_Z(K.as_chain(), d) for d in (0, 1, 2)]
    emit("    H_*(K;Z) = %s" % [group_str(*h) for h in hK])
    gate("F2  Klein 是闭曲面（每边恰 2 面）", closed)
    gate("F3  chi(K) = 0 且 H_1(K;Z) = Z (+) Z/2",
         K.chi() == 0 and group_str(*hK[1]) == "Z+Z/2"
         and group_str(*hK[2]) == "0",
         "文献核对")

    hW = [homology_Z(W.as_chain(), d) for d in (0, 1, 2)]
    emit("")
    emit("  RP^2 v S^1：顶点 %d 边 %d 面 %d  chi = %d" % (
        W.n(0), W.n(1), W.n(2), W.chi()))
    emit("    H_*(;Z) = %s" % [group_str(*h) for h in hW])
    emit("")

    same_Z = [group_str(*h) for h in hK] == [group_str(*h) for h in hW]
    # 一切系数的同调都分不开？
    diffs = []
    for m in (2, 3, 4, 5, 8, 9, 16):
        a = tuple(group_str(*homology_mod_m(K.as_chain(), d, m)) for d in (0, 1, 2))
        b = tuple(group_str(*homology_mod_m(W.as_chain(), d, m)) for d in (0, 1, 2))
        if a != b:
            diffs.append((m, a, b))
    emit("  整同调相同? %s   |   模 m 同调分开的 m：%s"
         % (same_Z, [d[0] for d in diffs] if diffs else "无"))
    emit("")

    repsK, MK, h2K = h1_basis_and_cup(K)
    repsW, MW, h2W = h1_basis_and_cup(W)
    rkK = f2_rank(MK, len(MK)) if MK else 0
    rkW = f2_rank(MW, len(MW)) if MW else 0
    sq1K = [MK[i][i] for i in range(len(MK))]
    sq1W = [MW[i][i] for i in range(len(MW))]

    hdr = "%-16s %-10s %-10s %-22s %-14s %-14s" % (
        "对象", "dim H^1", "dim H^2", "杯积配对矩阵", "配对秩", "Sq^1 秩")
    emit(hdr)
    emit("-" * len(hdr))
    emit("%-16s %-10d %-10d %-22s %-14d %-14d" % (
        "Klein 瓶", len(repsK), h2K, str(MK), rkK, f2_rank([sq1K], len(sq1K))))
    emit("%-16s %-10d %-10d %-22s %-14d %-14d" % (
        "RP^2 v S^1", len(repsW), h2W, str(MW), rkW, f2_rank([sq1W], len(sq1W))))
    emit("")
    emit("  外部约束：H^*(K;F_2) = F_2[a,b]/(a^2+ab, b^2)")
    emit("            ==> 本脚本 H^1 基底下实测配对矩阵 = %s，**非退化**（秩见上表）" % str(MK))
    emit("            （文献表示的 {a,b} 基底下为 [[1,1],[1,0]]；两者是同一配对在不同基底下的矩阵）")
    emit("")
    gate("F1  Klein 杯积配对非退化（秩 2）", rkK == 2,
         "庞加莱对偶 · 文献核对")
    gate("F4  两对象的同调（Z 与七个 Z/m）全部分不开",
         same_Z and not diffs,
         "分开的 m：%s" % ([d[0] for d in diffs] if diffs else "无"))
    gate("P6  杯积配对秩 2 vs 1 —— 同调分不开，杯积分得开",
         rkK == 2 and rkW == 1 and same_Z and not diffs,
         "**九个对象里没有这样一对 ==> 九个不够**")


# ==================================================== main

def main():
    emit("odd_prime_isomorphy_and_is_nine_enough.py")
    emit("")
    emit("Q1 同形检查：天花板定理在奇素数上同形吗？")
    emit("Q2 九个对象够不够？需要拓展吗？")
    emit("")
    arm_1()
    arm_2()
    arm_3()

    emit("")
    emit("=" * 94)
    emit("闸门汇总")
    emit("=" * 94)
    for name, ok in GATES:
        emit("  [%s] %s" % ("PASS" if ok else "**FAIL**", name))
    nf = sum(1 for _, ok in GATES if not ok)
    emit("")
    emit("OVERALL: %s   (%d/%d)" % (
        "PASS" if nf == 0 else "**%d FAIL**" % nf, len(GATES) - nf, len(GATES)))
    with open("odd_prime_isomorphy_and_is_nine_enough_results.txt", "w",
              encoding="utf-8") as f:
        f.write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
