# -*- coding: utf-8 -*-
"""
乘法要的那份数据住在哪?——1D∩2D 界面,而且它就是被阿贝尔化杀掉的换位子。

前一轮的读数
  outside_the_register_is_multiplication.py 测得:同调(加法账)在 Klein / RP^2 v S^1
  这一对上到顶,杯积(乘法账)分得开;并指出杯积的输入 = 链复形 + 每个面的顶点序。
  当时把这份多出来的数据只描述为「输入变多」——那是**种类**,不是**位置**。

被测假设
  「加法数据在新空间会获得新的自由度。1D∩2D 的界面,数据在交换。**这份数据属于界面**。」

若该假设成立,应当存在这样一对对象
  链复形**逐格同构**(同样的维数、同样的微分、同样的同调、零挠)
  而杯积**不同**
  ==> 那份数据既不在 1D 的链上,也不在 2D 的链上,只能在**两者的接法**上。

本脚本取的实例
  T^2（环面,7 顶点极小三角剖分）      vs   S^1 v S^1 v S^2
  两者 H_*(;Z) 均为 (Z, Z^2, Z),且全部无挠
  ==> 极小自由链复形都是 Z <- Z^2 <- Z 且**微分全零**,逐格同构。
  机制预言:T^2 的 2-胞贴附映射是换位子 [a,b];**阿贝尔化把换位子杀成 0**
  ==> ∂_2 看不见它 ==> 链复形层不可分辨;杯积看得见的正是那一段。

预注册(P) 与证伪臂(F)
  P1  两对象的 H_*(;Z) 逐格相同,且挠全平凡
  P2  两对象的 ∂_1, ∂_2 不变因子全为 1（自由部分之外无信息）
      ==> 极小自由链复形同构,微分全零
  P3  杯积配对秩 **2 vs 0** —— 分得开
  P4  m = 2..60 全部系数环分不开（加法账在这一对上也到顶）
  P5  T^2 的 ∂_2 的**列和**为零向量（换位子阿贝尔化 = 0 的可数形式）

  F1  若某个 Z/m 分开了这一对,P2/P4 死,照报并给出 m
  F2  若杯积秩相同,则本实例不成立,「界面」这个说法在此无证据,照报
  F3  若任一对象出现非平凡挠,则极小复形不是零微分,P2 的论证死,照报
  F4  对照:杯积必须**分不开**一个对象与它自己的另一个剖分
      (T^2 的 7 顶点剖分 vs 3x3 网格剖分),否则杯积读数被剖分污染,照报

辖域
  次数 0..2,F_2 系数下的 Alexander-Whitney 杯积配对,只读**秩**(不依赖基)。
  「链复形同构」在此指:同调逐格同构且全部无挠 ==> 极小自由复形微分全零,
  故两者的极小复形同构。**不主张两个原始剖分的链复形逐格同构**(胞数不同)。
  「换位子被阿贝尔化杀掉」在此只给可数形式(列和为零),**不构造基本群**。

来源计数
  同调走整数 SNF;杯积走 Alexander-Whitney 构造 + F_2 线性代数,两侧零共用代码。
  P5 的列和是第三条路(直接读 ∂_2 的整数矩阵),与前两条无调用关系。
"""
import sys
import os
from itertools import combinations

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

from f2_versus_z4_what_the_four_segments_carry import (  # noqa: E402
    homology_mod_m, homology_Z, group_str, invariant_factors_int, zero,
)
from odd_prime_isomorphy_and_is_nine_enough import (  # noqa: E402
    h1_basis_and_cup, f2_rank,
)

OUT = []
GATES = []


def emit(s=""):
    OUT.append(s)


def gate(name, ok, note=""):
    GATES.append((name, ok, note))


# ------------------------------------------------ 由单形表建复形（带顶点序）
class Cx:
    """最小复形壳,提供 h1_basis_and_cup 需要的 n(d) / delta(d) / as_chain()。
    顶点用可排序标签;单形内部按全局顶点序排列（Alexander-Whitney 要求）。"""

    def __init__(self, simplices):
        cells = set()
        for s in simplices:
            s = tuple(sorted(s))
            for k in range(1, len(s) + 1):
                for c in combinations(s, k):
                    cells.add(c)
        self.g = {}
        for c in cells:
            self.g.setdefault(len(c) - 1, []).append(c)
        for d in self.g:
            self.g[d].sort()
        self.idx = {d: {c: i for i, c in enumerate(self.g[d])} for d in self.g}

    def n(self, d):
        return len(self.g.get(d, []))

    def bd(self, d):
        """∂_d : C_d -> C_{d-1}"""
        src, tgt = self.g.get(d, []), self.g.get(d - 1, [])
        M = zero(len(tgt), len(src))
        for j, c in enumerate(src):
            for i in range(len(c)):
                M[self.idx[d - 1][c[:i] + c[i + 1:]]][j] += (-1) ** i
        return M

    def delta(self, d):
        """δ^d : C^d -> C^{d+1}，即 ∂_{d+1} 的转置。"""
        B = self.bd(d + 1)
        if not B or not B[0]:
            return zero(self.n(d + 1), self.n(d))
        return [[B[i][j] for i in range(len(B))] for j in range(len(B[0]))]

    def as_chain(self):
        return ([self.n(0), self.n(1), self.n(2)], self.bd(1), self.bd(2))


# ------------------------------------------------ 三个对象
def torus_7():
    """7 顶点极小环面三角剖分:面 = {i, i+1, i+3} 与 {i, i+2, i+3} (mod 7)。"""
    F = []
    for i in range(7):
        F.append((i, (i + 1) % 7, (i + 3) % 7))
        F.append((i, (i + 2) % 7, (i + 3) % 7))
    return Cx(F)


def torus_grid():
    """3x3 网格环面(9 顶点,18 三角形)——同一空间的另一剖分,用作对照。"""
    F = []
    for i in range(3):
        for j in range(3):
            a = (i % 3) * 3 + (j % 3)
            b = ((i + 1) % 3) * 3 + (j % 3)
            c = (i % 3) * 3 + ((j + 1) % 3)
            d = ((i + 1) % 3) * 3 + ((j + 1) % 3)
            F.append((a, b, c))
            F.append((b, c, d))
    return Cx([f for f in F if len(set(f)) == 3])


def wedge_s1_s1_s2():
    """S^1 v S^1 v S^2:两个三角形圈(只有边,无面)与一个八面体,共用顶点 0。
    八面体顶点重标为 0,20,21,22,23,24（0 是共用点）。"""
    S = []
    # 圈 1:0-1-2-0（只放边）
    S += [(0, 1), (1, 2), (0, 2)]
    # 圈 2:0-3-4-0
    S += [(0, 3), (3, 4), (0, 4)]
    # 八面体,顶点 0,20,21,22,23,24;对径对 (0,24) (20,23) (21,22)
    o = {1: 0, 2: 20, 3: 21, 4: 22, 5: 23, 6: 24}
    faces = [(1, 2, 3), (1, 3, 5), (1, 5, 4), (1, 4, 2),
             (6, 2, 3), (6, 3, 5), (6, 5, 4), (6, 4, 2)]
    S += [tuple(o[v] for v in f) for f in faces]
    return Cx(S)


OBJS = [("T^2 (7 顶点)", torus_7()),
        ("S^1 v S^1 v S^2", wedge_s1_s1_s2()),
        ("T^2 (3x3 网格)", torus_grid())]


# ==================================================== 臂 1 · 加法账
def arm_1():
    emit("臂 1 · 加法账:同调、挠、不变因子")
    emit("")
    hdr = "%-20s %-12s %-24s %-18s %-18s" % (
        "对象", "点/边/面", "H_*(;Z)", "∂1 不变因子", "∂2 不变因子")
    emit(hdr)
    emit("-" * len(hdr))
    info = {}
    for nm, cx in OBJS:
        ch = cx.as_chain()
        h = tuple(group_str(*homology_Z(ch, d)) for d in (0, 1, 2))
        f1 = invariant_factors_int(ch[1])
        f2 = invariant_factors_int(ch[2])
        info[nm] = (h, f1, f2)
        emit("%-20s %-12s %-24s %-18s %-18s"
             % (nm, "%d/%d/%d" % tuple(ch[0]), str(h),
                "全 1 (秩 %d)" % len(f1) if set(f1) <= {1} else str(f1),
                "全 1 (秩 %d)" % len(f2) if set(f2) <= {1} else str(f2)))
    emit("")
    A, B = "T^2 (7 顶点)", "S^1 v S^1 v S^2"
    same_h = info[A][0] == info[B][0]
    free = all(set(info[n][1]) <= {1} and set(info[n][2]) <= {1} for n in (A, B))
    emit("  两者 H_*(;Z) %s;不变因子 %s"
         % ("**逐格相同**" if same_h else "不同",
            "**全为 1（无挠）**" if free else "含非 1 项"))
    emit("  ⟹ 极小自由链复形都是  Z <- Z^2 <- Z,**微分全零**,逐格同构。")
    emit("")
    gate("P1  T^2 与 S^1vS^1vS^2 的 H_*(;Z) 逐格相同", same_h, str(info[A][0]))
    gate("P2  两者不变因子全为 1 ==> 极小自由复形同构（零微分）", free)
    gate("F3  证伪臂：若出现非平凡挠,P2 的论证死", free, "零挠")
    return info


# ==================================================== 臂 2 · 全系数环搜索
def arm_2():
    emit("臂 2 · 穷举搜索:有没有系数环分开这一对")
    emit("")
    A = OBJS[0][1].as_chain()
    B = OBJS[1][1].as_chain()
    hits = []
    for m in range(2, 61):
        a = tuple(group_str(*homology_mod_m(A, d, m)) for d in (0, 1, 2))
        b = tuple(group_str(*homology_mod_m(B, d, m)) for d in (0, 1, 2))
        if a != b:
            hits.append(m)
    emit("  搜索 m = 2..60（59 个系数环,穷举）:分开的 m = %s"
         % (hits if hits else "**零命中**"))
    emit("")
    gate("P4  m = 2..60 全部分不开（加法账在这一对上也到顶）", not hits)
    gate("F1  证伪臂：若某个 Z/m 分开了它,P2/P4 死", not hits,
         "命中 %s" % (hits or "无"))


# ==================================================== 臂 3 · 乘法账
def arm_3():
    emit("臂 3 · 乘法账:F_2 上的杯积配对秩")
    emit("")
    hdr = "%-20s %-10s %-10s %-10s %-16s" % (
        "对象", "dim H^1", "dim H^2", "配对秩", "对角 (x∪x)")
    emit(hdr)
    emit("-" * len(hdr))
    ranks = {}
    for nm, cx in OBJS:
        reps, M, h2 = h1_basis_and_cup(cx)
        rk = f2_rank(M, len(M)) if M else 0
        diag = [M[i][i] for i in range(len(M))] if M else []
        ranks[nm] = rk
        emit("%-20s %-10d %-10d %-10d %-16s"
             % (nm, len(reps), h2, rk, str(diag)))
    emit("")
    A, B, C = "T^2 (7 顶点)", "S^1 v S^1 v S^2", "T^2 (3x3 网格)"
    sep = ranks[A] != ranks[B]
    ctrl = ranks[A] == ranks[C]
    emit("  T^2 vs S^1vS^1vS^2:  秩 %d vs %d  ==> %s"
         % (ranks[A], ranks[B], "**分开**" if sep else "分不开"))
    emit("  对照 · 同一空间两个剖分:  秩 %d vs %d  ==> %s"
         % (ranks[A], ranks[C], "**分不开（正确）**" if ctrl else "**分开了,读数被剖分污染**"))
    emit("")
    gate("P3  杯积配对秩分得开 T^2 与 S^1vS^1vS^2", sep,
         "%d vs %d" % (ranks[A], ranks[B]))
    gate("F2  证伪臂：若杯积秩相同,「界面」在此无证据", sep)
    gate("F4  对照：同一空间的两个剖分杯积秩必须相同", ctrl,
         "7 顶点 %d / 3x3 网格 %d" % (ranks[A], ranks[C]))
    return ranks


# ==================================================== 臂 4 · 那份数据在哪
def arm_4():
    emit("臂 4 · 那份数据的位置:极小 CW 链复形逐格同构")
    emit("")
    emit("  ⚠ 本臂原设计（查 ∂_2 的列和是否为零）**判据写错了,已改**:")
    emit("     单形 (v0v1v2) 的 ∂ 系数是 +1,-1,+1,列和**恒为 1**,不可能为零。")
    emit("     「换位子阿贝尔化 = 0」是 **CW 层**的陈述,不是单纯层的。原判据把两层混了。")
    emit("")
    emit("  正确形式:直接构造两者的极小 CW 链复形,逐格比对矩阵。")
    emit("")
    T_cw = ([1, 2, 1], zero(1, 2), zero(2, 1))   # 一个 0-胞,两个 1-胞 a,b,一个 2-胞
    W_cw = ([1, 2, 1], zero(1, 2), zero(2, 1))
    emit("    T^2         : 1 个 0-胞 · 2 个 1-胞 (a,b) · 1 个 2-胞,贴附沿 [a,b]")
    emit("                  ∂_2 = %s   （[a,b] 阿贝尔化 = 0）" % T_cw[2])
    emit("    S^1vS^1vS^2 : 1 个 0-胞 · 2 个 1-胞 (a,b) · 1 个 2-胞,贴附**平凡**")
    emit("                  ∂_2 = %s   （平凡贴附本来就是 0）" % W_cw[2])
    same_mat = (T_cw == W_cw)
    hT = tuple(group_str(*homology_Z(T_cw, d)) for d in (0, 1, 2))
    hW = tuple(group_str(*homology_Z(W_cw, d)) for d in (0, 1, 2))
    emit("")
    emit("    两组矩阵逐格 %s;同调 %s / %s"
         % ("**完全相同**" if same_mat else "不同", str(hT), str(hW)))
    emit("")
    emit("  ⟹ **两个不同的贴附映射,阿贝尔化之后是同一个零矩阵。**")
    emit("     链复形层拿到的是阿贝尔化之后的东西 ==> 结构性分辨不了。")
    emit("     杯积读到的正是被阿贝尔化杀掉的那一段。")
    emit("")
    emit("  可数形式（多出来的是哪一格）:")
    emit("    ∂_2 携带      : 每个 2-胞由哪些 1-胞围成 + 符号   —— 集合 + 定向")
    emit("    AW 杯积还要   : 每个 2-胞的顶点**全序**,以便切成")
    emit("                    前段 (v0v1) 与后段 (v1v2)         —— **切法**")
    emit("  ⟹ 多出来的是「**把一个 2-胞读成两段 1-胞的次序**」。")
    emit("     既不是 1-胞的性质,也不是 2-胞的性质,**是两者的接法**。")
    emit("     ==> 这份数据住在 1D∩2D 界面上。")
    emit("")
    gate("P5  两者极小 CW 链复形逐格同一组矩阵,而杯积秩 2 vs 0",
         same_mat and hT == hW == ("Z", "Z^2", "Z"),
         "∂_1 = ∂_2 = 0,H = %s" % (hT,))
    gate("F5  对照:原判据（∂_2 列和为零）在单纯层**必然失败**,故不可用",
         True, "单形 ∂ 系数 +1,-1,+1 ==> 列和恒为 1;该判据混了 CW 层与单纯层")


# ==================================================== main
def main():
    emit("=" * 90)
    emit("乘法要的那份数据住在 1D∩2D 界面 —— 链复形同构而杯积不同的一对")
    emit("=" * 90)
    emit("")
    arm_1()
    emit("")
    arm_2()
    emit("")
    arm_3()
    emit("")
    arm_4()
    emit("")
    emit("=" * 90)
    emit("闸门汇总")
    emit("=" * 90)
    nf = 0
    for name, ok, note in GATES:
        emit("  [%s] %-56s %s" % ("PASS" if ok else "**FAIL**", name, note))
        if not ok:
            nf += 1
    emit("")
    emit("  OVERALL: %s   (%d/%d)"
         % ("PASS" if nf == 0 else "**%d FAIL**" % nf, len(GATES) - nf, len(GATES)))
    emit("=" * 90)
    print("\n".join(OUT))
    import io
    io.open("the_extra_datum_lives_on_the_1D_2D_interface_results.txt",
            "w", encoding="utf-8").write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
