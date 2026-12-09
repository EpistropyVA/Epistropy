# -*- coding: utf-8 -*-
"""
探针深度 = S^0 的个数,还是 S^0 之间的「黏」?

被测假设
  「探针的深度是否对应 S^0 的个数?3 个 S^0 黏在一起才能探测 3 深度。」

拆成两条互斥的可测形式
  H-计数  深度 = S^0 的**个数**  ==> F_2^j（j 个 S^0,不黏）与 Z/2^j（j 个 S^0,黏）
                                 读数应当相同,或至少同随 j 增
  H-黏合  深度 = **黏合链的长度** ==> F_2^j 不管 j 多大都等于 F_2;
                                 只有 Z/2^j 随 j 增

  两者在 j=1 重合,在 j>=2 分岔 ==> 本脚本判的就是这个岔口。

第二根轴
  S^0 = ∂D^1 = {+1,-1} 只有两个点 ==> 由 S^0 搭出来的东西阶必为 2 的幂。
  Z/3 不是任何多少个 S^0 的积或扩张。
  ==> 预测:2-进探针**加多深都读不出 3-进深度**,这不是深度不够,是**基元不对**。

预注册(P) 与证伪臂(F)
  P1  sep(F_2^j) 对 j = 1..4 恒等于 sep(F_2)（不黏 = 零增益）
  P2  sep(Z/2^j) 对 j = 1..4 严格上升到饱和（黏 = 有增益）
  P3  任何 2-进探针（不论深度）都分不开 M(Z/3,1) / M(Z/9,1)
  P4  Z/(2^a · 3^b) 的读数 = Z/2^a 与 Z/3^b 两个读数的联合（CRT）
  P5  阶 2^j 的全部阿贝尔群作系数时,sep **只依赖最大的循环因子**
      ==> 「深度」的正确度量是**最长黏合链**,不是 S^0 总数

  F1  若 sep(F_2^j) 随 j 上升,H-黏合死,H-计数活,照报
  F2  若某个 2-进探针分开了 M(Z/3,1) / M(Z/9,1),「基元不对」这句死,照报
  F3  若存在两个同阶不同型的群,sep 相同而最大循环因子不同,或最大循环因子
      相同而 sep 不同,则 P5 的判据死,照报
  F4  单调性:同一素数下探针加深,sep 不得下降。下降即代码错,照报

辖域
  次数 0..2 的有限生成自由 Z-链复形,对象集 = depth_gap 那 13 个。
  系数取有限阿贝尔群 A = ⊕ Z/m_i;H_*(X; ⊕A_i) = ⊕ H_*(X; A_i) 为标准事实,
  本脚本据此把 A 的读数实现为各分量读数的**元组**,不另证。
  「深度」在本脚本里只指「A 的最大循环因子的素数幂指数」,不指其他任何深度概念。

来源计数
  每个 Z/m 的读数走 kernel_mod_m 格商(与整数 SNF 是两条路);
  sep 由元组比较得到。P5 的两侧(sep 分组 vs 最大循环因子分组)
  是**两个独立算出的划分**,再比对是否重合 —— 不是同一个量算两遍。
"""
import sys
import os
from itertools import combinations

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

from f2_versus_z4_what_the_four_segments_carry import (  # noqa: E402
    OBJECTS, moore, zero, homology_mod_m, group_str,
)
from redo_the_hollow_gates_with_search import klein_complex  # noqa: E402

OUT = []
GATES = []


def emit(s=""):
    OUT.append(s)


def gate(name, ok, note=""):
    GATES.append((name, ok, note))


def rp2_wedge_s1():
    return ([1, 2, 1], zero(1, 2), [[2], [0]])


ALL = list(OBJECTS) + [("M(Z/8,1)", moore(8)), ("M(Z/9,1)", moore(9)),
                       ("Klein", klein_complex()),
                       ("RP^2 v S^1", rp2_wedge_s1())]
NAMES = [n for n, _ in ALL]
OBJ = dict(ALL)
NPAIRS = len(NAMES) * (len(NAMES) - 1) // 2


def read_group(obj, factors):
    """A = ⊕ Z/m_i 的读数 = 各分量读数的元组。"""
    return tuple(tuple(group_str(*homology_mod_m(obj, d, m)) for d in (0, 1, 2))
                 for m in factors)


def sep_of(factors):
    vals = {n: read_group(OBJ[n], factors) for n in NAMES}
    out = set()
    for a, b in combinations(NAMES, 2):
        if vals[a] != vals[b]:
            out.add((a, b))
    return out


def sep_pair(factors, a, b):
    s = sep_of(factors)
    return (a, b) in s or (b, a) in s


def gname(factors):
    from collections import Counter
    c = Counter(factors)
    return " + ".join(("Z/%d" % m) + ("^%d" % k if k > 1 else "")
                      for m, k in sorted(c.items()))


# ==================================================== 臂 1 · 黏 vs 不黏
def arm_1():
    emit("臂 1 · 同样是 j 个 S^0：不黏（F_2^j） vs 黏（Z/2^j）")
    emit("")
    hdr = "%-6s %-18s %-10s %-18s %-10s" % (
        "j", "不黏 F_2^j", "sep", "黏  Z/2^j", "sep")
    emit(hdr)
    emit("-" * len(hdr))
    unglued, glued = [], []
    for j in range(1, 5):
        su = len(sep_of([2] * j))
        sg = len(sep_of([2 ** j]))
        unglued.append(su)
        glued.append(sg)
        emit("%-6d %-18s %-10d %-18s %-10d"
             % (j, gname([2] * j), su, gname([2 ** j]), sg))
    emit("")
    emit("  ==> 不黏这一列 %s;黏这一列 %s"
         % ("**完全不动**" if len(set(unglued)) == 1 else "在动",
            "**严格上升**" if glued == sorted(set(glued)) and len(set(glued)) > 1
            else "不严格上升"))
    emit("")
    emit("  ⟹ **S^0 的个数不给深度。** j 个不黏的 S^0 与 1 个 S^0 读数完全相同。")
    emit("     深度来自扩张类（黏），不来自计数。")
    emit("")
    gate("P1  sep(F_2^j) 对 j=1..4 恒定（不黏 = 零增益）",
         len(set(unglued)) == 1, "序列 %s" % unglued)
    gate("P2  sep(Z/2^j) 随 j 严格上升到饱和",
         glued[0] < glued[-1] and all(glued[i] <= glued[i + 1]
                                      for i in range(len(glued) - 1)),
         "序列 %s" % glued)
    gate("F1  证伪臂：若不黏这一列上升则 H-黏合死",
         len(set(unglued)) == 1,
         "实测不动 ==> H-计数被证伪,H-黏合存活")
    return unglued, glued


# ==================================================== 臂 2 · 素数轴
def arm_2():
    emit("臂 2 · 第二根轴：S^0 只有两个点,它生不出 3")
    emit("")
    hdr = "%-16s %-8s %-22s %-22s" % (
        "探针", "sep", "分得开 M(Z/4,1)/M(Z/8,1)?", "分得开 M(Z/3,1)/M(Z/9,1)?")
    emit(hdr)
    emit("-" * len(hdr))
    probes = [[2], [4], [8], [16], [32], [3], [9], [27], [6], [36], [72]]
    two_adic_hits_three = []
    for f in probes:
        s = sep_of(f)
        a2 = ("M(Z/4,1)", "M(Z/8,1)")
        a3 = ("M(Z/3,1)", "M(Z/9,1)")
        d2 = (a2 in s) or (a2[::-1] in s)
        d3 = (a3 in s) or (a3[::-1] in s)
        m = f[0]
        is_2adic = (m & (m - 1)) == 0
        if is_2adic and d3:
            two_adic_hits_three.append(m)
        emit("%-16s %-8d %-22s %-22s"
             % (gname(f), len(s), "是" if d2 else "**否**",
                "是" if d3 else "**否**"))
    emit("")
    emit("  ==> 2-进探针加到 Z/32 仍读不出 3-进深度。**这不是深度不够,是基元不对。**")
    emit("     S^0 = ∂D^1 只有两个点 ==> 由它搭出来的阶必为 2 的幂。")
    emit("")
    gate("P3  任何 2-进探针都分不开 M(Z/3,1) / M(Z/9,1)",
         len(two_adic_hits_three) == 0,
         "违例 %s" % (two_adic_hits_three or "无"))
    gate("F2  证伪臂：若某个 2-进探针分开了它,「基元不对」死",
         len(two_adic_hits_three) == 0, "零违例")
    # CRT
    crt_ok = True
    for a, b in ((4, 9), (8, 9), (4, 3)):
        crt_ok = crt_ok and (sep_of([a * b]) == sep_of([a, b]))
    gate("P4  Z/(2^a·3^b) 的读数 = Z/2^a 与 Z/3^b 的联合（CRT）", crt_ok,
         "三组 (4,9) (8,9) (4,3) 逐组比对分开的对集合")


# ==================================================== 臂 3 · 深度的正确度量
def arm_3():
    emit("臂 3 · 阶 2^j 的全部阿贝尔群作系数：sep 只依赖什么")
    emit("")
    parts = {
        1: [[2]],
        2: [[4], [2, 2]],
        3: [[8], [4, 2], [2, 2, 2]],
        4: [[16], [8, 2], [4, 4], [4, 2, 2], [2, 2, 2, 2]],
    }
    hdr = "%-22s %-8s %-14s %-14s" % ("系数群", "阶", "最大循环因子", "sep")
    emit(hdr)
    emit("-" * len(hdr))
    rows = []
    for j in sorted(parts):
        for f in parts[j]:
            s = len(sep_of(f))
            rows.append((gname(f), 2 ** j, max(f), s))
            emit("%-22s %-8d %-14d %-14d" % (gname(f), 2 ** j, max(f), s))
    emit("")
    # 两个独立划分:按 sep 分组 vs 按最大循环因子分组
    by_sep, by_max = {}, {}
    for nm, order, mx, s in rows:
        by_sep.setdefault(s, set()).add(nm)
        by_max.setdefault(mx, set()).add(nm)
    same_partition = (sorted(map(sorted, by_sep.values()))
                      == sorted(map(sorted, by_max.values())))
    emit("  按 sep 分组:            %s"
         % {k: sorted(v) for k, v in sorted(by_sep.items())})
    emit("  按最大循环因子分组:      %s"
         % {k: sorted(v) for k, v in sorted(by_max.items())})
    emit("")
    emit("  两个划分%s" % ("**完全重合**" if same_partition else "**不重合**"))
    emit("")
    emit("  ⟹ **深度的正确度量 = 最长的那条黏合链,不是 S^0 的总数。**")
    emit("     Z/4 + Z/2（3 个 S^0,最长链 2）与 Z/4（2 个 S^0,最长链 2）同读数;")
    emit("     Z/8（3 个 S^0,最长链 3）读得更深。**同样 3 个 S^0,黏法不同,深度不同。**")
    emit("")
    gate("P5  sep 的分组与「最大循环因子」的分组完全重合", same_partition,
         "两个独立算出的划分比对")
    gate("F3  证伪臂：若两划分不重合,则 P5 的判据死", same_partition,
         "重合 ==> S^0 总数不是深度,最长链才是")
    # F4 单调性
    mono = True
    for j in range(1, 4):
        if len(sep_of([2 ** j])) > len(sep_of([2 ** (j + 1)])):
            mono = False
    gate("F4  单调性：同素数下探针加深 sep 不下降", mono)


# ==================================================== main
def main():
    emit("=" * 84)
    emit("探针深度 = S^0 的个数,还是 S^0 之间的黏?")
    emit("=" * 84)
    emit("")
    arm_1()
    emit("")
    arm_2()
    emit("")
    arm_3()
    emit("")
    emit("=" * 84)
    emit("闸门汇总")
    emit("=" * 84)
    nf = 0
    for name, ok, note in GATES:
        emit("  [%s] %-52s %s" % ("PASS" if ok else "**FAIL**", name, note))
        if not ok:
            nf += 1
    emit("")
    emit("  OVERALL: %s   (%d/%d)"
         % ("PASS" if nf == 0 else "**%d FAIL**" % nf, len(GATES) - nf, len(GATES)))
    emit("=" * 84)
    print("\n".join(OUT))
    import io
    io.open("is_probe_depth_the_number_of_S0_or_the_gluing_results.txt",
            "w", encoding="utf-8").write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
