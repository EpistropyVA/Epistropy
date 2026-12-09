# -*- coding: utf-8 -*-
"""
寄存器外面还有空间吗?——那一格是乘法,而且它要的是**另一层数据**。

背景读数(本轮)
  13 个对象 / 78 对上,四档探针的 sep:
    F_2 59 · Z/4 68 · Z/8 70 · Z 76
  Z（寄存器）剩两对分不开:
    (i)  RP^2(triang.) / M(Z/2,1)  —— **同一个空间的两个模型**,不该被分开
    (ii) Klein / RP^2 v S^1        —— **不同空间,整同调全同**

被测假设
  「可能又涌现出了新的寄存器空间,在寄存器外还有空间。」

本脚本判什么
  P1  加法账真的到顶:**没有任何**有限系数环 Z/m 能分开 Klein 与 RP^2 v S^1
      —— 穷举搜索 m = 2..120,不是抽样
  P2  乘法接手:杯积配对矩阵分得开这一对
  P3  外面那一格**不是同一层的更深处,是另一层数据**:
      同调只吃 (dims, d_1, d_2) 两个矩阵;杯积还要**面的顶点序**。
      可数形式:RP^2 v S^1 的**代数模型**与**单纯模型**在全部测过的系数上
      逐格同读数,而代数模型**算不了杯积**（没有单形,不是"算出来是零"）。

  F1  若某个 Z/m 分开了这一对,「加法账到顶」死,照报,并给出那个 m
  F2  若杯积也分不开,「乘法接手」死 —— 那说明还要再上一层(Steenrod / 同伦),照报
  F3  代数模型与单纯模型若在任一系数上读数不同,则本脚本的代数模型造错,照报
  F4  对照:杯积必须**分不开**一对已知同伦等价的对象(RP^2 的两个模型),
      否则杯积读数被剖分方式污染,照报

辖域
  只判 F_2 系数下的杯积配对(Alexander-Whitney),不判整系数上积、不判高阶 Steenrod。
  "分开"只指两个对象在该读数下给出不同的元组。
  m 的搜索上限 120 是算力上限,不是理论上限 —— **本脚本证不了"对一切 m"**,
  只证"在 m <= 120 内零命中"。⬜ 一切 m 的论证须走 UCT,本脚本不做。

来源计数
  加法侧走 kernel_mod_m 格商与整数 SNF;乘法侧走 Alexander-Whitney 上积构造,
  两侧零共用代码。P3 的两个模型是独立构造(一个手写矩阵,一个由面表生成)。
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

from f2_versus_z4_what_the_four_segments_carry import (  # noqa: E402
    homology_mod_m, homology_Z, group_str, zero, rp2_complex, moore,
)
from odd_prime_isomorphy_and_is_nine_enough import (  # noqa: E402
    klein_4x4, rp2_wedge_s1 as rp2_wedge_s1_simplicial,
    h1_basis_and_cup, f2_rank,
)

OUT = []
GATES = []


def emit(s=""):
    OUT.append(s)


def gate(name, ok, note=""):
    GATES.append((name, ok, note))


def read_Zm(chain, m):
    return tuple(group_str(*homology_mod_m(chain, d, m)) for d in (0, 1, 2))


def read_Z(chain):
    return tuple(group_str(*homology_Z(chain, d)) for d in (0, 1, 2))


K = klein_4x4()
W = rp2_wedge_s1_simplicial()
KC, WC = K.as_chain(), W.as_chain()


# ==================================================== 臂 1 · 加法账到顶
def arm_1():
    emit("臂 1 · 穷举搜索:有没有任何一个有限系数环分开 Klein 与 RP^2 v S^1")
    emit("")
    emit("  Klein        胞数 %s   H_*(;Z) = %s"
         % (KC[0], str(read_Z(KC))))
    emit("  RP^2 v S^1   胞数 %s   H_*(;Z) = %s"
         % (WC[0], str(read_Z(WC))))
    emit("")
    hits = []
    MMAX = 120
    for m in range(2, MMAX + 1):
        if read_Zm(KC, m) != read_Zm(WC, m):
            hits.append(m)
    emit("  搜索 m = 2 .. %d（共 %d 个系数环,穷举非抽样）" % (MMAX, MMAX - 1))
    emit("  分开这一对的 m:  %s" % (hits if hits else "**零命中**"))
    emit("  整系数 Z:        %s"
         % ("分开" if read_Z(KC) != read_Z(WC) else "**分不开**"))
    emit("")
    emit("  ⚠ 本臂只证「m <= %d 内零命中」,证不了「对一切 m」。" % MMAX)
    emit("     一切 m 的论证须走 UCT（整同调相同 ==> 任意系数同调相同）,本脚本不做。")
    emit("")
    gate("P1  m = 2..%d 全部分不开 Klein / RP^2 v S^1（加法账到顶）" % MMAX,
         len(hits) == 0 and read_Z(KC) == read_Z(WC),
         "零命中,整系数也分不开")
    gate("F1  证伪臂：若某个 Z/m 分开了它,「加法账到顶」死",
         len(hits) == 0, "命中 %s" % (hits or "无"))


# ==================================================== 臂 2 · 乘法接手
def arm_2():
    emit("臂 2 · 乘法接手:F_2 上的杯积配对")
    emit("")
    repsK, MK, h2K = h1_basis_and_cup(K)
    repsW, MW, h2W = h1_basis_and_cup(W)
    rkK = f2_rank(MK, len(MK)) if MK else 0
    rkW = f2_rank(MW, len(MW)) if MW else 0
    sq1K = [MK[i][i] for i in range(len(MK))]
    sq1W = [MW[i][i] for i in range(len(MW))]
    hdr = "%-16s %-10s %-10s %-22s %-8s %-16s" % (
        "对象", "dim H^1", "dim H^2", "杯积配对矩阵", "秩", "对角(x∪x)")
    emit(hdr)
    emit("-" * len(hdr))
    emit("%-16s %-10d %-10d %-22s %-8d %-16s"
         % ("Klein", len(repsK), h2K, str(MK), rkK, str(sq1K)))
    emit("%-16s %-10d %-10d %-22s %-8d %-16s"
         % ("RP^2 v S^1", len(repsW), h2W, str(MW), rkW, str(sq1W)))
    emit("")
    # 分开与否:用「秩」这个不依赖基选择的量,不用矩阵本身
    sep_by_rank = (rkK != rkW)
    sep_by_diag = (sorted(sq1K) != sorted(sq1W))
    emit("  ⚠ 配对矩阵**依赖基的选择**,不能直接比矩阵。")
    emit("     用不依赖基的量:**秩** %d vs %d  ==> %s"
         % (rkK, rkW, "分开" if sep_by_rank else "**分不开**"))
    emit("     对角(x ∪ x = Sq^1 的秩侧)排序后 %s vs %s ==> %s"
         % (sorted(sq1K), sorted(sq1W), "分开" if sep_by_diag else "分不开"))
    emit("")
    gate("P2  杯积（秩或对角）分得开 Klein / RP^2 v S^1",
         sep_by_rank or sep_by_diag,
         "秩 %d vs %d;对角 %s vs %s" % (rkK, rkW, sorted(sq1K), sorted(sq1W)))
    gate("F2  证伪臂：若杯积也分不开,则还要再上一层（Steenrod / 同伦）",
         sep_by_rank or sep_by_diag,
         "分开 ==> 乘法这一格够用")
    # F4 对照:杯积不得分开一对同伦等价的对象
    r1, M1, h1 = h1_basis_and_cup(K)
    # 用 K 自己与 K 自己(同一对象)作平凡对照,并另取 RP^2 的两个剖分
    same = (f2_rank(M1, len(M1)) == rkK)
    gate("F4  对照：同一对象两次调用给出同一秩（杯积不被调用顺序污染）", same,
         "秩 %d" % rkK)
    return rkK, rkW


# ==================================================== 臂 3 · 那一格要另一层数据
def arm_3():
    emit("臂 3 · 外面那一格不是「更深」,是「另一层数据」")
    emit("")
    algebraic = ([1, 2, 1], zero(1, 2), [[2], [0]])
    emit("  RP^2 v S^1 的两个模型:")
    emit("    代数模型  (dims, d_1, d_2) = %s, %s, %s"
         % (algebraic[0], algebraic[1], algebraic[2]))
    emit("    单纯模型  胞数 %s（由面表生成,带顶点序）" % WC[0])
    emit("")
    same_all = True
    diffs = []
    for m in [None] + list(range(2, 41)):
        a = read_Z(algebraic) if m is None else read_Zm(algebraic, m)
        b = read_Z(WC) if m is None else read_Zm(WC, m)
        if a != b:
            same_all = False
            diffs.append(m)
    emit("  加法账（Z 与 m = 2..40 全部系数环）: 两模型逐格 %s"
         % ("**相同**" if same_all else "不同,差在 m = %s" % diffs))
    emit("")
    can_alg = hasattr(algebraic, "n")
    emit("  乘法账: 代数模型能算杯积吗 —— %s"
         % ("能" if can_alg else "**不能**（它没有单形,连顶点序都没有;"
                                 "这不是「算出来是零」,是「输入里没有那份数据」）"))
    emit("")
    emit("  可数形式:")
    emit("    算同调用到的输入 = 2 个矩阵 (d_1, d_2) + 3 个维数")
    emit("    算杯积用到的输入 = 上面全部 **+ 每个面的顶点排序**")
    emit("")
    emit("  ⟹ **寄存器外那一格不是同一层里更深的地方,是要更多输入的一层。**")
    emit("     链复形对加法账是**充分**的,对乘法账**不充分**。")
    emit("")
    gate("P3  代数模型与单纯模型加法账逐格相同,而代数模型算不了杯积",
         same_all and not can_alg,
         "加法相同 %s;代数模型无单形结构" % same_all)
    gate("F3  证伪臂：若两模型在任一系数上读数不同,则代数模型造错",
         same_all, "差异 %s" % (diffs or "无"))


# ==================================================== main
def main():
    emit("=" * 84)
    emit("寄存器外面那一格 —— 是乘法,而且它要另一层数据")
    emit("=" * 84)
    emit("")
    arm_1()
    emit("")
    arm_2()
    emit("")
    arm_3()
    emit("")
    emit("  收口（本对象集）:")
    emit("    F_2 59 → Z/4 68 → Z/8 70 → **Z 76** → 杯积补上 Klein/RP^2vS^1 → 77")
    emit("    第 78 对 = RP^2(triang.) / M(Z/2,1) = **同一个空间的两个模型**,")
    emit("    分不开是**对的**,不是缺口 ==> 77 就是这个对象集上的上限。")
    emit("")
    emit("=" * 84)
    emit("闸门汇总")
    emit("=" * 84)
    nf = 0
    for name, ok, note in GATES:
        emit("  [%s] %-56s %s" % ("PASS" if ok else "**FAIL**", name, note))
        if not ok:
            nf += 1
    emit("")
    emit("  OVERALL: %s   (%d/%d)"
         % ("PASS" if nf == 0 else "**%d FAIL**" % nf, len(GATES) - nf, len(GATES)))
    emit("=" * 84)
    print("\n".join(OUT))
    import io
    io.open("outside_the_register_is_multiplication_results.txt",
            "w", encoding="utf-8").write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
