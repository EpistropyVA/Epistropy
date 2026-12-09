# -*- coding: utf-8 -*-
"""
深度缺口对象入集,复测「F_2 + Sq^1 ≡ Z/4」——并检验天花板 = min(探针深度, 被探深度)。

背景
  f2_borrows_an_origin_from_the_register.py 臂 3 在**九个对象**上测得
    (a) 纯 F_2 维数        sep = 25
    (b) F_2 维数 + Sq^1 秩  sep = 31
    (c) Z（寄存器）         sep = 35
  而 Z/4 系数读数同为 31、补上的也是同 6 对 ==> 记作「F_2 + Sq^1 = Z/4」。
  该九个对象已被自判为不够:有效对象 8 个 · 2-深度只到 2 · 挠只住次数 1 ·
  没有任何对象在同一度兼有自由部分与挠。

本次入集(填缺口)
  M(Z/8,1)    —— 2-深度 3(原集只到 2)
  M(Z/9,1)    —— 奇素数深度 2(原集奇素数只到 1)
  Klein 瓶     —— 同度兼有自由与挠(H_1 = Z + Z/2)
  RP^2 v S^1   —— 与 Klein 同调全同,Z 也分不开的那一对

预注册(写在运行之前,来自 does_returning_to_Z_restore_the_step_information.py 的读数)
  闭式:  H_1(M(Z/2^k,1); Z/2^j) = Z/2^min(j,k)   ==> **天花板 = min(j, k)**
  由此:
  PR1  扩展集上 sep(b) 仍等于 sep(c=Z/4)  —— 「F_2 + Sq^1 = Z/4」在更深的对象上不破
  PR2  M(Z/4,1) 与 M(Z/8,1) 在 (b) 与 Z/4 下**都分不开**
       理由:Sq^1 是一阶 Bockstein(深度 1);Z/4 深度 2;两者都 < 3
  PR3  Z 分得开 M(Z/4,1) 与 M(Z/8,1)
  PR4  M(Z/3,1) 与 M(Z/9,1) 在 (b) 与 Z/4 下都分不开(2-进探针读不到奇素数深度)
  PR5  Klein 与 RP^2 v S^1 在**四档全部**分不开(杯积才分得开,本脚本不算杯积)

  FALSIFICATION ARM(从框架另一处结论取,不从本预测取反)
    F1  **天花板可移**:把系数换成 Z/8(j=3),M(Z/4,1) 与 M(Z/8,1) **必须被分开**。
        若 Z/8 也分不开,则「天花板 = min(j,k)」死,照报。这是本轮最硬的一条。
    F2  **曲面分类**(外部定理):自造的 Klein 复形 H_1 必须 = Z + Z/2,不是 Z^2。
        算成环面则对象造错,照报。
    F3  **单调性**:sep 沿 F_2 -> Z/4 -> Z/8 -> Z 不得下降。下降即读数或代码错,照报。
    F4  Adem Sq^1 Sq^1 = 0 —— 本对象集全是 2 维复形,C^3 = 0 ==> **无鉴别力**,
        记 [N/A],**不计入闸门分母**。

辖域
  次数 0..2 的有限生成自由 Z-链复形。
  M(Z/2,2) 与 L(p,1) **不入集**:它们需要 d_3,而本脚本复用的 Sq^1 实现只到 2 度,
  混进来会让 (b) 这一档在不同对象上口径不一。⬜ 该两个对象留待 Sq^1 升到 3 度后再测。
  Sq^1 在此指 Bockstein 的 mod-2 约化,不指杯平方。
  「分开」只指两个对象在该读数下给出不同的元组。

来源计数
  (a)(b) 走 F_2 线性代数 + Z/4 中的 Bockstein;(c) 走 Z/m 格商;(d) 走整数 SNF。
  三条路的底层例程不同(f2_rank / kernel_mod_m / snf_with_transform),
  但 (c)(d) 共用 f2_versus_z4 的同一份 SNF 内核 —— **该处独立性 = 1,照录**。
"""
import sys
import os
from itertools import combinations

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

from f2_versus_z4_what_the_four_segments_carry import (  # noqa: E402
    OBJECTS, moore, zero, homology_mod_m, homology_Z, group_str,
)
from f2_borrows_an_origin_from_the_register import (  # noqa: E402
    reading_a, sq1_matrix,
)
from redo_the_hollow_gates_with_search import klein_complex  # noqa: E402

OUT = []
GATES = []


def emit(s=""):
    OUT.append(s)


def gate(name, ok, note=""):
    GATES.append((name, ok, note))


# ---------------------------------------------------------------- 对象集
def rp2_wedge_s1():
    """RP^2 v S^1 的代数模型:C_0=1, C_1=2, C_2=1, d1=0, d2=[[2],[0]]。
    H = (Z, Z + Z/2, 0) —— 与 Klein 瓶整同调全同。"""
    return ([1, 2, 1], zero(1, 2), [[2], [0]])


NEW = [
    ("M(Z/8,1)",   moore(8)),
    ("M(Z/9,1)",   moore(9)),
    ("Klein",      klein_complex()),
    ("RP^2 v S^1", rp2_wedge_s1()),
]
ALL = list(OBJECTS) + NEW
NAMES = [n for n, _ in ALL]
OBJ = dict(ALL)
NPAIRS = len(NAMES) * (len(NAMES) - 1) // 2


# ---------------------------------------------------------------- 四档读数
def read_F2(obj):
    return reading_a(obj)


def read_F2_Sq1(obj):
    h1, h2, r, _ = sq1_matrix(obj)
    return reading_a(obj) + (r,)


def read_Zm(obj, m):
    return tuple(group_str(*homology_mod_m(obj, d, m)) for d in (0, 1, 2))


def read_Z(obj):
    return tuple(group_str(*homology_Z(obj, d)) for d in (0, 1, 2))


def sep_set(fn):
    """返回被分开的对集合。"""
    vals = {n: fn(OBJ[n]) for n in NAMES}
    out = set()
    for a, b in combinations(NAMES, 2):
        if vals[a] != vals[b]:
            out.add((a, b))
    return out, vals


# ==================================================== 臂 1 · 对象身份核对
def arm_1():
    emit("臂 1 · 新入集四个对象的身份核对（造错了后面全废）")
    emit("")
    hdr = "%-14s %-10s %-26s %-26s" % ("对象", "点/边/面", "H_*(;Z)", "预期")
    emit(hdr)
    emit("-" * len(hdr))
    expect = {
        "M(Z/8,1)":   ("Z", "Z/8", "0"),
        "M(Z/9,1)":   ("Z", "Z/9", "0"),
        "Klein":      ("Z", "Z+Z/2", "0"),
        "RP^2 v S^1": ("Z", "Z+Z/2", "0"),
    }
    ok = True
    klein_ok = False
    for nm, obj in NEW:
        h = read_Z(obj)
        e = expect[nm]
        same = (h == e)
        ok = ok and same
        if nm == "Klein":
            klein_ok = same
        emit("%-14s %-10s %-26s %-26s"
             % (nm, "%d/%d/%d" % tuple(obj[0]), str(h),
                "%s %s" % (e, "" if same else "**不符**")))
    emit("")
    emit("  ==> Klein 与 RP^2 v S^1 整同调逐格相同 ==> 它们是本集里 Z 也分不开的那一对。")
    emit("")
    gate("A1  四个新对象的整同调与预期逐格一致", ok)
    gate("F2  曲面分类核对：自造 Klein 的 H_1 = Z + Z/2（非环面 Z^2）", klein_ok,
         "外部定理,不从本预测取反")


# ==================================================== 臂 2 · 四档 sep
def arm_2():
    emit("臂 2 · 四档读数在 %d 个对象 / %d 对上的分辨力" % (len(NAMES), NPAIRS))
    emit("")
    sF2, _ = sep_set(read_F2)
    sB, _ = sep_set(read_F2_Sq1)
    sZ4, _ = sep_set(lambda o: read_Zm(o, 4))
    sZ8, _ = sep_set(lambda o: read_Zm(o, 8))
    sZ, _ = sep_set(read_Z)
    hdr = "%-24s %-10s %-14s" % ("读数", "sep", "占比")
    emit(hdr)
    emit("-" * len(hdr))
    for nm, s in (("(a) 纯 F_2 维数", sF2), ("(b) F_2 维数 + Sq^1 秩", sB),
                  ("(c) Z/4 系数", sZ4), ("(c') Z/8 系数", sZ8),
                  ("(d) Z（寄存器）", sZ)):
        emit("%-24s %-10s %-14s" % (nm, "%d / %d" % (len(s), NPAIRS),
                                    "%.1f%%" % (100.0 * len(s) / NPAIRS)))
    emit("")
    emit("  九个对象时的旧读数（36 对）: 25 / 31 / 31 / — / 35")
    emit("")
    # PR1
    emit("  (b) 与 (c) 分开的对**集合**是否逐对相同: %s"
         % ("**是**" if sB == sZ4 else "否,差 %d 对" % len(sB ^ sZ4)))
    if sB != sZ4:
        emit("    只被 (b) 分开: %s" % sorted(sB - sZ4))
        emit("    只被 (c) 分开: %s" % sorted(sZ4 - sB))
    emit("")
    gate("PR1  扩展集上 sep(b) = sep(Z/4) 且分开的对集合相同",
         sB == sZ4, "|sep(b)| = %d, |sep(Z/4)| = %d" % (len(sB), len(sZ4)))
    # F3 单调性
    mono = (len(sF2) <= len(sZ4) <= len(sZ8) <= len(sZ))
    gate("F3  单调性 sep(F_2) <= sep(Z/4) <= sep(Z/8) <= sep(Z)", mono,
         "%d <= %d <= %d <= %d" % (len(sF2), len(sZ4), len(sZ8), len(sZ)))
    return sF2, sB, sZ4, sZ8, sZ


# ==================================================== 臂 3 · 天花板逐对验
def arm_3(sB, sZ4, sZ8, sZ):
    emit("臂 3 · 天花板 = min(探针深度, 被探深度) —— 逐对验")
    emit("")
    probes = [("(b) F_2+Sq^1", sB, 1), ("Z/4", sZ4, 2), ("Z/8", sZ8, 3),
              ("Z", sZ, "∞")]
    cases = [
        ("M(Z/4,1)", "M(Z/8,1)", "2-深度 2 vs 3"),
        ("M(Z/2,1)", "M(Z/4,1)", "2-深度 1 vs 2"),
        ("M(Z/3,1)", "M(Z/9,1)", "3-深度 1 vs 2"),
        ("Klein", "RP^2 v S^1", "整同调全同"),
    ]
    hdr = "%-24s %-14s %-10s %-10s %-10s %-8s" % (
        "对", "差别住哪", "b(深1)", "Z/4(深2)", "Z/8(深3)", "Z")
    emit(hdr)
    emit("-" * len(hdr))
    for a, b, why in cases:
        key = (a, b) if (a, b) in sZ else (b, a)
        row = []
        for _pn, s, _d in probes:
            k = (a, b) if (a, b) in s or (b, a) in s else None
            row.append("分开" if ((a, b) in s or (b, a) in s) else "**分不开**")
        emit("%-24s %-14s %-10s %-10s %-10s %-8s"
             % ("%s / %s" % (a, b), why, row[0], row[1], row[2], row[3]))
    emit("")

    def sep(s, a, b):
        return (a, b) in s or (b, a) in s

    pr2 = (not sep(sB, "M(Z/4,1)", "M(Z/8,1)")) and \
          (not sep(sZ4, "M(Z/4,1)", "M(Z/8,1)"))
    pr3 = sep(sZ, "M(Z/4,1)", "M(Z/8,1)")
    pr4 = (not sep(sB, "M(Z/3,1)", "M(Z/9,1)")) and \
          (not sep(sZ4, "M(Z/3,1)", "M(Z/9,1)"))
    pr5 = not any(sep(s, "Klein", "RP^2 v S^1") for _p, s, _d in probes)
    f1 = sep(sZ8, "M(Z/4,1)", "M(Z/8,1)")
    emit("  ==> 深度 2 的探针读不出 3;深度 3 的探针读得出。**天花板可移。**"
         if f1 else "  ==> **Z/8 也分不开 ==> 天花板读法死。**")
    emit("")
    gate("PR2  M(Z/4,1) / M(Z/8,1) 在 (b) 与 Z/4 下都分不开", pr2)
    gate("PR3  Z 分得开 M(Z/4,1) / M(Z/8,1)", pr3)
    gate("PR4  M(Z/3,1) / M(Z/9,1) 在 (b) 与 Z/4 下都分不开", pr4,
         "2-进探针读不到奇素数深度")
    gate("PR5  Klein / RP^2 v S^1 四档全部分不开", pr5,
         "杯积才分得开,本脚本不算")
    gate("F1  **天花板可移**:Z/8 必须分开 M(Z/4,1) / M(Z/8,1)", f1,
         "本轮最硬的一条:不成立则 min(j,k) 死")


# ==================================================== 臂 4 · 仍缺的对
def arm_4(sB, sZ):
    emit("臂 4 · Z 分得开而 (b) 分不开的对 —— 缺口住在哪")
    emit("")
    miss = sorted(sZ - sB)
    emit("  共 %d 对:" % len(miss))
    for a, b in miss:
        za, zb = read_Z(OBJ[a])[1], read_Z(OBJ[b])[1]
        emit("    %-24s / %-24s   Z: %s vs %s" % (a, b, za, zb))
    emit("")
    odd = [p for p in miss
           if any(c in read_Z(OBJ[p[0]])[1] + read_Z(OBJ[p[1]])[1]
                  for c in "3579")]
    emit("  其中差别涉及奇素数的: %d 对" % len(odd))
    emit("  其中差别是 2-深度 >= 3 的: %d 对"
         % len([p for p in miss if "8" in read_Z(OBJ[p[0]])[1] + read_Z(OBJ[p[1]])[1]]))
    emit("")
    emit("  ==> 缺口两类:**另一端没借**（奇素数）与 **借得不够深**（2-深度 3）。")
    emit("      九个对象时只看得见第一类 —— 第二类是本次入集才显影的。")
    emit("")
    gate("A2  仍缺的对里同时存在「奇素数」与「2-深度不足」两类", len(odd) > 0 and
         len([p for p in miss if "8" in read_Z(OBJ[p[0]])[1] + read_Z(OBJ[p[1]])[1]]) > 0,
         "奇素数 %d 对" % len(odd))


# ==================================================== main
def main():
    emit("=" * 88)
    emit("深度缺口对象入集 · 复测「F_2 + Sq^1 = Z/4」· 检验天花板 min(j,k)")
    emit("=" * 88)
    emit("")
    arm_1()
    emit("")
    sF2, sB, sZ4, sZ8, sZ = arm_2()
    emit("")
    arm_3(sB, sZ4, sZ8, sZ)
    emit("")
    arm_4(sB, sZ)
    emit("")
    emit("  [N/A] F4  Adem Sq^1 Sq^1 = 0 —— 本集全是 2 维复形,C^3 = 0")
    emit("            ==> 该核对**无鉴别力**,不计入下方分母。")
    emit("")
    emit("=" * 88)
    emit("闸门汇总")
    emit("=" * 88)
    nf = 0
    for name, ok, note in GATES:
        emit("  [%s] %-52s %s" % ("PASS" if ok else "**FAIL**", name, note))
        if not ok:
            nf += 1
    emit("")
    emit("  OVERALL: %s   (%d/%d)"
         % ("PASS" if nf == 0 else "**%d FAIL**" % nf, len(GATES) - nf, len(GATES)))
    emit("=" * 88)
    print("\n".join(OUT))
    import io
    io.open("depth_gap_objects_and_the_ceiling_retest_results.txt",
            "w", encoding="utf-8").write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
