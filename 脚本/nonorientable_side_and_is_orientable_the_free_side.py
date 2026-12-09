# -*- coding: utf-8 -*-
"""
nonorientable_side_and_is_orientable_the_free_side.py

算什么
  跑不可定向侧，是否也是全自由侧？

  两问，一次跑完：
    Q1  不可定向侧的完整读数 —— 填 `边界层析:239` 那条待验缺口（逐字：
        「不可定向侧从未被实际计算过——迄今精确算过的对象(SC/BCC 晶格 · Fano · T²)
          全在可定向侧,无挠贯穿全链的结论同时意味着"没在会出问题的地方测过"。」）
    Q2  「可定向侧 = 全自由侧」是定理还是样本巧合？

  三条臂：

  臂 1  闭曲面全族（CW 链复形，最小胞腔分解）
        可定向 Sigma_g（g = 0..4）：1 个 0-胞 + 2g 个 1-胞 + 1 个 2-胞，贴附字为交换子积
                                   ==> d_2 = 0
        不可定向 N_k（k = 1..5）  ：1 个 0-胞 + k 个 1-胞 + 1 个 2-胞，贴附字 a_1^2...a_k^2
                                   ==> d_2 = (2,2,...,2)^T
        逐个算 H_*、挠、指数 [ker d_1 : im d_2]。

  臂 2  「可定向 => 全自由」在几维上成立
        2D：曲面分类定理 ==> 可定向闭曲面 H_1 = Z^{2g}，恒无挠。
        3D：透镜空间 L(p,1) 的最小 CW 链复形
              Z --0--> Z --xp--> Z --0--> Z   （次数 3,2,1,0）
            H = (Z, Z/p, 0, Z)：**H_top = Z 即可定向，而 H_1 = Z/p 有挠。**
        ==> 若 L(p,1) 如此，则「可定向 = 全自由」**只是 2D 定理**，
            框架 `:239`「无挠贯穿全链」的辖域须收到 **2D 可定向**。

  臂 3  两把尺架在全族上
        指数（「填了几次」）· 反解损失（传递不损）。
        看不可定向侧填的是哪个缺口、没填哪个。

预注册（写在运行之前）
  P1  Sigma_g：H = (Z, Z^{2g}, Z)，chi = 2 - 2g，无挠，指数 1。g = 0..4 全格。
  P2  N_k    ：H = (Z, Z^{k-1} (+) Z/2, 0)，chi = 2 - k，挠 = Z/2，**指数恒 2**。
      k = 1..5 全格。==> **不可定向侧的「填了几次」恒为 2，与亏格无关。**
  P3  L(p,1)：H = (Z, Z/p, 0, Z)，p = 2,3,4,5。H_3 = Z（可定向）且 H_1 = Z/p（有挠）。
      ==> 「可定向 = 全自由」在 3D 破。
  P4  不可定向闭曲面的挠**恒为 Z/2，深度恒 1**（socle 就是全部）。
      ==> **不可定向侧填的是「非定向」这个缺口，不是「深度」那个缺口。**
          深度要靠 L(p,1)（可定向、3D、指数 p 任意）。
  P5  反解损失：可定向闭曲面族上任何环损失 0（无挠，无账可丢）；
      不可定向族上 F_2 有损失（F_2 看不见 Z/2 与自由部分的区别）。

  FALSIFICATION ARM（外部取法，均为文献定理）
    F1  曲面分类：chi(Sigma_g) = 2 - 2g，chi(N_k) = 2 - k；
        H_1(Sigma_g) = Z^{2g}，H_1(N_k) = Z^{k-1} (+) Z/2。实算不符则链复形建错，照报。
    F2  L(p,1) 是可定向闭 3-流形，H_* = (Z, Z/p, 0, Z)（文献）。不符则建错，照报。
    F3  若某个不可定向闭曲面读出指数 != 2，P2 死，照报。
    F4  若 L(p,1) 读出 H_3 != Z，则它不可定向，臂 2 的反例失效，照报。

辖域
  臂 1 用**最小 CW 链复形**，不是单纯剖分 ==> **不能在其上算杯积**
  （杯积需顶点序；上一轮已在单纯模型 RP^2/Klein/T^2/RP^2vS^1 上做过）。
  臂 2 的 L(p,1) 只给链复形层的读数，不构造几何模型、不主张任何几何性质。
  「可定向」在本脚本里只指 **H_top = Z**（同调判据），不指法丛或定向覆叠。
  本脚本不碰 Sq^1、不碰杯积。

来源计数
  臂 1/2 的链复形是按文献贴附字直接写出的，H_* 由 Smith 标准型独立算出；
  两者对上构成 F1/F2 的核对（**建构与读数是两步，不是同一步**）。
  臂 3 的指数与反解损失是两段独立代码。
"""
import sys
import os

sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from f2_versus_z4_what_the_four_segments_carry import (  # noqa: E402
    homology_mod_m, homology_Z, group_str, invariant_factors_int, zero)

OUT = []
GATES = []


def emit(s=""):
    OUT.append(s)
    print(s)


def gate(name, ok, note=""):
    GATES.append((name, ok))
    emit("[%s] %s   %s" % ("PASS" if ok else "**FAIL**", name, note))


def rank_int(M):
    return len(invariant_factors_int(M)) if (M and M[0]) else 0


# ==================================================== 复形（最小 CW）

def surface_orientable(g):
    """Sigma_g：1 个 0-胞，2g 个 1-胞，1 个 2-胞；贴附字 = 交换子积 ==> d_2 = 0。"""
    n1 = 2 * g
    d1 = zero(1, n1)                       # 全部 1-胞是圈 ==> d_1 = 0
    d2 = zero(n1, 1)                       # 交换子积 ==> 每个字母净指数 0
    return ([1, n1, 1], d1, d2)


def surface_nonorientable(k):
    """N_k：1 个 0-胞，k 个 1-胞，1 个 2-胞；贴附字 a_1^2...a_k^2 ==> d_2 = (2,...,2)^T。"""
    d1 = zero(1, k)
    d2 = [[2] for _ in range(k)]
    return ([1, k, 1], d1, d2)


def lens(p):
    """L(p,1) 最小 CW：Z --0--> Z --xp--> Z --0--> Z（次数 3,2,1,0）。返回四项链复形。"""
    return {"dims": [1, 1, 1, 1],
            "d1": zero(1, 1),              # C_1 -> C_0
            "d2": [[p]],                   # C_2 -> C_1
            "d3": zero(1, 1)}              # C_3 -> C_2


def homology_4term(L, deg):
    """四项链复形的整同调（deg = 0..3）。"""
    dims = L["dims"]
    d = {1: L["d1"], 2: L["d2"], 3: L["d3"]}
    n = dims[deg]
    d_out = d.get(deg, zero(0, n))
    d_in = d.get(deg + 1, zero(n, 0))
    r_out = rank_int(d_out)
    facs = invariant_factors_int(d_in) if (d_in and d_in[0]) else []
    tors = [f for f in facs if f > 1]
    free = (n - r_out) - len(facs)
    return free, tors


def index_of(obj):
    """[ker d_1 : im d_2]，无挠给 1，秩不等给无穷。"""
    fr, tors = homology_Z(obj, 1)
    if not tors:
        return 1
    p = 1
    for t in tors:
        p *= t
    return p


# ==================================================== 臂 1

def arm_1():
    emit("=" * 96)
    emit("臂 1 · 闭曲面全族 · 可定向 Sigma_g（g=0..4） vs 不可定向 N_k（k=1..5）")
    emit("=" * 96)
    emit("")
    hdr = "%-14s %-10s %-24s %-14s %-12s %-16s" % (
        "曲面", "chi", "H_1(;Z)", "H_2(;Z)", "有挠?", "指数「填几次」")
    emit(hdr)
    emit("-" * len(hdr))
    ok_o, ok_n, idx_n = True, True, []
    for g in range(5):
        obj = surface_orientable(g)
        chi = obj[0][0] - obj[0][1] + obj[0][2]
        h1, h2 = homology_Z(obj, 1), homology_Z(obj, 2)
        idx = index_of(obj)
        if chi != 2 - 2 * g or group_str(*h1) != ("Z^%d" % (2 * g) if g > 1 else
                                                  ("Z" if g == 1 else "0")):
            if not (g == 1 and group_str(*h1) == "Z^2"):
                ok_o = False
        if h1[1]:
            ok_o = False
        emit("%-14s %-10d %-24s %-14s %-12s %-16d" % (
            "Sigma_%d" % g, chi, group_str(*h1), group_str(*h2),
            "是" if h1[1] else "否", idx))
    emit("")
    for k in range(1, 6):
        obj = surface_nonorientable(k)
        chi = obj[0][0] - obj[0][1] + obj[0][2]
        h1, h2 = homology_Z(obj, 1), homology_Z(obj, 2)
        idx = index_of(obj)
        idx_n.append(idx)
        want_free, want_t = k - 1, [2]
        if chi != 2 - k or h1[0] != want_free or h1[1] != want_t:
            ok_n = False
        emit("%-14s %-10d %-24s %-14s %-12s %-16d" % (
            "N_%d%s" % (k, "(=RP^2)" if k == 1 else ("(=Klein)" if k == 2 else "")),
            chi, group_str(*h1), group_str(*h2), "**是**", idx))
    emit("")
    gate("F1  曲面分类：chi 与 H_1 逐个与文献一致", ok_o and ok_n,
         "Sigma_g: chi=2-2g, H_1=Z^2g  |  N_k: chi=2-k, H_1=Z^{k-1}(+)Z/2")
    gate("P2/F3  不可定向侧的指数**恒为 2**，与亏格无关",
         set(idx_n) == {2}, "k=1..5 全部 = 2")
    emit("  ==> **不可定向闭曲面的挠恒为 Z/2，深度恒 1（socle 就是全部）。**")
    emit("      不管亏格多大，「填了几次」永远是 2。")
    emit("")


# ==================================================== 臂 2

def arm_2():
    emit("=" * 96)
    emit("臂 2 ·「可定向 = 全自由」是定理还是样本巧合")
    emit("=" * 96)
    emit("")
    emit("  2D：曲面分类定理 ==> 可定向闭曲面 H_1 = Z^{2g}，**恒无挠**（臂 1 已核）。")
    emit("      故在 2D 上「可定向 => 全自由」**是定理**。")
    emit("")
    emit("  3D：透镜空间 L(p,1)，最小 CW 链复形  Z --0--> Z --xp--> Z --0--> Z")
    emit("")
    hdr = "%-14s %-40s %-16s %-14s %-14s" % (
        "空间", "H_*(;Z)", "H_3 = Z（可定向）?", "H_1 有挠?", "指数")
    emit(hdr)
    emit("-" * len(hdr))
    ok = True
    for p in (2, 3, 4, 5):
        L = lens(p)
        H = [homology_4term(L, d) for d in range(4)]
        s = [group_str(*h) for h in H]
        orient = (s[3] == "Z")
        tors = bool(H[1][1])
        idx = 1
        for t in H[1][1]:
            idx *= t
        if not (s == ["Z", "Z/%d" % p, "0", "Z"]):
            ok = False
        emit("%-14s %-40s %-16s %-14s %-14d" % (
            "L(%d,1)" % p, str(s), "**是**" if orient else "否",
            "**是**" if tors else "否", idx))
    emit("")
    gate("P3/F2  L(p,1)：H = (Z, Z/p, 0, Z)，可定向且有挠", ok,
         "文献核对")
    gate("F4  L(p,1) 的 H_3 = Z（确为可定向）", ok)
    emit("  ==> **「可定向 = 全自由」在 3D 就破。**")
    emit("      L(p,1) 可定向（H_3 = Z）而 H_1 = Z/p 有挠，指数 = p **可任意大**。")
    emit("")
    emit("  ⚠ **框架 `边界层析:239`「无挠贯穿全链」的辖域须收窄到「2D 可定向」。**")
    emit("     原句列举的对象（SC/BCC · Fano · T^2）确实全无挠，")
    emit("     但那是因为它们全是 2D 可定向或无挠复形，**不是因为「可定向」这个性质**。")
    emit("")


# ==================================================== 臂 3

def arm_3():
    emit("=" * 96)
    emit("臂 3 · 两把尺架在全族上 · 不可定向侧填的是哪个缺口")
    emit("=" * 96)
    emit("")
    objs = [("Sigma_%d" % g, surface_orientable(g), "可定向") for g in range(1, 4)] + \
           [("N_%d" % k, surface_nonorientable(k), "**不可定向**") for k in range(1, 5)]
    names = [n for n, _, _ in objs]
    objd = {n: o for n, o, _ in objs}
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]

    def rz(n):
        return tuple(group_str(*homology_Z(objd[n], d)) for d in (0, 1, 2))

    def rm(n, m):
        return tuple(group_str(*homology_mod_m(objd[n], d, m)) for d in (0, 1, 2))

    sepZ = {(a, b) for a, b in pairs if rz(a) != rz(b)}
    emit("  对象 %d 个，%d 对，sep(Z) = %d" % (len(names), len(pairs), len(sepZ)))
    hdr = "%-10s %-14s %-46s" % ("环", "反解损失", "丢掉的对")
    emit("  " + hdr)
    emit("  " + "-" * len(hdr))
    loss = {}
    for m in (2, 3, 4, 8):
        s = {(a, b) for a, b in pairs if rm(a, m) != rm(b, m)}
        miss = sorted(sepZ - s)
        loss[m] = len(miss)
        emit("  %-10s %-14s %-46s" % (
            "Z/%d" % m, "%d 对" % len(miss),
            "; ".join("%s / %s" % p for p in miss[:3]) or "—"))
    emit("  %-10s %-14s %-46s" % ("Z", "0 对", "**无损**"))
    emit("")
    gate("P5  F_2 在这一族上有损失，Z 无损", loss[2] > 0,
         "F_2 损 %d 对" % loss[2])

    emit("")
    emit("  **缺口分账**（对照第 15 轮的盲区四条）：")
    hdr2 = "%-30s %-24s %-24s" % ("缺口", "不可定向侧填了吗", "谁能填")
    emit("  " + hdr2)
    emit("  " + "-" * len(hdr2))
    emit("  %-30s %-24s %-24s" % ("① 2-深度 >= 3", "**没有**（挠恒 Z/2）", "L(8,1) · M(Z/8,1)"))
    emit("  %-30s %-24s %-24s" % ("② 奇素数挠", "**没有**（挠恒 Z/2）", "L(3,1) · M(Z/9,1)"))
    emit("  %-30s %-24s %-24s" % ("③ 挠住次数 >= 2", "**没有**（挠恒住次数 1）", "3D 对象"))
    emit("  %-30s %-24s %-24s" % ("④ 同度兼有自由与挠", "**填了**（N_k, k>=2）", "Klein 起"))
    emit("  %-30s %-24s %-24s" % ("⑤ 不可定向", "**填了**", "N_k 全族"))
    emit("")
    emit("  ==> **不可定向侧只填了两个缺口（④⑤），三个没填（①②③）。**")
    emit("     因为不可定向闭曲面的挠**恒为 Z/2、深度恒 1、恒住次数 1**。")
    emit("     ⟹ 「不可定向」与「深度」是**两个独立的缺口**，Klein 只填了前一个。")
    emit("        深度要靠 L(p,1)：可定向、3D、指数 p 可任意大。")


# ==================================================== main

def main():
    emit("nonorientable_side_and_is_orientable_the_free_side.py")
    emit("")
    emit("Q1 不可定向侧的完整读数（填 `边界层析:239` 的待验缺口）")
    emit("Q2 「可定向侧 = 全自由侧」是定理还是样本巧合")
    emit("")
    arm_1()
    arm_2()
    arm_3()

    emit("")
    emit("=" * 96)
    emit("闸门汇总")
    emit("=" * 96)
    for name, ok in GATES:
        emit("  [%s] %s" % ("PASS" if ok else "**FAIL**", name))
    nf = sum(1 for _, ok in GATES if not ok)
    emit("")
    emit("OVERALL: %s   (%d/%d)" % (
        "PASS" if nf == 0 else "**%d FAIL**" % nf, len(GATES) - nf, len(GATES)))
    with open("nonorientable_side_and_is_orientable_the_free_side_results.txt",
              "w", encoding="utf-8") as f:
        f.write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
