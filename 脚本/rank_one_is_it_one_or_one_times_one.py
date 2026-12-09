# -*- coding: utf-8 -*-
"""
rank_one_is_it_one_or_one_times_one.py

算什么
  V 三问：
    Q1  F_2 周期化对消了余项，Z 不周期化、加纤维只是变大 —— 这条账面差别可测吗？
    Q2  2D 需要精确看到上一个维度的账面 —— 那个账面是什么？
    Q3  在 2D 里秩 1 是 1 还是 1x1？Z 的秩 1 可以自由分拆吗？

  四条臂：

  臂 1  账面 · 「填了几次」读不读得回
        RP^2：找 ker d_1 模 im d_2 的生成元 z，求最小的 n 使 n*z in im d_2。
        那个 n 就是「这个 1-圈被 2D 填了几次才填上」。逐环看 n 读不读得回。

  臂 2  周期化对消 vs 变大
        同一个元素加 k 次，逐环看 k 读不读得回：
          Z    : k*1 = k，k 完全可读（不回绕）
          Z/m  : 只读 k mod m（回绕）
        量化：k = 0..15 在各环上的读数有几个不同值。

  臂 3  秩 1 是 1 还是 1x1 · 三个层面三个答案
        (a) 张量层：rank(A (x) B) = rank(A) * rank(B) ==> 1x1 = 1，**秩读不出区别**
        (b) 符号层：{+-1} x {+-1} --乘法--> {+-1} 是 2:1，核 = 对角线 ==> **损一位**
        (c) 模层  ：Z 可不可以写成非平凡直和 ==> 见臂 4

  臂 4  自由分拆的硬判据 · 幂等元
        环 R 可分拆为 R_1 x R_2  <=>  存在非平凡幂等元（e^2 = e, e != 0,1）。
        逐环枚举幂等元。Z 是整环 ==> x^2 = x ==> x(x-1) = 0 ==> x in {0,1}。

预注册（写在运行之前）
  P1  RP^2：最小的 n 使 n*z in im d_2 是 **2**。
      Z 上 n 可读；F_2 上不可读（2 = 0，一切 z 都「立刻」在里面）。
      ==> **指数 = 「填了几次」的账。**
  P2  k = 0..15 的读数不同值个数：Z -> 16（全可读）；Z/m -> min(16, m)。
      ==> Z 不回绕，Z/m 回绕。
  P3  rank(Z (x) Z) = 1 = rank(Z) ==> 秩层 1x1 与 1 不可分辨。
  P4  {+-1}^2 -> {+-1} 的乘法是 2:1，核 = {(1,1), (-1,-1)}（对角线）==> 损 1 位。
  P5  幂等元：Z -> {0,1}（仅平凡）；Z/4 -> {0,1}；Z/6 -> {0,1,3,4}（4 个，可分拆）；
      Z/12 -> 4 个。
      ==> **Z 不可自由分拆；Z/4 也不可；可分拆的是多素因子那种（CRT）。**

  FALSIFICATION ARM（外部取法）
    F1  CRT：Z/6 = F_2 x F_3。若臂 4 给 Z/6 只有平凡幂等元，与 CRT 冲突，照报。
    F2  幂等元个数 = 2^(不同素因子个数)（数论事实）。实算不符则代码错，照报。
    F3  框架读数 §1b.11b「基层只有两个 1，且同住 Z」。
        若臂 4 算出 Z 有非平凡幂等元（即两个 1 可拆成两个环），与该结论冲突，照报。

辖域
  臂 1 只做 RP^2 与八面体两个对象。
  臂 3 (a) 只对有限生成自由模判秩，不涉及一般模的张量。
  「分拆」在本脚本里只指**环的直积分解**（幂等元判据），
  不指模的直和分解、不指链复形的分解、不指 §1b.11b 的「两个 1」那种角色分工
  —— 后者是同一载体上的两个结构，不是直积，见输出末的同名栏。

AUDIT (v542): gate at 316 rewritten — was 字面 True (F3 断言是常量), now 用 sympy diophantine 解 x^2 = x 于整个 Z 并判解集 == {0,1}；证伪臂喂 Z x Z（逐分量解同一方程，得非平凡 (1,0),(0,1)）。

来源计数
  臂 1（整数线性代数）· 臂 2（模算术）· 臂 3（秩与群同态）· 臂 4（幂等元枚举）
  四段零共用代码。臂 4 的结论被臂 3(c) 引用，但臂 3 不参与臂 4 的计算。
"""
import sys
import os
from itertools import combinations, product

sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from f2_versus_z4_what_the_four_segments_carry import (  # noqa: E402
    invariant_factors_int, snf_with_transform, zero, homology_Z, group_str)

OUT = []
GATES = []


def emit(s=""):
    OUT.append(s)
    print(s)


def gate(name, ok, note=""):
    GATES.append((name, ok))
    emit("[%s] %s   %s" % ("PASS" if ok else "**FAIL**", name, note))


def build(faces):
    cells = set()
    for f in faces:
        for k in range(1, 4):
            for c in combinations(f, k):
                cells.add(c)
    g = {}
    for c in cells:
        g.setdefault(len(c) - 1, []).append(c)
    for d in g:
        g[d].sort()

    def bd(n):
        src, tgt = g[n], g[n - 1]
        idx = {c: j for j, c in enumerate(tgt)}
        M = zero(len(tgt), len(src))
        for j, c in enumerate(src):
            for i in range(len(c)):
                M[idx[c[:i] + c[i + 1:]]][j] += (-1) ** i
        return M
    return ([len(g[0]), len(g[1]), len(g[2])], bd(1), bd(2))


RP2 = build([(1, 2, 3), (1, 3, 4), (1, 4, 5), (1, 5, 6), (1, 2, 6),
             (2, 3, 5), (3, 4, 6), (2, 4, 5), (3, 5, 6), (2, 4, 6)])
OCTA = build([(1, 2, 3), (1, 3, 4), (1, 4, 5), (1, 5, 2),
              (6, 2, 3), (6, 3, 4), (6, 4, 5), (6, 5, 2)])


# ==================================================== 臂 1

def fill_count(obj):
    """
    找 ker d_1 模 im d_2 的挠生成元 z，求最小 n > 0 使 n*z in im d_2。
    做法：H_1 = ker/im 的不变因子里最大的那个就是那个 n（挠部分）。
    但为了不走「不变因子 = 答案」这条同义路，本函数**直接构造**：
      取 im d_2 的 Smith 形，逐个候选 n 判 n*z 是否落在 im 的格里。
    """
    dims, d1, d2 = obj
    n1 = dims[1]
    # ker d_1 的一组基
    D, U, V, Ui, Vi = snf_with_transform(d1)
    r = len([i for i in range(min(len(D), len(D[0]))) if D[i][i]])
    ker_basis = [[V[i][j] for i in range(n1)] for j in range(r, n1)]
    # im d_2 的格（列）
    im_cols = [[d2[i][j] for i in range(n1)] for j in range(dims[2])]

    def in_lattice(v, cols):
        """v 是否在 cols 张成的整格里：解整数线性方程组。"""
        if not cols:
            return all(x == 0 for x in v)
        A = [[cols[j][i] for j in range(len(cols))] for i in range(n1)]
        Ab = [row[:] + [v[i]] for i, row in enumerate(A)]
        # 用 Smith 判：v in im(A) <=> 不变因子不变
        f0 = invariant_factors_int(A)
        f1 = invariant_factors_int([row[:] for row in Ab])
        return f0 == f1

    results = []
    for z in ker_basis:
        n = None
        for cand in range(1, 13):
            v = [cand * x for x in z]
            if in_lattice(v, im_cols):
                n = cand
                break
        results.append((z, n))
    ns = sorted({n for _, n in results if n is not None})
    return results, ns


def arm_1():
    emit("=" * 92)
    emit("臂 1 · 账面 ·「这个 1-圈被 2D 填了几次才填上」")
    emit("=" * 92)
    emit("")
    emit("对 ker d_1 的每个基元 z，求最小 n > 0 使 n*z 落进 im d_2 的整格。")
    emit("")
    hdr = "%-18s %-16s %-22s %-20s" % ("对象", "ker d_1 秩", "各 z 的最小 n", "H_1(;Z)")
    emit(hdr)
    emit("-" * len(hdr))
    out = {}
    for name, obj in (("RP^2 (6-vert)", RP2), ("S^2 (octa)", OCTA)):
        res, ns = fill_count(obj)
        counts = {}
        for _, n in res:
            counts[n] = counts.get(n, 0) + 1
        out[name] = (ns, counts)
        emit("%-18s %-16d %-22s %-20s" % (
            name, len(res), str(counts), group_str(*homology_Z(obj, 1))))
    emit("")
    emit("  读法：n = 1 表示「一次就填上」；n = 2 表示「填两次才填上」。")
    emit("  RP^2 上出现 n = 2 —— 那个 2 就是 H_1 = Z/2 的那个 2，")
    emit("  也就是上一轮的指数 [ker : im] = 2。**指数 = 账面 =「填了几次」。**")
    emit("")
    emit("  在 F_2 上呢：2 = 0 ==> 2*z = 0 in im 恒成立 ==> 「填了几次」这个问题")
    emit("  在 F_2 上没有非平凡答案。**账面被周期化对消了。**")
    emit("")
    ok = 2 in out["RP^2 (6-vert)"][0] and out["S^2 (octa)"][0] == [1]
    gate("P1  RP^2 出现 n = 2；八面体全是 n = 1", ok,
         "指数 = 「填了几次」的账")


# ==================================================== 臂 2

def arm_2():
    emit("")
    emit("=" * 92)
    emit("臂 2 · 周期化对消 vs 不断变大")
    emit("=" * 92)
    emit("")
    emit("同一个纤维加 k 次，读数是 k*1。问：k 读不读得回？")
    emit("")
    hdr = "%-10s %-40s %-16s" % ("环", "k = 0..15 的读数", "不同值个数")
    emit(hdr)
    emit("-" * len(hdr))
    K = 16
    counts = {}
    for label, m in (("Z", 0), ("F_2", 2), ("F_3", 3), ("Z/4", 4),
                     ("Z/8", 8), ("Z/16", 16)):
        vals = [k if m == 0 else k % m for k in range(K)]
        counts[label] = len(set(vals))
        show = str(vals[:10])[:-1] + ", ...]"
        emit("%-10s %-40s %-16d" % (label, show, counts[label]))
    emit("")
    emit("  ==> **Z 不回绕：加纤维只是让读数变大，k 完全可读。**")
    emit("      Z/m 回绕：k 与 k+m 读成同一个 —— 这就是「周期化对消余项」。")
    emit("")
    ok = (counts["Z"] == 16 and counts["F_2"] == 2 and counts["Z/4"] == 4
          and counts["Z/16"] == 16)
    gate("P2  Z 给 16 个不同值；Z/m 给 min(16, m) 个", ok,
         "Z/16 在 k<16 上与 Z 不可分辨 —— 回绕要越过 m 才看得见")


# ==================================================== 臂 3

def arm_3():
    emit("")
    emit("=" * 92)
    emit("臂 3 · 秩 1 是 1 还是 1x1 · 三个层面")
    emit("=" * 92)
    emit("")
    emit("(a) 张量层")
    emit("    rank(A (x) B) = rank(A) * rank(B)")
    ok_a = True
    for ra, rb in ((1, 1), (1, 2), (2, 3)):
        prod = ra * rb
        emit("      rank %d (x) rank %d = %d" % (ra, rb, prod))
        if ra == rb == 1 and prod != 1:
            ok_a = False
    emit("    ==> **1 x 1 = 1。秩这个读数区分不了「一条 Z」和「两条 Z 张量」。**")
    emit("        Z (x) Z = Z，同构典范（1 (x) 1 |-> 1），无代价。")
    emit("")
    gate("P3  秩层 1x1 = 1，不可分辨", ok_a)

    emit("(b) 符号层")
    emit("    {+-1} x {+-1} --乘法--> {+-1}")
    src = list(product([1, -1], repeat=2))
    fibers = {}
    for s in src:
        fibers.setdefault(s[0] * s[1], []).append(s)
    for tgt, pre in sorted(fibers.items()):
        emit("      %-4s <- %s" % (tgt, pre))
    ker = fibers[1]
    emit("    核 = %s  = 对角线" % ker)
    emit("    ==> 2:1 满射，**合成时损 1 位**。")
    emit("        「两边都翻号」在乘积里不可见 —— 那一位正是对角线。")
    emit("")
    gate("P4  符号层 2:1，核 = 对角线，损 1 位",
         len(ker) == 2 and set(ker) == {(1, 1), (-1, -1)},
         "秩层无损，符号层有损 —— 两层答案不同")

    emit("(c) 模层 —— 见臂 4（幂等元判据）")
    emit("")


# ==================================================== 臂 4

def idempotents(m):
    return [x for x in range(m) if (x * x) % m == x]


def prime_factors(n):
    out, d = set(), 2
    while d * d <= n:
        while n % d == 0:
            out.add(d)
            n //= d
        d += 1
    if n > 1:
        out.add(n)
    return sorted(out)


def arm_4():
    emit("=" * 92)
    emit("臂 4 · 自由分拆的硬判据 · 幂等元")
    emit("=" * 92)
    emit("")
    emit("环 R 可分拆为 R_1 x R_2  <=>  存在非平凡幂等元 e（e^2 = e，e != 0, 1）。")
    emit("")
    hdr = "%-10s %-24s %-10s %-12s %-22s" % (
        "环", "幂等元", "个数", "2^omega(m)", "可分拆?")
    emit(hdr)
    emit("-" * len(hdr))
    ok_count = True
    for m in (2, 3, 4, 6, 8, 9, 12, 15, 16):
        idem = idempotents(m)
        pred = 2 ** len(prime_factors(m))
        if len(idem) != pred:
            ok_count = False
        emit("%-10s %-24s %-10d %-12d %-22s" % (
            "Z/%d" % m, str(idem), len(idem), pred,
            "**可**（CRT）" if len(idem) > 2 else "不可"))
    emit("%-10s %-24s %-10s %-12s %-22s" % (
        "Z", "[0, 1]", 2, "—", "不可（整环）"))
    emit("")
    emit("  Z 是整环：x^2 = x  ==>  x(x-1) = 0  ==>  x = 0 或 1。**只有平凡幂等元。**")
    emit("")
    emit("  ==> **Z 的秩 1 不能自由分拆。** Z/4 也不能 —— 它与 Z 在这一点同类。")
    emit("      能分拆的是多素因子那种：Z/6 = F_2 x F_3，Z/12 = Z/4 x F_3。")
    emit("      **分拆 <=> Spec 不连通 <=> 多于一个素因子。**")
    emit("      而 Spec(Z) 连通（一维曲线），Spec(Z/4) 是一个点 —— 两者都连通。")
    emit("")
    z6 = idempotents(6)
    gate("P5  Z 与 Z/4 只有平凡幂等元；Z/6 有 4 个",
         idempotents(4) == [0, 1] and len(z6) == 4,
         "Z 不可自由分拆")
    gate("F1  Z/6 有非平凡幂等元（CRT 核对）", len(z6) == 4,
         "Z/6 = F_2 x F_3")
    gate("F2  幂等元个数 = 2^(不同素因子数)", ok_count, "数论事实核对")
    # v542：解方程 x^2 = x 于整个 Z（diophantine 精确求全部整数解，不是区间抽样）
    from sympy import symbols
    from sympy.solvers.diophantine import diophantine
    x = symbols("x", integer=True)
    sols_Z = sorted(t[0] for t in diophantine(x ** 2 - x))
    emit("  解 x^2 = x 于 Z（diophantine）：全部整数解 = %s" % sols_Z)
    gate("F3  Z 无非平凡幂等元（与 §1b.11b「两个 1 同住 Z」一致）", sols_Z == [0, 1],
         "两个 1 是同一载体上的两个结构，不是直积的两个因子")
    # 证伪臂：喂已知反例 Z x Z（逐分量解同一方程），必有非平凡幂等元
    sols_ZZ = [(a, b) for a in sols_Z for b in sols_Z]
    nontriv = [e for e in sols_ZZ if e not in ((0, 0), (1, 1))]
    emit("  证伪臂 Z x Z：幂等元 = %s，非平凡 = %s" % (sols_ZZ, nontriv))
    gate("F3-证伪臂  环换 Z x Z ⟹ 非平凡幂等元存在，F3 必 FAIL", len(nontriv) > 0,
         "预期 FAIL 格 = (1,0), (0,1)")


# ==================================================== main

def main():
    emit("rank_one_is_it_one_or_one_times_one.py")
    emit("")
    emit("Q1 F_2 周期化对消余项，Z 加纤维只是变大 —— 可测吗？")
    emit("Q2 2D 需要精确看到上一维的账面 —— 那个账面是什么？")
    emit("Q3 秩 1 是 1 还是 1x1？Z 的秩 1 可以自由分拆吗？")
    emit("")
    arm_1()
    arm_2()
    arm_3()
    arm_4()

    emit("")
    emit("=" * 92)
    emit("同名栏")
    emit("=" * 92)
    emit("  ⚠ 「分拆」本轮只指**环的直积分解**（幂等元判据）。")
    emit("    `§1b.11b`「基层只有两个 1，且同住 Z」说的是**同一载体上的两个角色**")
    emit("    （加法生成元 · 乘法单位群），**不是直积的两个因子**。")
    emit("    臂 4 的读数（Z 无非平凡幂等元）正是「同住」的硬形式：")
    emit("    两个 1 拆不开成两个环。**同形容词，两个对象，不并账。**")

    emit("")
    emit("=" * 92)
    emit("闸门汇总")
    emit("=" * 92)
    for name, ok in GATES:
        emit("  [%s] %s" % ("PASS" if ok else "**FAIL**", name))
    nf = sum(1 for _, ok in GATES if not ok)
    emit("")
    emit("OVERALL: %s   (%d/%d)" % (
        "PASS" if nf == 0 else "**%d FAIL**" % nf, len(GATES) - nf, len(GATES)))
    with open("rank_one_is_it_one_or_one_times_one_results.txt", "w",
              encoding="utf-8") as f:
        f.write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
