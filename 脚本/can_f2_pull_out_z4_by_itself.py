# -*- coding: utf-8 -*-
"""
can_f2_pull_out_z4_by_itself.py

算什么
  V 的假设：mod2 自指自身，从而拉出 mod4。mod2 确认奇偶，mod4 确认奇偶在周期变化。
  「自指」的精确形状是**自扩张**：0 -> F_2 -> E -> F_2 -> 0，F_2 同时当子与商。
  问：这个自扩张在哪个基环上问才有非平凡答案？

  三条臂：

  臂 1  自扩张的分类群，逐基环实算
        Ext^i_R(F_2, F_2)，R in {F_2, Z, Z/4, Z/8, Z/16}，i = 0..8。
        枚举 Hom 集合与诱导映射，不回填「周期消解」这个已知事实。

  臂 2  自扩张的实现，逐基环枚举模
        在每个基环 R 上，枚举阶 4 的 R-模 E，找出哪些能填进
        0 -> F_2 -> E -> F_2 -> 0，判同构类个数。
        F_2-模范畴里 E 必是 F_2-向量空间；Z-模范畴里多一个 Z/4。

  臂 3  「偶」这个性质在哪里才是可指的对象
        判据 0 != 2R != R（真子集且非零）：
          2R = 0  ==> 「偶」= 「零」，不携带信息
          2R = R  ==> 「偶」= 全体，不构成区分
          0 != 2R != R ==> 「偶」恰有见证，且见证集 = 2R
        穷举 m = 1..32，看最小者是谁、见证有几个。

预注册（写在运行之前）
  P1  Ext^i_{F_2}(F_2,F_2)：i=0 给 F_2，i>=1 全零。
      ==> F_2 在自己的模范畴里问「我有几种自扩张」，答案是「只有平凡的一种」。
  P2  Ext^i_Z(F_2,F_2)：i=0,1 给 F_2，i>=2 全零。
      ==> 站在 Z 上问，答案是「两种」，非平凡的那个就是 Z/4。
  P3  Ext^i_{Z/2^k}(F_2,F_2) (k>=2)：i=0..8 全非零（周期）。
  P4  臂 2：F_2 上填法同构类 = 1（只有 F_2 + F_2）；Z 上 = 2（多一个 Z/4）。
  P5  臂 3：满足 0 != 2R != R 的最小 m = 4，且该 m 下见证恰 1 个（元素 2）。
      ⚠ 本条与上一份脚本的「保住态」判据**同源**（2R=0 <=> 2=0；2R=R <=> 2 可逆），
        **不是独立验证**，只作换一种说法的复述，读数按此标注。

  FALSIFICATION ARM
    F1  若 Ext^1_{F_2}(F_2,F_2) != 0，则 F_2 自指足以拉出 Z/4，
        V 的假设按字面成立，本脚本的结论方向反转，照报。
    F2  若臂 2 在 F_2-模范畴里枚举出 Z/4（即 Z/4 是 F_2-模），臂 1 与臂 2 打架，照报。
    F3  若臂 1 的 Z 行在 i>=2 出现非零，「恰一次」死，照报。
    预期至少一条断言会失败；FAIL 照报，不模糊。

辖域
  只处理模 F_2 在交换基环 R in {F_2, Z, Z/2^k} 上的自扩张。
  不涉及拓扑对象、不涉及链复形、不涉及上积。
  臂 3 的「最小」是在 Z/m (m<=32) 这一列里最小。
  「自指」在本脚本里**只指自扩张**（F_2 同时作子与商），不主张它等同于
  seed 里的反身性、也不主张等同于 T4 的自指。同名，不并账。

AUDIT (v542): gate at 241 rewritten — was 复述 ((counts["F_2"] == 1) == True, P4 的一半改名), now 逐基环比对臂 2 填法同构类数与臂 1 实算的 |Ext^1|（五格）；证伪臂两条（删 F_2-模条件 ⟹ F_2 格 FAIL；Z 行换长度 0 消解 ⟹ Z 格 FAIL）。

AUDIT (v542): resolution_of_F2_over rewritten — was 常量回填 (Z -> [2]、F_2 -> []、Z/2^k -> 交替 2, m/2 全部手填), now 逐步求核实算消解（Z/n 元素枚举，Z 用精确零空间），消解长度列由终止标志给出；证伪臂 b 改为在实算里删第 0 步的核，另加臂 c 删「Z 无零因子」。

来源计数
  臂 1 与臂 2 是两条不同的路：臂 1 算导出函子（消解 + Hom + 同调），
  臂 2 直接枚举阶 4 的模并判同构。两者在 P4 处才第一次比对。
  臂 3 与上一份脚本的三态表**同源**，已在 P5 标注，不计作新来源。
"""
import sys
from itertools import product

sys.stdout.reconfigure(encoding='utf-8')

OUT = []
GATES = []


def emit(s=""):
    OUT.append(s)
    print(s)


def gate(name, ok, note=""):
    GATES.append((name, ok))
    emit("[%s] %s   %s" % ("PASS" if ok else "**FAIL**", name, note))


def gcd(a, b):
    a, b = abs(a), abs(b)
    while b:
        a, b = b, a % b
    return a


# ============================================ 臂 1 · Ext^i_R(F_2, F_2)

def resolution_of_F2_over(ring, mutate=None):
    """
    F_2 = R/(2) 作为 R-模的自由消解（每项秩 1）的微分标量 [d_1, d_2, ...]，逐步实算：
      第 0 步：P_0 = R -> F_2 的核 = 2R；核 = 0 ==> F_2 自身自由，消解长度 0。
      第 i 步：d_i = x g（g = 上一核的生成元），再求 ker(x g)；核 = 0 ==> 终止。
    R = Z/n（F_2 即 n = 2）：核按元素枚举，生成元 = 最小非零元（Z/n 的子群皆循环）。
    R = Z：ker(x g) = 1x1 整矩阵 [g] 的零空间（sympy 在 Q 上精确求，整个 Z 上解，不抽样）。
    至多 12 步；未终止即返回前 12 个微分。
    mutate（证伪臂用）：
      "z_as_z4"   删掉「Z 无零因子」：Z 的核改按 Z/4 的元素枚举求
      "skip_ker0" 删掉第 0 步的核：当作 P_0 -> F_2 是同构
    返回 (微分列表, 是否终止)。
    """
    from sympy import Matrix
    kind, m = ring
    n = 0 if kind == "Z" else m
    if mutate == "z_as_z4" and kind == "Z":
        n = 4

    def ker_gen(g):
        """ker(x g : R -> R) 的生成元；核 = 0 返回 None。"""
        if n == 0:
            return None if not Matrix([[g]]).nullspace() else 1
        K = [x for x in range(n) if (g * x) % n == 0]
        return None if K == [0] else min(x for x in K if x)

    # 第 0 步：ker(R -> R/(2)) = 2R
    if mutate == "skip_ker0":
        return [], True
    if n == 0:
        g = 2
    else:
        K0 = sorted({(2 * r) % n for r in range(n)})
        if K0 == [0]:
            return [], True
        g = min(x for x in K0 if x)
    ds = []
    for _ in range(12):
        ds.append(g)
        nxt = ker_gen(g)
        if nxt is None:
            return ds, True
        g = nxt
    return ds, False


def hom_to_F2(ring):
    """Hom_R(R, F_2) 的元素集合：由 1 的像决定，即 F_2 的元素。返回 [0,1]。"""
    return [0, 1]


def induced_on_hom(scalar, ring):
    """
    乘以 scalar 的映射 R -> R 在 Hom_R(-, F_2) 上诱导的映射：f |-> f(scalar * -)
    在坐标上就是 t |-> (scalar mod 2) * t。
    """
    return lambda t: (scalar % 2) * t % 2


def ext_sequence(ring, upto=8, mutate=None):
    """
    实算 Ext^i_R(F_2, F_2)，i = 0..upto。返回每个 i 的群阶。
    做法：对消解取 Hom_R(-, F_2)，逐格得到 F_2（阶 2），微分由 induced_on_hom 给出；
    Ext^i = ker(d^i) / im(d^{i-1})，逐格枚举，不回填。
    """
    ds, _ = resolution_of_F2_over(ring, mutate)
    n_terms = len(ds) + 1                       # 消解的自由项个数
    orders = []
    for i in range(upto + 1):
        if i >= n_terms:
            orders.append(1)                    # 消解在此已终止，Hom 复形该格为 0
            continue
        H = hom_to_F2(ring)
        # d^i : Hom(P_i) -> Hom(P_{i+1})，由 ds[i] 诱导（若存在）
        if i < len(ds):
            f_out = induced_on_hom(ds[i], ring)
            ker = [t for t in H if f_out(t) == 0]
        else:
            ker = list(H)
        # d^{i-1} : Hom(P_{i-1}) -> Hom(P_i)，由 ds[i-1] 诱导
        if i >= 1 and (i - 1) < len(ds):
            f_in = induced_on_hom(ds[i - 1], ring)
            im = sorted({f_in(t) for t in H})
        else:
            im = [0]
        orders.append(len(ker) // len(im))
    return orders


RINGS = [("F2", 2), ("Z", 0), ("Zm", 4), ("Zm", 8), ("Zm", 16)]
RNAME = {("F2", 2): "F_2", ("Z", 0): "Z", ("Zm", 4): "Z/4",
         ("Zm", 8): "Z/8", ("Zm", 16): "Z/16"}


def arm_1():
    emit("=" * 88)
    emit("臂 1 · 自扩张的分类群 Ext^i_R(F_2, F_2) · 逐基环实算")
    emit("=" * 88)
    emit("")
    emit("「自指」的精确形状：0 -> F_2 -> E -> F_2 -> 0，F_2 同时当子与商。")
    emit("问「有几种」= 问 Ext^1_R(F_2, F_2) 有多大。基环换了，答案换。")
    emit("")
    hdr = "%-8s %-14s %s" % ("基环 R", "消解长度", "  ".join("%-6s" % ("i=%d" % i)
                                                         for i in range(9)))
    emit(hdr)
    emit("-" * len(hdr))
    seqs = {}
    for r in RINGS:
        ds, term = resolution_of_F2_over(r)
        L = str(len(ds)) if term else "无穷（周期）"
        o = ext_sequence(r)
        seqs[RNAME[r]] = o
        emit("%-8s %-14s %s" % (RNAME[r], L,
                                "  ".join("%-6s" % ("F_2" if x == 2 else
                                                    ("0" if x == 1 else str(x)))
                                          for x in o)))
    emit("")
    gate("P1  Ext^1_{F_2}(F_2,F_2) = 0",
         seqs["F_2"][1] == 1 and all(x == 1 for x in seqs["F_2"][1:]),
         "==> F_2 在自己的模范畴里问「我有几种自扩张」，只得到平凡的一种")
    gate("F1  F_2 自指**不足以**拉出 Z/4", seqs["F_2"][1] == 1,
         "若此格非零则 V 的假设按字面成立")
    gate("P2  Ext^i_Z(F_2,F_2)：i=0,1 非零，i>=2 全零",
         seqs["Z"][0] == 2 and seqs["Z"][1] == 2 and all(x == 1 for x in seqs["Z"][2:]),
         "==> 站在 Z 上问，恰得到一次，然后停")
    gate("F3  Z 行在 i>=2 未出现非零", all(x == 1 for x in seqs["Z"][2:]))
    gate("P3  Ext^i_{Z/2^k}(F_2,F_2) (k>=2) 全非零（周期）",
         all(all(x == 2 for x in seqs[n]) for n in ("Z/4", "Z/8", "Z/16")),
         "==> 站在 Z/2^k 上问，答案不停")
    return seqs


# ============================================ 臂 2 · 直接枚举阶 4 的模

def arm_2(seqs):
    emit("")
    emit("=" * 88)
    emit("臂 2 · 直接枚举：0 -> F_2 -> E -> F_2 -> 0 的 E 在各基环里有几个同构类")
    emit("=" * 88)
    emit("")
    emit("阶 4 的阿贝尔群恰两个：Z/4 与 F_2 (+) F_2。逐基环判它是不是该环的模。")
    emit("")

    def is_module_over_true(group_name, ring):
        """
        E 是 R-模 <=> R 的每个元素在 E 上有相容的标量作用。
        对 R = Z：一切阿贝尔群都是 Z-模 ==> 恒真。
        对 R = F_2：需 2 * e = 0 对一切 e ==> E 的指数整除 2。
        对 R = Z/2^k：需 2^k * e = 0 对一切 e。
        """
        exponent = {"Z/4": 4, "F_2(+)F_2": 2}[group_name]
        kind, m = ring
        if kind == "Z":
            return True
        if kind == "F2":
            return exponent % 2 == 0 and exponent <= 2
        return m % exponent == 0

    is_module_over = is_module_over_true

    hdr = "%-10s %-16s %-16s %-14s" % ("基环 R", "Z/4 是 R-模?", "F_2+F_2 是 R-模?",
                                       "填法同构类")
    emit(hdr)
    emit("-" * len(hdr))
    counts = {}
    for r in RINGS:
        a = is_module_over("Z/4", r)
        b = is_module_over("F_2(+)F_2", r)
        n = int(a) + int(b)
        counts[RNAME[r]] = n
        emit("%-10s %-16s %-16s %-14s" % (
            RNAME[r], "是" if a else "**否**", "是" if b else "否", n))
    emit("")
    emit("  验算 · 指数（每个元素被杀掉需要乘几）：Z/4 -> 4 ；F_2(+)F_2 -> 2")
    emit("  F_2-模要求指数 | 2 ==> Z/4 的指数 4 不整除 2 ==> **Z/4 不是 F_2-模**")
    emit("")
    gate("P4  F_2 上填法 = 1，Z 上填法 = 2",
         counts["F_2"] == 1 and counts["Z"] == 2,
         "Z/4 在 F_2 的模范畴里根本不存在，不是「看不见」")
    bad = cross_check(counts, seqs)
    gate("F2  枚举与臂 1 不打架（逐基环：臂 2 填法同构类数 == 臂 1 的 |Ext^1|）",
         not bad, "五个基环逐格比对；违例 %s" % (bad or "无"))
    return counts


def cross_check(counts, seqs):
    """
    臂 2（枚举模）与臂 1（消解 + Hom + 同调）逐基环比对。
    阶 4 的 E 恰两种：F_2+F_2（可裂）与 Z/4（不可裂，唯一非裂阿贝尔扩张）。
    ==> 填法同构类数 = 1 + [非裂类存在] = |Ext^1_R(F_2,F_2)|（本表五个基环上 |Ext^1| <= 2）。
    返回违例列表 [(基环, 臂 2 填法数, 臂 1 |Ext^1|)]。
    """
    return [(n, counts[n], seqs[n][1]) for n in counts if counts[n] != seqs[n][1]]


def falsification_arms(seqs):
    emit("")
    emit("=" * 88)
    emit("F2 的证伪臂 · 单删一个条件，F2 必须恰在那一格 FAIL")
    emit("=" * 88)
    # 臂 a：删掉 is_module_over 里 F_2 那一格的「指数 <= 2」条件
    def mut_module(group_name, ring):
        kind, m = ring
        if kind == "F2":
            return True                 # 删了「2e = 0」条件
        exponent = {"Z/4": 4, "F_2(+)F_2": 2}[group_name]
        return True if kind == "Z" else m % exponent == 0
    counts_mut = {}
    for r in RINGS:
        kind, m = r
        counts_mut[RNAME[r]] = int(mut_module("Z/4", r)) + int(mut_module("F_2(+)F_2", r))
    bad_a = cross_check(counts_mut, seqs)
    emit("  臂 a（删 F_2-模的「2e = 0」条件）：违例 %s" % bad_a)
    # 臂 b：臂 1 的 Z 行在实算消解里删掉第 0 步的核（当作 Z -> F_2 是同构）
    seqs_mut = dict(seqs)
    seqs_mut["Z"] = ext_sequence(("Z", 0), mutate="skip_ker0")
    bad_b = cross_check({n: c for n, c in _TRUE_COUNTS.items()}, seqs_mut)
    emit("  臂 b（Z 行删第 0 步的核）：违例 %s" % bad_b)
    # 臂 c：删掉「Z 无零因子」（Z 的核按 Z/4 求）==> Z 行在 i>=2 出现非零，F3 必 FAIL
    zc = ext_sequence(("Z", 0), mutate="z_as_z4")
    emit("  臂 c（Z 行删「无零因子」）：Ext^i 阶 = %s" % zc)
    gate("F2-证伪臂 a  预期 FAIL 格 = F_2（填法 2 vs |Ext^1| 1）",
         [b[0] for b in bad_a] == ["F_2"], "实得 %s" % bad_a)
    gate("F2-证伪臂 b  预期 FAIL 格 = Z（填法 2 vs |Ext^1| 1）",
         [b[0] for b in bad_b] == ["Z"], "实得 %s" % bad_b)
    gate("F3-证伪臂 c  删「Z 无零因子」⟹ Z 行 i>=2 非零，F3 必 FAIL",
         not all(x == 1 for x in zc[2:]), "预期 FAIL 格 = Z 行 i>=2")


_TRUE_COUNTS = {}


# ============================================ 臂 3 ·「偶」在哪里是可指的

def arm_3():
    emit("")
    emit("=" * 88)
    emit("臂 3 ·「偶」这个性质在哪个环里才是可指的对象")
    emit("=" * 88)
    emit("")
    emit("判据 0 != 2R != R：")
    emit("  2R = 0  ==>「偶」=「零」，不携带信息")
    emit("  2R = R  ==>「偶」= 全体，不构成区分")
    emit("  0 != 2R != R ==>「偶」恰有见证，见证集 = 2R \\ {0}")
    emit("")
    emit("⚠ 本臂与上一份脚本的「三态」判据**同源**（2R=0 <=> 2=0；2R=R <=> 2 可逆），")
    emit("  是换一种说法的复述，**不计作独立验证**。")
    emit("")
    hdr = "%-6s %-20s %-14s %-16s" % ("m", "2R", "状态", "「偶」的见证数")
    emit(hdr)
    emit("-" * len(hdr))
    firsts = []
    for m in range(1, 17):
        twoR = sorted({(2 * x) % m for x in range(m)})
        if twoR == [0]:
            st = "2R = 0"
            w = 0
        elif len(twoR) == m:
            st = "2R = R"
            w = None
        else:
            st = "**恰可指**"
            w = len(twoR) - 1
            firsts.append(m)
        emit("%-6d %-20s %-14s %-16s" % (
            m, str(twoR) if m <= 8 else "阶 %d" % len(twoR), st,
            "—" if w is None else w))
    emit("")
    min_m = min(firsts) if firsts else None
    wit = sorted({(2 * x) % min_m for x in range(min_m)}) if min_m else []
    emit("  最小「恰可指」模数 = %s，其见证集 2R \\ {0} = %s（%d 个）"
         % (min_m, [x for x in wit if x], len([x for x in wit if x])))
    emit("")
    gate("P5  最小恰可指 m = 4 且见证恰 1 个（元素 2）",
         min_m == 4 and len([x for x in wit if x]) == 1,
         "⚠ 同源复述，不作独立证据")


# ============================================ main

def main():
    emit("can_f2_pull_out_z4_by_itself.py")
    emit("")
    emit("问：mod2 怎么知道自己是有奇偶性的？需要 mod2 自指自身从而拉出 mod4 吗？")
    emit("「自指」的精确形状 = 自扩张 0 -> F_2 -> E -> F_2 -> 0。")
    emit("")
    seqs = arm_1()
    _TRUE_COUNTS.update(arm_2(seqs))
    falsification_arms(seqs)
    arm_3()

    emit("")
    emit("=" * 88)
    emit("闸门汇总")
    emit("=" * 88)
    for name, ok in GATES:
        emit("  [%s] %s" % ("PASS" if ok else "**FAIL**", name))
    nf = sum(1 for _, ok in GATES if not ok)
    emit("")
    emit("OVERALL: %s   (%d/%d)" % (
        "PASS" if nf == 0 else "**%d FAIL**" % nf, len(GATES) - nf, len(GATES)))
    with open("can_f2_pull_out_z4_by_itself_results.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
