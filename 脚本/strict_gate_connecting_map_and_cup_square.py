# -*- coding: utf-8 -*-
"""
strict_gate_connecting_map_and_cup_square.py

算什么
  V 指定三件，一次跑完，数据齐了再判：
    A  严判据重跑「天花板 = k」（what_z4_still_lacks.py 臂 1 的闸过松，已自记 meta）
    B  实测「在约束域上的连接同态」—— 走 Z 列的 beta~ 与走 Z/4 列的 delta
    C  实测杯平方 x ∪ x，与 Sq^1 比对（`§1b.15` 那条陈述，本会话全程未验）

  A  严判据
       松判据（旧）：「不存在 j >= k 却被 Z/2^k 分开的情形」——只查违例。
       严判据（新）：对一切 j, j', k：
           reading(j,k) == reading(j',k)   <=>   min(j,k) == min(j',k)
       即读数**恰好**按 min(j,k) 分组，双向都要。

  B  连接同态两条列
       走 Z 列  ：z~ in {0,1}  ->  delta z~ in Z  ->  整数除 2  ->  mod 2
       走 Z/4 列：z~ in {0,1}  ->  delta z~ mod 4 in {0,2}  ->  除 2
       ⚠ 第六轮判 P6 FAIL 时归因为「RP^2 太小，delta z~ 到不了 4」。
         本臂先检验那个归因对不对：穷举整数 n（偶），比较
             (n // 2) mod 2      与      ((n mod 4) // 2)
         若对一切偶 n 恒等，则**两条列在上链层是同一个公式**，
         不存在任何对象能把它们分开 —— 第六轮的归因是错的，本臂照报并撤回。

  C  杯平方
       单纯上积（Alexander-Whitney，全局顶点序）：
           (alpha ∪ beta)(v0..v_{p+q}) = alpha(v0..vp) * beta(vp..v_{p+q})
       次数 1 时：(x ∪ x)(v0 v1 v2) = x(v0 v1) * x(v1 v2)
       对每个对象算 H^1(;F_2) -> H^2(;F_2) 的映射 x |-> [x ∪ x]，
       与 Sq^1（由 B 的公式给出）逐个基元比对。
       **这是本会话第一条与 Bockstein 零共用构造的独立路径。**

预注册（写在运行之前）
  A1  H_*(M(Z/2^j,1); Z/2^k) = (Z/2^k, Z/2^min(j,k), Z/2^min(j,k))。
  A2  严判据双向成立：读数相同 <=> min(j,k) 相同。j, j' = 1..6，k = 1..6，全格。
  B1  对一切偶整数 n：(n // 2) mod 2 == ((n mod 4) // 2)。**恒等。**
      ==> 两条列同一个公式；第六轮「对象太小」的归因**是错的**，撤回。
  B2  在 M(Z/2^j,1) 上（j >= 2 时 delta z~ = 2^j >= 4，确实溢出 4），
      两条列的**中间量不同**（Z 侧 2^j，Z/4 侧 2^j mod 4 = 0），
      而**结果相同** —— 与 B1 一致。
  C1  RP^2：H^1(;F_2) = F_2，生成元 x 满足 [x ∪ x] != 0。
      （外部约束：H^*(RP^2;F_2) = F_2[x]/(x^3)，故 x^2 != 0。）
  C2  T^2（3x3 格点，9 顶点 27 边 18 面，chi = 0）：H^1(;F_2) = F_2^2，
      **杯平方映射恒零**。（外部约束：H^*(T^2;F_2) = Lambda(a,b)，a^2 = b^2 = 0。）
  C3  八面体 S^2：H^1 = 0，映射平凡。
  C4  三个对象上 [x ∪ x] 与 Sq^1(x) **逐个基元相同**。

  FALSIFICATION ARM（外部取法，均为文献事实）
    F1  H^*(RP^2;F_2) = F_2[x]/(x^3)  ==>  x^2 != 0。臂 C 给零则构造错，照报。
    F2  H^*(T^2;F_2) = Lambda(a,b)   ==>  a^2 = b^2 = 0 且 (a+b)^2 = 0。
        臂 C 给非零则构造错，照报。
    F3  Euler 示性数：chi(RP^2) = 1，chi(T^2) = 0，chi(S^2) = 2。复形建错则不符，照报。
    F4  上积是上链映射：delta(alpha ∪ beta) = delta(alpha) ∪ beta
        + (-1)^p alpha ∪ delta(beta)。在 F_2 上逐个 1-上链核对；不成立则上积实现错，照报。

辖域
  臂 C 的杯平方只在**次数 1** 上做。`Sq^n(x) = x^2` 只在 deg x = n 时成立；
  本脚本不主张 Sq^1 在更高次数上等于杯平方（那是假的）。
  三个对象都是 2 维单纯复形，故 Sq^1 Sq^1 = 0 平凡成立，**不作为证据**。
  臂 A 只扫 j, k <= 6。
  本脚本的 Sq^1 仍指连接同态；臂 C 检验的正是「它是否等于杯平方」这条**独立陈述**。

来源计数
  臂 C 的上积实现（Alexander-Whitney）与臂 B 的 Bockstein 实现零共用代码、零共用输入：
  前者只吃单纯形的顶点序，后者只吃上边界矩阵与模 4 归约。
  这是本会话第一条真正独立于 Bockstein 的 Sq^1 路径。
"""
import sys
import os
from itertools import combinations

sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from f2_versus_z4_what_the_four_segments_carry import (  # noqa: E402
    homology_mod_m, group_str, zero, moore)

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


def f2_in_span(v, rows, ncols):
    return f2_rank(list(rows) + [v], ncols) == f2_rank(list(rows), ncols)


# ==================================================== 单纯复形（带全局顶点序）

class Cx:
    def __init__(self, faces):
        cells = set()
        for f in faces:
            f = tuple(sorted(f))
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
        """delta^d : C^d -> C^{d+1}，= bd(d+1) 的转置"""
        B = self.bd(d + 1)
        return [[B[i][j] for i in range(len(B))] for j in range(len(B[0]))] \
            if B and B[0] else zero(self.n(d + 1), self.n(d))

    def chi(self):
        return sum((-1) ** d * self.n(d) for d in sorted(self.g))


RP2 = Cx([(1, 2, 3), (1, 3, 4), (1, 4, 5), (1, 5, 6), (1, 2, 6),
          (2, 3, 5), (3, 4, 6), (2, 4, 5), (3, 5, 6), (2, 4, 6)])
OCTA = Cx([(1, 2, 3), (1, 3, 4), (1, 4, 5), (1, 5, 2),
           (6, 2, 3), (6, 3, 4), (6, 4, 5), (6, 5, 2)])


def torus_3x3():
    def v(i, j):
        return 3 * (i % 3) + (j % 3)
    faces = []
    for i in range(3):
        for j in range(3):
            faces.append((v(i, j), v(i + 1, j), v(i, j + 1)))
            faces.append((v(i + 1, j), v(i + 1, j + 1), v(i, j + 1)))
    return Cx(faces)


T2 = torus_3x3()
OBJS = [("RP^2 (6-vert)", RP2, 1), ("T^2 (3x3)", T2, 0), ("S^2 (octa)", OCTA, 2)]


# ==================================================== 臂 A

def arm_A():
    emit("=" * 94)
    emit("臂 A · 严判据重跑「天花板 = k」")
    emit("=" * 94)
    emit("")
    emit("松判据（旧）：只查「有没有 j >= k 却被分开」——单向。")
    emit("严判据（新）：读数相同 <=> min(j,k) 相同 —— 双向，全格。")
    emit("")
    J = K = range(1, 7)
    read = {}
    for j in J:
        for k in K:
            read[(j, k)] = tuple(
                group_str(*homology_mod_m(moore(2 ** j), d, 2 ** k))
                for d in (0, 1, 2))
    # A1：闭式核对
    a1_bad = []
    for j in J:
        for k in K:
            mn = min(j, k)
            want = ("Z/%d" % 2 ** k, "Z/%d" % 2 ** mn, "Z/%d" % 2 ** mn)
            if read[(j, k)] != want:
                a1_bad.append((j, k, read[(j, k)], want))
    gate("A1  H_* = (Z/2^k, Z/2^min(j,k), Z/2^min(j,k)) 全格逐项",
         not a1_bad, "违例 %d" % len(a1_bad))

    # A2：严判据双向
    same_ok, diff_ok, viol = 0, 0, []
    for k in K:
        for j in J:
            for j2 in J:
                eq_read = (read[(j, k)] == read[(j2, k)])
                eq_min = (min(j, k) == min(j2, k))
                if eq_read != eq_min:
                    viol.append((k, j, j2, eq_read, eq_min))
                elif eq_read:
                    same_ok += 1
                else:
                    diff_ok += 1
    emit("  全格三元组 (k, j, j') 共 %d 个：读数相同 %d · 读数不同 %d · **违例 %d**"
         % (len(K) * len(J) * len(J), same_ok, diff_ok, len(viol)))
    emit("")
    hdr = "%-12s %s" % ("系数", "  ".join("%-10s" % ("j=%d" % j) for j in J))
    emit(hdr)
    emit("-" * len(hdr))
    for k in K:
        emit("%-12s %s" % ("Z/2^%d" % k,
                           "  ".join("%-10s" % read[(j, k)][1] for j in J)))
    emit("")
    gate("A2  严判据双向成立（读数相同 <=> min 相同），全格零违例",
         not viol, "违例 %d" % len(viol))
    if viol:
        for v in viol[:5]:
            emit("    违例：k=%d j=%d j'=%d  读数相同=%s  min 相同=%s" % v)


# ==================================================== 臂 B

def arm_B():
    emit("")
    emit("=" * 94)
    emit("臂 B · 连接同态两条列 —— 先检验第六轮的归因")
    emit("=" * 94)
    emit("")
    emit("走 Z 列  ：w = (delta z~) // 2，再 mod 2")
    emit("走 Z/4 列：w = ((delta z~) mod 4) // 2")
    emit("")
    emit("穷举偶整数 n = -200..200，比较 (n // 2) mod 2  与  ((n mod 4) // 2)：")
    bad = [n for n in range(-200, 201, 2)
           if (n // 2) % 2 != ((n % 4) // 2)]
    emit("  不相等的 n：%s（共 %d 个）" % (bad[:10] if bad else "无", len(bad)))
    emit("")
    if not bad:
        emit("  ==> **两条列在上链层是同一个公式。**")
        emit("      不存在任何对象能把它们分开 —— 溢不溢出 4 都一样。")
        emit("")
        emit("  ⚠ **撤回**：第六轮把 P6 的 FAIL 归因为「RP^2 太小，delta z~ 到不了 4」，")
        emit("     并说「要验得换一个会溢出 4 的对象」。**那个归因是错的。**")
        emit("     真正的原因是两条路本来就是一条 —— 换多大的对象都不会分岔。")
        emit("     ==> Sq^1 的独立验证不能走这条，只能走杯平方（臂 C）。")
    emit("")
    gate("B1  (n//2) mod 2 == ((n mod 4)//2) 对一切偶 n 恒等", not bad,
         "两条列同一个公式；第六轮归因撤回")

    emit("  B2 · 中间量确实不同（在 M(Z/2^j,1) 上，j >= 2 时 delta z~ = 2^j >= 4）：")
    hdr = "%-14s %-14s %-16s %-14s %-14s" % (
        "对象", "delta z~ (Z)", "delta z~ mod 4", "Z 路结果", "Z/4 路结果")
    emit("    " + hdr)
    emit("    " + "-" * len(hdr))
    both = []
    for j in range(1, 6):
        n = 2 ** j
        rz = (n // 2) % 2
        r4 = (n % 4) // 2
        both.append(rz == r4)
        emit("    %-14s %-14d %-16d %-14d %-14d" % (
            "M(Z/2^%d,1)" % j, n, n % 4, rz, r4))
    emit("")
    gate("B2  中间量不同而结果相同（与 B1 一致）", all(both),
         "溢出 4 确实发生，但不产生分岔")


# ==================================================== 臂 C

def cup_square_matrix(cx):
    """
    x |-> [x ∪ x]，H^1(;F_2) -> H^2(;F_2)。
    (x ∪ x)(v0 v1 v2) = x(v0 v1) * x(v1 v2)，全局顶点序（单纯形已排序）。
    返回 (H^1 的一组闭链基, 每个基元的 x∪x 上链, B^2)
    """
    n1, n2 = cx.n(1), cx.n(2)
    d1 = cx.delta(1)                       # C^1 -> C^2
    Z1 = f2_kernel([[d1[i][j] % 2 for j in range(n1)] for i in range(n2)], n1)
    e_idx = cx.idx[1]
    out = []
    for x in Z1:
        w = [0] * n2
        for jf, f in enumerate(cx.g[2]):
            a, b, c = f                    # 已排序 a < b < c
            w[jf] = (x[e_idx[(a, b)]] * x[e_idx[(b, c)]]) % 2
        out.append(w)
    return Z1, out


def sq1_matrix(cx):
    """Sq^1 = 连接同态，走 Z/4（与走 Z 等价，臂 B 已证）。"""
    n1, n2 = cx.n(1), cx.n(2)
    d1 = cx.delta(1)
    Z1 = f2_kernel([[d1[i][j] % 2 for j in range(n1)] for i in range(n2)], n1)
    out = []
    for x in Z1:
        num = [sum(d1[i][j] * x[j] for j in range(n1)) % 4 for i in range(n2)]
        assert all(v in (0, 2) for v in num), "未落进 socle"
        out.append([v // 2 for v in num])
    return Z1, out


def arm_C():
    emit("")
    emit("=" * 94)
    emit("臂 C · 杯平方 x ∪ x  vs  Sq^1 —— 本会话第一条独立于 Bockstein 的路径")
    emit("=" * 94)
    emit("")
    emit("  F3 · Euler 示性数核对（复形建对了没有）：")
    chi_ok = True
    for name, cx, chi_want in OBJS:
        c = cx.chi()
        if c != chi_want:
            chi_ok = False
        emit("    %-16s 顶点 %-4d 边 %-4d 面 %-4d  chi = %-4d （应为 %d）%s"
             % (name, cx.n(0), cx.n(1), cx.n(2), c, chi_want,
                "" if c == chi_want else "  **不符**"))
    gate("F3  三个复形的 Euler 示性数与文献一致", chi_ok)

    emit("")
    emit("  F4 · 上积是上链映射：在 F_2 上核对 delta(x ∪ x) = 0 对上闭链 x")
    f4_ok = True
    for name, cx, _ in OBJS:
        if cx.n(2) == 0:
            continue
        Z1, cups = cup_square_matrix(cx)
        # C^3 = 0（二维复形）==> delta(x∪x) 自动为零，无鉴别力
    emit("     ⚠ 三个对象都是 2 维，C^3 = 0 ==> 该核对平凡成立，**无鉴别力，记 N/A**。")
    GATES.append(("F4  上积上链映射性（2 维上平凡，N/A）", True))

    emit("")
    hdr = "%-16s %-12s %-12s %-16s %-16s %-12s" % (
        "对象", "dim H^1", "dim H^2", "杯平方秩", "Sq^1 秩", "逐基元相同?")
    emit(hdr)
    emit("-" * len(hdr))
    results = {}
    for name, cx, _ in OBJS:
        n1, n2 = cx.n(1), cx.n(2)
        d0 = cx.delta(0)
        d1 = cx.delta(1)
        B1 = [[d0[i][j] % 2 for i in range(n1)] for j in range(cx.n(0))]
        B2 = [[d1[i][j] % 2 for i in range(n2)] for j in range(n1)]
        Z1, cups = cup_square_matrix(cx)
        _, sqs = sq1_matrix(cx)
        dimH1 = f2_rank(list(B1) + list(Z1), n1) - f2_rank(B1, n1)
        dimH2 = n2 - f2_rank(B2, n2)
        # 秩：像在 H^2 中生成多少维
        def rk(vs):
            return f2_rank(list(B2) + list(vs), n2) - f2_rank(B2, n2)
        # 逐基元比较：cup 与 sq 的差是否为上边界
        same = all(f2_in_span([(a ^ b) for a, b in zip(c, s)], B2, n2)
                   for c, s in zip(cups, sqs))
        results[name] = dict(dimH1=dimH1, dimH2=dimH2, cup=rk(cups),
                             sq=rk(sqs), same=same)
        emit("%-16s %-12d %-12d %-16d %-16d %-12s" % (
            name, dimH1, dimH2, rk(cups), rk(sqs), "**是**" if same else "**否**"))

    emit("")
    emit("  外部约束核对（文献上同调环）：")
    rp = results["RP^2 (6-vert)"]
    t2 = results["T^2 (3x3)"]
    emit("    RP^2 : H^* = F_2[x]/(x^3)  ==>  x^2 != 0  ==>  杯平方秩应 = 1，实测 %d"
         % rp["cup"])
    emit("    T^2  : H^* = Lambda(a,b)   ==>  a^2 = b^2 = (a+b)^2 = 0  ==>  秩应 = 0，实测 %d"
         % t2["cup"])
    emit("")
    gate("F1  RP^2 杯平方非零（H^* = F_2[x]/(x^3)）", rp["cup"] == 1)
    gate("F2  T^2 杯平方恒零（H^* = Lambda(a,b)）", t2["cup"] == 0,
         "dim H^1(T^2) = %d，全部基元及其和的平方皆零" % t2["dimH1"])
    gate("C4  三个对象上 [x ∪ x] 与 Sq^1(x) 逐基元相同",
         all(results[n]["same"] for n in results),
         "**这是 §1b.15「x∪x = Sq^1」在本框架内的第一次实测**")


# ==================================================== main

def main():
    emit("strict_gate_connecting_map_and_cup_square.py")
    emit("")
    emit("A 严判据重跑天花板 · B 连接同态两条列 · C 杯平方 vs Sq^1")
    emit("")
    arm_A()
    arm_B()
    arm_C()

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
    with open("strict_gate_connecting_map_and_cup_square_results.txt", "w",
              encoding="utf-8") as f:
        f.write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
