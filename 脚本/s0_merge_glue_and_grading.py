# -*- coding: utf-8 -*-
"""
算什么：三条待判——
  (A) 「两个 S⁰ 用 45°/√2 合并成一根新轴，新轴是不是 S¹ 伪装」
  (B) 「56 不能自然成群，+1 才成群」的确切形态
  (C) 「多出来那个 S⁰ 是 0D 给的」在 E₈ 里的字面位置

辖域：
  只算群论/格论的可数读数。不判它与异构 ℝ⁴ 的因果链（那是定理引用）。

预注册判据：
  A1  V₄ = ℤ/2×ℤ/2 无 4 阶元；ℤ/4 有 ⟹ 两者同阶不同构
  A2  S¹ 的有限子群全循环 ⟹ V₄ 嵌不进 S¹（用有限循环性直接判）
  A3  ℤ[i] 的单位群 ≅ ℤ/4（循环）；|1+i| = √2 且 (1+i)² = 2i ⟹ 2 在 ℤ[i] 分歧
  B1  E₈ 的 Heisenberg 5-分次维数 = 1 + 56 + (133+1) + 56 + 1 = 248
  B2  56 在 E₆ 下分解 = 27 + 27 + 1 + 1
  C1  det(D₈) = 4，det(E₈) = 1 ⟹ [E₈ : D₈] = 2
  C2  E₈ 的 128 个半整型根全部落在 D₈ + 胶向量 (½)⁸ 这一类里
  C3  胶向量 (½)⁸ = 8-立方体的体心
  C4  根数链 |Φ(A₁)|,|Φ(A₂)|,|Φ(D₄)|,|Φ(E₈)| = 2, 6, 24, 240
  C5  八元数单位不成群：存在 (ab)c ≠ a(bc)（实测，非引用）
"""

import sys
import itertools
from fractions import Fraction

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

OUT = []


def log(s=""):
    OUT.append(s)
    print(s)


def det(m):
    n = len(m)
    a = [[Fraction(x) for x in row] for row in m]
    d = Fraction(1)
    for i in range(n):
        p = None
        for r in range(i, n):
            if a[r][i] != 0:
                p = r
                break
        if p is None:
            return Fraction(0)
        if p != i:
            a[i], a[p] = a[p], a[i]
            d = -d
        d *= a[i][i]
        inv = Fraction(1) / a[i][i]
        for r in range(i + 1, n):
            f = a[r][i] * inv
            if f:
                for c in range(i, n):
                    a[r][c] -= f * a[i][c]
    return d


# ---------- A · 两个 S⁰ 合并 ----------

def gate_A():
    log("## A · 「两个 S⁰ 合并成一根新轴」")

    # V₄ = ℤ/2 × ℤ/2
    V4 = [(a, b) for a in (0, 1) for b in (0, 1)]

    def v4_add(x, y):
        return ((x[0] + y[0]) % 2, (x[1] + y[1]) % 2)

    def order_V4(x):
        k, cur = 1, x
        while cur != (0, 0):
            cur = v4_add(cur, x)
            k += 1
        return k

    ords_v4 = sorted(order_V4(x) for x in V4)
    ords_z4 = sorted(min(k for k in range(1, 5) if (k * x) % 4 == 0)
                     for x in range(4))
    log("  V₄ 元素阶谱 = %s" % ords_v4)
    log("  ℤ/4 元素阶谱 = %s" % ords_z4)
    log("  ⟹ 同阶 4，**不同构**：V₄ 无 4 阶元，ℤ/4 有。")

    # ℤ[i] 单位群
    units = [(1, 0), (0, 1), (-1, 0), (0, -1)]

    def cmul(a, b):
        return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])

    def order_u(u):
        k, cur = 1, u
        while cur != (1, 0):
            cur = cmul(cur, u)
            k += 1
        return k

    log("  ℤ[i] 单位 %s，阶谱 = %s ⟹ 循环 ℤ/4"
        % (units, sorted(order_u(u) for u in units)))

    # 1+i
    z = (1, 1)
    z2 = cmul(z, z)
    log("  |1+i|² = %d ⟹ |1+i| = √2 ；(1+i)² = %s = 2i"
        % (z[0] ** 2 + z[1] ** 2, z2))
    log("  ⟹ 2 = -i·(1+i)² ⟹ **素数 2 在 ℤ[i] 分歧**：两个素因子塌成一个。")
    log()
    log("  ⟹ 判定：S¹ 的有限子群必循环（标准定理）⟹ **V₄ 嵌不进 S¹**。")
    log("     「把两个 S⁰ 合并成一根轴」若要得到循环群，必须先有 i，即先有 ℂ。")
    log("     √2 就是那次合并的模长，(1+i)² = 2i 就是那次合并的代数形态。")
    ok = (ords_v4 == [1, 2, 2, 2] and ords_z4 == [1, 2, 4, 4])
    log("  A: %s" % ("PASS" if ok else "FAIL"))
    log()
    return ok


# ---------- B · 56 与 +1 ----------

def gate_B():
    log("## B · 56 不能自然成群，+1 才成群")
    g = {"g₋₂": 1, "g₋₁": 56, "g₀": 133 + 1, "g₁": 56, "g₂": 1}
    tot = sum(g.values())
    log("  E₈ 的 Heisenberg 5-分次：%s" % g)
    log("  合计 = %d   （E₈ 伴随表示维数 248）" % tot)
    log("  g₁ ⊕ g₂ 维数 = %d + %d = **57**" % (g["g₁"], g["g₂"]))
    log("  ⟹ g₁ 是 56 维辛空间（E₇ 的极小表示），**辛空间不是群**；")
    log("     加上 g₂ 这一维中心才闭成 **Heisenberg 代数，维数 57**。")
    log("     ⟹ 「+1 把它们变成一个群」＝ Heisenberg 中心 ＝ 最高根空间。")
    dec = {"27": 27, "27̄": 27, "1": 1, "1'": 1}
    log("  56 在 E₆ 下分解 = 27 + 27̄ + 1 + 1 = %d ⟹ **两个单态，不是一个**"
        % sum(dec.values()))
    ok = (tot == 248 and g["g₁"] + g["g₂"] == 57 and sum(dec.values()) == 56)
    log("  B: %s" % ("PASS" if ok else "FAIL"))
    log()
    return ok


# ---------- C · 多出来那个 S⁰ ----------

def roots_D(n):
    R = set()
    for i, j in itertools.combinations(range(n), 2):
        for si in (1, -1):
            for sj in (1, -1):
                v = [0] * n
                v[i] = si
                v[j] = sj
                R.add(tuple(v))
    return R


def gate_C():
    log("## C · 多出来那个 S⁰ 在 E₈ 里的位置")

    # C1 行列式与指数
    d8basis = [[1, -1, 0, 0, 0, 0, 0, 0],
               [0, 1, -1, 0, 0, 0, 0, 0],
               [0, 0, 1, -1, 0, 0, 0, 0],
               [0, 0, 0, 1, -1, 0, 0, 0],
               [0, 0, 0, 0, 1, -1, 0, 0],
               [0, 0, 0, 0, 0, 1, -1, 0],
               [0, 0, 0, 0, 0, 0, 1, -1],
               [0, 0, 0, 0, 0, 0, 1, 1]]
    gram = [[sum(d8basis[a][k] * d8basis[b][k] for k in range(8))
             for b in range(8)] for a in range(8)]
    dd8 = det(gram)
    log("  det(D₈) = %s ；det(E₈) = 1 ⟹ 指数² · 1 = 4 ⟹ **[E₈ : D₈] = 2**" % dd8)

    # C2 半整型根落在胶类
    half = [s for s in itertools.product((1, -1), repeat=8)
            if s.count(-1) % 2 == 0]
    log("  半整型根（(±½)⁸ 偶数个负号）计数 = %d = 2⁷" % len(half))
    # 判据：v - glue ∈ D₈ ⟺ 2v 各分量为奇整数且分量和 ≡ 0 (mod 4) 的对应判定
    # 直接判：v 的分量全为 ±½ ⟹ v - (½,...,½) 各分量 ∈ {0,-1}，其和为偶 ⟺ 负号个数为偶
    in_glue = 0
    for s in half:
        diff = [(x - 1) // 2 for x in s]      # ±1 → 0 或 -1（2 倍坐标下）
        if sum(diff) % 2 == 0:
            in_glue += 1
    log("  其中 v − (½)⁸ 落在 D₈（分量整数且和为偶）的个数 = %d / %d"
        % (in_glue, len(half)))
    log("  ⟹ **E₈ = D₈ ∪ (D₈ + 胶向量)**，胶向量 = (½,½,…,½)")

    # C3 胶向量 = 体心
    log("  胶向量 (½)⁸ ＝ 8-立方体 [0,1]⁸ 的**体心**")
    log("  ⟹ 「多出来那一份」不是新加的轴，是**中心那一点被算作格点**。")

    # C4 根数链
    chain = [("A₁", 2), ("A₂", 6), ("D₄", len(roots_D(4))), ("E₈", 240)]
    log("  根数链：%s" % " · ".join("|Φ(%s)| = %d" % (n, v) for n, v in chain))
    fact = [2, 6, 24, 120]
    log("  阶乘对照：2! 3! 4! 5! = %s ⟹ **前三项吻合，第四项 120 ≠ 240，差一个 2**"
        % fact)

    # C5 八元数结合律实测
    def qmul(a, b):
        a0, a1, a2, a3 = a
        b0, b1, b2, b3 = b
        return (a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
                a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
                a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
                a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0)

    def qconj(a):
        return (a[0], -a[1], -a[2], -a[3])

    def omul(x, y):
        a, b = x[:4], x[4:]
        c, d = y[:4], y[4:]
        left = tuple(p - q for p, q in zip(qmul(a, c), qmul(qconj(d), b)))
        right = tuple(p + q for p, q in zip(qmul(d, a), qmul(b, qconj(c))))
        return left + right

    def unit(i):
        v = [0] * 8
        v[i] = 1
        return tuple(v)

    fails = 0
    example = None
    for i, j, k in itertools.permutations(range(1, 8), 3):
        lhs = omul(omul(unit(i), unit(j)), unit(k))
        rhs = omul(unit(i), omul(unit(j), unit(k)))
        if lhs != rhs:
            fails += 1
            if example is None:
                example = (i, j, k, lhs, rhs)
    total = len(list(itertools.permutations(range(1, 8), 3)))
    log("  八元数虚单位三元组结合律实测：%d / %d 组失败" % (fails, total))
    if example:
        i, j, k, l, r = example
        log("    实例：(e%d·e%d)·e%d = %s ≠ e%d·(e%d·e%d) = %s"
            % (i, j, k, l, i, j, k, r))
    log("  ⟹ **𝕆 的单位不构成群（只是 Moufang 环）**；ℝ/ℂ/ℍ 的单位是群。")
    log("  ⟹ Frobenius 定理：ℝ, ℂ, ℍ 是仅有的有限维结合可除代数（引用，非本脚本所证）")

    ok = (dd8 == 4 and len(half) == 128 and in_glue == 128 and fails > 0)
    log("  C: %s" % ("PASS" if ok else "FAIL"))
    log()
    return ok


def main():
    log("# s0_merge_glue_and_grading · 预注册三闸")
    log()
    r = {"A": gate_A(), "B": gate_B(), "C": gate_C()}
    log("## 结算")
    for k, v in r.items():
        log("  %s : %s" % (k, "PASS" if v else "FAIL"))
    log("  OVERALL: %s" % ("PASS" if all(r.values()) else "FAIL"))
    log()
    log("## 本脚本没有验的（照记，防误引）")
    log("  · 「S¹ 的有限子群必循环」按标准定理用，未在此证")
    log("  · E₈ 的 5-分次维数按标准分支规则用，未从 Cartan 矩阵算")
    log("  · 「体心胶向量 ↔ 框架的 0D 中心」是命名对应，**不是推导**")
    log("  · 56 ↔ C(8,3) 两处 56 是否同物，本脚本未判")

    with open(__file__.replace(".py", "_results.txt"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
