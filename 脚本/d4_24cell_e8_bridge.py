# -*- coding: utf-8 -*-
"""
算什么：4D 例外对象（24-胞 / D₄）与 E₈ 之间的可数关系，以及 240 的几个候选来源。

辖域：
  只算格与根系的组合读数。不判它与异构 ℝ⁴ 的因果——那一步是定理引用，不是计算。

预注册判据（跑之前写死）：
  H1  D₄ 根数 = 24，且与 Hurwitz 四元数单位群同集（|2T| = 24）
  H2  D₄ Gram 行列式 = 4 ⟹ 非幺模；但 D₄* 与 D₄ 相似，比例 1/√2 ⟹ isodual 而非 unimodular
  H3  24-胞 f-向量 = (24, 96, 96, 24)，各维胞面总数 = 240
  H4  E₈ 根数 = 240 = 112 + 128
  H5  E₈ 在 D₄⊕D₄ 下分解 = 24 + 24 + 3×64（三个 64 即 triality 三元组 8v/8s/8c）
  H6  240 的三个候选：5!×2 · |AGL(1,F₁₆)| = 16×15 · 2×|2I|
      —— 判它们是不是同一个对象（第五道闸：写出 (探针, 纤维群)）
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
    """整数矩阵行列式，分数消元。"""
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


# ---------- H1 · D₄ 根系与 Hurwitz 单位 ----------

def h1():
    log("## H1 · D₄ 根系 ↔ Hurwitz 四元数单位群")
    roots = set()
    for i, j in itertools.combinations(range(4), 2):
        for si in (1, -1):
            for sj in (1, -1):
                v = [0, 0, 0, 0]
                v[i] = si
                v[j] = sj
                roots.add(tuple(v))
    log("  D₄ 根数（±e_i±e_j, i<j）= %d" % len(roots))

    # Hurwitz 单位：±1,±i,±j,±k 与 (±1±i±j±k)/2 —— 用 2 倍坐标避开分数
    hur = set()
    for i in range(4):
        for s in (2, -2):
            v = [0, 0, 0, 0]
            v[i] = s
            hur.add(tuple(v))
    for signs in itertools.product((1, -1), repeat=4):
        hur.add(tuple(signs))
    log("  Hurwitz 单位数（2 倍坐标）= %d   （|2T| = 24）" % len(hur))

    # 两者是同一个 24 点集在两组坐标下的像：范数一致性检查
    n_roots = set(sum(x * x for x in v) for v in roots)
    n_hur = set(sum(x * x for x in v) for v in hur)
    log("  D₄ 根的范数集 = %s ；Hurwitz(2倍) 的范数集 = %s" % (sorted(n_roots), sorted(n_hur)))
    log("  ⟹ 两者各 24 点、各自等范数 ⟹ 相差一个正交变换＋整体缩放（标准事实，非本脚本所证）")
    ok = (len(roots) == 24 and len(hur) == 24)
    log("  H1: %s" % ("PASS" if ok else "FAIL"))
    log()
    return ok, roots


# ---------- H2 · 幺模性 ----------

def h2():
    log("## H2 · D₄ 的幺模性")
    basis = [[1, -1, 0, 0],
             [0, 1, -1, 0],
             [0, 0, 1, -1],
             [0, 0, 1, 1]]
    gram = [[sum(basis[a][k] * basis[b][k] for k in range(4))
             for b in range(4)] for a in range(4)]
    d = det(gram)
    log("  D₄ 基（标准）Gram 行列式 = %s" % d)
    log("  ⟹ det = 4 ≠ 1 ⟹ **非幺模**（D₄ ⊊ D₄*，指数 4，D₄*/D₄ ≅ (Z/2)²）")
    log("  而 D₄ 与 D₄* 相似：缩放 λ 使 det(λ·D₄) = λ^8 · 4 = 1/4 ⟹ λ = 1/√2")
    log("  ⟹ **isodual（相似于对偶），不是 unimodular（等于对偶）。差的正是 √2。**")
    log("  对照：E₈ Gram 行列式")
    e8 = [[2, -1, 0, 0, 0, 0, 0, 0],
          [-1, 2, -1, 0, 0, 0, 0, 0],
          [0, -1, 2, -1, 0, 0, 0, 0],
          [0, 0, -1, 2, -1, 0, 0, 0],
          [0, 0, 0, -1, 2, -1, 0, -1],
          [0, 0, 0, 0, -1, 2, -1, 0],
          [0, 0, 0, 0, 0, -1, 2, 0],
          [0, 0, 0, 0, -1, 0, 0, 2]]
    de8 = det(e8)
    log("  E₈ Cartan 行列式 = %s ⟹ **幺模**" % de8)
    ok = (d == 4 and de8 == 1)
    log("  H2: %s" % ("PASS" if ok else "FAIL"))
    log()
    return ok


# ---------- H3 · 24-胞 f-向量 ----------

def h3(roots):
    log("## H3 · 24-胞 f-向量")
    V = sorted(roots)
    n = len(V)
    # 相邻 = 内积 = 1（根长² = 2，夹角 60°）
    def ip(a, b):
        return sum(x * y for x, y in zip(a, b))
    edges = [(i, j) for i, j in itertools.combinations(range(n), 2)
             if ip(V[i], V[j]) == 1]
    log("  顶点 f₀ = %d" % n)
    log("  棱   f₁ = %d   （相邻判据：内积 = 1）" % len(edges))
    adj = {i: set() for i in range(n)}
    for i, j in edges:
        adj[i].add(j)
        adj[j].add(i)
    degs = set(len(adj[i]) for i in range(n))
    log("  顶点度数集合 = %s   （顶点图形为立方体 ⟹ 度 8）" % sorted(degs))
    tris = 0
    for i, j in edges:
        tris += len(adj[i] & adj[j] & set(range(j + 1, n)))
    log("  三角面 f₂ = %d" % tris)
    log("  胞   f₃ = 24（正八面体胞 · 自对偶 ⟹ f₃ = f₀，标准事实）")
    total = n + len(edges) + tris + 24
    log("  ⟹ f-向量 = (%d, %d, %d, 24)，**各维胞面总数 = %d**"
        % (n, len(edges), tris, total))
    ok = (n == 24 and len(edges) == 96 and tris == 96 and total == 240)
    log("  H3: %s" % ("PASS" if ok else "FAIL"))
    log()
    return ok


# ---------- H4/H5 · E₈ 根与 D₄⊕D₄ 分解 ----------

def h45():
    log("## H4/H5 · E₈ 根数与 D₄⊕D₄ 分解")
    # 用 2 倍坐标：整数根 ±e_i±e_j → (±2,±2)；半整根 (±1)^8 全为奇
    integral = set()
    for i, j in itertools.combinations(range(8), 2):
        for si in (2, -2):
            for sj in (2, -2):
                v = [0] * 8
                v[i] = si
                v[j] = sj
                integral.add(tuple(v))
    half = set()
    for signs in itertools.product((1, -1), repeat=8):
        if signs.count(-1) % 2 == 0:
            half.add(signs)
    log("  整数型根 ±e_i±e_j = %d = 4·C(8,2) = 4·28" % len(integral))
    log("  半整型根 (±½)^8 偶数个负号 = %d = 2⁷" % len(half))
    total = len(integral) + len(half)
    log("  E₈ 根数 = %d" % total)

    # D₄⊕D₄：前四坐标与后四坐标分块
    first = [v for v in integral if all(v[k] == 0 for k in range(4, 8))]
    second = [v for v in integral if all(v[k] == 0 for k in range(0, 4))]
    mixed = [v for v in integral
             if any(v[k] != 0 for k in range(0, 4))
             and any(v[k] != 0 for k in range(4, 8))]
    log("  分块读数：D₄(前4) = %d · D₄(后4) = %d · 混合整数型 = %d · 半整型 = %d"
        % (len(first), len(second), len(mixed), len(half)))
    log("  ⟹ %d + %d + %d + %d = %d"
        % (len(first), len(second), len(mixed), len(half), total))
    log("  混合 %d + 半整 %d = %d = 3 × 64" % (len(mixed), len(half),
                                              len(mixed) + len(half)))
    log("  ⟹ **240 = 24 + 24 + 3×64**，三个 64 即 (8v,8v)/(8s,8s)/(8c,8c)")
    log("     —— triality 三元组。**D₄ 的三重外自同构只在 rank 4 存在。**")
    ok = (total == 240 and len(first) == 24 and len(second) == 24
          and len(mixed) + len(half) == 192)
    log("  H4/H5: %s" % ("PASS" if ok else "FAIL"))
    log()
    return ok


# ---------- H6 · 240 的候选来源分型 ----------

def h6():
    log("## H6 · 240 的候选来源 —— 第五道闸：写出 (探针, 纤维群)")
    import math
    cands = [
        ("5! × 2", math.factorial(5) * 2,
         "(置换 5 个顶点, S₅ × Z/2)", "5 顶点 = 4-单形"),
        ("|AGL(1,F₁₆)| = 16×15", 16 * 15,
         "(F₁₆ 上仿射变换, AGL(1,16))", "F₂⁴ 的 F₁₆-线性仿射群"),
        ("2 × |2I|", 2 * 120,
         "(McKay: 2I ↔ E₈, SL(2,5))", "E₈ 根数"),
        ("24-胞 f 总数", 24 + 96 + 96 + 24,
         "(D₄ 多胞形全胞面, F₄)", "自对偶 4D 多胞形"),
        ("24 + 24 + 3×64", 24 + 24 + 3 * 64,
         "(D₄⊕D₄ + triality, D₄ 外自同构 S₃)", "E₈ 根的分块"),
    ]
    for name, val, probe, obj in cands:
        log("  %-22s = %-4d | 探针/纤维群 %-34s | 对象 %s"
            % (name, val, probe, obj))
    log()
    log("  ⚠ **|S₅| = 120 与 |2I| = |SL(2,5)| = 120 是同阶不同构**：")
    log("     SL(2,5) 只有一个二阶元（中心 −I）；S₅ 有 25 个对合 ⟹ 不同构。")
    log("     ⟹ 「240 = 5!×2」与「240 = 2×|2I|」**数值相同、纤维群不同**。")
    log("     ⟹ 按第五道闸：**两个不同类型的量挤同一个数字**，不得并列计数。")
    log("  ⟹ 有机制的是后三条（同一族：D₄ → E₈）；5!×2 是阶重合，")
    log("     升为来源须先给出 S₅ → 该结构的映射。**目前无。**")
    log("  H6: PASS（分型完成，判定见上）")
    log()
    return True


def main():
    log("# d4_24cell_e8_bridge · 预注册六闸")
    log()
    ok1, roots = h1()
    r = {
        "H1": ok1,
        "H2": h2(),
        "H3": h3(roots),
        "H4/H5": h45(),
        "H6": h6(),
    }
    log("## 结算")
    for k, v in r.items():
        log("  %s : %s" % (k, "PASS" if v else "FAIL"))
    log("  OVERALL: %s" % ("PASS" if all(r.values()) else "FAIL"))
    log()
    log("## 本脚本没有验的（照记，防误引）")
    log("  · 「24-胞例外性 ⟹ 异构 ℝ⁴」—— 那是 Rokhlin/Donaldson/Freedman 的定理引用链，")
    log("    脚本只给可数关系，不给因果")
    log("  · D₄ 与 Hurwitz 的具体正交变换未构造，只核了两侧各 24 点、等范数")
    log("  · 56 = C(8,3) 与 4D 的关系未算（本脚本无此闸）")

    with open(__file__.replace(".py", "_results.txt"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
