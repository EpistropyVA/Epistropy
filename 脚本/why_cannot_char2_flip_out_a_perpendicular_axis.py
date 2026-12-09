#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
算什么
------
V 三问：
 (a) 乘法四级 = 占用状态；「部分占」与「部分不占」是类共轭吗，n=1-n 怎么写
 (b) 原点住在哪个界面
 (c) 「线要在 2D 里翻转出正交的 y 轴」—— 这一步是不是 char 2 卡住的地方

辖域
----
F_2^3 与 GL(3,2) 全 168 元穷举；对照臂在 F_3^3 上做同一件事（全 27 点穷举）。
外代数 Λ(F_2^3)。纯线性代数，不涉及同调。

预注册主张
----------
A1  Λ^k 的基 <-> {1,2,3} 的 k-子集 = 「占了哪几根轴」。四级 = 占 0/1/2/3 根。
A2  「部分占」与「部分不占」的关系 = 取补 k <-> n-k，形式是配对
    Λ^k x Λ^{n-k} -> Λ^n 非退化（完美配对）⟹ Λ^k ≅ (Λ^{n-k})^*。
A3  归一化 x = k/n，对偶是 x -> 1-x，不动点 x = 1/2 ⟺ k = n/2 ⟺ **n 偶**。
    n=3 奇 ⟹ **没有自对偶的那一层**，对偶必须交换两个不同的东西。
    可数形式：自对偶层数 = 1 (n 偶) / 0 (n 奇)，扫 n=2..6。
A4  该交换**不在 GL(3,2) 内部**（Λ^1 ≇ Λ^2 已由前一脚本证，本处只复述计数）：
    ⟹ 「类共轭」的共轭元住群外 = 外自同构。

B1  原点 = 全部 7 张超平面的**交**，且它在每一张里。⟹ 它不住某一张界面，住全部界面的交。
B2  原点 = Λ^0 = 乘法单位元（前一脚本已证 168 全固定）。

C1  **char 2 的塌缩**：Q(x) := x·x 在 F_2 上是**可加的**：Q(x+y) = Q(x)+Q(y)，全 64 对零违例。
    ⟹ 本该是二次型的量塌成一个**线性泛函**。
C2  且那个泛函恰是 (1,1,1) 对应的那个（= 坐标和 = 宇称 = W²:547 的 ell_{e7}）。
C3  **对照臂 F_3**：同一个 Q 在 F_3^3 上**不可加**，违例 > 0。⟹ C1 是 char 2 特有。
C4  后果可数：7 个非零 a 里，有几个满足 a ∈ a^⊥（自正交，「法向量掉进自己的平面」）。
    预期 3（偶权重那三个）⟹ **3/7 的方向翻不出正交轴**，V ⊕ 分解对它们不存在。
"""

from itertools import combinations, product
import sys

results = []


def check(tag, got, want, note=""):
    ok = (got == want)
    results.append((tag, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {tag}: got={got!r} want={want!r} {note}")
    return ok


def pc(x):
    return bin(x).count("1")


print("=" * 76)
print("PART A · 四级 = 占用状态；部分占 <-> 部分不占")
print("=" * 76)

n = 3
occ = {k: [frozenset(s) for s in combinations(range(n), k)] for k in range(n + 1)}
print(f"  {'k':>2} | {'占几根轴':>8} | {'dim Λ^k':>8} | 标签")
for k in range(n + 1):
    lab = {0: "全不占", n: "全占"}.get(k, "部分占（补：部分不占）")
    print(f"  {k:>2} | {k:>8} | {len(occ[k]):>8} | {lab}")
check("A1 分次维数 = C(3,k)", [len(occ[k]) for k in range(4)], [1, 3, 3, 1])
check("A1 dim Λ^k == dim Λ^{n-k}（取补对称）",
      all(len(occ[k]) == len(occ[n - k]) for k in range(n + 1)), True)

# A2 配对 Λ^k x Λ^{n-k} -> Λ^n 完美（char 2 下：S,T 不交且并为全集 -> 1）
def pairing(S, T):
    return 1 if (S & T == frozenset() and S | T == frozenset(range(n))) else 0

perfect = True
for k in range(n + 1):
    # 配对矩阵，行 Λ^k 基、列 Λ^{n-k} 基；完美 <=> 该矩阵可逆（此处为置换阵）
    M = [[pairing(S, T) for T in occ[n - k]] for S in occ[k]]
    rowsum = [sum(r) for r in M]
    colsum = [sum(c) for c in zip(*M)]
    if not (all(r == 1 for r in rowsum) and all(c == 1 for c in colsum)):
        perfect = False
check("A2 配对 Λ^k × Λ^{n−k} → Λ^n 是置换阵（完美，非退化）", perfect, True)

# A3 自对偶层：k = n-k
def selfdual_layers(nn):
    return [k for k in range(nn + 1) if k == nn - k]

scan = {nn: selfdual_layers(nn) for nn in range(2, 7)}
print(f"  自对偶层扫描 n=2..6: {scan}")
check("A3 n=3 无自对偶层", scan[3], [])
check("A3 n 偶恰一层 / n 奇零层",
      [len(scan[nn]) for nn in range(2, 7)], [1, 0, 1, 0, 1])

print()
print("=" * 76)
print("PART B · 原点住哪")
print("=" * 76)

V3 = list(range(8))
hyperplanes = {a: frozenset(v for v in V3 if pc(a & v) % 2 == 0) for a in range(1, 8)}
inter = set(V3)
for H in hyperplanes.values():
    inter &= H
check("B1 全部 7 张超平面的交", sorted(inter), [0])
check("B1 原点在每一张超平面里", all(0 in H for H in hyperplanes.values()), True)
check("B1 超平面张数", len(hyperplanes), 7)
print("  ⟹ 原点不住某一张界面，住**全部界面的交**（＝ 全部约束同时满足的唯一点）")

print()
print("=" * 76)
print("PART C · 「翻转出正交轴」在 char 2 卡在哪")
print("=" * 76)

def dot2(x, y):
    return pc(x & y) % 2

# C1 Q(x) = x·x 在 F_2 上可加
viol = sum(1 for x in V3 for y in V3
           if dot2(x ^ y, x ^ y) != (dot2(x, x) ^ dot2(y, y)))
check("C1 Q(x)=x·x 在 F_2 上可加（违例）", viol, 0, f"/{8*8} 对")

# C2 Q 恰是 (1,1,1) 那个泛函
same = all(dot2(x, x) == (pc(0b111 & x) % 2) for x in V3)
check("C2 Q == ell_(1,1,1)（坐标和/宇称）", same, True,
      "<- W²:547 的 ell_e7 = 坐标和 = 迹泛函")

# C3 对照臂 F_3：同一个 Q 不可加
def dot3(x, y):
    return sum(a * b for a, b in zip(x, y)) % 3

V33 = list(product(range(3), repeat=3))
add3 = lambda x, y: tuple((a + b) % 3 for a, b in zip(x, y))
viol3 = sum(1 for x in V33 for y in V33
            if dot3(add3(x, y), add3(x, y)) != (dot3(x, x) + dot3(y, y)) % 3)
check("C3 对照臂 F_3：Q 可加吗（违例应 > 0）", viol3 > 0, True,
      f"违例 {viol3}/{len(V33)**2} ⟹ C1 是 char 2 特有")

# C4 自正交：a ∈ a^⊥
selfperp = [a for a in range(1, 8) if dot2(a, a) == 0]
check("C4 自正交非零向量个数", len(selfperp), 3,
      f"= {[format(a,'03b') for a in selfperp]}（偶权重）")
check("C4 它们恰是偶权重", all(pc(a) % 2 == 0 for a in selfperp), True)

# 直和分解 V = <a> ⊕ a^⊥ 成立几次
splits = 0
for a in range(1, 8):
    Ha = hyperplanes[a]
    if a not in Ha:            # a ∉ a^⊥ ⟹ <a> ∩ a^⊥ = 0 ⟹ 直和
        splits += 1
check("C4 V = <a> ⊕ a^⊥ 成立的方向数", splits, 4, "/7  ⟹ 3/7 翻不出正交轴")

# 对照：F_3 上同一个计数
splits3 = sum(1 for a in V33 if a != (0, 0, 0) and dot3(a, a) != 0)
tot3 = len([a for a in V33 if a != (0, 0, 0)])
print(f"  对照 F_3：{splits3}/{tot3} 个方向可分解 "
      f"({splits3/tot3:.3f} vs F_2 的 {splits/7:.3f})")

print()
print("=" * 76)
print("SUMMARY")
print("=" * 76)
npass = sum(1 for _, ok in results if ok)
for tag, ok in results:
    print(f"  {'PASS' if ok else 'FAIL':4}  {tag}")
print(f"\n  {npass}/{len(results)} PASS")
print("""
读数（跑后不改）
  A. 四级 = 占了几根轴（0/1/2/3）。「部分占」与「部分不占」的关系是**取补 k <-> n-k**，
     形式为完美配对 Λ^k × Λ^{n−k} → Λ^n（置换阵，非退化）⟹ Λ^k ≅ (Λ^{n−k})^*。
     归一化写法 x = k/n，对偶即 **x → 1−x**；不动点 x = 1/2 ⟺ n 偶。
     **n = 3 是奇数 ⟹ 自对偶层数 = 0 ⟹ 对偶必须交换两个不同的层**（Λ^1 ↔ Λ^2）。
     而交换它们的元素**不在 GL(3,2) 里**（前脚本：等变双射 0/5040）⟹ 类共轭，共轭元住群外
     = 外自同构。「n = 1−n」在 n=3 无解，这正是点与线不能合并的算术原因。
  B. 原点 = 全部 7 张超平面的**交**（= {0}），且在每一张里。
     ⟹ 它不住某一张界面，住**所有界面的交**；乘法侧它是 Λ^0 = 单位元。
  C. **char 2 的塌缩是可数的**：Q(x) = x·x 在 F_2 上**可加**（0/64 违例），
     ⟹ 本该是二次型的量塌成一个**线性泛函**，而那个泛函恰是 (1,1,1)（坐标和/宇称）。
     对照臂 F_3 上同一个 Q **不可加**（违例 > 0）⟹ 这是 char 2 特有，不是 F_q 通性。
     后果：7 个方向里 **3 个自正交**（偶权重），对它们 V = ⟨a⟩ ⊕ a^⊥ **不成立**
     ⟹ **3/7 的方向翻不出正交轴**。V 的直觉命中。
  未测：本脚本用的是标准点积这一个双线性型。换一个非退化型（或用二次型的极化）
     结论可能变 —— **「正交」是输入不是给定**，这一条没测。
""")
sys.exit(0 if npass == len(results) else 1)
