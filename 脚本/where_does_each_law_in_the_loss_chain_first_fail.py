"""丧失链表（互洽（二）「逻辑定律随维度的丧失链」）每格的门槛：每条定律在哪个维数、哪个对象上第一次失效。
读数（每格预期先写；对照臂必须 FAIL）：
  [M3] 𝔽₂² 的子空间格（{0}、三条直线、全空间）不分配：L1 ∧ (L2 ∨ L3) = L1 ≠ (L1∧L2) ∨ (L1∧L3) = {0}   预期 True
  [M3·1] 𝔽₂¹ 的子空间格（{0}, 全空间）分配                                                       预期 True
  [HEY] 有限拓扑的开集格恒分配（随机 200 个有限拓扑，穷举三元组）                                      预期 True
  [XM] D¹ 的离散化读数：Sierpiński 空间 {a,b}，开集 {∅,{a},X}：U={a}，¬U=∅，U∨¬U≠X                 预期 True
  [SO2] SO(2) 两元可交换（数值，1e-12）                                                         预期 True
  [SO3] SO(3) 存在不交换的两元                                                                  预期 True
  [对照] 把 [M3] 的空间换成 𝔽₂¹（只有一条「直线」）⟹ 三条不同直线不存在，M₃ 判据应报 False          预期 False
有序性两格（ℝⁿ 在 n ≥ 2 无与拓扑相容的全序 · ℂ 非有序域）为文献值，本脚本不算。
运行：python where_does_each_law_in_the_loss_chain_first_fail.py
"""
import itertools
import math
import random

import numpy as np


def subspaces(n):
    vecs = list(itertools.product((0, 1), repeat=n))
    add = lambda a, b: tuple((x + y) % 2 for x, y in zip(a, b))
    subs = set()
    for k in range(len(vecs) + 1):
        for gens in itertools.combinations(vecs, min(k, n)):
            span = {tuple([0] * n)}
            for g in gens:
                span |= {add(s, g) for s in span}
            subs.add(frozenset(span))
    return sorted(subs, key=len)


def meet(a, b):
    return a & b


def join(a, b, subs):
    return min((s for s in subs if a <= s and b <= s), key=len)


def m3_fails(n):
    subs = subspaces(n)
    lines = [s for s in subs if len(s) == 2]
    if len(lines) < 3:
        return False
    L1, L2, L3 = lines[:3]
    lhs = meet(L1, join(L2, L3, subs))
    rhs = join(meet(L1, L2), meet(L1, L3), subs)
    return lhs != rhs


def distributive(n):
    subs = subspaces(n)
    return all(meet(a, join(b, c, subs)) == join(meet(a, b), meet(a, c), subs)
               for a, b, c in itertools.product(subs, repeat=3))


def random_topology(pts, rng):
    base = [frozenset(x for x in pts if rng.random() < 0.5) for _ in range(4)]
    opens = {frozenset(), frozenset(pts)} | set(base)
    changed = True
    while changed:
        changed = False
        for a, b in itertools.product(list(opens), repeat=2):
            for c in (a | b, a & b):
                if c not in opens:
                    opens.add(c)
                    changed = True
    return opens


def heyting_distributive(trials=200):
    rng = random.Random(668)
    for _ in range(trials):
        pts = list(range(rng.randint(2, 4)))
        T = random_topology(pts, rng)
        for a, b, c in itertools.product(T, repeat=3):
            if a & (b | c) != (a & b) | (a & c):
                return False
    return True


def rot2(t):
    return np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])


def rotx(t):
    return np.array([[1, 0, 0], [0, math.cos(t), -math.sin(t)], [0, math.sin(t), math.cos(t)]])


def rotz(t):
    return np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])


checks = [
    ("M3", m3_fails(2), True),
    ("M3·1", distributive(1), True),
    ("HEY", heyting_distributive(), True),
    ("XM", (lambda X, U, negU: (U | negU) != X)(frozenset("ab"), frozenset("a"), frozenset()), True),
    ("SO2", np.allclose(rot2(0.3) @ rot2(1.1), rot2(1.1) @ rot2(0.3), atol=1e-12), True),
    ("SO3", not np.allclose(rotx(0.3) @ rotz(1.1), rotz(1.1) @ rotx(0.3), atol=1e-12), True),
    ("对照", m3_fails(1), False),
]
for name, got, want in checks:
    print(("PASS" if got == want else "FAIL"), name, "got", got, "want", want)
print("ALL PASS" if all(g == w for _, g, w in checks) else "SOME FAIL")
