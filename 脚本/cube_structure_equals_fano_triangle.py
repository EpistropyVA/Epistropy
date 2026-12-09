# -*- coding: utf-8 -*-
"""
正体与正面选的是不是同一件事？

问：立方体在 F_2^3 上「等于一个标架」。Fano 侧有没有同一性质？

臂 A（几何/仿射侧，本脚本独立枚举）：
  把「立方体结构」定义为 8 个点上的一个 Q_3 图结构（不提基、不提标架）。
  全部 Q_3 结构 = 8!/|Aut(Q_3)|。问其中与加法相容（全部平移都是图自同构）的有几个。

臂 B（射影/线性侧）：
  Fano 的标架 = 三角形 = 三个不共线点，稳定子 S_3。

两臂的定义互不引用：臂 A 只说「图」与「平移」，臂 B 只说「共线」。
"""
import sys
from itertools import permutations, combinations, product as iproduct
sys.stdout.reconfigure(encoding='utf-8')

V8 = list(range(8))                       # F_2^3 全部 8 点（含 0）
V7 = list(range(1, 8))                    # 7 个非零点 = Fano 点
def wt(x): return bin(x).count("1")

# ---------- 臂 A ----------
E0 = frozenset(frozenset((a, b)) for a in V8 for b in V8 if wt(a ^ b) == 1)
assert len(E0) == 12

allQ3 = set()
for p in permutations(V8):
    allQ3.add(frozenset(frozenset((p[a], p[b])) for e in E0 for a, b in [tuple(e)]))
print(f"[臂A] 8 个点上全部 Q_3 图结构 = {len(allQ3)}   （闭式 8!/48 = {40320 // 48}）")

def translation_compatible(E):
    for t in V8:
        if frozenset(frozenset((a ^ t, b ^ t)) for e in E for a, b in [tuple(e)]) != E:
            return False
    return True

compat = {E for E in allQ3 if translation_compatible(E)}
print(f"[臂A] 其中与加法相容（全部 8 个平移都是图自同构）的 = {len(compat)}")

# 标架 -> 立方体结构
FRAMES = [frozenset(t) for t in combinations(V7, 3) if t[0] ^ t[1] ^ t[2] != 0]
def cube_of(frame):
    return frozenset(frozenset((v, v ^ b)) for v in V8 for b in frame)
img = {cube_of(f) for f in FRAMES}
print(f"[臂A] 标架数 = {len(FRAMES)}；标架 ↦ 立方体结构 的像的大小 = {len(img)}（单射？{len(img) == len(FRAMES)}）")
print(f"[臂A] 该像 == 与加法相容的全体？ {img == compat}")

# ---------- GL 等变性 ----------
def apply_lin(M, v):
    r = 0
    for k, e in enumerate((1, 2, 4)):
        if v & e: r ^= M[k]
    return r
GL = [M for M in iproduct(V7, repeat=3) if len({apply_lin(M, v) for v in V8}) == 8]
print(f"\n[对账] |GL(3,2)| = {len(GL)}")

viol = 0
for M in GL:
    for f in FRAMES:
        gf = frozenset(apply_lin(M, x) for x in f)
        gE = frozenset(frozenset((apply_lin(M, a), apply_lin(M, b)))
                       for e in cube_of(f) for a, b in [tuple(e)])
        if cube_of(gf) != gE:
            viol += 1
print(f"[对账] 「标架 ↦ 立方体结构」的 GL-等变违例 = {viol} / {len(GL) * len(FRAMES)}")

# ---------- 平移在立方体结构上的作用 ----------
moved = 0
for E in compat:
    for t in V8:
        if frozenset(frozenset((a ^ t, b ^ t)) for e in E for a, b in [tuple(e)]) != E:
            moved += 1
print(f"[对账] 平移把某个立方体结构搬到别处的次数 = {moved} / {len(compat) * 8}")
print(f"[读数] ⟹ 平移在「立方体结构」这个集合上作用平凡 ⟹ AGL 的作用穿过 GL")

# ---------- 臂 B：Fano 侧 ----------
LINES = {frozenset({a, b, a ^ b}) for a, b in combinations(V7, 2)}
TRI = [frozenset(t) for t in combinations(V7, 3) if frozenset(t) not in LINES]
print(f"\n[臂B] Fano 的线数 = {len(LINES)}；三个点的组合 C(7,3) = {len(list(combinations(V7,3)))}")
print(f"[臂B] 不共线的三点组（三角形）= {len(TRI)}   （= C(7,3) − 线数 = 35 − 7）")
print(f"[臂B] 三角形集合 == 标架集合？ {set(TRI) == set(FRAMES)}")

stab = [M for M in GL if frozenset(apply_lin(M, x) for x in FRAMES[0]) == FRAMES[0]]
print(f"[臂B] Stab_GL(一个三角形) 的阶 = {len(stab)}；指标 = {len(GL) // len(stab)}")

# ---------- 对比：Fano 侧有没有「与加法相容」这一层 ----------
allFano = set()
for p in permutations(V7):
    q = {v: p[i] for i, v in enumerate(V7)}
    allFano.add(frozenset(frozenset(q[x] for x in L) for L in LINES))
print(f"\n[对比] 7 个点上全部 Fano 平面结构 = {len(allFano)}   （闭式 7!/168 = {5040 // 168}）")
add_compat = {F for F in allFano if F == LINES}
print(f"[对比] 其中与加法相容（线 = {{a,b,a+b}}）的 = {len(add_compat)}")
print(f"[读数] ⟹ 射影侧「与加法相容」只剩 1 个，不是 28。")
print(f"       28 在射影侧不是『结构数』，是『三角形数』。两侧的 28 出现在不同的问句上。")
