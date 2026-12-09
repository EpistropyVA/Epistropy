# -*- coding: utf-8 -*-
"""
i_几何 = i_代数：立方体等距的仿射身份与 4 阶元的提升类型。

臂 A（本脚本，独立）：把立方体等距取作 **Q_3 图自同构**——对全部 8! = 40320 个顶点
置换暴力筛「保 Hamming 距离 1」。该定义完全不提仿射、不提平移，故仿射性是**测出来的**，
不是参数化塞进去的。

臂 B（在册，独立）：带符号单项自同构群 1 -> (Z/2)^3 -> G -> GL(3,2) -> 1（|G| = 1344）
中「21 个对合各有 8 个提升：4 个 2 阶、4 个 4 阶」（住 同名登记 §3 表）。

本脚本只报读数，不下同构判定。
"""
import sys
from itertools import permutations
sys.stdout.reconfigure(encoding='utf-8')

V = list(range(8))
def wt(x): return bin(x).count("1")

EDGES = {frozenset((a, b)) for a in V for b in V if wt(a ^ b) == 1}

# ---------- 臂 A：Q_3 的图自同构，暴力 ----------
autos = []
for p in permutations(V):
    if all(wt(p[a] ^ p[b]) == 1 for a, b in [tuple(e) for e in EDGES]):
        autos.append(p)
print(f"[臂A] Q_3 图自同构个数（8! 全筛）= {len(autos)}")

# ---------- 仿射性：是测出来的 ----------
def as_affine(p):
    """若 p 是 F_2-仿射，返回 (A, t)，A 为 3x3 列表示（作用在基 1,2,4 上的像）；否则 None"""
    t = p[0]
    img = [p[1] ^ t, p[2] ^ t, p[4] ^ t]          # 线性部分在基上的像
    def lin(v):
        r = 0
        for k, e in enumerate((1, 2, 4)):
            if v & e: r ^= img[k]
        return r
    if all(p[v] == (lin(v) ^ t) for v in V):
        return tuple(img), t
    return None

aff = [as_affine(p) for p in autos]
n_aff = sum(a is not None for a in aff)
print(f"[臂A] 其中 F_2-仿射的个数 = {n_aff}；非仿射例外 = {len(autos) - n_aff}")

# 线性部分的秩/可逆性 & 是否穷尽 S_3
lins = {a[0] for a in aff}
print(f"[臂A] 不同线性部分个数 = {len(lins)}（应为 6 = |S_3|，即坐标置换）")
print(f"[臂A] 不同平移个数 = {len({a[1] for a in aff})}（应为 8 = |F_2^3|）")

# ---------- 阶谱 ----------
def compose(p, q):  return tuple(p[q[v]] for v in V)
def order(p):
    o, cur = 1, p
    ident = tuple(V)
    while cur != ident:
        cur = compose(p, cur); o += 1
    return o

from collections import Counter
spec = Counter(order(p) for p in autos)
print(f"[臂A] 阶谱 = {dict(sorted(spec.items()))}；总计 {sum(spec.values())}")

# ---------- 12 个 4 阶元的解剖 ----------
def lin_order(img):
    """线性部分的阶"""
    def apply(img, v):
        r = 0
        for k, e in enumerate((1, 2, 4)):
            if v & e: r ^= img[k]
        return r
    cur, o = img, 1
    while cur != (1, 2, 4):
        cur = tuple(apply(img, x) for x in cur); o += 1
    return o
def apply_lin(img, v):
    r = 0
    for k, e in enumerate((1, 2, 4)):
        if v & e: r ^= img[k]
    return r
def fix_space(img):
    return {v for v in V if apply_lin(img, v) == v}

four = [(p, as_affine(p)) for p in autos if order(p) == 4]
print(f"\n[臂A] 4 阶等距个数 = {len(four)}")

bad_lin = bad_t = 0
squares = Counter()
for p, (img, t) in four:
    if lin_order(img) != 2: bad_lin += 1
    if t in fix_space(img):  bad_t += 1
    sq = compose(p, p)
    a2 = as_affine(sq)
    squares[(a2[0] == (1, 2, 4), wt(a2[1]))] += 1

print(f"[臂A]   线性部分阶 != 2 的例外 = {bad_lin}")
print(f"[臂A]   平移落在 Fix(线性部分) 内的例外 = {bad_t}")
print(f"[臂A]   i^2 的形态 (线性部分=id?, 平移的 Hamming 重量) 分布 = {dict(squares)}")
print(f"[读数]  Hamming 重量 2 = 面对角；重量 3 = 体对角；重量 1 = 棱")

# ---------- 保原点的等距里有没有 4 阶 ----------
stab0 = [p for p in autos if p[0] == 0]
print(f"\n[臂A] 保顶点 0 的等距个数 = {len(stab0)}，阶谱 = {dict(sorted(Counter(order(p) for p in stab0).items()))}")
print(f"[读数] 保原点子群阶 {len(stab0)}，无 4 阶元 ⟹ 几何 i 必须挪动原点")

# ---------- 与 AGL(3,2) 的关系（只报指标，不判同构） ----------
print(f"\n[臂A] |AGL(3,2)| = 8 * 168 = 1344；48 整除 1344，指标 = {1344 // len(autos)}")
print(f"[辖域] 本脚本全部在 F_2^3 / Q_3 上穷举，q = 2。不涉及带符号单项群 G 的构造，")
print(f"       故「G 与 AGL(3,2) 是否同构」本脚本判不了，登记不焊。")

# ---------- 附录：O_h 在 AGL(3,2) 中的指标 28 是不是标架 28 ----------
print("\n" + "=" * 60)
print("[附录] 指标 28 的身份：是标架 28，还是又一个撞脸？")

# O_h 的保原点部分
lin_of_stab0 = {as_affine(p)[0] for p in autos if p[0] == 0}
# 标架 {e1,e2,e4} = {1,2,4} 在 GL(3,2) 中的稳定子（穷举全部 168 个可逆线性映射）
from itertools import product as iproduct
GL = []
for img in iproduct(V, repeat=3):
    if 0 in img: continue
    seen = {apply_lin(img, v) for v in V}
    if len(seen) == 8: GL.append(img)
print(f"[附录] |GL(3,2)| 穷举 = {len(GL)}")

FRAME = frozenset({1, 2, 4})
stab_frame = {img for img in GL if frozenset(apply_lin(img, v) for v in FRAME) == FRAME}
print(f"[附录] Stab_GL(标架{{e1,e2,e4}}) 的阶 = {len(stab_frame)}")
print(f"[附录] O_h 的保原点线性部分 == Stab_GL(该标架)? {lin_of_stab0 == stab_frame}")

# 陪集对应：g*O_h  <->  g 的线性部分作用在标架上的像
FRAMES3 = [frozenset(t) for t in __import__("itertools").combinations(V[1:], 3)
           if t[0] ^ t[1] ^ t[2] != 0]
orbit = {frozenset(apply_lin(img, v) for v in FRAME) for img in GL}
print(f"[附录] GL(3,2) 在标架 {{e1,e2,e4}} 上的轨道大小 = {len(orbit)}（全部标架数 = {len(FRAMES3)}）")
print(f"[附录] 轨道 == 全部标架? {orbit == set(FRAMES3)}")
print(f"[读数] T <= O_h ⟹ AGL/O_h 的陪集与 GL/Stab(标架) 的陪集一一对应，")
print(f"       而后者的商就是标架集 ⟹ 指标 28 = 标架 28，非撞脸。")
print(f"⚠ 辖域：这一句是群论恒等式（O_h = T ⋊ S_3 且 S_3 = Stab(标架)），")
print(f"       **不**断言 AGL(3,2)-集与 §10 那三个 GL(3,2)-集同构——群不同，登记不焊。")
