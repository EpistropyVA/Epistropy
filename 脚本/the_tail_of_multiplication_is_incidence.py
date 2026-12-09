#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
算什么
------
「只看头不看尾，不完全的乘法」。
头 = Λ^1 × Λ^1 -> Λ^2（两点定一线，1D∩2D）。
尾 = Λ^1 × Λ^2 -> Λ^3（2D∩3D）—— 前几个脚本只验了它是完美配对，没问它是什么。

辖域
----
V = F_2^3，G = GL(3,2) 全 168 元穷举。外代数 Λ(V)。对照臂在 F_3^3 上做配对完美性。
不涉及同调、不涉及点积、不涉及标架 —— 本脚本刻意不使用任何双线性型。

预注册主张
----------
T1  尾部乘法就是**关联**：对全部 7x7 = 49 对 (p, ω)，
      p ∧ ω = 0  <=>  p ∈ line(ω)
    逐对核对，违例 0。
T2  零集大小 = 21（关联对 = 旗）· 非零集 = 28（非关联 = 反旗）。
T3  **该配对典范**：不用标架、不用点积。可数形式 —— 零集在 G 下不变，
    违例 0 /(168 x 49)。⟹ char 2 的点积病碰不到它。
T4  28 作为 G-集：传递，轨道 [28]，稳定子阶 6。
T5  **头在模层死、尾在模层活**（本脚本的证伪臂在这里）：
      dim Hom_G(Λ^2 V, V)  预期 **0**  （对上 `维度树:415` / `同名登记 §25.6`）
      dim Hom_G(Λ^2 V, V*) 预期 **1**  （二者同构，Schur）
    若第一个非 0，「集合层活、模层死」那句要改。
T6  对照臂：Λ^1 x Λ^2 -> Λ^3 的完美性与特征无关 —— 在 F_3^3 上重做，仍完美。
    ⟹ 尾部不是 char 2 现象。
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


# ---------------------------------------------------------------- 线性映射：用「基向量的像」表示
def apply_cols(cols, v):
    r = 0
    for i in range(3):
        if v >> i & 1:
            r ^= cols[i]
    return r


def is_invertible(cols):
    piv = []
    for v in cols:
        for p in piv:
            v = min(v, v ^ p)
        if v:
            piv.append(v)
            piv.sort(reverse=True)
    return len(piv) == 3


G = [c for c in product(range(8), repeat=3) if is_invertible(c)]
check("setup |GL(3,2)|", len(G), 168)

# ---------------------------------------------------------------- Λ^2：基 (e1e2, e1e3, e2e3) -> bit 0,1,2
PAIRS = [(0, 1), (0, 2), (1, 2)]
PIDX = {frozenset(p): i for i, p in enumerate(PAIRS)}


def wedge2(u, v):
    """两个 Λ^1 元素(int) 的外积 -> Λ^2 元素(int over PAIRS)。char 2。"""
    r = 0
    for a in range(3):
        if not (u >> a & 1):
            continue
        for b in range(3):
            if not (v >> b & 1) or a == b:
                continue
            r ^= 1 << PIDX[frozenset((a, b))]
    return r


def lam2_action(g, w):
    """g 作用在 Λ^2 元素 w 上。"""
    r = 0
    for i, (a, b) in enumerate(PAIRS):
        if w >> i & 1:
            r ^= wedge2(g[a], g[b])
    return r


def wedge3(p, w):
    """Λ^1 x Λ^2 -> Λ^3（一维，返回 0 或 1）。char 2。"""
    tot = 0
    for i, (a, b) in enumerate(PAIRS):
        if not (w >> i & 1):
            continue
        c = ({0, 1, 2} - {a, b}).pop()
        if p >> c & 1:
            tot ^= 1
    return tot


L1 = list(range(1, 8))
L2 = list(range(1, 8))
check("Λ^2 非零元个数", len(L2), 7)

# ---------------------------------------------------------------- T1/T2 尾部 = 关联
# line(ω) := {p : p ∧ ω = 0} —— 用配对**自己**定义线，不借点积
line_of = {w: frozenset(p for p in L1 if wedge3(p, w) == 0) for w in L2}
sizes = sorted({len(L) for L in line_of.values()})
check("T1 每个 ω 的零集大小恒为 3（＝一条线）", sizes, [3])

# 独立对照：Fano 线 = {a,b,a^b}
fano = {frozenset((a, b, a ^ b)) for a, b in combinations(L1, 2) if len({a, b, a ^ b}) == 3}
check("T1 零集族 == Fano 线族", set(line_of.values()) == fano, True,
      "<- 两条独立路径：外积零集 vs XOR 三元组")
check("T1 ω ↦ line(ω) 是双射", len(set(line_of.values())), 7)

incident = [(p, w) for p in L1 for w in L2 if wedge3(p, w) == 0]
nonincident = [(p, w) for p in L1 for w in L2 if wedge3(p, w) == 1]
check("T2 关联对（积为 0）", len(incident), 21, "= 旗 = |G/B|")
check("T2 非关联对（积为顶类）", len(nonincident), 28, "= 反旗")
check("T2 合计", len(incident) + len(nonincident), 49)

# ---------------------------------------------------------------- T3 典范性
viol = 0
tot = 0
for g in G:
    for p in L1:
        for w in L2:
            tot += 1
            if wedge3(p, w) != wedge3(apply_cols(g, p), lam2_action(g, w)):
                viol += 1
check("T3 配对 G-不变（违例）", viol, 0, f"/{tot}")
print("  ⟹ 全程未用点积、未用标架 ⟹ char 2 的对称型塌缩碰不到这一格")

# ---------------------------------------------------------------- T4 28 的 G-集结构
def act_pair(g, pw):
    p, w = pw
    return (apply_cols(g, p), lam2_action(g, w))


def orbits(dom, act):
    seen, orbs = set(), []
    for x in dom:
        if x in seen:
            continue
        o = {act(g, x) for g in G}
        orbs.append(len(o))
        seen |= o
    return sorted(orbs, reverse=True)


check("T4 反旗 28 的轨道", orbits(nonincident, act_pair), [28], "<- 传递")
x0 = nonincident[0]
stab = sum(1 for g in G if act_pair(g, x0) == x0)
check("T4 反旗点稳定子阶", stab, 6, "= 168/28")
check("T4 旗 21 的轨道", orbits(incident, act_pair), [21], "<- 也传递")

# ---------------------------------------------------------------- T5 头在模层死
def hom_G(rho_src, rho_tgt):
    """枚举 3x3 F_2 矩阵(以基像 cols 表示)，数 G-等变者。含零映射。"""
    n = 0
    for M in product(range(8), repeat=3):
        ok = True
        for g in G:
            for i in range(3):
                # M(rho_src(g) e_i) vs rho_tgt(g) M(e_i)
                lhs = apply_cols(M, rho_src(g, 1 << i))
                rhs = rho_tgt(g, M[i])
                if lhs != rhs:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            n += 1
    return n


rho_L2 = lam2_action
rho_V = lambda g, v: apply_cols(g, v)

def inv(g):
    for h in G:
        if all(apply_cols(h, apply_cols(g, 1 << i)) == (1 << i) for i in range(3)):
            return h
    raise RuntimeError


INV = {g: inv(g) for g in G}

def rho_Vstar(g, a):
    """对偶作用：(g·a)(v) = a(g^{-1}v)。a 为系数向量，配对 = 位与的宇称。"""
    h = INV[g]
    r = 0
    for i in range(3):
        if pc(a & apply_cols(h, 1 << i)) % 2:
            r |= (1 << i)
    return r

n_hom_V = hom_G(rho_L2, rho_V)
n_hom_Vs = hom_G(rho_L2, rho_Vstar)
# |Hom| = 2^dim（F_2 上），故 dim = log2
import math
check("T5 [证伪臂] Hom_G(Λ²V, V) 元素个数", n_hom_V, 1,
      "<- 只有零映射 ⟹ dim 0，头在模层死")
check("T5 Hom_G(Λ²V, V*) 元素个数", n_hom_Vs, 2,
      "<- 零 + 一个同构 ⟹ dim 1，Λ²V ≅ V*")

# ---------------------------------------------------------------- T6 对照臂 F_3
def wedge3_F3(p, w):
    """F_3 上 Λ^1 x Λ^2 -> Λ^3，带符号。"""
    tot = 0
    for i, (a, b) in enumerate(PAIRS):
        if w[i] == 0:
            continue
        c = ({0, 1, 2} - {a, b}).pop()
        sgn = 1 if (a, b, c) in [(0, 1, 2), (1, 2, 0), (2, 0, 1)] else -1
        tot = (tot + sgn * w[i] * p[c]) % 3
    return tot

V3_1 = [v for v in product(range(3), repeat=3) if any(v)]
V3_2 = [w for w in product(range(3), repeat=3) if any(w)]
# 完美性：对每个非零 w，映射 p ↦ p∧w 是满射到 F_3（即非退化）
perfect3 = all(len({wedge3_F3(p, w) for p in V3_1}) == 3 for w in V3_2)
check("T6 对照臂 F_3：配对非退化", perfect3, True, "<- 尾部与特征无关")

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
  1. **乘法的尾巴就是关联。** Λ^1 × Λ^2 → Λ^3 的零集恰是 Fano 线族
     （与 XOR 三元组独立对上），49 对劈成 **21 关联（旗） + 28 非关联（反旗）**。
     两个数都是框架主干上的数，此前从未由外积产生。
  2. **这一格典范**：全程不用点积、不用标架，G-不变违例 0/8232。
     ⟹ Turn 12 那个 char 2 的病（对称型 Q 塌成线性泛函、3/7 无正交补）**碰不到尾部**。
     对照臂 F_3 上配对同样非退化 ⟹ 尾部与特征无关。
     ⟹ **char 2 不是乘法的问题，是正交的问题。**
  3. **头死尾活，实测**：Hom_G(Λ²V, V) 只有零映射（dim 0，对上 `维度树:415`
     「模层死」），而 Hom_G(Λ²V, V*) 有两个元素（dim 1，Λ²V ≅ V*）。
     ⟹ 「两点定一线」在模层死，是因为它把结果写回了 V；写到 V* 就活。
     **死的不是乘法，是落点选错了对偶侧。**
  4. 21 与 28 在此都传递，反旗稳定子阶 6 = 168/28。
  未测：本脚本只做 Λ 这一种乘法；循环轴 (b,B) 与 AW/EZ 幺半缝仍未碰。
     「乘法在 2D∩3D」与框架的 2D→3D 协边界面（S²+4等分，`W³:138`）**是不是同一个界面**，
     本脚本未对照 —— 那需要几何侧，这里只有代数侧。
""")
sys.exit(0 if npass == len(results) else 1)
