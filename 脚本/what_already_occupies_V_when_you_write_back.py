#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
算什么
------
「把结果写回 V，发现已被占用了。被什么占用？是不是自己产出又写回自己？」
在 Sym^2(V) 里找那个占位者。

辖域
----
V = F_2^3，G = GL(3,2) 全 168 元穷举。Sym^2 V（dim 6）与 Λ^2 V（dim 3）。
char 2。纯模论，不用点积、不用标架。

预注册主张
----------
S1  char 2 下平方映射 sq: V -> Sym^2 V, x |-> x^2 是**可加的**（Frobenius）
    ——(x+y)^2 = x^2 + y^2，全 64 对零违例。⟹「自己乘自己」在 char 2 是线性动作。
S2  sq 是 G-等变的单射，像 F := span{x_1^2, x_2^2, x_3^2} 是 3 维 G-子模，且 **F ≅ V**。
    ⟹ **占用 V 那个位置的，正是 V 自己的平方像 —— 自己产出写回自己。**
S3  商 Sym^2 V / F ≅ Λ^2 V ≅ V^*（维数 3；用前脚本已证的 Λ^2V ≅ V^*）。
S4  **扩张不裂**：Sym^2 V 的 G-子模只有 0 ⊂ F ⊂ Sym^2 V 三个，
    特别地**没有与 F 互补的 3 维子模** ⟹ 不可分解。
    ⟹ V 与 V^* 在 Sym^2 里被粘死，分不开。
S5  对照臂：同一构造在 F_3 上，sq **不可加**（违例 > 0），Sym^2 与 Λ^2 直和分解
    ⟹ S1–S4 是 char 2 特有。

证伪臂
------
F1  预期 S4 里 3 维 G-子模个数恰为 **1**（只有 F）。若 >= 2，扩张可能裂，S4 塌。
F2  阳性对照：Sym^2 V 的 G-子模总数应 >= 3（0、F、全空间）。若 < 3 说明枚举器坏。
"""

from itertools import product, combinations
import sys

results = []


def check(tag, got, want, note=""):
    ok = (got == want)
    results.append((tag, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {tag}: got={got!r} want={want!r} {note}")
    return ok


def apply_cols(cols, v):
    r = 0
    for i in range(3):
        if v >> i & 1:
            r ^= cols[i]
    return r


def is_inv(cols):
    piv = []
    for v in cols:
        for p in piv:
            v = min(v, v ^ p)
        if v:
            piv.append(v); piv.sort(reverse=True)
    return len(piv) == 3


G = [c for c in product(range(8), repeat=3) if is_inv(c)]
check("setup |GL(3,2)|", len(G), 168)

# ---------------------------------------------------------------- Sym^2 基
# 0:x0^2  1:x1^2  2:x2^2  3:x0x1  4:x0x2  5:x1x2
SQ = {0: 0, 1: 1, 2: 2}
CROSS = {frozenset((0, 1)): 3, frozenset((0, 2)): 4, frozenset((1, 2)): 5}


def sym2_of_product(u, v):
    """u,v ∈ V(int) 的对称积，返回 Sym^2 元素(int over 6 基)。char 2。"""
    r = 0
    for a in range(3):
        if not (u >> a & 1):
            continue
        for b in range(3):
            if not (v >> b & 1):
                continue
            if a == b:
                r ^= 1 << SQ[a]
            else:
                r ^= 1 << CROSS[frozenset((a, b))]
    return r
# 注：a≠b 时 x_a x_b 与 x_b x_a 各贡献一次 ⟹ 系数 2 ≡ 0；
# 需分别处理：下面 sym2_mul 显式按 (a<b) 收集系数 c_ai c_bj + c_bi c_aj。


def sym2_mul(u, v):
    """正确的对称积：coeff(x_a^2) = u_a v_a ; coeff(x_a x_b) = u_a v_b + u_b v_a (a<b)。"""
    r = 0
    for a in range(3):
        if (u >> a & 1) and (v >> a & 1):
            r ^= 1 << SQ[a]
    for a, b in combinations(range(3), 2):
        c = ((u >> a & 1) * (v >> b & 1) + (u >> b & 1) * (v >> a & 1)) % 2
        if c:
            r ^= 1 << CROSS[frozenset((a, b))]
    return r


def sq(x):
    return sym2_mul(x, x)


# ---------------------------------------------------------------- S1 Frobenius 可加
viol = sum(1 for x in range(8) for y in range(8) if sq(x ^ y) != (sq(x) ^ sq(y)))
check("S1 sq 可加（Frobenius）违例", viol, 0, "/64")
print(f"  sq 的像: {[format(sq(x),'06b') for x in range(1,8)]}")

# ---------------------------------------------------------------- G 在 Sym^2 上的作用
def sym2_action(g, w):
    r = 0
    for a in range(3):
        if w >> SQ[a] & 1:
            r ^= sym2_mul(g[a], g[a])
    for (a, b), idx in [((0, 1), 3), ((0, 2), 4), ((1, 2), 5)]:
        if w >> idx & 1:
            r ^= sym2_mul(g[a], g[b])
    return r


# S2 sq 等变 + 像是 3 维子模 + ≅ V
eq = all(sq(apply_cols(g, x)) == sym2_action(g, sq(x)) for g in G for x in range(8))
check("S2 sq 是 G-等变的", eq, True)

F = {0}
for x in range(8):
    F |= {f ^ sq(x) for f in F}
F = set()
gens = [sq(1), sq(2), sq(4)]
F = {0}
for gn in gens:
    F |= {f ^ gn for f in F}
check("S2 |F| = 2^3", len(F), 8, "⟹ dim F = 3")
check("S2 F 是 G-子模", all(sym2_action(g, f) in F for g in G for f in F), True)
# F ≅ V：sq 是双射 V -> F 且等变
check("S2 sq: V -> F 是双射", len({sq(x) for x in range(8)}), 8, "⟹ F ≅ V")

# ---------------------------------------------------------------- S3 商 ≅ Λ^2
# 商基 = 三个交叉项的像；商上的作用 = Λ^2 作用（丢掉平方项）
def quot(w):
    return w >> 3          # 只保留 bits 3,4,5


def quot_action(g, q):
    """先提升、作用、再投影 —— 与 Λ^2 的作用比对。"""
    w = q << 3
    return quot(sym2_action(g, w))


PAIRS = [(0, 1), (0, 2), (1, 2)]
PIDX = {frozenset(p): i for i, p in enumerate(PAIRS)}


def wedge2(u, v):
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
    r = 0
    for i, (a, b) in enumerate(PAIRS):
        if w >> i & 1:
            r ^= wedge2(g[a], g[b])
    return r


same = all(quot_action(g, q) == lam2_action(g, q) for g in G for q in range(8))
check("S3 商的作用 == Λ^2 的作用", same, True, "⟹ Sym²V/F ≅ Λ²V ≅ V*")

# ---------------------------------------------------------------- S4 子模格
def submodule_generated(v):
    S = {0}
    frontier = {v}
    while frontier:
        S |= {s ^ f for s in S for f in frontier}
        new = {sym2_action(g, s) for g in G for s in S} - S
        frontier = new
        if new:
            S |= {s ^ n for s in set(S) for n in new}
    # 闭包
    changed = True
    while changed:
        changed = False
        add = {sym2_action(g, s) for g in G for s in S} | {a ^ b for a in S for b in S}
        if not add <= S:
            S |= add
            changed = True
    return frozenset(S)


subs = {frozenset({0})}
for v in range(64):
    subs.add(submodule_generated(v))
# 闭合于和
changed = True
while changed:
    changed = False
    for A, B in list(combinations(subs, 2)):
        C = frozenset({a ^ b for a in A for b in B})
        if C not in subs:
            subs.add(C); changed = True

dims = sorted(len(S).bit_length() - 1 for S in subs)
check("F2 阳性对照：G-子模总数 >= 3", len(subs) >= 3, True, f"实得 {len(subs)}，维数谱 {dims}")
three_dim = [S for S in subs if len(S) == 8]
check("F1 [证伪臂] 3 维 G-子模个数", len(three_dim), 1, "<- 只有 F ⟹ 无补 ⟹ 不裂")
check("S4 那个 3 维子模就是 F", set(three_dim[0]) == F, True)
check("S4 子模格 = {0, F, 全}", sorted(dims), [0, 3, 6], "⟹ 不可分解")

# ---------------------------------------------------------------- S5 对照臂 F_3
def sq3(x):
    return tuple((a * a) % 3 for a in x)


def add3(x, y):
    return tuple((a + b) % 3 for a, b in zip(x, y))


V33 = list(product(range(3), repeat=3))
viol3 = sum(1 for x in V33 for y in V33 if sq3(add3(x, y)) != add3(sq3(x), sq3(y)))
check("S5 对照臂 F_3：sq 可加吗（违例应 > 0）", viol3 > 0, True,
      f"违例 {viol3}/{len(V33)**2} ⟹ Frobenius 线性是 char 2 特有")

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
  1. **占用者已具名：V 自己的平方像。** char 2 下 sq: x ↦ x² 可加（0/64 违例）
     ⟹「自己乘自己」是一个线性动作（Frobenius）；它 G-等变、单射，
     像 F ⊂ Sym²V 是 3 维 G-子模且 **F ≅ V**。
     ⟹ V 的问句「是不是自己产出又写回到自己了」——**是**，逐条可数。
  2. 商 Sym²V / F 的作用与 Λ²V 逐元素相同 ⟹ Sym²V 是 V 与 V* 之间的一个扩张：
       0 → V(平方像) → Sym²V → Λ²V ≅ V* → 0
  3. **扩张不裂**：Sym²V 的 G-子模格恰为 {0, F, 全}（维数谱 [0,3,6]），
     3 维子模**只有 F 一个** ⟹ 没有互补子模 ⟹ 不可分解。
     ⟹ **V 与 V* 在 Sym² 里粘死，分不开。** 这就是「写回 V 时位置已被占」的机制：
     不是没地方，是那个 3 维位置**唯一**且已被 Frobenius 像占住。
  4. 对照臂 F_3：sq 不可加 ⟹ 1–3 全是 char 2 特有。
  未测：本扩张与 `⟦锚:1344不裂⟧` 的那个不裂扩张**只是同形**，两者的群与被扩张对象都不同，
     未造映射，**不焊**。
""")
sys.exit(0 if npass == len(results) else 1)
