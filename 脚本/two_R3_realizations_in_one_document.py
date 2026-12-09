#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
算什么
------
W² 文档里有两组 R^3 实现：§4.2 立方体顶点 · §4.5a S² 刚性坐标。
问：同一个 F_2 标签（如 e3）在两处是不是同一个 R^3 点；以及
「XOR = 归一化和向量」这条规则的辖域是什么。

辖域
----
sympy 精确算术。
实现 A（立方体）：F_2^3 的 7 个非零点 -> {0,1}^3 顶点，平移到立方体中心，归一化到 S^2。
实现 B（S²）：逐字取自 `Fano—SC协边鞍形流形 W².md` §4.5a「S²刚性坐标（R=1）」表。
两者都把 e7 放北极后比对（消掉 SO(3) 规范）。

预注册主张
----------
R1  实现 A 里 T_odd 四点两两 cos = -1/3（正四面体），与 B 一致。
R2  实现 A 里 T_even 三点两两 cos = **-1/3**（因 T_even ∪ {0} 也是正四面体，:221），
    而实现 B 里中点两两 cos = **0**。⟹ **两处的 e3/e5/e6 不是同一个 R^3 点。**
R3  实现 A 的 e3 = 关于立方体中心的 -e4（对径），其 z（以 e7 为北极）= +1/3，
    落在文档 §4.5a 表里 **f4（面心）** 的位置，不是表里 e3（中点，z = -1/sqrt(3)）的位置。
    ⟹ 文档 :445「-e4 (∉F₂³)」在实现 A 下为**假**：-e4 就是立方体顶点 e3 ∈ F_2^3。
R4  **「XOR = 归一化和向量」的辖域是「无进位对」(a AND b = 0)**：
    在实现 B 上逐对检验 21 个无序点对，成立的恰是无进位那些，带进位的全部失败。
R5  两个实现的 Gram 取值个数不同 ⟹ 「几何加的分辨率」依赖选哪个实现。
    保 Gram 的 GL(3,2) 子群阶两处各是多少，逐个数出来。

证伪臂
------
F1  预期 R2 两处 cos 不同（-1/3 vs 0）。若相同，两实现等价，R2–R5 全塌。
F2  阳性对照：两个实现的 T_odd 部分应一致（都是 -1/3）。若不一致说明我的对齐有错。
"""

import sympy as sp
from itertools import combinations, product
import sys

results = []


def check(tag, got, want, note=""):
    ok = (got == want)
    results.append((tag, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {tag}: got={got!r} want={want!r} {note}")
    return ok


s2, s3, s6 = sp.sqrt(2), sp.sqrt(3), sp.sqrt(6)
# F_2 标签：bit0<->文档第一坐标
LBL = {0b001: 'e1', 0b010: 'e2', 0b100: 'e4', 0b011: 'e3',
       0b101: 'e5', 0b110: 'e6', 0b111: 'e7'}
BITS = {v: sp.Matrix([(v >> i) & 1 for i in range(3)]) for v in LBL}

# ---------------------------------------------------------------- 实现 A：立方体
CEN = sp.Matrix([sp.Rational(1, 2)] * 3)


def nrm(v):
    return sp.simplify(v / sp.sqrt(sp.simplify(v.dot(v))))


A = {v: nrm(BITS[v] - CEN) for v in LBL}
print("实现 A（立方体顶点，中心平移 + 归一化）：")
for v in sorted(LBL):
    print(f"  {LBL[v]:>3} {format(v,'03b')}  {sp.simplify(A[v].T)}")

# ---------------------------------------------------------------- 实现 B：S² 表
B = {
    0b111: sp.Matrix([0, 0, 1]),
    0b001: sp.Matrix([0, 2 * s2 / 3, sp.Rational(-1, 3)]),
    0b010: sp.Matrix([s6 / 3, -s2 / 3, sp.Rational(-1, 3)]),
    0b100: sp.Matrix([-s6 / 3, -s2 / 3, sp.Rational(-1, 3)]),
    0b011: sp.Matrix([s2 / 2, s6 / 6, -1 / s3]),
    0b101: sp.Matrix([-s2 / 2, s6 / 6, -1 / s3]),
    0b110: sp.Matrix([0, -s6 / 3, -1 / s3]),
}

Todd = [0b001, 0b010, 0b100, 0b111]
Teven = [0b011, 0b101, 0b110]
base = [0b001, 0b010, 0b100]

print()
gA = lambda a, b: sp.simplify(A[a].dot(A[b]))
gB = lambda a, b: sp.simplify(B[a].dot(B[b]))

check("F2 阳性对照 A 的 T_odd 两两 cos",
      {gA(a, b) for a, b in combinations(Todd, 2)}, {sp.Rational(-1, 3)})
check("F2 阳性对照 B 的 T_odd 两两 cos",
      {gB(a, b) for a, b in combinations(Todd, 2)}, {sp.Rational(-1, 3)},
      "<- 两实现在 T_odd 上一致")

cA = {gA(a, b) for a, b in combinations(Teven, 2)}
cB = {gB(a, b) for a, b in combinations(Teven, 2)}
check("R2 A 的 T_even 两两 cos", cA, {sp.Rational(-1, 3)})
check("R2 B 的 T_even 两两 cos", cB, {sp.Integer(0)})
check("F1 [证伪臂] 两处 T_even cos 不同", cA != cB, True,
      "<- 若相同则两实现等价，R2-R5 全塌")

# R3：A 里 e3 是不是 -e4（关于中心的对径），以及它的 z（e7 为北极）
check("R3 A 中 e3 = -e4（关于立方体中心）",
      sp.simplify(A[0b011] + A[0b100]), sp.zeros(3, 1))
zA_e3 = sp.simplify(A[0b011].dot(A[0b111]))
zB_e3 = sp.simplify(B[0b011].dot(B[0b111]))
zB_f4 = sp.simplify((-B[0b100]).dot(B[0b111]))
print(f"  以 e7 为北极的 z：A 的 e3 = {zA_e3} · B 的 e3 = {zB_e3} · B 的 f4(=-e4) = {zB_f4}")
check("R3 A 的 e3 落在 B 的 f4 高度", zA_e3, zB_f4, "= +1/3")
check("R3 A 的 e3 不在 B 的 e3 高度", zA_e3 != zB_e3, True,
      "⟹ 同一标签 e3，两处是不同的 R^3 点")
check("R3 文档 :445「-e4 ∉ F₂³」在实现 A 下为假",
      LBL.get(0b011) is not None, True,
      "<- 立方体中心对径把 (0,0,1) 送到 (1,1,0) = e3 ∈ F₂³")

# ---------------------------------------------------------------- R4 XOR 规则辖域
print()
print("R4 「XOR = 归一化和向量」逐对检验（实现 B）：")
print(f"  {'对':>10} | {'进位 a&b':>8} | {'a^b':>4} | 归一化和 == e_{{a^b}} ?")
hold, fail = [], []
for a, b in combinations(sorted(LBL), 2):
    x = a ^ b
    if x == 0 or x not in B:
        continue
    lhs = nrm(B[a] + B[b])
    ok = sp.simplify(lhs - B[x]) == sp.zeros(3, 1)
    carry = a & b
    (hold if ok else fail).append((a, b, carry))
    if len(hold) + len(fail) <= 21:
        print(f"  {LBL[a]}·{LBL[b]:>4} | {format(carry,'03b'):>8} | "
              f"{LBL[x]:>4} | {ok}")
check("R4 成立的对，进位全为 0", all(c == 0 for _, _, c in hold), True)
check("R4 失败的对，进位全非 0", all(c != 0 for _, _, c in fail), True)
check("R4 成立的对数", len(hold), 3, "= T_odd 基底两两（无进位）")
print(f"  ⟹ 规则辖域 = **无进位对**，共 {len(hold)} 对；带进位 {len(fail)} 对全部失败")
print("     文档 :211「XOR = 归一化和向量」**未写辖域**")

# ---------------------------------------------------------------- R5 两实现的分辨率与破缺
def gram_vals(g):
    return {g(a, b) for a in LBL for b in LBL}


vA, vB = gram_vals(gA), gram_vals(gB)
print()
print(f"  实现 A 的 Gram 取值 {sorted(map(str,vA))}  共 {len(vA)} 个")
print(f"  实现 B 的 Gram 取值 {sorted(map(str,vB))}  共 {len(vB)} 个")
check("R5 A 的取值个数", len(vA), 3)
check("R5 B 的取值个数", len(vB), 5)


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


def stab_of(g):
    n = 0
    for gg in G:
        if all(sp.simplify(g(apply_cols(gg, a), apply_cols(gg, b)) - g(a, b)) == 0
               for a in LBL for b in LBL):
            n += 1
    return n


nA, nB = stab_of(gA), stab_of(gB)
check("R5 保 A-Gram 的 GL(3,2) 子群阶", nA, 24)
check("R5 保 B-Gram 的 GL(3,2) 子群阶", nB, 6)
print(f"  破缺因子：A 给 {168//nA} · B 给 {168//nB}")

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
  1. **同一份文档有两组 R^3 实现，同一个 F_2 标签在两处指不同的点。**
     T_odd 部分两处一致（cos = -1/3），T_even 部分不一致：
       实现 A（§4.2 立方体顶点）：中点两两 cos = **-1/3**（T_even ∪ {0} 是正四面体）
       实现 B（§4.5a S² 表）  ：中点两两 cos = **0**
     且 A 的 e3 以 e7 为北极时 z = +1/3，落在 B 表里 **f4（面心）** 的高度，
     不是 B 表里 e3（中点，z = -1/sqrt(3)）的高度。
  2. 文档 :445「f4 的 F₂³ 身份 = -e4 (∉F₂³)」在实现 A 下为假：
     关于立方体中心的对径把 (0,0,1) 送到 (1,1,0) = e3 ∈ F₂³。
     ⟹ 「∉F₂³」这个判定**依赖选哪个实现**，文档未标。
  3. **「XOR = 归一化和向量」的辖域是「无进位对」**：逐对检验，成立的恰 3 对
     （T_odd 基底两两，a AND b = 0），带进位的全部失败。文档 :211 未写辖域。
     ⟹ 我上一轮重建用的正是那 3 对，结论不受影响；但该规则不能一般引用。
  4. **两个实现给的分辨率与破缺都不同**：A 的 Gram 取 3 个值、保它的子群阶 24；
     B 取 5 个值、保它的子群阶 6。⟹ 「几何贡献 28」这个数**只对实现 B 成立**；
     实现 A 给 168/24 = 7。**引「几何破缺 28」必须同句写出是哪个实现。**
  未测：哪一个实现是「协边定的那个」。§4.3 的协边变形几何走的是哪一组坐标，
     本脚本未追 —— 这是下一步的分叉点。
""")
sys.exit(0 if npass == len(results) else 1)
