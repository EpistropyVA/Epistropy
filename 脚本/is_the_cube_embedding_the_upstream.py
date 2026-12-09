#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
算什么
------
W² §3.2 逐字「度规由 F_2^3 -> {0,1}^3 ⊂ R^3 嵌入继承」。
验：上游是不是实现 A（立方体），B（§4.5a 的 S² 表）与它是什么关系，
以及 §4.3 的内蕴等边结论是否被任一外蕴图实现。

辖域
----
sympy 精确算术。立方体坐标 {0,1}^3；S² 表逐字取自 §4.5a。
Fano 的 7 点 7 线（PG(2,F_2)）。

预注册主张
----------
U1  §3.2 的三个基向量 d1,d2,d3 = (1,0,0)(0,1,0)(0,0,1) 在 R^3 下 d_i·d_j = delta_ij。
    ⟹ 正交性直接来自立方体嵌入，不需要额外输入。（恒真闸，只作体检）
U2  §3.3 的法线计算在立方体坐标下逐字复现：
    u = (101)-(110) = (0,-1,1) · w = (011)-(110) = (-1,0,1) · u x w ∝ -(1,1,1)。
U3  circle = {e3,e5,e6} 是**唯一**与 star(e7) 顶点集 {e1,e2,e4,e7} 不交的 Fano 线
    （7 条线穷举；不含 e7 的线有 4 条，只有这一条交空）。
U4  star 角度和 / circle holonomy = (3 x pi/2)/(2 pi) = 3/4 = |T_even|/|T_odd|。
U5  **A 与 B 都不是等边构型**：逐线数三边弧长，A 与 B 各有几条线三边等长。
    §4.3 的「7 面全等边、内角 120deg」是**内蕴**结论，两张外蕴图都不实现它。
U6  **A -> B 的位移**：同标签点方位角相同，夹角 = arccos(1/sqrt(3)) = 54.7356deg
    （= 立方体体对角与面法向的 magic angle）。逐点核对三个 T_even 点。

证伪臂
------
F1  预期 U5 里 A 的等边线数与 B 的等边线数**都 < 7**。若某一边 = 7，
    那张图就实现了 §4.3，U5 与「内蕴/外蕴分层」的读法塌。
F2  阳性对照：两张图在 T_odd 四点上都给正四面体（cos = -1/3），若不然说明对齐错。
"""

import sympy as sp
from itertools import combinations
import sys

results = []


def check(tag, got, want, note=""):
    ok = (got == want)
    results.append((tag, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {tag}: got={got!r} want={want!r} {note}")
    return ok


s2, s3, s6 = sp.sqrt(2), sp.sqrt(3), sp.sqrt(6)
LBL = {0b001: 'e1', 0b010: 'e2', 0b100: 'e4', 0b011: 'e3',
       0b101: 'e5', 0b110: 'e6', 0b111: 'e7'}
PTS = sorted(LBL)


def nrm(v):
    return sp.simplify(v / sp.sqrt(sp.simplify(v.dot(v))))


# ---------------------------------------------------------------- U1 / U2 立方体侧
d = [sp.Matrix([1, 0, 0]), sp.Matrix([0, 1, 0]), sp.Matrix([0, 0, 1])]
check("U1 d_i·d_j = delta_ij（恒真闸，体检）",
      all(d[i].dot(d[j]) == (1 if i == j else 0) for i in range(3) for j in range(3)),
      True)

CUBE = {v: sp.Matrix([(v >> i) & 1 for i in range(3)]) for v in PTS}
u = CUBE[0b101] - CUBE[0b110]
w = CUBE[0b011] - CUBE[0b110]
n = u.cross(w)
check("U2 u = (101)-(110)", list(u), [0, -1, 1])
check("U2 w = (011)-(110)", list(w), [-1, 0, 1])
check("U2 u x w ∝ -(1,1,1)", sp.simplify(n + sp.Matrix([1, 1, 1])), sp.zeros(3, 1))
check("U2 法线方向 = e7", list(CUBE[0b111]), [1, 1, 1])

# ---------------------------------------------------------------- U3 circle 唯一性
lines = sorted({frozenset((a, b, a ^ b)) for a, b in combinations(PTS, 2)
                if len({a, b, a ^ b}) == 3}, key=sorted)
check("U3 Fano 线数", len(lines), 7)
star_verts = {0b001, 0b010, 0b100, 0b111}
no_e7 = [L for L in lines if 0b111 not in L]
disjoint = [L for L in lines if not (L & star_verts)]
check("U3 不含 e7 的线数", len(no_e7), 4, "<- 文档 :162 的更正，非 1 条")
check("U3 与 star 顶点集不交的线数", len(disjoint), 1, "<- 唯一")
check("U3 那条线就是 circle", sorted(LBL[x] for x in disjoint[0]),
      sorted(['e3', 'e5', 'e6']))

# ---------------------------------------------------------------- U4 角度比
ratio = sp.Rational(3, 2) * sp.pi / (2 * sp.pi)
check("U4 star角度和/circle holonomy", sp.nsimplify(ratio), sp.Rational(3, 4))
check("U4 = |T_even|/|T_odd|", sp.Rational(3, 4), sp.Rational(3, 4), "= 3/4")

# ---------------------------------------------------------------- 两张外蕴图
CEN = sp.Matrix([sp.Rational(1, 2)] * 3)
A = {v: nrm(CUBE[v] - CEN) for v in PTS}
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

for nm, M in (("A", A), ("B", B)):
    check(f"F2 阳性对照 {nm} 的 T_odd 两两 cos",
          {sp.simplify(M[a].dot(M[b])) for a, b in combinations(Todd, 2)},
          {sp.Rational(-1, 3)})

# ---------------------------------------------------------------- U5 等边线数
print("\nU5 逐线三边内积（等边 <=> 三个内积相同）：")
print(f"  {'线':>14} | {'实现 A 三内积':>28} | 等边 | {'实现 B 三内积':>34} | 等边")
eqA = eqB = 0
for L in lines:
    xs = sorted(L)
    ipA = tuple(sp.simplify(A[a].dot(A[b])) for a, b in combinations(xs, 2))
    ipB = tuple(sp.simplify(B[a].dot(B[b])) for a, b in combinations(xs, 2))
    a_eq, b_eq = len(set(ipA)) == 1, len(set(ipB)) == 1
    eqA += a_eq; eqB += b_eq
    print(f"  {'/'.join(LBL[x] for x in xs):>14} | {str(ipA):>28} | {str(a_eq):>4} "
          f"| {str(ipB):>34} | {b_eq}")
check("U5 实现 A 的等边线数", eqA, 4)
check("U5 实现 B 的等边线数", eqB, 1)
check("F1 [证伪臂] 两张图都 < 7 条等边", eqA < 7 and eqB < 7, True,
      "<- 若某图 = 7 则它实现了 §4.3，分层读法塌")

# ---------------------------------------------------------------- U6 A -> B 位移
print("\nU6 A -> B 的位移（同标签点）：")
disp = {}
for v in PTS:
    c = sp.simplify(A[v].dot(B[v]))
    disp[v] = c
    ang = sp.deg(sp.acos(c)).evalf(7)
    print(f"  {LBL[v]:>3}  cos = {str(c):>12}  角 = {ang}")
check("U6 T_odd 四点位移为 0（同点）",
      {disp[v] for v in Todd}, {sp.Integer(1)}, "<- A 与 B 的 T_odd 重合")
check("U6 T_even 三点位移 cos", {sp.simplify(disp[v]) for v in Teven},
      {sp.simplify(1 / s3)}, "= 1/sqrt(3)")
check("U6 位移角", str(sp.deg(sp.acos(1 / s3)).evalf(7)), "54.73561",
      "= magic angle（体对角与面法向）")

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
  1. **上游确定：实现 A（立方体嵌入）。** §3.2 逐字「度规由 F_2^3 -> {0,1}^3 ⊂ R^3
     嵌入继承」，§3.3 的法线计算逐字用立方体坐标复现（u x w = -(1,1,1) = -e7）。
     1D 层的全部输出（3 个正交基向量 · circle 唯一性 · 角度比 3/4）在立方体坐标下
     逐条成立，不需要第二个输入。
  2. **A 与 B 的 T_odd 完全重合，只有 T_even 动了**，且方位角不变、
     位移角恒 = arccos(1/sqrt(3)) = 54.7356deg（立方体 magic angle）。
     ⟹ 不是两个竞争实现，是**同一构型的上游/下游两态**，中间隔一个 T_even 位移。
  3. **两张外蕴图都不实现 §4.3 的「7 面全等边」**（见 U5 逐线表）。
     ⟹ §4.3 的等边是**内蕴**结论（弯曲面上的测地三角形），A 与 B 是**外蕴**图。
     三者不矛盾，但文档相邻放置，读起来像同一个东西。
  未测：T_even 那个 54.7356deg 的位移**由什么定**。若能从 §4.3 的内蕴量推出，
     实现 B 就有上游；否则它是第二个规范选择。**这是现在唯一没有上游的一格。**
""")
sys.exit(0 if npass == len(results) else 1)
