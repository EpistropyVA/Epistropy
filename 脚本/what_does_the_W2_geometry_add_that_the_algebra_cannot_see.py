#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
算什么
------
「e7 是代数上同权，但几何上 e1-e7 的 7 点坐标不同，差异在几何上，坐标在 W² 文档里。」
把 W² 的 S² 刚性坐标装进来，问：几何加进来的到底是什么，代数看不见的是哪一格。

辖域
----
坐标逐字取自 `product/math/Fano—SC协边鞍形流形 W².md` 的「S²刚性坐标（R=1）」表。
sympy 精确算术（无浮点）。F_2 侧为标准点积。G = GL(3,2) 全 168 元穷举。

预注册主张
----------
W1  7 点在 R=1 球面上（|v| = 1 逐点精确）。
W2  R^3 内积取 **5 个值**：1（自身）· -1/3（基底两两 & e7↔基底）· 0（中点两两）
      · -1/sqrt(3)（e7↔中点 ＋ 基底↔中点中 3 对）· +1/sqrt(3)（基底↔中点中 6 对，type IV）。
    沿革：首版预注册 4 值（照 W² §4.5a「内积」行），跑出 5 值 FAIL——多出的 +1/sqrt(3) 即
    `维度树 ⟦锚:21边四类⟧` 的 type IV，W² 该行漏列；期望改为 5，FAIL 是命题被推翻，非管道故障。
W3  F_2 侧点积只取 **2 个值**（0/1）。⟹ 几何把配对从 2 值细化到 5 值。
W7  21 条边按内积分四类 6/6/3/6（-1/3 · -1/sqrt(3) · 0 · +1/sqrt(3)）；基底↔中点 9 对的符号
    完全由 F_2 点积定：+1/sqrt(3) ⟺ ⟨a,b⟩_F2 = 1（6 对），-1/sqrt(3) ⟺ 0（3 对），零例外。
    [证伪臂] 若符号按「是否共 Fano 线」定，9 对里必有不符（按汉明重定不可作臂：基底↔中点重和恒 3）。
W4  **三个中点（偶权重 011/101/110）在 R^3 里两两正交（cos = 0）**，
    而它们正是 Turn 12 里 F_2 侧的三个**自正交**向量（a·a = 0）。同一批点。
W5  **两侧读数在中点块上互补**：
      F_2 Gram（中点 3x3） = J - I  （对角 0，非对角 1）
      R^3 Gram（中点 3x3） = I      （对角 1，非对角 0）
    逐格取反。⟹「正交」一词在两个空间给相反答案。
W6  [证伪臂] 保持 R^3 Gram 的 g ∈ GL(3,2) 个数 —— 预期 **6**（= C3v/S3，`W²:376`）。
    若为 168，几何什么也没加，V 的判断塌；若为 6，几何加的正是那 168/6 = 28。
"""

from itertools import combinations, product
import sympy as sp
import sys

results = []


def check(tag, got, want, note=""):
    ok = (got == want)
    results.append((tag, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {tag}: got={got!r} want={want!r} {note}")
    return ok


s2, s3, s6 = sp.sqrt(2), sp.sqrt(3), sp.sqrt(6)

# 逐字取自 W² 「S²刚性坐标（R=1）」表
COORD = {
    0b111: sp.Matrix([0, 0, 1]),                                   # e7 北极
    0b001: sp.Matrix([0, 2 * s2 / 3, sp.Rational(-1, 3)]),         # e1 (100)->bit0
    0b010: sp.Matrix([s6 / 3, -s2 / 3, sp.Rational(-1, 3)]),       # e2 (010)
    0b100: sp.Matrix([-s6 / 3, -s2 / 3, sp.Rational(-1, 3)]),      # e4 (001)
    0b011: sp.Matrix([s2 / 2, s6 / 6, -1 / s3]),                   # e3 (110)
    0b101: sp.Matrix([-s2 / 2, s6 / 6, -1 / s3]),                  # e5 (101)
    0b110: sp.Matrix([0, -s6 / 3, -1 / s3]),                       # e6 (011)
}
NAME = {0b111: "e7", 0b001: "e1", 0b010: "e2", 0b100: "e4",
        0b011: "e3", 0b101: "e5", 0b110: "e6"}
PTS = sorted(COORD)


def pc(x):
    return bin(x).count("1")


# ---------------------------------------------------------------- W1 单位球
norms = {p: sp.simplify(COORD[p].dot(COORD[p])) for p in PTS}
check("W1 全部 |v|^2 = 1", set(norms.values()), {1})

# ---------------------------------------------------------------- W2 R^3 内积取值
gram_R = {}
for a, b in product(PTS, repeat=2):
    gram_R[(a, b)] = sp.nsimplify(sp.simplify(COORD[a].dot(COORD[b])))
vals_R = sorted({sp.nsimplify(v) for v in gram_R.values()}, key=lambda t: float(t))
print("  R^3 内积取值:", [sp.srepr(v)[:0] or str(v) for v in vals_R])
check("W2 R^3 内积取值个数", len(vals_R), 5)
check("W2 取值集合", set(map(str, vals_R)),
      {str(sp.Integer(1)), str(sp.Rational(-1, 3)), str(sp.Integer(0)),
       str(sp.nsimplify(-1 / s3)), str(sp.nsimplify(1 / s3))},
      "= {1, -1/3, 0, -sqrt(3)/3, +sqrt(3)/3}")

# 逐条对上文档的「内积」行
base = [0b001, 0b010, 0b100]
mid = [0b011, 0b101, 0b110]
e7 = 0b111
check("W2 基底两两 cos", {gram_R[(a, b)] for a, b in combinations(base, 2)},
      {sp.Rational(-1, 3)}, "= -1/3 (109.5deg)")
check("W2 中点两两 cos", {gram_R[(a, b)] for a, b in combinations(mid, 2)},
      {sp.Integer(0)}, "= 0 (90deg) <- 正交")
check("W2 e7<->基底", {gram_R[(e7, a)] for a in base}, {sp.Rational(-1, 3)})
check("W2 e7<->中点", {sp.simplify(gram_R[(e7, a)]) for a in mid},
      {sp.simplify(-1 / s3)}, "= -1/sqrt(3)")

# ---------------------------------------------------------------- W3 F_2 侧
gram_F = {(a, b): pc(a & b) % 2 for a in PTS for b in PTS}
check("W3 F_2 点积取值个数", len(set(gram_F.values())), 2, "= {0,1}")

# ---------------------------------------------------------------- W7 21 边四类 ＋ 基底↔中点符号
from collections import Counter
edge_cls = Counter(str(gram_R[(a, b)]) for a, b in combinations(PTS, 2))
check("W7 21 边按内积四类", dict(edge_cls),
      {str(sp.Rational(-1, 3)): 6, str(sp.nsimplify(-1 / s3)): 6, '0': 6 // 2, str(sp.nsimplify(1 / s3)): 6},
      "= -1/3:6 · -1/sqrt3:6 · 0:3 · +1/sqrt3:6")
bm = [(a, b) for a in base for b in mid]
sign_by_F2 = all((gram_R[(a, b)] > 0) == (gram_F[(a, b)] == 1) for a, b in bm)
check("W7 基底↔中点符号 ＝ F_2 点积", sign_by_F2, True, "(9 对逐一)")
check("W7 基底↔中点 +/- 计数", (sum(1 for p in bm if gram_R[p] > 0), sum(1 for p in bm if gram_R[p] < 0)), (6, 3))
FANO = [{0b001, 0b010, 0b011}, {0b001, 0b100, 0b101}, {0b010, 0b100, 0b110},
        {0b001, 0b110, 0b111}, {0b010, 0b101, 0b111}, {0b100, 0b011, 0b111}, {0b011, 0b101, 0b110}]
alt_line = all((gram_R[(a, b)] > 0) == any({a, b} <= L for L in FANO) for a, b in bm)
check("W7 [证伪臂] 按「共 Fano 线」定符号", alt_line, False, "(应不符：e1↔e6 共线而为 −)")
print(f"  ⟹ 几何把配对从 {len(set(gram_F.values()))} 值细化到 {len(vals_R)} 值")

# ---------------------------------------------------------------- W4 三个中点
selfperp_F2 = [a for a in PTS if gram_F[(a, a)] == 0]
check("W4 F_2 自正交点", sorted(NAME[a] for a in selfperp_F2),
      sorted(NAME[a] for a in mid), "<- 与三个中点是同一批")
check("W4 它们在 R^3 两两正交",
      all(gram_R[(a, b)] == 0 for a, b in combinations(mid, 2)), True)

# ---------------------------------------------------------------- W5 互补
GF = [[gram_F[(a, b)] for b in mid] for a in mid]
GR = [[int(gram_R[(a, b)]) for b in mid] for a in mid]
print(f"  中点块 F_2 Gram = {GF}")
print(f"  中点块 R^3 Gram = {GR}")
check("W5 F_2 Gram = J - I", GF, [[0, 1, 1], [1, 0, 1], [1, 1, 0]])
check("W5 R^3 Gram = I", GR, [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
check("W5 两者逐格互补（0<->1）",
      all(GF[i][j] + GR[i][j] == 1 for i in range(3) for j in range(3)), True,
      "<- 同一批点，「正交」给相反答案")

# ---------------------------------------------------------------- W6 证伪臂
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

keep = []
for g in G:
    ok = True
    for a, b in product(PTS, repeat=2):
        if sp.simplify(gram_R[(apply_cols(g, a), apply_cols(g, b))] - gram_R[(a, b)]) != 0:
            ok = False
            break
    if ok:
        keep.append(g)
check("W6 [证伪臂] 保 R^3 Gram 的 g 个数", len(keep), 6,
      "<- 若为 168 则几何零贡献；6 = C3v/S3（W²:376）")
check("W6 破缺因子 168/6", 168 // len(keep), 28, "= 标架数")
# 这 6 个的轨道
def orbits(elems, dom):
    seen, orbs = set(), []
    for x in dom:
        if x in seen:
            continue
        o = {apply_cols(g, x) for g in elems}
        orbs.append(sorted(NAME[y] for y in o))
        seen |= o
    return orbs
print(f"  保 Gram 的 6 个元素在 7 点上的轨道: {orbits(keep, PTS)}")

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
  1. 几何加进来的是**配对的分辨率**：F_2 点积只有 2 个值（0/1），
     W² 的 R^3 内积有 **5 个值**（1 · -1/3 · 0 · ±1/sqrt(3)），21 条边分四类 6/6/3/6；
     W² 「内积」行漏列 +1/sqrt(3)（基底↔中点 6 对），该格符号由 F_2 点积定，9/9。
     ⟹ 「差异在几何上」可数：同一批 7 点，代数 2 值，几何把 21 条边分成四类。
  2. **三个中点（偶权重）在两个空间里「正交」的答案完全相反**：
       F_2 侧：自己与自己正交（a·a = 0），彼此不正交（a·b = 1）  ->  Gram = J - I
       R^3 侧：自己与自己不正交（|v|=1），彼此正交（cos = 0）      ->  Gram = I
     逐格互补。⟹ Turn 12 那「3/7 翻不出正交轴」的三个点，
     正是 R^3 里唯一真正两两正交的三个点。**同一批点，两个空间，读数取反。**
  3. 破缺可数：保 R^3 Gram 的 GL(3,2) 元素恰 **6** 个（不是 168），
     破缺因子 168/6 = 28 = 标架数。⟹ 几何**不是零贡献**，它贡献的正是那 28。
     e7 的特殊性来自这一步，不来自代数（对上 `W²:547` 的 CAUTION，未推翻，只给了它数）。
  未测：本脚本把 W² 坐标当作给定输入，**未重推那组坐标**（它来自 1D->2D 协边匹配，
     `W² §4.3.1-4.3.3`）。⟹「坐标唯一」这一条本脚本不能声称。
""")
sys.exit(0 if npass == len(results) else 1)
