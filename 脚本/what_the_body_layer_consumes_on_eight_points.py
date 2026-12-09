# -*- coding: utf-8 -*-
"""
what_the_body_layer_consumes_on_eight_points.py

承 `what_the_body_layer_consumes.py`（7 点侧，判出「闭曲面上 rank d_3 = 0」）。
本脚本换到 8 点载体，问同一个问题的正版形式：

    E^1 -> E^2 的账是「7 条 Fano 线 x 3 条边 = 21，重数恒 1，零剩余」。
    E^2 -> E^3 的同单位形式是「几个 3-胞 x 几张面 = 几，重数几」？

候选 3-胞：F_2^3 的 14 个 2-flat（4 点陪集）。`S0串联 §1b.35` 已册这 14 个，
但那里把它们读作「面层的 4 个条目」（7 个不过原点者 x 4 = 28 个非 Fano 三元组）；
**读作 3-胞、并数它们对面层的覆盖重数，是本脚本要测的。**

辖域
  - 点集：F_2^3 全 8 点（含原点）。7 点侧的对照读数取自同批脚本。
  - 系数：F2 与 Z 双跑（`W2 §4.5c` 共同成立条件写明系数取 Z，除非注明 F2）。
  - 只测载体已固定时的读数。

预注册闸（须有搜索：机器去找一个它还不知道的数）
  H1 [搜索] 14 个 2-flat 作 3-胞，对 56 张三角面的覆盖重数分布是什么？
            事先不知；若恒为 1 则与「7 条线用尽 21 条边」同构。
  H2 [搜索] 覆盖重数若为 1，则 3-胞层「用尽」面层。逐张面反查所属 2-flat 数。
  H3 [搜索] 收进原点前后，可用 3-胞数与可覆盖面数各是多少？差额即第 8 个点买到的。
  H4 [搜索] (8,28,56,14) 复形的逐层桶账 · F2 与 Z 双跑 · 挠部报出。
  H5 [搜索] `W2 §4.5(5)` 的 C' 行 (b0,b1,b2)=(1,0,14) 且 chi=15：
            在 8 点侧全部自然 (E,F,T) 组合里搜命中。
  H6 [搜索] `W2` 称 14 个四面体的 d_3 是 14x14 幺模基（det=1）。
            d_3 的靶是 56 维不是 14 维 ⟹ 先报真实形状，再报 SNF。
  H7 [控制臂] 把 2-flat 换成「任取 14 个 4 点集」，重数分布必须不同。
            若相同，读数器对输入无反应，H1 作废。
  H8 [证伪臂] 预期至少一条断言失败。FAIL 照报。
"""

import itertools
import random
import numpy as np
from sympy import Matrix
from sympy.matrices.normalforms import smith_normal_form

random.seed(20260901)

PTS8 = list(range(8))
PTS7 = [1, 2, 3, 4, 5, 6, 7]

TRI8 = [frozenset(t) for t in itertools.combinations(PTS8, 3)]
E8 = [frozenset(t) for t in itertools.combinations(PTS8, 2)]
V8 = [frozenset([p]) for p in PTS8]

# 14 个 2-flat：4 点且 XOR 和为 0
FLATS = [frozenset(t) for t in itertools.combinations(PTS8, 4)
         if t[0] ^ t[1] ^ t[2] ^ t[3] == 0]
THRU_ORIGIN = [f for f in FLATS if 0 in f]
OFF_ORIGIN = [f for f in FLATS if 0 not in f]
FANO_LINES = [frozenset(t) for t in itertools.combinations(PTS7, 3)
              if t[0] ^ t[1] ^ t[2] == 0]


def f2_rank_cols(M):
    basis, r = [], 0
    for j in range(M.shape[1]):
        v = 0
        for i in range(M.shape[0]):
            if M[i, j] % 2:
                v |= (1 << i)
        for b in basis:
            v = min(v, v ^ b)
        if v:
            basis.append(v); basis.sort(reverse=True); r += 1
    return r


class Cx:
    def __init__(self, name, cells):
        self.name, self.cells = name, cells
        self.index = [{c: i for i, c in enumerate(l)} for l in cells]

    def d(self, k, signed=False):
        if k <= 0 or k >= len(self.cells):
            return np.zeros((0, 0), dtype=np.int64)
        M = np.zeros((len(self.cells[k - 1]), len(self.cells[k])), dtype=np.int64)
        for j, c in enumerate(self.cells[k]):
            for s, v in enumerate(sorted(c)):
                face = c - {v}
                i = self.index[k - 1].get(face)
                if i is not None:
                    M[i, j] = (-1) ** s if signed else 1
        return M


print("=" * 78)
print("E^2 -> E^3 消耗账 · 8 点载体")
print("=" * 78)
print(f"\n[基线] 2-flat 共 {len(FLATS)} 个（过原点 {len(THRU_ORIGIN)} / "
      f"不过原点 {len(OFF_ORIGIN)}）· 三角面 {len(TRI8)} · 边 {len(E8)}")

results = []

# ---- H1 [搜索] 覆盖重数分布 ----
cover = {t: 0 for t in TRI8}
for fl in FLATS:
    for v in fl:
        cover[fl - {v}] += 1
mult = {}
for t, c in cover.items():
    mult[c] = mult.get(c, 0) + 1
H1 = (set(mult.keys()) == {1})
print(f"\nH1 [搜索] 14 个 2-flat 作 3-胞，对 56 张面的覆盖重数分布：{mult}")
print(f"          14 x 4 = {14*4}，面总数 {len(TRI8)}")
results.append(("H1 3-胞层对面层的覆盖重数恒为 1（零重复零剩余）",
                f"重数分布 {mult}", H1))

# ---- H2 [搜索] 逐张面反查所属 2-flat ----
bad = [t for t, c in cover.items() if c != 1]
H2 = (len(bad) == 0)
print(f"H2 [搜索] 覆盖重数 != 1 的面：{len(bad)} 张")
# 机制：每个三角形唯一确定第四点 a^b^c
mech_ok = all((frozenset(t) | {t[0] ^ t[1] ^ t[2]}) in set(FLATS)
              and len(frozenset(t) | {t[0] ^ t[1] ^ t[2]}) == 4
              for t in itertools.combinations(PTS8, 3))
print(f"          机制核验：每张面 {{a,b,c}} 唯一补出第四点 a^b^c ⟹ "
      f"{'56/56 成立' if mech_ok else '有例外'}")
results.append(("H2 逐张面所属 2-flat 唯一", f"例外 {len(bad)} 张", H2 and mech_ok))

# ---- H3 [搜索] 第 8 个点买到什么 ----
tri7 = [t for t in TRI8 if 0 not in t]
cov7 = {t: 0 for t in tri7}
for fl in OFF_ORIGIN:
    for v in fl:
        f = fl - {v}
        if 0 not in f:
            cov7[f] += 1
m7 = {}
for t, c in cov7.items():
    m7[c] = m7.get(c, 0) + 1
print(f"\nH3 [搜索] 7 点侧（不含原点）：可用 3-胞 {len(OFF_ORIGIN)} 个，"
      f"覆盖 {len(tri7)} 张面的重数分布 {m7}")
print(f"          8 点侧：可用 3-胞 {len(FLATS)} 个，覆盖 {len(TRI8)} 张面")
print(f"          差额：3-胞 {len(FLATS)-len(OFF_ORIGIN)} 个 · "
      f"面 {len(TRI8)-len(tri7)} 张 · 边 {len(E8)-21} 条")
# 7 点侧覆盖不全：Fano 线未被任何 off-origin 2-flat 覆盖
uncovered7 = [t for t, c in cov7.items() if c == 0]
H3 = (len(uncovered7) == 7 and set(map(frozenset, uncovered7)) == set(FANO_LINES))
print(f"          7 点侧未被覆盖的面：{len(uncovered7)} 张，"
      f"{'恰为 7 条 Fano 线' if H3 else '不是 Fano 线'}")
results.append(("H3 7 点侧漏掉的 7 张面恰是 Fano 线，须原点才补上",
                f"未覆盖 {len(uncovered7)} 张", H3))

# ---- H4 [搜索] 桶账 · F2 与 Z ----
cx = Cx("8 点 (8,28,56,14 个 2-flat)", [V8, E8, TRI8, FLATS])
print(f"\nH4 [搜索] 逐层桶账")
f = [len(c) for c in cx.cells]
r2f2 = [0, f2_rank_cols(cx.d(1)), f2_rank_cols(cx.d(2)), f2_rank_cols(cx.d(3))]
kerf2 = [f[k] - r2f2[k] for k in range(4)]
bet = [kerf2[k] - (r2f2[k + 1] if k + 1 < 4 else 0) for k in range(4)]
print(f"          f 向量        : {f}")
print(f"          rank d (F2)   : {r2f2[1:]}")
print(f"          dim ker (F2)  : {kerf2}")
print(f"          Betti (F2)    : {bet}")
for k in range(3):
    print(f"          桶{k}: 容量 {kerf2[k]:3d} | {k+1} 层倒进 {r2f2[k+1]:3d} "
          f"| 窟窿 b{k} = {kerf2[k]-r2f2[k+1]:3d}")

# Z 侧
d3z = cx.d(3, signed=True)
d2z = cx.d(2, signed=True)
rz3 = Matrix(d3z.tolist()).rank()
rz2 = Matrix(d2z.tolist()).rank()
rz1 = Matrix(cx.d(1, signed=True).tolist()).rank()
print(f"          rank d (Z)    : [{rz1}, {rz2}, {rz3}]  "
      f"⟹ 与 F2 {'一致' if [rz1,rz2,rz3]==r2f2[1:] else '不一致'}")
snf3 = smith_normal_form(Matrix(d3z.tolist()))
diag3 = [snf3[i, i] for i in range(min(snf3.shape)) if snf3[i, i] != 0]
print(f"          d_3 的 Z-SNF 非零对角：{diag3}")
H4 = ([rz1, rz2, rz3] == r2f2[1:])
results.append(("H4 Z 与 F2 秩一致（该载体无 2-挠影响本账）",
                f"Z {[rz1,rz2,rz3]} vs F2 {r2f2[1:]}", H4))

# ---- H6 [搜索] d_3 的真实形状 ----
print(f"\nH6 [搜索] d_3 形状 = {d3z.shape}（靶是 56 维面层，非 14 维）"
      f"，Z-秩 {rz3}，SNF 全 1 = {all(abs(x)==1 for x in diag3)}")
H6 = (d3z.shape == (56, 14))
results.append(("H6 d_3 是 56x14，`W2` 所称「14x14 幺模基」形状不符",
                f"实际 {d3z.shape}，秩 {rz3}", H6))

# ---- H5 [搜索] C' 行命中搜索 ----
print(f"\nH5 [搜索] 在 8 点侧搜 (b0,b1,b2)=(1,0,14) 且 chi=15：")
hits = []
for E in (27, 28):
    for F in range(0, 57):
        for T in (0, 7, 14):
            if 8 - E + F - T == 15:
                hits.append((8, E, F, T))
print(f"          chi=15 的 (V,E,F,T) 组合：{hits}")
# 直接测两个自然候选
def ledger_of(cells, label):
    c = Cx(label, cells)
    ff = [len(x) for x in cells]
    rr = [0] + [f2_rank_cols(c.d(k)) for k in range(1, len(cells))]
    kk = [ff[k] - rr[k] for k in range(len(cells))]
    bb = [kk[k] - (rr[k + 1] if k + 1 < len(cells) else 0) for k in range(len(cells))]
    chi = sum((-1) ** k * ff[k] for k in range(len(ff)))
    print(f"          {label:34s} f={ff} chi={chi} Betti(F2)={bb}")
    return bb, chi

E27 = [e for e in E8 if e != frozenset({0, 7})]
cands = [
    ([V8, E27, TRI8[:0] + [t for t in TRI8], FLATS], "8点/27边/56面/14体"),
    ([V8, E27, [t for t in TRI8 if frozenset({0, 7}) - t == frozenset({0, 7}) or True][:14], []],
     "推前复形 8点/27边/14面"),
    ([V8, E8, TRI8, FLATS], "8点/28边/56面/14体"),
    ([V8, E8, TRI8, []], "8点/28边/56面/0体"),
]
found = []
for cells, lab in cands:
    bb, chi = ledger_of(cells, lab)
    if len(bb) > 2 and bb[0] == 1 and bb[1] == 0 and bb[2] == 14 and chi == 15:
        found.append(lab)
H5 = (len(found) == 0)
print(f"          命中 (1,0,14)&chi=15 的自然候选：{found if found else '零'}")
results.append(("H5 C' 行 (1,0,14)&chi=15 在 8 点自然候选上未复现",
                f"命中 {found}", H5))

# ---- H7 控制臂 ----
print(f"\nH7 [控制臂] 随机 14 个 4 点集的覆盖重数分布：")
ALL4 = [frozenset(t) for t in itertools.combinations(PTS8, 4)]
diffs = 0
for _ in range(5):
    rnd = random.sample(ALL4, 14)
    cv = {t: 0 for t in TRI8}
    for fl in rnd:
        for v in fl:
            cv[fl - {v}] += 1
    mm = {}
    for t, c in cv.items():
        mm[c] = mm.get(c, 0) + 1
    print(f"           {mm}")
    if set(mm.keys()) != {1}:
        diffs += 1
H7 = (diffs == 5)
results.append(("H7 控制臂：随机 14 个 4 点集不给重数恒 1（读数器对输入有反应）",
                f"5/5 中有 {diffs} 次不同", H7))

print("\n" + "=" * 78)
print("闸读数")
print("=" * 78)
for name, detail, ok in results:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}\n         {detail}")
print(f"\n  {sum(o for _,_,o in results)}/{len(results)} PASS")
