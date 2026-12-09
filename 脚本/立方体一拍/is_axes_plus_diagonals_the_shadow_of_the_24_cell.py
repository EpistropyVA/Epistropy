"""xyz 三轴 ＋ 四条体对角「同时参与」，在 4D 里是不是一个等长、等权的对象（24-胞 ＝ 16-胞 ∪ 超立方）沿 𝟙 的影子。

对象：H := {±a_i}（8）∪ {(±½,±½,±½,±½)}（16）＝ 24 个 Hurwitz 单位，4D 长度全为 1。沿 𝟙=(1,1,1,1) 正交投到 3D。
预注册：
  H1 4D 内 24 点等长（长² ＝ 1）
  H2 投影后：零 2 · 半体对角 (±½,±½,±½) 每向 2 重（共 16）· 轴向单位 每向 1 重（共 6）
  H3 投影的四阶各向同性 ⟨x⁴⟩ = 3⟨x²y²⟩ 成立（等权）
  H4 按「重数 × 长⁴」计 轴 : 体对角 ＝ 2/5 : 3/5（＝ 开放问题「视界熵」节的消去权）
  （H3 与 H4 是同一个方程，不算两个读数）
  H5 六阶不各向同性
  H6 凸包 ＝ 菱形十二面体 14 顶点，内切半径 1/√2
  证伪臂：只取 16-胞（8 点）或只取超立方（16 点）⟹ H3 应 FAIL
"""
import itertools
import sympy as sp
import numpy as np

half = sp.Rational(1, 2)
cell16 = []
for i in range(4):
    for sg in (1, -1):
        v = [0] * 4; v[i] = sg; cell16.append(tuple(sp.Integer(c) for c in v))
tess = [tuple(half * c for c in s) for s in itertools.product((1, -1), repeat=4)]
H = cell16 + tess
B = sp.Matrix([[1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]]) / 2

def proj(S):
    return [tuple(B * sp.Matrix(s)) for s in S]

def iso(P):
    n = len(P)
    x4 = sum(p[0] ** 4 for p in P) / n; x2y2 = sum(p[0] ** 2 * p[1] ** 2 for p in P) / n
    x6 = sum(p[0] ** 6 for p in P) / n; x4y2 = sum(p[0] ** 4 * p[1] ** 2 for p in P) / n
    x2y2z2 = sum(p[0] ** 2 * p[1] ** 2 * p[2] ** 2 for p in P) / n
    return x4 == 3 * x2y2, (x6 == 5 * x4y2 and x4y2 == 3 * x2y2z2), (x4, 3 * x2y2)

print("H1", "PASS" if {sum(c * c for c in v) for v in H} == {1} else "FAIL")
P = proj(H)
from collections import Counter
cnt = Counter(P)
kinds = Counter()
for p, m in cnt.items():
    nz = sum(1 for c in p if c != 0)
    kinds[({0: '零', 1: '轴', 3: '体对角'}.get(nz, '其他'), sum(c * c for c in p), m)] += 1
print("H2 （类, 长², 重数）: 方向数", dict(kinds))
h2 = (kinds == Counter({('零', 0, 2): 1, ('体对角', sp.Rational(3, 4), 2): 8, ('轴', 1, 1): 6}))
print("H2", "PASS" if h2 else "FAIL")
i4, i6, vals = iso(P)
print("H3", "PASS" if i4 else "FAIL", vals)
w_axis = sum(m * (sum(c * c for c in p)) ** 2 for p, m in cnt.items() if sum(1 for c in p if c != 0) == 1)
w_diag = sum(m * (sum(c * c for c in p)) ** 2 for p, m in cnt.items() if sum(1 for c in p if c != 0) == 3)
print("H4 四阶有效权 轴 : 体对角 =", w_axis / (w_axis + w_diag), ":", w_diag / (w_axis + w_diag))
print("H4", "PASS" if (w_axis / (w_axis + w_diag), w_diag / (w_axis + w_diag)) == (sp.Rational(2, 5), sp.Rational(3, 5)) else "FAIL")
print("H5", "PASS（六阶不各向同性）" if not i6 else "FAIL")
V = np.array([[float(c) for c in p] for p in cnt if any(p)])
def support(u):
    u = np.array(u, float); u /= np.linalg.norm(u); return float(np.max(V @ u))
print("H6 支撑（轴, 面对角, 体对角）=", [round(support(u), 4) for u in ((1, 0, 0), (1, 1, 0), (1, 1, 1))], " 1/√2 =", round(2 ** -0.5, 4))
from scipy.spatial import ConvexHull
nhull = len(ConvexHull(V).vertices)
print("H6 凸包顶点数 =", nhull, "· 沿 (110) 支撑 =", round(support((1, 1, 0)), 6))
print("H6", "PASS" if nhull == 14 and abs(support((1, 1, 0)) - 2 ** -0.5) < 1e-9 else "FAIL")
for name, S in (("证伪臂 只 16-胞", cell16), ("证伪臂 只超立方", tess)):
    i4, _, vals = iso(proj(S))
    print(name, "四阶各向同性:", i4, vals)
# 3D 看得见的拍数与每拍均方位移
vis = sum(m for p, m in cnt.items() if any(p))
msd = sum(m * sum(c * c for c in p) for p, m in cnt.items()) / 24
print(f"24 拍中 3D 有位移的 {vis}，无位移的 {24 - vis}；每拍 3D 均方位移 {msd}（4D 为 1）")
