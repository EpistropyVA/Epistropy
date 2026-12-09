"""每根轴独立地以概率 q 走 +1、q 走 −1、1−2q 不动：q 取多少时一拍的步分布四阶各向同性；
以及各种「一拍」的可达多面体内切半径（各向同性信号速度的因果上限）。

预注册：
  Q1 单轴四阶累积量 κ₄(q) = 2q − 12q² 的非零根唯一，q = 1/6
  Q2 q = 1/6 时 3D 乘积步（26 邻 ＋ 不动）⟨x⁴⟩ = 3⟨x²y²⟩ ；权重 = 8/27 · 2/27 · 1/54 · 1/216（D3Q27，文献值）
  Q3 q = 1/6 时 4D 乘积步沿 𝟙 投到 3D 同样四阶各向同性
  Q4 六阶不各向同性（κ₆ ≠ 0）
  证伪臂：q = 1/4 ⟹ Q2 应 FAIL
  R  内切半径：SC 6 邻（八面体）1/√3 · 26 邻（立方）1 · BCC 8 邻（立方 ½）1/2 · 4D 同拍投影（菱形十二面体）√2
"""
import itertools
import sympy as sp

q = sp.symbols('q', positive=True)
k4 = 2 * q - 3 * (2 * q) ** 2
print("Q1 κ₄(q) =", sp.factor(k4), " 根:", sp.solve(k4, q))

def prod_steps(n, qv):
    out = []
    for s in itertools.product((-1, 0, 1), repeat=n):
        w = sp.Integer(1)
        for c in s:
            w *= qv if c else (1 - 2 * qv)
        out.append((s, w))
    return out

def iso4(pts):
    x4 = sum(w * p[0] ** 4 for p, w in pts)
    x2y2 = sum(w * p[0] ** 2 * p[1] ** 2 for p, w in pts)
    return sp.nsimplify(x4), sp.nsimplify(3 * x2y2)

for qv, tag in ((sp.Rational(1, 6), "q=1/6"), (sp.Rational(1, 4), "证伪臂 q=1/4")):
    S3 = prod_steps(3, qv)
    a, b = iso4(S3)
    print(f"Q2 {tag} 3D: ⟨x⁴⟩={a} 3⟨x²y²⟩={b}", "各向同性" if a == b else "不各向同性")
    if qv == sp.Rational(1, 6):
        cls = {}
        for s, w in S3:
            cls[sum(1 for c in s if c)] = w
        print("   每条步的权（动 0/1/2/3 根轴）:", [cls[i] for i in range(4)], " 相邻两级之比:", cls[1] / cls[0])

B = sp.Matrix([[1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]]) / 2
S4 = prod_steps(4, sp.Rational(1, 6))
P = [(tuple(B * sp.Matrix(s)), w) for s, w in S4]
a, b = iso4(P)
print(f"Q3 4D 乘积步投 3D: ⟨x⁴⟩={a} 3⟨x²y²⟩={b}", "各向同性" if a == b else "不各向同性")

# 六阶：各向同性要求 ⟨x⁶⟩ = 5⟨x⁴y²⟩ 且 ⟨x⁴y²⟩ = 3⟨x²y²z²⟩
S3 = prod_steps(3, sp.Rational(1, 6))
x6 = sum(w * s[0] ** 6 for s, w in S3); x4y2 = sum(w * s[0] ** 4 * s[1] ** 2 for s, w in S3)
x2y2z2 = sum(w * s[0] ** 2 * s[1] ** 2 * s[2] ** 2 for s, w in S3)
print(f"Q4 六阶: ⟨x⁶⟩={x6} 5⟨x⁴y²⟩={5*x4y2} ; ⟨x⁴y²⟩={x4y2} 3⟨x²y²z²⟩={3*x2y2z2}",
      "各向同性" if (x6 == 5 * x4y2 and x4y2 == 3 * x2y2z2) else "不各向同性")

# 内切半径：凸包 = {x : n·x ≤ h(n)}，内切半径 = min_n h(n)/|n|；对称多面体取候选法向三类
import numpy as np
def inradius(vertices):
    V = np.array(vertices, float)
    best = None
    rng = np.random.default_rng(0)
    cands = [np.array(u, float) for u in ((1, 0, 0), (1, 1, 0), (1, 1, 1))]
    cands += [v for v in rng.normal(size=(20000, 3))]
    for u in cands:
        u = u / np.linalg.norm(u)
        h = float(np.max(V @ u))
        if best is None or h < best[0]:
            best = (h, u)
    return best
sets = {
    "SC 6 邻（仅轴向相邻）": [s for s in itertools.product((-1, 0, 1), repeat=3) if sum(map(abs, s)) == 1],
    "SC 26 邻（3D 全同拍）": [s for s in itertools.product((-1, 0, 1), repeat=3) if any(s)],
    "BCC 8 邻（仅对角握手，步 (½,½,½)）": [tuple(c / 2 for c in s) for s in itertools.product((-1, 1), repeat=3)],
    "4D 同拍投影": [tuple(float(x) for x in B * sp.Matrix(s)) for s in itertools.product((-1, 0, 1), repeat=4) if any(s)],
}
for name, vs in sets.items():
    h, u = inradius(vs)
    print(f"R {name}: 内切半径 {h:.4f} · 触点方向 ≈ {np.round(np.abs(u)/np.max(np.abs(u)),2)}")
