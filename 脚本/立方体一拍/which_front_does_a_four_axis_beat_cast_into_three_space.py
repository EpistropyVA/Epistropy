"""一拍在 ℤ⁴ 里走，沿 𝟙=(1,1,1,1) 投到 3D，波前是什么形、各向同性到几阶。

对象：d_i := a_i 沿 𝟙 的正交投影（边界层析 §7.2.1 · 开放问题「视界熵」节的 d_i，|d_i|² = 3/4）。
三种「一拍」：
  A 单轴拍   : ±a_i（8 步）                       —— 只有对角握手
  B 顶点拍   : (±1,±1,±1,±1)（16 步）             —— 四轴同拍、各走一格
  C 全拍     : {−1,0,1}⁴ ∖ 0（80 步）             —— 轴向、面对角、体对角都算同一拍
读数：① 投影后的步按 3D 方向类分几种、各几条、多长  ② 一拍可达集的凸包顶点（波前形状）
      ③ 二阶矩是否 ∝ I  ④ 四阶各向同性判据 ⟨x⁴⟩ = 3⟨x²y²⟩
预注册：
  P1 A 的凸包 = 立方体（8 顶点，体对角/轴向可达比 √3）
  P2 B、C 的凸包 = 菱形十二面体（14 顶点 = 8 + 6）
  P3 三种拍的二阶矩都 ∝ I（投影恒等式）
  P4 A 的四阶不各向同性
  对照：投影方向换成 (1,1,1,0)，二阶矩仍各向同性（正交标架沿任意方向投影皆然）
"""
import itertools
from fractions import Fraction as Fr
import sympy as sp

def projector(n_vec):
    n = sp.Matrix(n_vec)
    return sp.eye(4) - n * n.T / (n.T * n)[0]

# 3D 正交基（𝟙^⊥ 内），使 d_i = (±1,±1,±1)/2
B = sp.Matrix([[1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]]) / 2   # 行正交、长 1

def proj3(s):
    return tuple(B * sp.Matrix(s))

def steps(kind):
    if kind == 'A':
        out = []
        for i in range(4):
            for sg in (1, -1):
                v = [0] * 4; v[i] = sg; out.append(tuple(v))
        return out
    if kind == 'B':
        return list(itertools.product((1, -1), repeat=4))
    if kind == 'C':
        return [s for s in itertools.product((-1, 0, 1), repeat=4) if any(s)]

def classify(p):
    a = sorted(abs(x) for x in p)
    nz = sum(1 for x in a if x != 0)
    return {0: '零', 1: '轴', 2: '面对角', 3: '体对角' if a[0] == a[1] == a[2] else '一般'}[nz] if nz < 3 or a[0] == a[2] else '一般'

def hull_vertices(points):
    # 凸包顶点：不能写成其余点凸组合者；点少，用线性规划
    from scipy.optimize import linprog
    import numpy as np
    P = np.array([[float(x) for x in p] for p in points])
    verts = []
    for k in range(len(P)):
        others = np.delete(P, k, axis=0)
        A_eq = np.vstack([others.T, np.ones(len(others))])
        b_eq = np.append(P[k], 1.0)
        r = linprog(np.zeros(len(others)), A_eq=A_eq, b_eq=b_eq, bounds=(0, None))
        if not r.success:
            verts.append(points[k])
    return verts

def moments(pts):
    n = len(pts)
    m2 = sp.zeros(3, 3)
    for p in pts:
        v = sp.Matrix(p); m2 += v * v.T
    m2 /= n
    x4 = sum(p[0] ** 4 for p in pts) / n
    x2y2 = sum(p[0] ** 2 * p[1] ** 2 for p in pts) / n
    return m2, sp.nsimplify(x4), sp.nsimplify(x2y2)

res = {}
for kind in 'ABC':
    S = steps(kind)
    P3 = [proj3(s) for s in S]
    cls = {}
    for p in P3:
        c = classify(p); L2 = sum(x * x for x in p)
        cls.setdefault((c, sp.nsimplify(L2)), 0); cls[(c, sp.nsimplify(L2))] += 1
    uniq = list({p for p in P3})
    hv = hull_vertices(uniq)
    hv_cls = {}
    for p in hv:
        c = classify(p); L2 = sp.nsimplify(sum(x * x for x in p))
        hv_cls[(c, L2)] = hv_cls.get((c, L2), 0) + 1
    m2, x4, x2y2 = moments(P3)
    iso2 = (m2 - m2[0, 0] * sp.eye(3)) == sp.zeros(3, 3)
    print(f"== 拍 {kind} · 4D 步 {len(S)} ==")
    print("  投影步分类（类, 长²）: 条数 ", {f"{k[0]} {k[1]}": v for k, v in sorted(cls.items(), key=str)})
    print("  凸包顶点 ", len(hv), {f"{k[0]} 长²={k[1]}": v for k, v in hv_cls.items()})
    print("  二阶矩 ∝ I :", iso2, " ⟨x²⟩ =", m2[0, 0])
    print("  四阶: ⟨x⁴⟩ =", x4, " 3⟨x²y²⟩ =", 3 * x2y2, " 各向同性:", sp.simplify(x4 - 3 * x2y2) == 0)
    res[kind] = (len(hv), iso2, sp.simplify(x4 - 3 * x2y2) == 0, hv_cls)

# 波前可达半径（凸包支撑函数）沿三类方向，B/C
import numpy as np
def support(hv, u):
    u = np.array(u, float); u /= np.linalg.norm(u)
    return max(float(np.dot(np.array([float(x) for x in p]), u)) for p in hv)
for kind in 'ABC':
    S = steps(kind); hv = hull_vertices(list({proj3(s) for s in S}))
    r = [support(hv, u) for u in ((1, 0, 0), (1, 1, 0), (1, 1, 1))]
    print(f"拍 {kind} 一拍可达（轴, 面对角, 体对角）= {r[0]:.4f}, {r[1]:.4f}, {r[2]:.4f} · 最大/最小 = {max(r)/min(r):.4f}")

print("P1", "PASS" if res['A'][0] == 8 else "FAIL")
print("P2", "PASS" if res['B'][0] == 14 and res['C'][0] == 14 else "FAIL", res['B'][0], res['C'][0])
print("P3", "PASS" if all(res[k][1] for k in 'ABC') else "FAIL")
print("P4", "PASS" if not res['A'][2] else "FAIL")

# 证伪臂：换投影方向 (1,1,1,0)
n = sp.Matrix([1, 1, 1, 0]); Pn = projector([1, 1, 1, 0])
M = sp.zeros(4, 4)
for s in steps('A'):
    v = Pn * sp.Matrix(s); M += v * v.T
ev = sorted(set(M.eigenvals().keys()), key=lambda z: float(z))
print("对照（沿 (1,1,1,0) 投）二阶矩非零本征值:", ev, "· 对照（沿 (1,1,1,0) 投）仍各向同性:", len([e for e in ev if e != 0]) == 1)
