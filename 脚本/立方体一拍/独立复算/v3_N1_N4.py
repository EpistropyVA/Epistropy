# -*- coding: utf-8 -*-
# verify3 · N1-N4 独立重算（精确算术：fractions / sympy）
import itertools, sys, os
from fractions import Fraction as F
import sympy as sp
import numpy as np
from scipy.spatial import ConvexHull

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'v3_N1_N4_results.txt')
_buf = []
def log(*a):
    s = ' '.join(str(x) for x in a)
    _buf.append(s); print(s)

H = F(1, 2)
PROJ = [(H, H, -H, -H), (H, -H, H, -H), (H, -H, -H, H)]
def proj(v):
    return tuple(sum(p[i] * v[i] for i in range(4)) for p in PROJ)
def hcomp(v):  # 沿单位向量 𝟙/2 的分量
    return sum(v) * H
def n2(v):
    return sum(x * x for x in v)

# ---------------- N1 ----------------
log('==== N1 ====')
axes4 = []
for i in range(4):
    for s in (1, -1):
        v = [F(0)] * 4; v[i] = F(s); axes4.append(tuple(v))
halves = [tuple(F(s, 2) for s in sg) for sg in itertools.product((1, -1), repeat=4)]
H24 = axes4 + halves
log('H24 个数', len(H24), ' 4D 长² 集合', sorted(set(n2(v) for v in H24)))
cls = {'±a_i': axes4,
       '奇数个负号': [v for v in halves if sum(1 for x in v if x < 0) % 2 == 1],
       '两正两负': [v for v in halves if sum(1 for x in v if x < 0) == 2],
       '±½𝟙': [v for v in halves if sum(1 for x in v if x < 0) in (0, 4)]}
for name, lst in cls.items():
    imgs = [proj(v) for v in lst]
    log(name, '个数', len(lst), ' 像的长²', sorted(set(n2(p) for p in imgs)), ' 不同像数', len(set(imgs)),
        ' h 值', sorted(set(hcomp(v) for v in lst)))
# 三正一负 ↦ −a_i 的像 ?
for v in cls['奇数个负号']:
    neg = [i for i in range(4) if v[i] < 0]
    pos = [i for i in range(4) if v[i] > 0]
    p = proj(v)
    if len(neg) == 1:
        i = neg[0]; a = [F(0)] * 4; a[i] = F(-1)
        assert p == proj(tuple(a)), ('三正一负', v)
    else:
        i = pos[0]; a = [F(0)] * 4; a[i] = F(1)
        assert p == proj(tuple(a)), ('一正三负', v)
log('三正一负(负号在 i) ↦ proj(−a_i) ; 一正三负(正号在 i) ↦ proj(+a_i) : PASS')
from collections import Counter
mult = Counter(proj(v) for v in H24)
bylen = Counter((n2(p), m) for p, m in mult.items())
log('影子 (长², 重数) -> 点数 :', dict(bylen))
hs = Counter(abs(hcomp(v)) for v in H24)
log('|h| 计数 :', dict(hs), ' h²+|Δx|² 集合', sorted(set(hcomp(v) ** 2 + n2(proj(v)) for v in H24)))
# BCC 壳（晶胞棱 1）：格 = Z^3 ∪ (Z^3 + (½,½,½))
bcc = [tuple(F(x, 2) for x in t) for t in itertools.product(range(-4, 5), repeat=3)
       if len(set(x % 2 for x in t)) == 1]
shells = sorted(set(n2(p) for p in bcc))[:4]
log('BCC 壳长² 前四', shells, ' 壳计数', [sum(1 for p in bcc if n2(p) == s) for s in shells])
shadow = set(mult)
sh01 = set(p for p in bcc if n2(p) in shells[:3])
log('影子点集 == {0}∪壳1∪壳2 :', shadow == sh01)

# ---------------- N2 ----------------
log('==== N2 ====')
def lattice_basis(vecs):
    # 精确：乘 2 成整数，Hermite 行约化
    M = sp.Matrix([[int(2 * x) for x in v] for v in vecs])
    from sympy.matrices.normalforms import hermite_normal_form
    Hn = hermite_normal_form(M.T).T
    return Hn  # 行为基（×2 单位）
def describe(vecs):
    Hn = lattice_basis(vecs)
    det = abs(Hn.det()) if Hn.rows == 3 else None
    return Hn.tolist(), det
d = [proj(a) for a in axes4]
set1 = d
pm = [v for v in itertools.product((-1, 0, 1), repeat=4) if any(v)]
set2 = [proj(tuple(F(x) for x in v)) for v in pm]
set3 = [tuple(F(x) for x in v) for v in [(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)]]
set4 = [tuple(F(x) for x in v) for v in itertools.product((-1, 0, 1), repeat=3) if any(v)]
# 参考格（×2 整数坐标）：BCC(棱1) = {全同奇偶}, 原胞体积(×2坐标) = 4 ; SC(棱1) = (2Z)^3, det 8
def is_bcc(vecs):
    ok_in = all(len(set(int(2 * x) % 2 for x in v)) == 1 for v in vecs)
    _, det = describe(vecs)
    return ok_in and det == 4
def is_sc(vecs):
    ok_in = all(all(int(2 * x) % 2 == 0 for x in v) for v in vecs)
    _, det = describe(vecs)
    return ok_in and det == 8
for nm, s in [('只走对角 ±a_i 像', set1), ('{-1,0,1}^4\\0 像', set2), ('轴向 6', set3), ('26 邻居', set4)]:
    b, det = describe(s)
    log(nm, ' HNF(×2 坐标)', b, ' det', det, ' BCC?', is_bcc(s), ' SC?', is_sc(s))
    pts = np.array(sorted(set(s)), dtype=float)
    hull = ConvexHull(pts)
    verts = [tuple(sp.nsimplify(x) for x in pts[i]) for i in hull.vertices]
    vl = Counter(sum(x * x for x in v) for v in verts)
    # 支撑函数
    def supp(n):
        nn = sp.sqrt(sum(x * x for x in n))
        return sp.nsimplify(max(sum(sp.Rational(p[i]) * n[i] for i in range(3)) for p in set(s)) / nn)
    hs3 = [supp(n) for n in [(1,0,0),(1,1,0),(1,1,1)]]
    # 内切半径 = 原点到各面距离的最小值
    inr = min(abs(eq[3]) for eq in hull.equations)
    log('   凸包顶点数', len(verts), ' 顶点长²分布', dict(vl), ' 支撑距 (100):(110):(111)', hs3, ' 原点到面最小距', sp.nsimplify(round(inr, 12), [sp.sqrt(2), sp.sqrt(3)]))
    if nm.startswith('{'):
        V2 = set(tuple(F(str(x)) for x in v) for v in verts)
        twice = set(tuple(2 * x for x in p) for p in sh01 if n2(p) != 0)
        log('   14 顶点 == 2×(壳1∪壳2) :', V2 == twice)

# ---------------- N3 ----------------
log('==== N3 ====')
log('论证核：K 凸、含原点。信号沿每个方向 n 以同速 v 到达 ⟹ t v n ∈ tK ∀n ⟹ v ≤ min_n ρ_K(n) = min_n h_K(n)（原点为心的最大内含球）。')
log('K 中心对称 ⟹ 若 B(c,r)⊂K 则 B(−c,r)⊂K，凸性给 B(0,r)⊂K ⟹ 原点为心的最大球 = 内切球。')
# 数值反例：不对称集合 min h < inradius
tri = np.array([[0.1, 0.0], [-1, 1], [-1, -1], [3, 0.0]])
hull = ConvexHull(tri)
minh = min(abs(eq[2]) for eq in hull.equations)
log('非对称例（2D 三角形 (-1,±1),(3,0)，原点在内）: 原点到边最小距 =', round(minh, 6), ' 而内切半径 =', round(2 * 4 / (2 + 2 * np.sqrt(17)), 6), '(面积·2/周长) -> 不对称时 min h < 内切半径，"中心对称"这一条件是必要的限定')

# ---------------- N4 ----------------
log('==== N4 ====')
kx, ky, kz, t, k = sp.symbols('k_x k_y k_z t k', real=True)
lam6 = (sp.cos(kx) + sp.cos(ky) + sp.cos(kz)) / 3
l111 = sp.simplify(lam6.subs({kx: k / sp.sqrt(3), ky: k / sp.sqrt(3), kz: k / sp.sqrt(3)}))
log('轴向 6 步沿 (111): λ =', l111, ' ; λ − cos(k/√3) =', sp.simplify(l111 - sp.cos(k / sp.sqrt(3))))
def omega2_series(lam, order):
    # ω² = arccos(λ)² 的齐次展开：k -> t k
    lt = lam.subs({kx: t * kx, ky: t * ky, kz: t * kz})
    ser = sp.series(lt, t, 0, order + 1).removeO()
    x = sp.expand(1 - ser)   # 1 − λ = 2 sin²(ω/2)
    # ω² = (2 asin(sqrt(x/2)))² = 2x + x²/3 + 4x³/45 + x⁴/35 ...   (acos(1−x))² 的级数
    y = sp.symbols('y')
    acs = sp.series(sp.acos(1 - y) ** 2, y, 0, 5).removeO()
    w2 = sp.expand(acs.subs(y, x))
    return sp.Poly(w2, t)
P6 = omega2_series(lam6, 6)
for dirn, nm in [((1,0,0),'100'), ((1,1,0),'110'), ((1,1,1),'111')]:
    nn = sp.sqrt(sum(x*x for x in dirn))
    sub = {kx: dirn[0]/nn, ky: dirn[1]/nn, kz: dirn[2]/nn}
    log('轴向 6 步 沿', nm, ' ω² 的 k²,k⁴,k⁶ 系数 :', [sp.nsimplify(sp.simplify(P6.coeff_monomial(t**n).subs(sub))) for n in (2,4,6)])
# H24 影子
c = [sp.cos(q/2) for q in (kx,ky,kz)]
lam24 = (2 + 2*(sp.cos(kx)+sp.cos(ky)+sp.cos(kz)) + 16*c[0]*c[1]*c[2]) / 24
# 核对 λ24 = 步集平均
chk = sum(m * sp.cos(sum(sp.Rational(p[i]) * (kx,ky,kz)[i] for i in range(3))) for p, m in mult.items()) / 24
log('λ24 闭式 − 逐步平均 =', sp.simplify(sp.expand_trig(chk - lam24)))
P24 = omega2_series(lam24, 6)
k2 = kx**2+ky**2+kz**2
e2 = kx**2*ky**2+ky**2*kz**2+kz**2*kx**2
c2 = sp.expand(P24.coeff_monomial(t**2)); c4 = sp.expand(P24.coeff_monomial(t**4)); c6 = sp.expand(P24.coeff_monomial(t**6))
log('H24: k² 项 − k²/4 =', sp.simplify(c2 - k2/4), ' ; k⁴ 项 + (k²)²/192 =', sp.simplify(c4 + k2**2/192))
aniso = sum(a**4*b**2 for a in (kx,ky,kz) for b in (kx,ky,kz) if a != b) - 3*kx**2*ky**2*kz**2
log('H24: k⁶ 项 =', sp.factor(c6))
# 拟合 k⁶ = α (k²)³ + β·aniso
al, be = sp.symbols('al be')
sol = sp.solve(sp.Poly(sp.expand(c6 - al*k2**3 - be*aniso), kx, ky, kz).coeffs(), [al, be], dict=True)
log('H24: k⁶ 项 = α(k²)³ + β[Σ_{i≠j}k_i⁴k_j² − 3k_x²k_y²k_z²] 的解 :', sol)
log('H24: 奇次项 t¹,t³,t⁵ :', [P24.coeff_monomial(t**n) for n in (1,3,5)])

with open(OUT, 'w', encoding='utf-8') as f:
    f.write('\n'.join(_buf) + '\n')
