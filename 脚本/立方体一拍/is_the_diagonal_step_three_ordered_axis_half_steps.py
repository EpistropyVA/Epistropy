"""对角步进能不能拆成「沿各轴的条件半步」的有序乘积；次序管什么；换成沿四条体对角的四个半步会怎样。

记：W_a(θ) := cos θ·I − i·(a·σ)·sin θ（按自旋沿 a 的正负，平移 ∓/± 半步；任意单位向量 a 皆幺正）
  三轴积   P3(π) := 按次序 π 相乘的 W_x(k_x/2)·W_y(k_y/2)·W_z(k_z/2)        步 ＝ (±½,±½,±½)
  四对角积 P4(π) := 按次序 π 相乘的 W_{d̂_i}(k·d_i/2)，i = 1..4，d_i 取 T_odd 四向 (½,½,½)(½,−½,−½)(−½,½,−½)(−½,−½,½)
                                                                          步 ＝ Σ ±d_i/2 ＝ 零 · 轴向一格 · 半体对角
色散：cos ω = ½·Tr。
预注册：
  S1 三轴积的 6 种次序 ＝ 上一份脚本的 6 个幺正号型（对全四个号 ε₀..ε₃ 各自比：16 种号型里恰一个使 u 与 n⃗ 逐项数值相等，六个互不相同）；k³ 项符号 ＝ 次序的奇偶
  S2 回文两拍 P3(xyz)·P3(zyx)：每拍等效 ω² 无 k³ 项（一阶方向差消失）；k⁴ 项仍各向异性
  S3 四对角积：长波 n⃗ ≈ k/√3 ⟹ 速度 1/√3，三方向相同（靠 Σ d_i d_iᵀ = I）
  S4 四对角积 24 种次序：k³ 项不全为零；24 种次序分 6 类 × 4（循环移位类）；回文两拍后 k³ 项为零
  证伪臂：把四个自旋轴 d̂_i 换成不满足 Σ d d ᵀ ∝ I 的四个向量（三条坐标轴 ＋ 一条对角）⟹ S3 的「三方向同速」应 FAIL
读数：四对角积各类步（零／轴／对角）的权重（‖系数矩阵‖² 之和，总和 2），对 24 种次序都算。
"""
import itertools
from collections import Counter
import sympy as sp

kx, ky, kz, t = sp.symbols('k_x k_y k_z t', real=True)
sx = sp.Matrix([[0, 1], [1, 0]]); sy = sp.Matrix([[0, -sp.I], [sp.I, 0]]); sz = sp.Matrix([[1, 0], [0, -1]])
SIG = (sx, sy, sz); I2 = sp.eye(2)

def W(a, th):
    a = sp.Matrix(a); n = sp.sqrt(a.dot(a)); a = a / n
    return sp.cos(th) * I2 - sp.I * (a[0] * sx + a[1] * sy + a[2] * sz) * sp.sin(th)

def prod(ms):
    out = I2
    for m in ms:
        out = out * m
    return out

DIRS = {'轴': (1, 0, 0), '面对角': (1, 1, 0), '体对角': (1, 1, 1), '一般': (1, 2, 4)}

def w2_series(M, d, beats=1, order=5):
    nrm = sp.sqrt(sum(sp.Integer(x) ** 2 for x in d))
    sub = {kx: t * d[0] / nrm, ky: t * d[1] / nrm, kz: t * d[2] / nrm}
    u = sp.simplify((M.subs(sub)).trace() / 2)
    us = sp.series(u, t, 0, order + 1).removeO()
    a = sp.symbols('a2:%d' % (order + 1))
    w2 = sum(a[i] * t ** (i + 2) for i in range(order - 1))
    diff = sp.expand(1 - w2 / 2 + w2 ** 2 / 24 - sp.re(us) if False else 1 - w2 / 2 + w2 ** 2 / 24 - us)
    sol = sp.solve([diff.coeff(t, i) for i in range(2, order + 1)], a, dict=True)[0]
    return [sp.nsimplify(sp.simplify(sol[x] / beats ** 2)) for x in a]   # 每拍等效 ω²

# ---------- S1
axes = {'x': ((1, 0, 0), kx / 2), 'y': ((0, 1, 0), ky / 2), 'z': ((0, 0, 1), kz / 2)}
def P3(order):
    return prod([W(*axes[c]) for c in order])
c = [sp.cos(k / 2) for k in (kx, ky, kz)]; s = [sp.sin(k / 2) for k in (kx, ky, kz)]
import numpy as np, random
def sym_num(eps, k):
    cc = [np.cos(x / 2) for x in k]; ss = [np.sin(x / 2) for x in k]
    u = cc[0] * cc[1] * cc[2] + eps[0] * ss[0] * ss[1] * ss[2]
    n = np.array([ss[0] * cc[1] * cc[2] + eps[1] * cc[0] * ss[1] * ss[2],
                  cc[0] * ss[1] * cc[2] + eps[2] * ss[0] * cc[1] * ss[2],
                  cc[0] * cc[1] * ss[2] + eps[3] * ss[0] * ss[1] * cc[2]])
    return u, n
random.seed(7)
KS = [[random.uniform(-3, 3) for _ in range(3)] for _ in range(5)]
SIGN16 = list(itertools.product((1, -1), repeat=4))
def match_signs(M):
    """在 16 种号型里找出使 (u, n⃗) 与 M（A = u·I − i n⃗·σ）逐项数值相等者。"""
    f = sp.lambdify((kx, ky, kz), M, 'numpy')
    sg = [np.array(m.tolist(), dtype=complex) for m in SIG]
    hit = []
    for eps in SIGN16:
        good = True
        for k in KS:
            Mn = np.array(f(*k), dtype=complex)
            u = np.trace(Mn) / 2; n = [0.5j * np.trace(sg[j] @ Mn) for j in range(3)]
            u0, n0 = sym_num(eps, k)
            if abs(u - u0) > 1e-10 or any(abs(n[j] - n0[j]) > 1e-10 for j in range(3)):
                good = False; break
        if good:
            hit.append(eps)
    return hit
def perm_sign(p):
    idx = ['xyz'.index(ch) for ch in p]
    inv = sum(1 for i in range(3) for j in range(i + 1, 3) if idx[i] > idx[j])
    return -1 if inv % 2 else 1
ok1 = True; k3 = {}
for p in itertools.permutations('xyz'):
    M = P3(p)
    uni = sp.simplify(M * M.H - I2) == sp.zeros(2, 2)
    hit = match_signs(M)
    eps0 = hit[0] if len(hit) == 1 else hit
    ok1 &= len(hit) == 1
    coef = w2_series(M, DIRS['体对角'])
    k3[''.join(p)] = (perm_sign(p), eps0, coef[1])
    ok1 &= uni and coef[0] == sp.Rational(1, 4)
print("S1 次序: (奇偶, 配到的号型 ε₀..ε₃, 体对角 k³ 系数)")
for p, v in k3.items():
    print("   ", p, v)
distinct = len({v[1] for v in k3.values() if isinstance(v[1], tuple)}) == 6
ok1 &= distinct
print("   S1 各次序配到的号型（全四个号）恰一个且六个互不相同:", distinct)
par_ok = len({(v[0], sp.sign(v[2])) for v in k3.values()}) == 2
print("S1", "PASS" if ok1 and par_ok else "FAIL")

# ---------- S2
M2 = P3('xyz') * P3('zyx')
r = {d: w2_series(M2, v, beats=2) for d, v in DIRS.items()}
for d in r:
    print(f"   回文两拍 沿{d}: 每拍 ω² = {r[d][0]}·k² + ({r[d][1]})·k³ + ({r[d][2]})·k⁴")
s2 = all(r[d][1] == 0 for d in r) and len({r[d][2] for d in r}) > 1 and all(r[d][0] == sp.Rational(1, 4) for d in r)
print("S2", "PASS" if s2 else "FAIL")

# ---------- S3 / S4
D4 = [sp.Matrix(v) / 2 for v in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))]
kvec = sp.Matrix([kx, ky, kz])
def P4(order, spin_axes=None):
    spin_axes = spin_axes or D4
    return prod([W(spin_axes[i], kvec.dot(D4[i]) / 2) for i in order])
M = P4((0, 1, 2, 3))
print("   四对角积 幺正:", sp.simplify(M * M.H - I2) == sp.zeros(2, 2))
r3 = {d: w2_series(M, v) for d, v in DIRS.items()}
for d in r3:
    print(f"   四对角积(1234) 沿{d}: ω² = {r3[d][0]}·k² + ({r3[d][1]})·k³ + ({r3[d][2]})·k⁴")
print("S3", "PASS" if all(r3[d][0] == sp.Rational(1, 3) for d in r3) else "FAIL")
vals = {}
for p in itertools.permutations(range(4)):
    vals[p] = tuple(w2_series(P4(p), d3)[1] for d3 in ((1, 1, 1), (1, 2, 4), (2, -1, 5)))
classes = {}
for p, v in vals.items():
    classes.setdefault(v, []).append(''.join(str(i + 1) for i in p))
print("   四对角积 24 次序按三个方向 (1,1,1)、(1,2,4)、(2,−1,5) 的 k³ 系数分组:")
for v, ps in classes.items():
    print("     ", v, "←", len(ps), "种", ps[:4], "…" if len(ps) > 4 else "")
Mp = P4((0, 1, 2, 3)) * P4((3, 2, 1, 0))
rp = {d: w2_series(Mp, v, beats=2) for d, v in DIRS.items()}
for d in rp:
    print(f"   四对角回文两拍 沿{d}: 每拍 ω² = {rp[d][0]}·k² + ({rp[d][1]})·k³ + ({rp[d][2]})·k⁴")
def cyc(a, b):
    return any(a == b[r:] + b[:r] for r in range(4))
cls_ok = len(classes) == 6 and all(len(ps) == 4 for ps in classes.values()) and all(cyc(ps[0], q) for ps in classes.values() for q in ps)
print("   S4 分类：", len(classes), "类，每类大小", sorted(len(ps) for ps in classes.values()), "· 同类互为循环移位:", cls_ok)
s4 = any(any(x != 0 for x in v) for v in vals.values()) and all(rp[d][1] == 0 for d in rp) and cls_ok
print("S4", "PASS" if s4 else "FAIL")

# ---------- 证伪臂
bad_axes = [sp.Matrix((1, 0, 0)), sp.Matrix((0, 1, 0)), sp.Matrix((0, 0, 1)), sp.Matrix((1, 1, 1))]
Mb = P4((0, 1, 2, 3), spin_axes=bad_axes)
rb = {d: w2_series(Mb, v, order=3)[0] for d, v in DIRS.items()}
print("证伪臂（自旋轴换成三坐标轴＋一对角）首项:", rb, "⟹", "各向异性（预期）" if len(set(rb.values())) > 1 else "仍各向同性（不该）")

# ---------- 四对角积各类步的权重
import numpy as np
sig = [np.array(m.tolist(), dtype=complex) for m in SIG]
def proj(a, sgn):
    a = np.array([float(x) for x in a]); a = a / np.linalg.norm(a)
    return (np.eye(2) + sgn * sum(ai * si for ai, si in zip(a, sig))) / 2
allw = {}
for perm in itertools.permutations(range(4)):
    acc = {}
    for eps in itertools.product((1, -1), repeat=4):
        Mx = np.eye(2, dtype=complex); disp = np.zeros(3)
        for i in perm:
            Mx = Mx @ proj(D4[i], eps[i]); disp += -eps[i] * np.array([float(x) for x in D4[i]]) / 2
        key = tuple(np.round(disp, 6)); acc[key] = acc.get(key, 0) + Mx
    wt = {'零': 0.0, '轴': 0.0, '对角': 0.0}
    for v, Mx in acc.items():
        nz = sum(1 for x in v if abs(x) > 1e-9)
        wt[{0: '零', 1: '轴', 3: '对角'}[nz]] += float(np.real(np.trace(Mx.conj().T @ Mx)))
    allw[perm] = tuple(round(wt[k] / 2, 6) for k in ('零', '轴', '对角'))
print("四对角积各类步权重占比（零 : 轴 : 对角；总和 2 归一），对全部 24 种次序:", dict(Counter(allw.values())))
