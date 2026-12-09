# -*- coding: utf-8 -*-
# verify3 · N5-N8 独立重算（sympy 精确）
import itertools, os
import sympy as sp
from sympy.combinatorics import Permutation

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'v3_N5_N8_results.txt')
_buf = []
def log(*a):
    s = ' '.join(str(x) for x in a)
    _buf.append(s); print(s)

# ---------- 扭群代数 Cl(0,3) : 单项式按升序 , g_i² = −1 ----------
def mono_mul(a, b):
    # a, b : 升序指标元组 ; 返回 (sign, 升序元组)
    lst = list(a) + list(b)
    sign = 1
    # 冒泡排序计相邻对换
    changed = True
    while changed:
        changed = False
        for i in range(len(lst) - 1):
            if lst[i] > lst[i + 1]:
                lst[i], lst[i + 1] = lst[i + 1], lst[i]; sign = -sign; changed = True
    out = []
    i = 0
    while i < len(lst):
        if i + 1 < len(lst) and lst[i] == lst[i + 1]:
            sign = -sign; i += 2   # g_i² = −1
        else:
            out.append(lst[i]); i += 1
    return sign, tuple(out)
basis = [tuple(i for i in range(3) if b[i]) for b in itertools.product((0, 1), repeat=3)]
idx = {m: n for n, m in enumerate(basis)}
def bits(m): return ''.join('1' if i in m else '0' for i in range(3))
def Lmat(m):
    M = sp.zeros(8, 8)
    for b in basis:
        s, r = mono_mul(m, b)
        M[idx[r], idx[b]] = s
    return M
L = [Lmat((i,)) for i in range(3)]
I8 = sp.eye(8)
om = L[0] * L[1] * L[2]
Gam = sp.diag(*[(-1) ** len(b) for b in basis])
log('==== §5 复核（供 N5 用）====')
log('L_i² = −I :', all(Li * Li == -I8 for Li in L), ' 反对易 :', all(L[i]*L[j] == -L[j]*L[i] for i in range(3) for j in range(3) if i != j))
log('ω² = +I :', om * om == I8, ' [ω,L_i]=0 :', all(om * Li == Li * om for Li in L))
log('ΓL_iΓ = −L_i :', all(Gam*Li*Gam == -Li for Li in L), ' ΓωΓ = −ω :', Gam*om*Gam == -om)
Pp = (I8 + om) / 2; Pm = (I8 - om) / 2
log('块维数 ω=+1 :', Pp.rank(), ' ω=−1 :', Pm.rank())
log('ω=+1 块内 L3 + L1L2 = 0 :', (L[2] + L[0]*L[1]) * Pp == sp.zeros(8, 8), ' ; ω=−1 块内 L3 − L1L2 = 0 :', (L[2] - L[0]*L[1]) * Pm == sp.zeros(8, 8))
s011, r = mono_mul((1, 2), (0, 2)); log('e011·e101 =', s011, 'e' + bits(r))
log('偶重四点平方号 :', [mono_mul(m, m) for m in [(), (1, 2), (0, 2), (0, 1)]])

# ---------- N5 ----------
log('==== N5 ====')
cx, cy, cz, sx, sy, sz = sp.symbols('c_x c_y c_z s_x s_y s_z')
cs = [(cx, sx), (cy, sy), (cz, sz)]
def expL(i): return cs[i][0] * I8 + cs[i][1] * L[i]       # exp(L_i k_i/2) , L_i² = −I
def block_cos(perm, P):
    M = sp.eye(8)
    for i in perm: M = M * expL(i)
    assert M * om == om * M
    return sp.expand((M * P).trace() / 4)                 # 4 维块上 = 标量部 = cos φ
for perm in itertools.permutations(range(3)):
    sg = Permutation(list(perm)).signature()
    log('L 写法 次序', ''.join('xyz'[i] for i in perm), ' sgn', sg, ' ω=+1 块 cosφ =', block_cos(perm, Pp), ' | ω=−1 块 cosφ =', block_cos(perm, Pm))
sig = [sp.Matrix([[0, 1], [1, 0]]), sp.Matrix([[0, -sp.I], [sp.I, 0]]), sp.Matrix([[1, 0], [0, -1]])]
I2 = sp.eye(2)
def W(i): return cs[i][0] * I2 - sp.I * cs[i][1] * sig[i]
for perm in itertools.permutations(range(3)):
    sg = Permutation(list(perm)).signature()
    M = sp.eye(2)
    for i in perm: M = M * W(i)
    u = sp.expand(M.trace() / 2)
    log('Pauli 写法 次序', ''.join('xyz'[i] for i in perm), ' sgn', sg, ' u =', u)
# Pauli 写法落在哪一块： −iσ_j 满足 (−iσ_x)(−iσ_y)(−iσ_z) = ?
t3 = (-sp.I * sig[0]) * (-sp.I * sig[1]) * (-sp.I * sig[2])
log('(−iσ_x)(−iσ_y)(−iσ_z) =', t3.tolist(), ' ⟹ L_i ↦ −iσ_i 是 ω =', t3[0, 0], ' 块的表示')
# (d) 级数
kx, ky, kz, t = sp.symbols('k_x k_y k_z t', real=True)
eps = sp.symbols('epsilon_0')
ks = (kx, ky, kz)
uu = sp.prod([sp.cos(t * q / 2) for q in ks]) + eps * sp.prod([sp.sin(t * q / 2) for q in ks])
y = sp.symbols('y')
acs = sp.series(sp.acos(1 - y) ** 2, y, 0, 4).removeO()
x = sp.expand(sp.series(1 - uu, t, 0, 6).removeO())
w2 = sp.expand(acs.subs(y, x))
w2 = sum(sp.expand(w2).coeff(t, n) * t ** n for n in range(0, 6))
k2 = kx**2 + ky**2 + kz**2; e2 = kx**2*ky**2 + ky**2*kz**2 + kz**2*kx**2
log('(d) ω² 至 k⁵ :', [sp.factor(w2.coeff(t, n).subs(eps**2, 1)) for n in range(2, 6)])
log('(d) k² 项 − k²/4 =', sp.simplify(w2.coeff(t, 2) - k2/4), ' ; k³ 项 + ε0 kxkykz/4 =', sp.simplify(w2.coeff(t, 3) + eps*kx*ky*kz/4),
    ' ; k⁴ 项 + e2/48 =', sp.simplify((w2.coeff(t, 4)).subs(eps**2, 1) + e2/48))
# 16 种带号型
cnt = 0; good = []
c = [cx, cy, cz]; s = [sx, sy, sz]
rel = {sx**2: 1 - cx**2, sy**2: 1 - cy**2, sz**2: 1 - cz**2}
for e in itertools.product((1, -1), repeat=4):
    u = cx*cy*cz + e[0]*sx*sy*sz
    n = [s[i]*c[(i+1)%3]*c[(i+2)%3] + e[i+1]*c[i]*s[(i+1)%3]*s[(i+2)%3] for i in range(3)]
    val = sp.expand(sp.expand(u**2 + sum(q**2 for q in n)).subs(rel))
    if val == 1: good.append(e)
log('16 种带号型中 u²+|n|²≡1 的个数 :', len(good), good)
# 六种次序各自的 (ε0..ε3)
got = []
for perm in itertools.permutations(range(3)):
    M = sp.eye(2)
    for i in perm: M = M * W(i)
    u = sp.expand(M.trace() / 2)
    nvec = [sp.expand(sp.I * (M * sig[i]).trace() / 2) for i in range(3)]
    e0 = u.coeff(sx*sy*sz)
    e123 = tuple(nvec[i].coeff(c[i]*s[(i+1)%3]*s[(i+2)%3]) for i in range(3))
    got.append((e0,) + e123)
log('六种次序的 (ε0..ε3) :', got, ' 互不相同且 ⊂ good :', len(set(got)) == 6 and set(got) <= set(good))

# ---------- N6 ----------
log('==== N6 ====')
def Wk(i, k): return sp.cos(k[i]/2) * I2 - sp.I * sp.sin(k[i]/2) * sig[i]
def prodm(ms):
    M = sp.eye(2)
    for m in ms: M = M * m
    return M
kv = (kx, ky, kz); kneg = (-kx, -ky, -kz)
R = lambda k: prodm([Wk(0,k), Wk(1,k), Wk(2,k), Wk(2,k), Wk(1,k), Wk(0,k)])
Rk = R(kv); Rm = R(kneg)
log('三轴回文 R(−k) − R(k)† = 0 :', sp.simplify(Rm - Rk.H) == sp.zeros(2, 2), ' ; Tr R 实 :', sp.simplify(sp.im(sp.expand(Rk.trace()))) == 0,
    ' ; TrR(k) − TrR(−k) =', sp.simplify(sp.expand(Rk.trace() - Rm.trace())))
U1 = prodm([Wk(0,kv), Wk(1,kv), Wk(2,kv)]); U1m = prodm([Wk(0,kneg), Wk(1,kneg), Wk(2,kneg)])
log('对照（非回文）U_xyz : U(−k) − U(k)† = 0 ?', sp.simplify(U1m - U1.H) == sp.zeros(2, 2), ' ; TrU(k) − TrU(−k) =', sp.simplify(sp.expand(U1.trace() - U1m.trace())))
def per_beat_w2(trace_half, beats, order):
    # cos(beats·ω) = trace_half
    tt = trace_half.subs({kx: t*kx, ky: t*ky, kz: t*kz}, simultaneous=True)
    xx = sp.expand(sp.series(1 - tt, t, 0, order + 1).removeO())
    acs = sp.series(sp.acos(1 - y) ** 2, y, 0, 4).removeO()
    ww = sp.expand(acs.subs(y, xx)) / beats**2
    return [sp.factor(sp.expand(ww).coeff(t, n)) for n in range(0, order + 1)]
co = per_beat_w2(sp.expand(Rk.trace()/2), 2, 5)
log('三轴回文 每拍 ω² 各次 (k⁰..k⁵) :', co)
log('   k⁴ 项 + e2/12 =', sp.simplify(co[4] + e2/12))
# 四对角
d = [sp.Matrix([1, 1, 1])/2, sp.Matrix([1, -1, -1])/2, sp.Matrix([-1, 1, -1])/2, sp.Matrix([-1, -1, 1])/2]
def Wd(i, k, axis=None):
    a = axis if axis is not None else d[i] / sp.sqrt(sp.Rational(3, 4))
    th = sum(k[j] * d[i][j] for j in range(3)) / 2
    return sp.cos(th) * I2 - sp.I * sp.sin(th) * sum((a[j] * sig[j] for j in range(3)), sp.zeros(2, 2))
V = lambda k, order: prodm([Wd(i, k) for i in order])
pal = (0, 1, 2, 3, 3, 2, 1, 0)
Vk = V(kv, pal); Vm = V(kneg, pal)
log('四对角回文 R(−k) − R(k)† = 0 :', sp.simplify(Vm - Vk.H) == sp.zeros(2, 2))
co = per_beat_w2(sp.expand(Vk.trace()/2), 2, 4)
log('四对角回文 每拍 ω² 各次 (k⁰..k⁴) :', co)
classes = {}
for order in itertools.permutations(range(4)):
    co = per_beat_w2(sp.expand(V(kv, order).trace()/2), 1, 3)
    classes.setdefault((sp.simplify(co[2] - k2/3), sp.factor(co[3])), []).append(''.join(str(i+1) for i in order))
log('V_π 24 种次序按 (k² 项 − k²/3, k³ 项) 分类 : 类数', len(classes))
for key, v in classes.items(): log('  ', key, v)

# ---------- N7 ----------
log('==== N7 ====')
dhat = [di / sp.sqrt(sp.Rational(3, 4)) for di in d]
M = sum((dhat[i] * d[i].T for i in range(4)), sp.zeros(3, 3)) / 2
log('Σ d_i d_iᵀ =', sum((di * di.T for di in d), sp.zeros(3, 3)).tolist(), ' ; M(â_i = d̂_i) =', sp.simplify(M).tolist())
# 首阶：V ≈ I − i (Mk)·σ
Vt = V(tuple(t*q for q in kv), (0, 1, 2, 3))
lin = sp.simplify(sp.diff(Vt, t).subs(t, 0))
Mk = M * sp.Matrix(kv)
log('dV/dt|0 + i (Mk)·σ = 0 :', sp.simplify(lin + sp.I * sum((Mk[j] * sig[j] for j in range(3)), sp.zeros(2, 2))) == sp.zeros(2, 2))
ex = [sp.Matrix([1,0,0]), sp.Matrix([0,1,0]), sp.Matrix([0,0,1])]
target = sorted([sp.Rational(1,4) - sp.sqrt(3)/8, sp.Rational(1,4), sp.Rational(1,4)], key=lambda z: float(z))
found = {}
import itertools as it
for jdiag in range(4):                       # 哪个因子保留对角自旋轴
    others = [i for i in range(4) if i != jdiag]
    for perm in it.permutations(range(3)):   # 三条坐标轴如何派给其余三个因子
        for dsel in range(4):                # 对角自旋轴取哪条体对角
            for sgn in (1, -1):
                ax = [None]*4
                for n_, i in enumerate(others): ax[i] = ex[perm[n_]]
                ax[jdiag] = sgn * dhat[dsel]
                Mc = sum((ax[i] * d[i].T for i in range(4)), sp.zeros(3, 3)) / 2
                spec = tuple(sorted([sp.nsimplify(sp.simplify(z)) for z in (Mc.T * Mc).eigenvals(multiple=True)], key=lambda z: float(z)))
                found.setdefault(spec, []).append((jdiag+1, tuple('xyz'[p] for p in perm), dsel+1, sgn))
log('反例枚举（保留对角的因子 × 三轴派法 × 取哪条对角 × 号）共', sum(len(v) for v in found.values()), '种 ; 不同的 MᵀM 谱', len(found), '种')
for spec, v in found.items():
    log('  谱', spec, ' 种数', len(v), ' 例', v[:2], ' == 文档谱 :', [sp.simplify(a-b) for a, b in zip(spec, target)] == [0, 0, 0])

# ---------- N8 ----------
log('==== N8 ====')
def shift_expand(order, axes=None):
    # W = P₋ e^{+iθ} + P₊ e^{−iθ} , θ = k·d/2 , P± = (I ± â·σ)/2 ; 位移 = Σ ε_i d_i /2 （e^{−i k·x} 约定）
    terms = {(0, 0, 0): sp.eye(2)}
    for i in order:
        a = dhat[i] if axes is None else axes[i]
        asig = sum((a[j] * sig[j] for j in range(3)), sp.zeros(2, 2))
        new = {}
        for sh, mat in terms.items():
            for e in (1, -1):
                P = (I2 + e * asig) / 2
                sh2 = tuple(sh[j] + e * d[i][j] / 2 for j in range(3))
                new[sh2] = new.get(sh2, sp.zeros(2, 2)) + mat * P
        terms = new
    return terms
res = set()
for order in itertools.permutations(range(4)):
    terms = shift_expand(order)
    w = {}
    for sh, mat in terms.items():
        l2 = sum(q*q for q in sh)
        w[l2] = w.get(l2, 0) + sp.simplify((mat.H * mat).trace())
    tot = sum(w.values())
    res.add(tuple(sorted((sp.nsimplify(k_), sp.nsimplify(sp.simplify(v / tot))) for k_, v in w.items())))
log('V_π 各类 ‖系数‖_F² 占比 {位移长²: 占比}（24 种次序的不同结果数', len(res), '）:', res)
terms = shift_expand((0, 1, 2, 3))
log('位移种类计数 :', {str(k_): v for k_, v in sp.ordered(__import__('collections').Counter(sum(q*q for q in sh) for sh in terms).items())})

with open(OUT, 'w', encoding='utf-8') as f:
    f.write('\n'.join(_buf) + '\n')
