"""把标量波换成两分量、一阶、幺正的步进（只用 8 个对角步 (±½,±½,±½)），长波速度还是不是 1/2。

对象：A(k) = u(k)·I − i·n(k)·σ，u、n 为 c_i := cos(k_i/2)、s_i := sin(k_i/2) 的三重积之和：
  u   = c c c + ε0·s s s
  n_x = s c c + ε1·c s s ,  n_y = c s c + ε2·s c s ,  n_z = c c s + ε3·s s c
每一项都是 e^{i(±k_x ± k_y ± k_z)/2} 的线性组合 ⟹ 只用 8 个对角步。
幺正 ⟺ u² + |n|² ≡ 1。色散：cos ω = u。
（形式取自记忆里的 Weyl 量子元胞自动机；此处不信记忆，穷举 16 种号型现算。）
预注册：
  U1 16 种号型里恰有若干种使 u²+|n|² ≡ 1（≥1）；读数：恰 6 种，其余不幺正（证伪格：不幺正的号型必须存在）
  U2 幺正解的长波：n ≈ k/2（Weyl 型），ω² 首项 k²/4 ⟹ 速度 1/2，三方向相同
  U3 幺正解的各向异性最低阶：ω² 的 k³ 项沿体对角非零、沿轴为零（一阶相对各向异性）
  U4 存在成对的解，k³ 项符号相反（两种手征）
"""
import itertools
import sympy as sp

kx, ky, kz, t = sp.symbols('k_x k_y k_z t', real=True)
c = [sp.cos(k / 2) for k in (kx, ky, kz)]
s = [sp.sin(k / 2) for k in (kx, ky, kz)]

def symbol(eps):
    u = c[0] * c[1] * c[2] + eps[0] * s[0] * s[1] * s[2]
    nx = s[0] * c[1] * c[2] + eps[1] * c[0] * s[1] * s[2]
    ny = c[0] * s[1] * c[2] + eps[2] * s[0] * c[1] * s[2]
    nz = c[0] * c[1] * s[2] + eps[3] * s[0] * s[1] * c[2]
    return u, (nx, ny, nz)

def unitary(eps):
    u, n = symbol(eps)
    return sp.simplify(sp.expand_trig(sp.expand(u ** 2 + sum(x ** 2 for x in n))) - 1) == 0

def numeric_unitary(eps):
    import random
    random.seed(1)
    u, n = symbol(eps)
    f = sp.lambdify((kx, ky, kz), u ** 2 + sum(x ** 2 for x in n))
    return all(abs(f(random.uniform(-3, 3), random.uniform(-3, 3), random.uniform(-3, 3)) - 1) < 1e-12 for _ in range(50))

sols = []
for eps in itertools.product((1, -1), repeat=4):
    ok = numeric_unitary(eps)
    if ok:
        assert unitary(eps), eps      # 数值过的再做符号核
        sols.append(eps)
print("U1 幺正号型:", sols, f"· {len(sols)}/16", "PASS" if 0 < len(sols) < 16 else "FAIL")

dirs = {'轴': (1, 0, 0), '面对角': (1, 1, 0), '体对角': (1, 1, 1)}
def omega2(eps, d):
    u, n = symbol(eps)
    nrm = sp.sqrt(sum(x * x for x in d))
    sub = {kx: t * d[0] / nrm, ky: t * d[1] / nrm, kz: t * d[2] / nrm}
    us = sp.series(u.subs(sub), t, 0, 6).removeO()
    a2, a3, a4, a5 = sp.symbols('a2 a3 a4 a5')
    w2 = a2 * t ** 2 + a3 * t ** 3 + a4 * t ** 4 + a5 * t ** 5
    cosw = 1 - w2 / 2 + w2 ** 2 / 24
    diff = sp.expand(cosw - us)
    sol = sp.solve([diff.coeff(t, i) for i in (2, 3, 4, 5)], [a2, a3, a4, a5], dict=True)[0]
    return [sp.nsimplify(sol[a]) for a in (a2, a3, a4, a5)]

out = {}
for eps in sols:
    u, n = symbol(eps)
    lin = [sp.series(x.subs({kx: t * kx, ky: t * ky, kz: t * kz}), t, 0, 2).removeO().coeff(t, 1) for x in n]
    out[eps] = {d: omega2(eps, v) for d, v in dirs.items()}
    print(f"号型 {eps}: n 的一阶 = {lin}")
    for d in dirs:
        a2, a3, a4, a5 = out[eps][d]
        print(f"   沿{d}: ω² = {a2}·k² + ({a3})·k³ + ({a4})·k⁴ + ({a5})·k⁵")

u2 = all(out[e][d][0] == sp.Rational(1, 4) for e in sols for d in dirs)
print("U2", "PASS" if u2 else "FAIL")
u3 = all(out[e]['体对角'][1] != 0 and out[e]['轴'][1] == 0 for e in sols)
print("U3", "PASS" if u3 else "FAIL")
signs = {sp.sign(out[e]['体对角'][1]) for e in sols}
print("U4", "PASS" if signs == {1, -1} else "FAIL", "体对角 k³ 系数:", {e: out[e]['体对角'][1] for e in sols})
