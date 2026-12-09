# √d 扭转族：R^d 里立方体顶点层 (±1)^d/√d 与坐标轴层 ±e_i；σ_d: √d↦−√d
# ① d=3 立方体标架下重建 W² 七点，Gram 阵与附录 A 逐格相等（换标架闸）；换标架矩阵是否 ℚ(√2,√3)-有理；立方体标架下 σ₂ 是否恒等
# ② d=2..12：√d 是否无理（Galois 可见）、两层上的 σ_d 矩阵、det、是否翻定向
import sympy as sp, itertools
r2, r3, r6 = sp.sqrt(2), sp.sqrt(3), sp.sqrt(6)
W2 = {'e7': (0,0,1), 'e1': (0,2*r2/3,-sp.Rational(1,3)), 'e2': (r6/3,-r2/3,-sp.Rational(1,3)), 'e4': (-r6/3,-r2/3,-sp.Rational(1,3)),
      'e3': (r2/2,r6/6,-1/r3), 'e5': (-r2/2,r6/6,-1/r3), 'e6': (0,-r6/3,-1/r3)}
F2 = {'e7': (1,1,1), 'e1': (1,0,0), 'e2': (0,1,0), 'e4': (0,0,1), 'e3': (1,1,0), 'e5': (1,0,1), 'e6': (0,1,1)}
def cube(a):
    if sum(a) % 2: return tuple(sp.Integer((-1)**(1+x))/r3 for x in a)       # T_odd → 半立方（偶数个负号）/√3
    i = a.index(0); return tuple(-sp.Integer(1) if j == i else sp.Integer(0) for j in range(3))  # T_even → −(a_i=0 那根轴)
C = {k: cube(v) for k, v in F2.items()}
names = list(W2)
gram = lambda P: sp.Matrix(len(names), len(names), lambda i, j: sp.nsimplify(sp.simplify(sum(x*y for x, y in zip(P[names[i]], P[names[j]])))))
g_ok = sp.simplify(gram(W2) - gram(C)) == sp.zeros(7, 7)
print('① Gram(W² 标架) == Gram(立方体标架)：', g_ok)
V = sp.Matrix([C[k] for k in ('e1','e2','e4')]).T; W = sp.Matrix([W2[k] for k in ('e1','e2','e4')]).T
R = sp.simplify(W * V.inv())
print('   换标架 R（立方→W²）=', [sp.nsimplify(x) for x in R], ' 正交=', sp.simplify(R.T*R - sp.eye(3)) == sp.zeros(3,3), ' det=', sp.simplify(R.det()))
print('   R 把 7 点全对上：', all(sp.simplify(R*sp.Matrix(C[k]) - sp.Matrix(W2[k])) == sp.zeros(3,1) for k in names))
print('   立方体标架坐标里出现的无理数：', sorted({str(sp.nsimplify(x)) for v in C.values() for x in v if not sp.nsimplify(x).is_rational}))
print('   ⟹ 立方体标架只用 ℚ(√3)；σ₂ 在其中恒等；W² 标架里 σ₂ 的作用 ＝ σ₂(R)·R⁻¹ =',
      [sp.nsimplify(x) for x in sp.simplify(R.subs(r2, -r2).subs(sp.sqrt(6), -sp.sqrt(6)) * R.T)] if True else '')
# 用系数法求 σ₂(R)：R 的元素写成 ℚ(√2,√3) 线性组合
def sig2(x):
    x = sp.nsimplify(sp.expand(x)); s = sp.Symbol('s')
    y = sp.expand(x.subs(sp.sqrt(6), s*sp.sqrt(3)).subs(sp.sqrt(2), s)).subs(s, -sp.sqrt(2))
    return sp.nsimplify(sp.simplify(y))
R2 = R.applyfunc(sig2)
print('   σ₂(R)·R⁻¹ =', list(sp.simplify(R2 * R.T)), '（应 = W² 标架下 σ₂ 的 diag(−,−,+)）')
print()
print('② d | √d 无理? | 平方自由部 | 立方层上 σ_d | 轴层上 σ_d | det(立方层) | 翻定向?')
for d in range(2, 13):
    s = sp.sqrt(d); irr = not s.is_rational
    sf = sp.factorint(d); core = sp.prod([p for p, e in sf.items() if e % 2])
    det = (-1)**d if irr else 1
    print(f'  {d:>2} | {"是" if irr else "否"} | {core} | {"−I" if irr else "I"} | I | {det} | {"是" if det == -1 else "否"}')
