# 「无理 ＋ 不光滑 ⟹ 无周期？」分三层核：顶点角 · 边长 θ/π · 数本身的连分数
import sympy as sp
r3 = sp.sqrt(3)
print('① 顶点角 α/π：', {k: sp.nsimplify((sp.pi + k*sp.pi/2)/3/sp.pi) for k in (1,2,3,4,-1)})
print('   k=3：α=5π/6 ⟹ 绕顶点拼 12 个角 = 10π = 绕 5 圈才闭合（周期 12，绕数 5）')
print('② 边长 θ/π 是否有理：2cos(rπ) 是代数整数，且次数 2 时只可能 n∈{5,8,10,12}')
cands = {f'2cos(2π·{j}/{n})': sp.nsimplify(2*sp.cos(2*sp.pi*j/n)) for n in (5,8,10,12) for j in range(1, n) if sp.gcd(j, n) == 1}
for k, c in {1: sp.Integer(0), 2: sp.Rational(-1,3), 3: 3-2*r3, 4: sp.Rational(-1,2)}.items():
    x = 2*c; mp = sp.minimal_polynomial(x, sp.Symbol('t'))
    alg_int = sp.Poly(mp).LC() == 1
    hit = [n for n, v in cands.items() if sp.simplify(v - x) == 0]
    rat_pi = (x in (0, 1, -1, 2, -2)) or bool(hit)
    print(f'   k={k}: 2cosθ={x}  极小多项式={mp}  代数整数={alg_int}  二次分圆值命中={hit or "否（有理值另判）"}  ⟹ θ/π {"有理" if rat_pi else "无理"}')
print('③ 连分数（Lagrange：二次无理数 ⟺ 连分数最终周期）')
for name, x in {'3−2√3': 3-2*r3, '3+2√3': 3+2*r3, '√3': r3, '2+√3': 2+r3}.items():
    print(f'   {name} =', sp.continued_fraction_periodic(*{'3−2√3': (3,1,12,-1), '3+2√3': (3,1,12,1), '√3': (0,1,3,1), '2+√3': (2,1,3,1)}[name]), '  ≈', sp.N(x, 12))
print('   单位 (2+√3)：范数', sp.expand((2+r3)*(2-r3)), '· 3+2√3 = √3·(2+√3)：', sp.simplify(r3*(2+r3) - (3+2*r3)) == 0)
