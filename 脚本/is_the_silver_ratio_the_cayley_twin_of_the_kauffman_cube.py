# 一次性：r2 与 A^3 是否为同一 Cayley 变换在 t 与 it 上的像；两个 3 是否互为倒数的两读
import sympy as sp
f = lambda t: sp.simplify((1+t)/(1-t))
A3 = sp.Rational(1,3) - sp.I*2*sp.sqrt(2)/3          # W² §5.2.3
r2 = 3 + 2*sp.sqrt(2)
t = 1/sp.sqrt(2)
print("f(1/√2) == r2:", sp.simplify(f(t) - r2) == 0)
print("f(i/√2) == 1/A3:", sp.simplify(sp.expand_complex(f(sp.I*t) - 1/A3)) == 0)
print("f(i√2) == -A3:", sp.simplify(sp.expand_complex(f(sp.I*sp.sqrt(2)) + A3)) == 0)
th = sp.acos(sp.Rational(1,3))
print("sec+tan(θ_A) == r2:", sp.simplify(1/sp.cos(th) + sp.tan(th) - r2) == 0)
print("cos θ_A · cosh(log r2) == 1:", sp.simplify(sp.Rational(1,3) * (r2 + 1/r2)/2) == 1)
# 1/d = (d'-1)/(d'+1) 的正整数解
print([(d, dp) for dp in range(2, 200) for d in range(1, 200) if sp.Rational(1, d) == sp.Rational(dp-1, dp+1)])
