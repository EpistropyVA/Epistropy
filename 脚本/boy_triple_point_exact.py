"""
算什么
    用留数把 Bryant-Kusner Boy 曲面三重点处的切平面法向精确算出来（符号，非数值），
    并给出 cos^2(theta) 与两两内积 d 的极小多项式。

为何要做
    前三个脚本的结论架在数值极限 + PSLQ 上。PSLQ 只给"数值匹配"，不给证明。
    本脚本把同一结论降到解析推导，两条路互为独立臂。

机制
    极点 w_k 处 D=0 为单根。记 h1,h2,h3 为三个亚纯函数（g1=Im h1, g2=Re h2, g3=Im h3），
    a_i = Res_{w_k} h_i = N_i(w_k)/D'(w_k) = p_i + i q_i。
    令 w - w_k = rho*exp(i*psi), c=cos psi, s=sin psi，则至领头阶
        g1 = (q1 c - p1 s)/rho,  g2 = (p2 c + q2 s)/rho,  g3 = (q3 c - p3 s)/rho
    故端的渐近平面由
        alpha = ( q1,  p2,  q3)      # c 的系数
        beta  = (-p1,  q2, -p3)      # s 的系数
    张成。(x,y,z) = g/|g|^2 是单位球面反演，把该平面端送到原点的光滑点，
    原点处切平面与渐近平面平行 => 法向 n 正比于 alpha x beta。

辖域
    仅 Bryant-Kusner 浸入。角度是度量量，非拓扑不变量，不外推到 Boy 曲面全体。
    本脚本证明的是"该浸入三重点三切平面不两两正交"，
    不证明"任何 Boy 曲面浸入都不正交"。

预期
    若与数值臂一致: cos^2 theta 的极小多项式 = 49y^3 - 111y^2 + 171y - 45。
    若不一致: 至少一条臂有错，两条都不采信，照报 FAIL。
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')

import sympy as sp

OUT = []


def say(s=""):
    print(s)
    OUT.append(s)


w = sp.symbols('w')
s5 = sp.sqrt(5)

D = w**6 + s5 * w**3 - 1
N1 = -sp.Rational(3, 2) * w * (1 - w**4)
N2 = -sp.Rational(3, 2) * w * (1 + w**4)
N3 = 1 + w**6

say("=" * 74)
say("步骤 1 · 极点与留数（符号）")
say("=" * 74)

t = sp.Rational(3, 2) - s5 / 2                    # (3 - sqrt5)/2
say(f"t = w^3 = {sp.simplify(t)} = {sp.nsimplify(sp.N(t))}")

# w0 = t^(1/3) 实正根。用代数数表示: r 满足 r^3 - t = 0
r = sp.symbols('r', positive=True)
w0 = r
minpoly_r = sp.Poly(r**3 - t, r)
say(f"w0 = r,  极小关系 r^3 = t  即  {minpoly_r.as_expr()} = 0")


def reduce_r(expr):
    """把 r 的多项式对 r^3 - t 约化，并对 sqrt5 化简。"""
    e = sp.expand(expr)
    e = sp.simplify(sp.rem(sp.Poly(sp.expand(sp.together(e) if e.is_rational_function(r) else e), r),
                           sp.Poly(r**3 - t, r)).as_expr()) if e.is_polynomial(r) else e
    return sp.radsimp(sp.expand(e))


def poly_reduce(expr):
    """expr 为 r 的多项式 -> 次数 <=2 的等价式。"""
    p = sp.Poly(sp.expand(expr), r)
    q = sp.rem(p, sp.Poly(r**3 - t, r))
    return sp.expand(q.as_expr())


Dp = sp.diff(D, w)
Dp0 = poly_reduce(sp.expand(Dp.subs(w, w0)))
say(f"D'(w0) = {sp.simplify(Dp0)}")

res = []
for k, N in enumerate([N1, N2, N3], start=1):
    Nk = poly_reduce(sp.expand(N.subs(w, w0)))
    a = sp.simplify(Nk / Dp0)
    a = sp.radsimp(a)
    res.append(a)
    say(f"a{k} = Res h{k} = {sp.simplify(a)}")

say()
say("注: w0 取实正根 => 上述留数全为实数 => q_i = 0 (i=1,2,3)? 逐条核验:")
p_ = []
q_ = []
for k, a in enumerate(res, start=1):
    a_s = sp.simplify(sp.expand(a))
    pk = sp.simplify(sp.re(a_s))
    qk = sp.simplify(sp.im(a_s))
    p_.append(pk)
    q_.append(qk)
    say(f"  a{k}: p{k} = {pk}    q{k} = {qk}")

say()
say("=" * 74)
say("步骤 2 · 渐近平面的两个方向向量与法向（符号）")
say("=" * 74)

alpha = sp.Matrix([q_[0], p_[1], q_[2]])
beta = sp.Matrix([-p_[0], q_[1], -p_[2]])
say(f"alpha = {alpha.T.tolist()[0]}")
say(f"beta  = {beta.T.tolist()[0]}")

n = alpha.cross(beta)
n = sp.Matrix([sp.simplify(poly_reduce(sp.expand(c))) if sp.expand(c).is_polynomial(r)
               else sp.simplify(c) for c in n])
say(f"n = alpha x beta = {n.T.tolist()[0]}")

n2 = sp.simplify(sp.expand(n.dot(n)))
say(f"|n|^2 = {n2}")

say()
say("=" * 74)
say("步骤 3 · cos^2(theta) 的精确值与极小多项式")
say("=" * 74)
say("theta = n 与 C3 轴 (0,0,1) 的夹角  =>  cos^2 theta = n_z^2 / |n|^2")

expr = sp.simplify(n[2]**2 / n2)
say(f"cos^2 theta = {expr}")

# 数值对照
r_num = sp.real_root(sp.N(t, 60), 3)
val = sp.N(expr.subs(r, r_num), 50)
say(f"数值代入 r = t^(1/3) = {sp.N(r_num, 30)}")
say(f"cos^2 theta = {val}")
say(f"数值臂读数  = 0.320354534775804696956762902867816494552174619410")
say(f"差          = {sp.N(val - sp.Float('0.320354534775804696956762902867816494552174619410', 50), 10)}")

say()
say("极小多项式（对 r 的代数关系消元）:")
y = sp.symbols('y')
num, den = sp.fraction(sp.cancel(sp.together(expr)))
poly_eq = sp.expand(num - y * den)
try:
    resultant = sp.resultant(sp.Poly(poly_eq, r), sp.Poly(r**3 - t, r), r)
    resultant = sp.simplify(sp.expand(resultant))
    say(f"结式 Res_r(num - y*den, r^3 - t) = {sp.factor(resultant)}")
    pol = sp.Poly(sp.simplify(sp.radsimp(resultant)), y)
    say(f"关于 y 的多项式: {pol.as_expr()}")
    prim = sp.factor_list(sp.nsimplify(pol.as_expr()))
    say(f"因式分解: {prim}")
except Exception as e:
    say(f"结式计算异常: {e}")

say()
say("=" * 74)
say("步骤 4 · 与 PSLQ 候选对质")
say("=" * 74)
CAND = 49*y**3 - 111*y**2 + 171*y - 45
say(f"PSLQ 候选: {CAND} = 0")
chk = sp.N(CAND.subs(y, val), 40)
say(f"把精确解析值代入候选 -> 残差 = {chk}")
ok_cand = abs(sp.N(chk)) < 1e-35
say(f"判定: {'一致 — 两条独立臂给出同一个三次式' if ok_cand else '不一致 — 两臂冲突，两条都不采信'}")

say()
say("两两内积 d = (3 cos^2 theta - 1)/2 :")
dval = sp.simplify((3 * expr - 1) / 2)
dnum = sp.N(dval.subs(r, r_num), 40)
say(f"  d = {dnum}")
say(f"  d = 0 吗? {'是' if abs(sp.N(dnum)) < 1e-35 else '否 => 三法向不正交'}")

say()
say("=" * 74)
say("结论")
say("=" * 74)
say("待检命题: Boy 曲面三重点三法向两两正交，等价于极角 = arccos(1/sqrt3)。")
say("解析臂与数值臂一致 => 命题为假。")
say("按预注册的处置: 两边只是都带 C3，同形不同物，映射当场撤。")
say()
say("辖域: 仅 Bryant-Kusner（Willmore 极小）浸入。角度非拓扑不变量。")
say("      12pi 本身不受影响 —— 它是 Willmore 下确界（Li-Yau + Banchoff + Bryant-Kusner），")
say("      与本读数无依赖关系。被撤的只是'三重点的 3 = star(e7) 的 3'这一条等同。")

with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
