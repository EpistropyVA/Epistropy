# Galois 共轭在每层上是不是一个正交线性映射；det 多少；像落在哪
# 坐标写成 ℚ(√2,√3) 基 (1,√2,√3,√6) 的有理系数，共轭 ＝ 系数翻号，不经 sympy 化简
from fractions import Fraction as F
import sympy as sp
B = [1, sp.sqrt(2), sp.sqrt(3), sp.sqrt(6)]
def c(q0=0, q2=0, q3=0, q6=0): return (F(q0), F(q2), F(q3), F(q6))
P = {  # 附录 A；-1/√3 = -√3/3 · √6/6 · √2/2
 'e7': (c(), c(), c(1)),
 'e1': (c(), c(q2=F(2,3)), c(F(-1,3))),
 'e2': (c(q6=F(1,3)), c(q2=F(-1,3)), c(F(-1,3))),
 'e4': (c(q6=F(-1,3)), c(q2=F(-1,3)), c(F(-1,3))),
 'e3': (c(q2=F(1,2)), c(q6=F(1,6)), c(q3=F(-1,3))),
 'e5': (c(q2=F(-1,2)), c(q6=F(1,6)), c(q3=F(-1,3))),
 'e6': (c(), c(q6=F(-1,3)), c(q3=F(-1,3))),
}
val = lambda t: sp.nsimplify(sum(sp.Rational(x.numerator, x.denominator)*b for x, b in zip(t, B)))
# 自检：单位长度 ＋ 与附录 A 内积表的两个代表值
for k, v in P.items(): assert sp.simplify(sum(val(x)**2 for x in v) - 1) == 0, k
def g(v, s2, s3):
    return tuple((x[0], s2*x[1], s3*x[2], s2*s3*x[3]) for x in v)
neg = lambda v: tuple(tuple(-y for y in x) for x in v)
allpts = dict(P); allpts.update({'−'+k: neg(v) for k, v in P.items()})
layers = {'T_odd': ['e7','e1','e2','e4'], 'T_even': ['e3','e5','e6']}
for name, (s2, s3) in {'σ2 (√2↦−√2)': (-1,1), 'σ3 (√3↦−√3)': (1,-1), 'σ23 (both)': (-1,-1)}.items():
    print('==', name)
    for L, pts in layers.items():
        V = sp.Matrix([[val(x) for x in P[k]] for k in pts]).T
        W = sp.Matrix([[val(x) for x in g(P[k], s2, s3)] for k in pts]).T
        M = sp.simplify(W * V[:, :3].inv()) if L == 'T_even' else sp.simplify(W[:, 1:] * V[:, 1:].inv())
        lin = sp.simplify(M*V - W) == sp.zeros(*W.shape)
        orth = sp.simplify(M.T*M - sp.eye(3)) == sp.zeros(3, 3)
        imgs = {k: next((n for n, q in allpts.items() if q == g(P[k], s2, s3)), '外') for k in pts}
        print(f'  {L}: M=diag{tuple(M[i,i] for i in range(3))} 对角={M.is_diagonal()} 线性={lin} 正交={orth} det={M.det()} 像={imgs}')
# 定向体积：T_odd 三点 det ∈ ℚ√3（σ₃ 翻号的来由）· T_even 三点 det ＝ ±1
Vodd = sp.Matrix([[val(x) for x in P[k]] for k in ('e1','e2','e4')]).T
Veven = sp.Matrix([[val(x) for x in P[k]] for k in ('e3','e5','e6')]).T
print('det(e1,e2,e4) =', sp.nsimplify(sp.simplify(Vodd.det())), '· det(e3,e5,e6) =', sp.nsimplify(sp.simplify(Veven.det())))
