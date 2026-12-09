# 抽核冷读 #4：维度树 §2D 二面角表。7 条 Fano 线各张一平面（Base/Hub 过原点；Circle 取 e3,e5,e6 所在平面），21 对平面夹角计数
import sympy as sp, itertools
from collections import Counter
r2, r3, r6 = sp.sqrt(2), sp.sqrt(3), sp.sqrt(6)
P = {'e7': (0,0,1), 'e1': (0,2*r2/3,-sp.Rational(1,3)), 'e2': (r6/3,-r2/3,-sp.Rational(1,3)), 'e4': (-r6/3,-r2/3,-sp.Rational(1,3)),
     'e3': (r2/2,r6/6,-1/r3), 'e5': (-r2/2,r6/6,-1/r3), 'e6': (0,-r6/3,-1/r3)}
V = {k: sp.Matrix(v) for k, v in P.items()}
L = {'L1(Base e1e2e3)': ('e1','e2','e3'), 'L2(Base e1e4e5)': ('e1','e4','e5'), 'L3(Base e2e4e6)': ('e2','e4','e6'),
     'L4(Hub e1e6e7)': ('e1','e6','e7'), 'L5(Hub e2e5e7)': ('e2','e5','e7'), 'L6(Hub e4e3e7)': ('e4','e3','e7'), 'L7(Circle e3e5e6)': ('e3','e5','e6')}
def normal(t):
    a, b, c = (V[x] for x in t)
    n = (b - a).cross(c - a); return n / sp.sqrt(n.dot(n))
for k, t in L.items():
    a, b, c = (V[x] for x in t)
    print(k, '过原点' if sp.simplify(sp.Matrix.hstack(a, b, c).det()) == 0 else '不过原点')
N = {k: normal(t) for k, t in L.items()}
cnt = Counter(); kinds = Counter()
typ = lambda k: k.split('(')[1].split()[0]
for a, b in itertools.combinations(L, 2):
    c = sp.nsimplify(sp.simplify(abs(N[a].dot(N[b]))))
    ang = sp.nsimplify(sp.acos(c) * 180 / sp.pi)
    cnt[str(c)] += 1; kinds[(str(c), '-'.join(sorted((typ(a), typ(b)))))] += 1
print('|cos| 计数（锐角）：', dict(cnt), '合计', sum(cnt.values()))
for k, v in sorted(kinds.items()): print('  ', k, v)
