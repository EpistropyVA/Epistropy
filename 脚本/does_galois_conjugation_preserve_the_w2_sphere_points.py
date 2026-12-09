"""Galois 共轭（√2↦−√2 · √3↦−√3 · 两者）作用于维度树附录 A 的 7 点 S² 坐标：像是否仍落在构型里。
辖域：sympy 精确，7 点逐一比对；只测点集是否保持，不测其他对称。"""
import sympy as sp
s2, s3, s6 = sp.sqrt(2), sp.sqrt(3), sp.sqrt(6)
P = {"e7": (0, 0, 1), "e1": (0, 2*s2/3, -sp.Rational(1, 3)), "e2": (s6/3, -s2/3, -sp.Rational(1, 3)),
     "e4": (-s6/3, -s2/3, -sp.Rational(1, 3)), "e3": (s2/2, s6/6, -1/s3), "e5": (-s2/2, s6/6, -1/s3),
     "e6": (0, -s6/3, -1/s3)}
a, b = sp.symbols("a b")
def conj(v, f2, f3):
    return tuple(sp.nsimplify(sp.simplify(c.subs({sp.sqrt(6): f2*f3*a*b, sp.sqrt(2): f2*a, sp.sqrt(3): f3*b}).subs({a: s2, b: s3}))) for c in v)
pts = {k: tuple(sp.simplify(c) for c in v) for k, v in P.items()}
for name, f2, f3 in [("√2↦−√2", -1, 1), ("√3↦−√3", 1, -1), ("both", -1, -1)]:
    img = {k: conj(v, f2, f3) for k, v in pts.items()}
    where = {k: next((j for j, w in pts.items() if all(sp.simplify(x - y) == 0 for x, y in zip(img[k], w))), "离开构型")
             for k in pts}
    print(name, where)
