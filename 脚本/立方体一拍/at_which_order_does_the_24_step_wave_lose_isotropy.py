"""24 步影子上的最简波动，长波速度是多少、各向异性从第几阶开始。

对象：步集 S 上的两步递推 u(t+1) + u(t−1) = 2·λ(k)·u(t)，λ(k) := 平均_s cos(k·s) ⟹ 色散 cos ω = λ(k)。
三个步集（3D，棱长单位）：
  H24 : 24-胞沿 𝟙 的影子（轴 6×1 · 半体对角 8×2 · 零 ×2）
  SC6 : 只轴向相邻
  Q27 : 3D 每轴 (1/6, 2/3, 1/6) 乘积步
读数：ω² 按 |k| 展开到 k⁶；沿 轴／面对角／体对角 三个方向各取系数；各向异性 = 三方向系数不全等的最低阶。
预注册：
  W1 H24 长波速度 c = 1/2（ω² 首项 k²/4），三方向相同
  W2 H24 的 k⁴ 项三方向相同（各向异性不在 k⁴）
  W3 H24 的 k⁶ 项三方向不同（各向异性自 k⁶ 起，即 δc/c ∝ (kℓ)⁴）
  W4 SC6 的 k⁴ 项三方向不同（证伪臂：若 SC6 也过 k⁴，判据失灵）
  W5 SC6 与 Q27 长波速度 = 1/√3
"""
import itertools
import sympy as sp

t = sp.symbols('t', positive=True)
half = sp.Rational(1, 2)
B = sp.Matrix([[1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]]) / 2

def h24():
    S = []
    for i in range(4):
        for sg in (1, -1):
            v = [0] * 4; v[i] = sg; S.append(tuple(v))
    S += [tuple(half * c for c in s) for s in itertools.product((1, -1), repeat=4)]
    return [(tuple(B * sp.Matrix(s)), sp.Rational(1, 24)) for s in S]

def sc6():
    out = []
    for i in range(3):
        for sg in (1, -1):
            v = [0] * 3; v[i] = sg; out.append((tuple(v), sp.Rational(1, 6)))
    return out

def q27():
    q = sp.Rational(1, 6); out = []
    for s in itertools.product((-1, 0, 1), repeat=3):
        w = sp.Integer(1)
        for c in s:
            w *= q if c else 1 - 2 * q
        out.append((s, w))
    return out

dirs = {'轴': (1, 0, 0), '面对角': (1, 1, 0), '体对角': (1, 1, 1)}

def omega2_series(steps, u):
    n = sp.sqrt(sum(c * c for c in u))
    lam = sum(w * sp.cos(t * sum(sp.Rational(a) * b for a, b in zip(u, p)) / n) for p, w in steps)
    lam_ser = sp.series(lam, t, 0, 8).removeO()
    # cos ω = λ ⟹ ω² = (acos λ)²，逐阶解
    a2, a4, a6 = sp.symbols('a2 a4 a6')
    w2 = a2 * t ** 2 + a4 * t ** 4 + a6 * t ** 6
    cosw = 1 - w2 / 2 + w2 ** 2 / 24 - w2 ** 3 / 720
    diff = sp.expand(cosw - lam_ser)
    sol = sp.solve([diff.coeff(t, 2), diff.coeff(t, 4), diff.coeff(t, 6)], [a2, a4, a6], dict=True)[0]
    return sp.nsimplify(sol[a2]), sp.nsimplify(sol[a4]), sp.nsimplify(sol[a6])

res = {}
for name, st in (('H24', h24()), ('SC6', sc6()), ('Q27', q27())):
    res[name] = {d: omega2_series(st, u) for d, u in dirs.items()}
    print(f"== {name} ==")
    for d, (c2, c4, c6) in res[name].items():
        print(f"  沿{d}: ω² = {c2}·k² + ({c4})·k⁴ + ({c6})·k⁶")

def same(name, idx):
    vals = {res[name][d][idx] for d in dirs}
    return len(vals) == 1

print("W1", "PASS" if same('H24', 0) and res['H24']['轴'][0] == sp.Rational(1, 4) else "FAIL")
print("W2", "PASS" if same('H24', 1) else "FAIL")
print("W3", "PASS" if not same('H24', 2) else "FAIL")
print("W4", "PASS" if not same('SC6', 1) else "FAIL（证伪臂没开火）")
print("W5", "PASS" if res['SC6']['轴'][0] == sp.Rational(1, 3) and res['Q27']['轴'][0] == sp.Rational(1, 3) else "FAIL")
print("Q27 各向异性最低阶:", "k⁴" if not same('Q27', 1) else ("k⁶" if not same('Q27', 2) else "高于 k⁶"))
c6 = res['H24']
spread = (max(c6[d][2] for d in dirs) - min(c6[d][2] for d in dirs)) / res['H24']['轴'][0]
print("H24 相对各向异性 δ(ω²)/ω² 的 k⁴ 系数（最大−最小）:", sp.nsimplify(spread), "≈", float(spread))
