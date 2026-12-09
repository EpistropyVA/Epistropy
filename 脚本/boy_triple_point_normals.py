"""
算什么
    Bryant-Kusner Boy 曲面（Willmore 能量 12pi 的 RP^2 -> R^3 浸入）三重点处
    三张切平面的单位法向，及其两两内积与对 C3 轴的极角。

判定
    待检命题: 三法向两两正交，等价于极角 theta = arccos(1/sqrt3) = 54.7356 度。
    正交 <=> cos^2 theta - (1/2) sin^2 theta = 0 <=> tan^2 theta = 2。
    等价性依赖三法向方位角两两相差 120 度，该条件由 C3 对称性给出，脚本第 1 步先验它。

辖域
    结论只覆盖 Bryant-Kusner 这一个浸入（Willmore 极小代表元）。
    Boy 曲面的其他浸入（Apery 代数版、Morin 版）度量不同，本读数不外推。
    正交性是度量性质，不是拓扑性质：同伦的浸入可给出不同角度。

参数化（Kusner）
    w in C, |w| <= 1，D = w^6 + sqrt5 w^3 - 1
    g1 = -(3/2) Im[ w(1-w^4)/D ]
    g2 = -(3/2) Re[ w(1+w^4)/D ]
    g3 =        Im[ (1+w^6)/D ] - 1/2
    g  = g1^2+g2^2+g3^2 ,  (x,y,z) = (g1,g2,g3)/g      # 单位球面反演

三重点定位（非数值搜索，是解析根）
    D = 0 <=> t = w^3 满足 t^2 + sqrt5 t - 1 = 0 <=> t = (-sqrt5 +- 3)/2
    t_+ = (3-sqrt5)/2 = phi^-2 ~ 0.381966  -> |w| = phi^(-2/3) ~ 0.72549，圆盘内
    t_- = -(3+sqrt5)/2 = -phi^2            -> |w| ~ 1.3785，圆盘外（与 t_+ 互为 w -> -1/conj(w) 对径像）
    故圆盘内恰三个极点，被 C3 循环置换；g -> inf 经反演落到原点
    => 三重点 = 原点，三个原像 = 这三个极点。
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')

from mpmath import mp, mpf, mpc, sqrt, exp, pi, cos, sin, acos, fabs, chop

mp.dps = 60

SQRT5 = sqrt(5)
ZETA = exp(2j * pi / 3)          # exp(2 pi i / 3)


def kusner_g(w):
    """返回 (g1, g2, g3)，均为实数。"""
    D = w**6 + SQRT5 * w**3 - 1
    g1 = -mpf(3) / 2 * ((w * (1 - w**4)) / D).imag
    g2 = -mpf(3) / 2 * ((w * (1 + w**4)) / D).real
    g3 = ((1 + w**6) / D).imag - mpf(1) / 2
    return (g1, g2, g3)


def kusner_F(w):
    """RP^2 -> R^3 浸入点。"""
    g1, g2, g3 = kusner_g(w)
    g = g1 * g1 + g2 * g2 + g3 * g3
    return (g1 / g, g2 / g, g3 / g)


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def norm(a):
    return sqrt(dot(a, a))


def unit(a):
    n = norm(a)
    return (a[0] / n, a[1] / n, a[2] / n)


def normal_at(w, h=None):
    """有限差分求单位法向。w = u + i v。"""
    if h is None:
        h = mpf(10) ** (-mp.dps // 3)
    Fu = [(a - b) / (2 * h) for a, b in zip(kusner_F(w + h), kusner_F(w - h))]
    Fv = [(a - b) / (2 * h) for a, b in zip(kusner_F(w + 1j * h), kusner_F(w - 1j * h))]
    return unit(cross(tuple(Fu), tuple(Fv)))


def fmt(v, d=12):
    return "(" + ", ".join(mp.nstr(c, d) for c in v) + ")"


OUT = []


def say(s=""):
    print(s)
    OUT.append(s)


# ---------------------------------------------------------------- 步骤 1
say("=" * 74)
say("步骤 1 · C3 对称性自检（若不过，说明所用 Kusner 公式记错，后续读数全部作废）")
say("=" * 74)
say("待检: F(zeta w) = R_z(120 度) F(w)，即绕 g3 轴转 120 度")

max_dev = mpf(0)
for wt in [mpc(0.3, 0.1), mpc(-0.5, 0.25), mpc(0.11, -0.62), mpc(0.8, 0.05)]:
    x, y, z = kusner_F(wt)
    X, Y, Z = kusner_F(ZETA * wt)
    c, s = cos(2 * pi / 3), sin(2 * pi / 3)
    # 解析预测: g2 + i g1 -> zeta (g2 + i g1)，g3 不变
    #   令 A = g2（第 2 分量）, B = g1（第 1 分量）；旋转后 A' = cA - sB, B' = sA + cB
    A, B = y, x
    Ap, Bp = c * A - s * B, s * A + c * B
    dev = max(fabs(X - Bp), fabs(Y - Ap), fabs(Z - z))
    max_dev = max(max_dev, dev)
    say(f"  w = {mp.nstr(wt, 8)}   偏差 = {mp.nstr(dev, 5)}")

say(f"最大偏差 = {mp.nstr(max_dev, 5)}")
C3_OK = max_dev < mpf(10) ** (-mp.dps + 10)
say(f"判定: {'通过' if C3_OK else '不通过'}  -> C3 绕 g3 轴，三原像方位角两两相差 120 度")
if not C3_OK:
    say("!! C3 自检失败，停止。")
    sys.exit(1)

# ---------------------------------------------------------------- 步骤 2
say()
say("=" * 74)
say("步骤 2 · 三重点定位（解析根，非搜索）")
say("=" * 74)
t_plus = (3 - SQRT5) / 2
r0 = t_plus ** (mpf(1) / 3)
say(f"t_+ = (3-sqrt5)/2 = {mp.nstr(t_plus, 20)}")
say(f"r0  = t_+^(1/3)   = {mp.nstr(r0, 20)}   (圆盘内, r0 < 1)")
poles = [r0 * ZETA**k for k in range(3)]
for k, wk in enumerate(poles):
    Dk = wk**6 + SQRT5 * wk**3 - 1
    say(f"  w_{k} = {mp.nstr(wk, 12)}   |D(w_k)| = {mp.nstr(abs(Dk), 5)}")
say()
say("极点邻域像点（应趋于原点）:")
for eps in [mpf(10)**-3, mpf(10)**-6, mpf(10)**-9]:
    P = kusner_F(poles[0] + eps)
    say(f"  eps = {mp.nstr(eps,3)}   |F| = {mp.nstr(norm(P), 8)}")

# ---------------------------------------------------------------- 步骤 3
say()
say("=" * 74)
say("步骤 3 · 极点处法向极限（多方向 x 多半径逼近，检验收敛且与方向无关）")
say("=" * 74)

AXIS = (mpf(0), mpf(0), mpf(1))     # C3 轴 = g3 轴
limits = []

for k, wk in enumerate(poles):
    say(f"--- 原像 w_{k} = {mp.nstr(wk, 12)} ---")
    samples = []
    for eps in [mpf(10)**-4, mpf(10)**-6, mpf(10)**-8]:
        row = []
        for j in range(6):
            wdir = exp(1j * pi * j / 3)
            n = normal_at(wk + eps * wdir)
            # 法向有符号歧义（RP^2 不可定向）；统一取 n_z >= 0 一侧比较
            if n[2] < 0:
                n = (-n[0], -n[1], -n[2])
            row.append(n)
            samples.append(n)
        spread = max(norm((a[0]-row[0][0], a[1]-row[0][1], a[2]-row[0][2])) for a in row)
        say(f"  eps = {mp.nstr(eps,3)}   方向间最大差 = {mp.nstr(spread, 6)}   n = {fmt(row[0], 14)}")
    nlim = samples[-1]
    limits.append(nlim)
    th = acos(min(mpf(1), fabs(dot(nlim, AXIS))))
    say(f"  极限法向 n_{k} = {fmt(nlim, 16)}")
    say(f"  对 C3 轴极角 theta = {mp.nstr(th * 180 / pi, 12)} 度   cos theta = {mp.nstr(fabs(dot(nlim,AXIS)), 16)}")
    say()

# ---------------------------------------------------------------- 步骤 4
say("=" * 74)
say("步骤 4 · 判定")
say("=" * 74)

TARGET_COS = 1 / sqrt(3)
TARGET_DEG = acos(TARGET_COS) * 180 / pi
say(f"待检目标: theta = arccos(1/sqrt3) = {mp.nstr(TARGET_DEG, 12)} 度  <=>  三法向两两正交")
say()

say("A · 两两内积（正交 <=> 全部为 0）:")
worst = mpf(0)
for i in range(3):
    for j in range(i + 1, 3):
        d = dot(limits[i], limits[j])
        worst = max(worst, fabs(d))
        say(f"  n_{i} . n_{j} = {mp.nstr(d, 14)}   夹角 = {mp.nstr(acos(max(mpf(-1),min(mpf(1),d)))*180/pi, 10)} 度")
say(f"  最大 |内积| = {mp.nstr(worst, 10)}")
say()

say("B · 极角:")
degs = []
for k, n in enumerate(limits):
    th = acos(min(mpf(1), fabs(dot(n, AXIS)))) * 180 / pi
    degs.append(th)
    say(f"  theta_{k} = {mp.nstr(th, 12)} 度   与目标差 = {mp.nstr(th - TARGET_DEG, 8)} 度")
say()

say("C · 方位角（验 120 度均分，即等价性的前提）:")
from mpmath import atan2
azs = []
for k, n in enumerate(limits):
    az = atan2(n[1], n[0]) * 180 / pi
    azs.append(az)
    say(f"  phi_{k} = {mp.nstr(az, 12)} 度")
say()

TOL = mpf(10) ** -20
ORTHO = worst < TOL
say("-" * 74)
if ORTHO:
    say("判定 = 是。三法向两两正交，极角 = arccos(1/sqrt3)。")
    say("     => 三重点的三轴与 star(e7) 三轴角度一致，映射的这一必要条件通过。")
    say("     注意: 通过的是必要条件，不是同一性证明。")
else:
    say("判定 = 否。三法向不正交。")
    say(f"     实测极角 {mp.nstr(degs[0], 10)} 度 != 目标 {mp.nstr(TARGET_DEG, 10)} 度")
    say("     => 两边只是都带 C3，同形不同物。按预先约定，该映射当场撤。")
say("-" * 74)
say()
say("辖域重申: 本读数只覆盖 Bryant-Kusner 浸入。角度是度量量，不是拓扑不变量，")
say("          换一个 Boy 曲面浸入可得别的角度，本结论不外推到 Boy 曲面全体。")

with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
