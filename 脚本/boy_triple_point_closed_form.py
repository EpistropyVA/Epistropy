"""
算什么
    boy_triple_point_normals.py 测得的极角 theta（Bryant-Kusner Boy 曲面三重点
    三法向对 C3 轴的夹角）提到 ~40 位，然后问 cos^2(theta) 有无闭形式。

为何要问
    上一脚本已判定 theta != arccos(1/sqrt3)，即"三法向正交"为假。
    本脚本不重判该结论，只补一件事: 实测值是杂数还是有结构。
    有闭形式 => 是一个真读数，可另行归属；无 => 确认为撞脸，不再追。

辖域
    同上: 仅 Bryant-Kusner 浸入。
    identify() 给出的候选是"数值上匹配"，不是证明；命中须另行推导才可承重。
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')

from mpmath import mp, mpf, mpc, sqrt, exp, pi, acos, fabs, identify, nstr, pslq

mp.dps = 120

SQRT5 = sqrt(5)
ZETA = exp(2j * pi / 3)


def kusner_F(w):
    D = w**6 + SQRT5 * w**3 - 1
    g1 = -mpf(3) / 2 * ((w * (1 - w**4)) / D).imag
    g2 = -mpf(3) / 2 * ((w * (1 + w**4)) / D).real
    g3 = ((1 + w**6) / D).imag - mpf(1) / 2
    g = g1 * g1 + g2 * g2 + g3 * g3
    return (g1 / g, g2 / g, g3 / g)


def cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]


def unit(a):
    n = sqrt(dot(a, a))
    return (a[0]/n, a[1]/n, a[2]/n)


def normal_at(w, h):
    Fu = [(a - b) / (2*h) for a, b in zip(kusner_F(w + h), kusner_F(w - h))]
    Fv = [(a - b) / (2*h) for a, b in zip(kusner_F(w + 1j*h), kusner_F(w - 1j*h))]
    return unit(cross(tuple(Fu), tuple(Fv)))


OUT = []


def say(s=""):
    print(s)
    OUT.append(s)


t_plus = (3 - SQRT5) / 2
r0 = t_plus ** (mpf(1) / 3)
w0 = mpc(r0, 0)

say("=" * 74)
say("步骤 1 · cos(theta) 高精度提取（逼近半径逐级缩小，差分步长恒 << 半径）")
say("=" * 74)

vals = []
for k in [10, 20, 30, 40]:
    eps = mpf(10) ** (-k)
    h = eps * mpf(10) ** (-30)
    n = normal_at(w0 + eps, h)
    c = fabs(n[2])
    vals.append((k, c))
    say(f"  eps = 1e-{k:<3d}  cos(theta) = {nstr(c, 45)}")

# 相邻两级一致的位数即可信位数
c1, c2 = vals[-2][1], vals[-1][1]
agree = -mp.log10(fabs(c1 - c2)) if c1 != c2 else mp.inf
say(f"  末两级一致位数 ~ {int(agree)}")
COS = vals[-1][1]
say()
say(f"cos(theta)   = {nstr(COS, 40)}")
say(f"cos^2(theta) = {nstr(COS**2, 40)}")
THETA = acos(COS) * 180 / pi
say(f"theta        = {nstr(THETA, 40)} 度")
say(f"参照 arccos(1/sqrt3) = {nstr(acos(1/sqrt(3))*180/pi, 20)} 度")
say(f"两两内积 (3c^2-1)/2  = {nstr((3*COS**2-1)/2, 30)}")
say()

say("=" * 74)
say("步骤 2 · 闭形式搜索")
say("=" * 74)
mp.dps = 40   # identify 用可信位数，不用全精度
C = +COS
C2 = +(COS**2)

targets = [("cos(theta)", C), ("cos^2(theta)", C2),
           ("tan^2(theta)", (1 - C2) / C2),
           ("两两内积 d", (3*C2 - 1)/2)]

CONSTS = ['sqrt(2)', 'sqrt(3)', 'sqrt(5)', 'pi', 'log(2)',
          '(1+sqrt(5))/2', 'exp(1)']

for name, v in targets:
    say(f"--- {name} = {nstr(v, 30)} ---")
    r = identify(v)
    say(f"    identify()          -> {r}")
    r2 = identify(v, CONSTS)
    say(f"    identify(+常数表)   -> {r2}")
    # 是否代数数: 找次数 <= 8 的整系数极小多项式
    found = None
    for deg in range(2, 9):
        rel = pslq([v**i for i in range(deg + 1)], maxcoeff=10**8, maxsteps=20000)
        if rel:
            found = (deg, rel)
            break
    say(f"    整系数极小多项式(次数<=8) -> {found if found else '未找到'}")
    say()

say("=" * 74)
say("读数")
say("=" * 74)
say("以上任一栏给出候选，均为数值匹配，须另行推导才可承重（R2: 引判据前先写辖域）。")
say("全部未找到 => theta 在 40 位精度下不是低次代数数、也不是常数表的初等组合")
say("           => 判为杂数，与 arccos(1/sqrt3) 的接近属撞脸，不再追。")

with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
