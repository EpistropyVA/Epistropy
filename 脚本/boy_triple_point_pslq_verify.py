"""
算什么
    把 boy_triple_point_closed_form.py 中 PSLQ 吐出的四条候选关系逐条代回核验，
    并在更高精度上重跑 PSLQ，判定哪些是真代数关系、哪些是容差内的伪关系。

为何必须做
    PSLQ 在精度不足时返回容差内的伪关系。可信性判据: 次数 n、系数量级 10^d 的
    关系需要位数 >> n*d。本脚本用两条独立手段判真伪:
      (a) 代回残差: 真关系残差应落在工作精度量级，伪关系残差远大于它
      (b) 提精度重跑: 真关系在更高精度下不变，伪关系会换一组系数或消失

辖域
    只判"这些整系数关系是否成立"，不判它们是否有几何来源。
    即使某条为真，"为什么是这个多项式"仍未答，不得据此承重。
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')

from mpmath import mp, mpf, mpc, sqrt, exp, pi, acos, fabs, nstr, pslq, mpmathify

SQRT5_ = None
ZETA_ = None


def setup():
    global SQRT5_, ZETA_
    SQRT5_ = sqrt(5)
    ZETA_ = exp(2j * pi / 3)


def kusner_F(w):
    D = w**6 + SQRT5_ * w**3 - 1
    g1 = -mpf(3) / 2 * ((w * (1 - w**4)) / D).imag
    g2 = -mpf(3) / 2 * ((w * (1 + w**4)) / D).real
    g3 = ((1 + w**6) / D).imag - mpf(1) / 2
    g = g1*g1 + g2*g2 + g3*g3
    return (g1/g, g2/g, g3/g)


def cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]


def unit(a):
    n = sqrt(dot(a, a))
    return (a[0]/n, a[1]/n, a[2]/n)


def cos_theta(dps):
    """在给定精度下提取 cos(theta)。逼近半径 1e-(dps/3)，差分步长再低 dps/3 位。"""
    mp.dps = dps + 30
    setup()
    t_plus = (3 - SQRT5_) / 2
    r0 = t_plus ** (mpf(1) / 3)
    w0 = mpc(r0, 0)
    eps = mpf(10) ** (-(dps // 3))
    h = eps * mpf(10) ** (-(dps // 3))
    Fu = [(a - b) / (2*h) for a, b in zip(kusner_F(w0 + eps + h), kusner_F(w0 + eps - h))]
    Fv = [(a - b) / (2*h) for a, b in zip(kusner_F(w0 + eps + 1j*h), kusner_F(w0 + eps - 1j*h))]
    n = unit(cross(tuple(Fu), tuple(Fv)))
    return fabs(n[2])


OUT = []


def say(s=""):
    print(s)
    OUT.append(s)


# ------------------------------------------------------------ 精度阶梯
say("=" * 74)
say("步骤 1 · cos(theta) 在三档精度下提取，取相互一致的位数为可信位")
say("=" * 74)
c60 = cos_theta(60)
c120 = cos_theta(120)
c200 = cos_theta(200)
mp.dps = 230
say(f"  dps=60 档  : {nstr(c60, 50)}")
say(f"  dps=120 档 : {nstr(c120, 50)}")
say(f"  dps=200 档 : {nstr(c200, 50)}")
d1 = fabs(c120 - c60)
d2 = fabs(c200 - c120)
say(f"  |120档-60档|  = {nstr(d1, 5)}   ~ 一致 {int(-mp.log10(d1))} 位")
say(f"  |200档-120档| = {nstr(d2, 5)}   ~ 一致 {int(-mp.log10(d2))} 位")
TRUST = int(-mp.log10(d2)) - 5
say(f"  => 可信位数取 {TRUST}")
say()

mp.dps = TRUST
C = +c200
C2 = +(C * C)
TAN2 = +((1 - C2) / C2)
DOTV = +((3 * C2 - 1) / 2)

say(f"cos(theta)   = {nstr(C, min(TRUST, 60))}")
say(f"cos^2(theta) = {nstr(C2, min(TRUST, 60))}")
say()

# ------------------------------------------------------------ 代回核验
say("=" * 74)
say("步骤 2 · 上一脚本的四条候选关系逐条代回")
say("=" * 74)
say("残差判据: 真关系残差 ~ 10^-可信位；伪关系残差远大于它。")
say()

CANDS = [
    ("cos(theta)",   C,     [-9532137, 10197100, 7758074, 22184231, -26768708]),
    ("cos^2(theta)", C2,    [45, -171, 111, -49]),
    ("tan^2(theta)", TAN2,  [-64, -96, -36, 45]),
    ("两两内积 d",    DOTV,  [5, 255, -93, 49]),
]

for name, v, coeffs in CANDS:
    resid = sum(mpf(c) * v**i for i, c in enumerate(coeffs))
    scale = max(fabs(mpf(c)) * fabs(v)**i for i, c in enumerate(coeffs))
    rel = fabs(resid) / scale
    verdict = "真" if rel < mpf(10) ** (-(TRUST - 10)) else "伪"
    say(f"--- {name} ---")
    say(f"    系数    = {coeffs}")
    say(f"    残差    = {nstr(resid, 8)}")
    say(f"    相对残差 = {nstr(rel, 8)}")
    say(f"    判定    = {verdict}")
    say()

# ------------------------------------------------------------ 高精度重跑
say("=" * 74)
say("步骤 3 · 在可信位全量上重跑 PSLQ（真关系应复现同一组系数）")
say("=" * 74)

for name, v, old in CANDS:
    say(f"--- {name} ---")
    hit = None
    for deg in range(2, 9):
        r = pslq([v**i for i in range(deg + 1)], maxcoeff=10**12, maxsteps=50000)
        if r:
            hit = (deg, r)
            break
    if hit:
        same = (list(hit[1]) == list(old) or
                list(hit[1]) == [-c for c in old])
        say(f"    高精度 PSLQ -> 次数 {hit[0]}, 系数 {hit[1]}")
        say(f"    与低精度结果一致? {'是' if same else '否 -> 低精度那条是伪关系'}")
    else:
        say(f"    高精度 PSLQ -> 未找到（次数<=8, 系数<=1e12）")
        say(f"    => 低精度给出的 {old} 是容差内的伪关系")
    say()

say("=" * 74)
say("读数")
say("=" * 74)
say("全部判伪 => theta 不是次数<=8 的代数数，与 arccos(1/sqrt3) 接近属撞脸。")
say("有一条判真 => 该关系可登记为读数，但'为什么是这个多项式'仍未答，")
say("             未推导前不得承重（按住不焊）。")

with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
