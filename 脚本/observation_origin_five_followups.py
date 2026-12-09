"""
observation_origin_five_followups.py

算什么：接 `what_closes_around_the_observation_origin.py` 的五个后续问题（W³ 刚性八卦限摆法，T 面集 88 张）。
  Q1  为什么没有「八面体 ＋ 1 或 2 个角尖」：列「1 角 2 轴」面的形状，查角尖面 {v, s₁e₁, s₂e₂}（s = v 的符号）在不在。
  Q2  按面型拆拷贝重数；特别是两个四面体的 8 张「3 角同宇称」大面。对账口：W³ §1.6「刚性 · T 3-胞层奇面 64」。
  Q3  同一个「共线 / 穿心 / 其他」三分，在 W² 实现 A（立方体顶点）、实现 B（§4.5a 鞍面）、W³ 刚性（拷贝 0）
      三套坐标下各是什么（按 Fano 线型：基基中 / 基中 e7 / 中中中）。
  Q4  12 张含原点的面落在哪些过原点的平面上；「原点在面上」的闭链用几张含原点面。
  Q5  每份拷贝的 T_odd（基 ＋ e7）落在哪个宇称的四面体、它的 (000) 落在哪个宇称；
      8 份合起来是否恰好铺满两个四面体的 8 个角点（`互洽:295`「补 (0,0,0) 得星形八面体」）。
辖域：精确整数／有理算术；实现 B 用 sympy 精确根式。
预注册（每条写明哪一格会 FAIL）：
  Q1  角尖面 {v, s_i e_i, s_j e_j} 在 T 里出现 0 张（若 >0 则 FAIL，缺席另有原因）。
  Q2  8 张四面体大面全为重数 1（若有重数 2，则四面体不是「独属面」，FAIL）。
  Q3  三套坐标下「基中 e7」三线都与中心共面（行列式 0）；「中中中」都不与中心共面。
      「基基中」在 W³ 共线、在 B 共大圆、在 A 为非退化且不过中心——若 A 下也过中心则 FAIL。
  Q4  12 张含原点面恰落在 O_h 的 6 张对角镜面 σ_d（x=±y 等）上，每张 2 面；若有面落在坐标面上则 FAIL。
  Q5  T_odd 的宇称 ＝ −(−1)^{wt(b)}，(000) 的宇称与之相反；8 份的 T_odd 并起来恰 8 角点、每角点被 4 份用作 T_odd。
"""
import io
import itertools
from collections import Counter

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
SRC = BASE + "/why_the_rigid_shell_cannot_close_orbit_reading.py"
OUT_PATH = BASE + "/observation_origin_five_followups_results.txt"
_LOG = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


src = io.open(SRC, encoding="utf-8").read()
MARK = "print(" + chr(34) + chr(92) + "n[G1]"
ns = {"itertools": itertools, "Counter": Counter}
exec(compile(src[src.index("def f8mul("):src.index(MARK)], SRC, "exec"), ns)
loc_B, FANO, T, lab, wt = ns["loc_B"], ns["FANO"], ns["T"], ns["lab"], ns["wt"]

fcT = Counter()
fcF = Counter()
for b in range(8):
    for L in T:
        fcT[frozenset(loc_B(b, x)[1:] for x in L)] += 1
    for L in FANO:
        fcF[frozenset(loc_B(b, x)[1:] for x in L)] += 1
FsT = list(fcT)


def is_corner(v):
    return all(c != 0 for c in v)


def par(v):
    return v[0] * v[1] * v[2]


def sub(a, b):
    return tuple(a[i] - b[i] for i in range(3))


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def dot(a, b):
    return sum(a[i] * b[i] for i in range(3))


def degenerate(f):
    p, q, r = sorted(f)
    return cross(sub(q, p), sub(r, p)) == (0, 0, 0)


def origin_in_face(f):
    """原点是否在（闭）三角形 f 上（整数坐标，精确）。"""
    p, q, r = sorted(f)
    if degenerate(f):
        return any(cross(a, b) == (0, 0, 0) and dot(a, b) < 0 for a, b in itertools.combinations(f, 2))
    n = cross(sub(q, p), sub(r, p))
    if dot(n, p) != 0:
        return False
    s = [dot(cross(sub(b, a), sub((0, 0, 0), a)), n) for a, b in ((p, q), (q, r), (r, p))]
    return all(x >= 0 for x in s) or all(x <= 0 for x in s)


log("=" * 78)
log("observation_origin_five_followups")
log("=" * 78)
log(f"复现闸 · T 互异面 {len(FsT)} (期望 88) · FANO 互异面 {len(fcF)} (期望 32)  "
    f"{'PASS' if len(FsT) == 88 and len(fcF) == 32 else 'FAIL'}")

# ── Q1 ──
log()
log("Q1 「1 角 2 轴」面的形状（相对角点 v 的符号 s）：")
shape = Counter()
for f in FsT:
    cs = [v for v in f if is_corner(v)]
    if len(cs) != 1:
        continue
    v = cs[0]
    tags = []
    for a in f:
        if a == v:
            continue
        i = next(k for k in range(3) if a[k] != 0)
        tags.append("同号" if a[i] == v[i] else "反号")
    shape[tuple(sorted(tags))] += 1
log(f"   {dict(shape)}")
tipfaces = 0
for v in itertools.product((1, -1), repeat=3):
    for i, j in itertools.combinations(range(3), 2):
        a = [0, 0, 0]
        a[i] = v[i]
        b = [0, 0, 0]
        b[j] = v[j]
        if frozenset([v, tuple(a), tuple(b)]) in fcT:
            tipfaces += 1
log(f"   角尖面 {{v, s_i e_i, s_j e_j}} 在 T 中出现 {tipfaces} / 24  "
    f"预注册 0：{'PASS' if tipfaces == 0 else 'FAIL'}")

# ── Q2 ──
log()
log("Q2 按面型 × 拷贝重数（T 面集）：")
bytype = Counter()
for f, m in fcT.items():
    nc = sum(1 for v in f if is_corner(v))
    tag = f"{nc}角{3 - nc}轴"
    if degenerate(f):
        tag += "·退化"
    elif origin_in_face(f):
        tag += "·含原点"
    bytype[(tag, m)] += 1
for k, v in sorted(bytype.items()):
    log(f"   {k}: {v}")
big = [f for f in FsT if sum(1 for v in f if is_corner(v)) == 3]
mult_big = Counter(fcT[f] for f in big)
log(f"   四面体大面 {len(big)} 张的重数 = {dict(mult_big)}  预注册全为 1：{'PASS' if set(mult_big) == {1} else 'FAIL'}")
odd = sum(1 for f, m in fcT.items() if m % 2 == 1)
log(f"   T 面集奇重数面 = {odd}  (对账：W³ §1.6「刚性 · T 3-胞层奇面 64」)")

# ── Q3 ──
log()
log("Q3 三套坐标下 Fano 线的三分（按线型）：")
from sympy import sqrt, Rational as R, Matrix


def lt(x):
    return {1: "基", 2: "中", 3: "e7"}[wt(x)]


def line_type(L):
    return "".join(sorted(lt(x) for x in L))


# 实现 A：立方体顶点，x ↦ ((−1)^{c_i})，c = lab[x]（正规基坐标）；互补对对径
def posA(x):
    return tuple(1 - 2 * c for c in lab[x])


# 实现 B：§4.5a 表，按正规基坐标 c 取（表以 e1=(100), e2=(010), e4=(001) 记，c 即该三元组）
TAB_B = {
    (1, 1, 1): (0, 0, 1),
    (1, 0, 0): (0, 2 * sqrt(2) / 3, R(-1, 3)),
    (0, 1, 0): (sqrt(6) / 3, -sqrt(2) / 3, R(-1, 3)),
    (0, 0, 1): (-sqrt(6) / 3, -sqrt(2) / 3, R(-1, 3)),
    (1, 1, 0): (sqrt(2) / 2, sqrt(6) / 6, -1 / sqrt(3)),
    (1, 0, 1): (-sqrt(2) / 2, sqrt(6) / 6, -1 / sqrt(3)),
    (0, 1, 1): (0, -sqrt(6) / 3, -1 / sqrt(3)),
}


def posB(x):
    return TAB_B[tuple(lab[x])]


def posW(x):
    return loc_B(0, x)[1:]


def rel(pts):
    M = Matrix([list(p) for p in pts])
    p, q, r = [Matrix([list(v)]) for v in pts]
    col = (q - p).cross(r - p)
    if all(c.simplify() == 0 for c in col):
        return "共线"
    if M.det().simplify() == 0:
        return "与中心共面"
    return "不与中心共面"


q3 = Counter()
for name, pos in (("A 立方体顶点", posA), ("B 鞍面", posB), ("W³ 刚性·拷贝0", posW)):
    for L in FANO:
        q3[(name, line_type(L), rel([pos(x) for x in sorted(L)]))] += 1
for k, v in sorted(q3.items()):
    log(f"   {k}: {v}")

# ── Q4 ──
log()
thru = [f for f in FsT if not degenerate(f) and origin_in_face(f)]
planes = Counter()
for f in thru:
    p, q, r = sorted(f)
    n = cross(sub(q, p), sub(r, p))
    g = max(abs(c) for c in n)
    from math import gcd
    g = gcd(gcd(abs(n[0]), abs(n[1])), abs(n[2]))
    n = tuple(c // g for c in n)
    if n < tuple(-c for c in n):
        n = tuple(-c for c in n)
    planes[n] += 1
kind = Counter("σ_d 对角镜面" if sorted(abs(c) for c in n) == [0, 1, 1]
               else "坐标面" if sorted(abs(c) for c in n) == [0, 0, 1] else "其他" for n in planes)
log(f"Q4 含原点面 {len(thru)} 张 · 所在平面法向 = {dict(planes)}")
log(f"   平面种类 = {dict(kind)}  预注册「6 张 σ_d，每张 2 面」："
    f"{'PASS' if kind == Counter({'σ_d 对角镜面': 6}) and set(planes.values()) == {2} else 'FAIL'}")

# ── Q5 ──
log()
use_odd = Counter()
ok5 = True
for b in range(8):
    todd = [loc_B(b, x)[1:] for x in range(1, 8) if wt(x) in (1, 3)]
    p_todd = {par(v) for v in todd}
    zero = tuple(s * t for s, t in zip((1, 1, 1), tuple(1 - 2 * c for c in lab[b])))
    pred = -((-1) ** sum(lab[b]))
    ok5 &= p_todd == {pred} and par(zero) == -pred
    for v in todd:
        use_odd[v] += 1
    log(f"Q5 拷贝 b={tuple(lab[b])} wt={sum(lab[b])} · T_odd 宇称 {p_todd} (预测 {{{pred}}}) · "
        f"(000) 位 {zero} 宇称 {par(zero)}")
log(f"   8 份 T_odd 覆盖角点 {len(use_odd)} 个，每角点被用作 T_odd 的份数 = {sorted(set(use_odd.values()))}")
log(f"   预注册：{'PASS' if ok5 and len(use_odd) == 8 and set(use_odd.values()) == {4} else 'FAIL'}")

with io.open(OUT_PATH, "w", encoding="utf-8") as fh:
    fh.write("\n".join(_LOG) + "\n")
log(f"\n结果已写入 {OUT_PATH}")


# ── Q6 · V 的单卦限草图验算（拷贝 000 的卦限：circle 在三根正半轴、远角标 e7、三条经 circle 点延伸的曲线）──
log()
log("Q6 草图验算（拷贝 b=000）")
b0 = next(b for b in range(8) if tuple(lab[b]) == (0, 0, 0))
mids0 = sorted(loc_B(b0, x)[1:] for x in range(8) if wt(x) == 2)
log(f"   S1 拷贝 000 的 circle 三点 = {mids0}  · 距原点² = {[dot(m, m) for m in mids0]}")
far = (1, 1, 1)
who = [(tuple(lab[b]), {0: '000', 1: '基', 2: '中', 3: 'e7'}[wt(x)]) for b in range(8) for x in range(8)
       if loc_B(b, x)[1:] == far]
log(f"   S2 远角 {far} 上：{who}")
log(f"      拷贝 000 自己的 e7 在 {loc_B(b0, next(x for x in range(8) if wt(x) == 3))[1:]}")
for m in mids0:
    other = tuple(2 * m[i] - far[i] for i in range(3))
    f = frozenset([far, m, other])
    copies = [tuple(lab[b]) for b in range(8) for L in T
              if frozenset(loc_B(b, x)[1:] for x in L) == f]
    n = cross(far, other)
    log(f"   S3 {far}→{m}→{other} · 是退化面 ? {f in fcT and degenerate(f)} · 重数 {fcT.get(f, 0)} · "
        f"属拷贝 {copies} · 与原点共面的平面法向 {n}")
deg = [f for f in FsT if degenerate(f)]
pl = Counter()
for f in deg:
    a, _, c = sorted(f)
    n = cross(a, c)
    from math import gcd
    g = gcd(gcd(abs(n[0]), abs(n[1])), abs(n[2]))
    n = tuple(x // g for x in n)
    if n < tuple(-x for x in n):
        n = tuple(-x for x in n)
    pl[n] += 1
log(f"   S4 12 条退化线所在（过原点）平面 = {dict(pl)}")
# S5：同一份拷贝在 W² SC 坐标（单位立方体 {0,1}³，原点 = (000)）与 W³ 刚性坐标下的距离²
log("   S5 拷贝 000：W² SC 坐标下到 (000) 的距离² vs W³ 下到观察原点的距离²")
for x in sorted(range(8), key=lambda x: (wt(x), lab[x])):
    p = loc_B(b0, x)[1:]
    log(f"      {tuple(lab[x])} wt={wt(x)} · W²: {wt(x)} · W³: {dot(p, p)}")
with io.open(OUT_PATH, "w", encoding="utf-8") as fh:
    fh.write("\n".join(_LOG) + "\n")
