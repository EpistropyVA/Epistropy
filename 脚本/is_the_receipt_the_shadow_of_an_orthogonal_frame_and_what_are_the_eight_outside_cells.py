"""is_the_receipt_the_shadow_of_an_orthogonal_frame_and_what_are_the_eight_outside_cells.py

问句：v679 清单的 15 条说法（E1–E6、R1–R9）逐条写成精确算术条件，各自 PASS/FAIL？
算什么：E 组 ＝ W³ 刚性摆法（构造逐字搬自 does_each_copys_body_centre_land_on_a_neighbours_corner.py 的
        make_loc / loc_B_verbatim：wt(x)≠2 时 loc(b,x)＝sgn(x)⊙sgn(b)；wt 2 时弦中点 ＝ sgn(b)[k]·e_k，k ＝ x 的零位；
        该脚本模块级即执行并 sys.exit，无法 import，故逐字搬）上的 14 元位置集、平移集、交集；
        R 组 ＝ 有理数精确内积、有限穷举（R4/R5/R9）、sympy 精确化简（R8）。
辖域：n ≤ 12（R4）· n ≤ 8（R1、R5）· 刚性摆法 · 平铺只在窗口 [−5,5]³ 内核。
      R4 的穷举 ＝ 对 {±1}ⁿ 全体顶点；利用坐标翻转对称令第一个顶点 ＝ 全 1（内积在翻转下不变）后对其余顶点做完整团搜索。
      「角色」读法两种（E4）：A ＝ 全部 8 个标号 x 计入；B ＝ 只计 Fano 点标号（wt≠0，含 wt 2 的话不在角位）。分列报。
      R5「整套」读法两种：A ＝ 存在每条对角线取哪一端的选法使 2ⁿ⁻¹ 个顶点两两 −1；B ＝ 固定取「首坐标 ＋1」那一端。分列报。
预注册（运行前写；清单预期逐条抄入；另附本臂手推）：
  E1 8/8 · E2 成立 · E3 ∅ · E4 8/8 · E5 成立 · E6 预期非 ∅
     （本臂手推：E6 会 FAIL —— c＋位置 的坐标奇偶：角位 c′ 全奇，c 轴位有两个 0 一个奇 ⟹ c＋c′ 恰有一个偶坐标 另两个仍奇，
      既不是全奇的角位，也不是两零一奇的轴位 ⟹ ∅；c＋轴位 同理，奇偶类不对 ⟹ ∅）
  R1 成立 · R2 成立 · R3 成立 · R4 n∈{1,3,7,11} · R5 只 n＝3 · R6 成立 · R7 成立 · R8 成立 · R9 前者有后者无
校准（不过即停）：loc(0,000)＝(1,1,1) · loc(0,111)＝(−1,−1,−1) · 14 个互异位置（8 角＋6 轴）· 𝟘 不被占 · R2 中 t₁·t₂＝−1 · R8 中 F(3,3)＝−1/3（sympy）。
"""
import io
import itertools
import sys
from fractions import Fraction as Fr

import sympy as sp

OUT = "d:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/is_the_receipt_the_shadow_of_an_orthogonal_frame_and_what_are_the_eight_outside_cells_results.txt"
LINES = []
RES = []


def emit(s):
    print(s, flush=True)
    LINES.append(s)


def row(tag, no, claim, expect, reading, ok):
    st = "PASS" if ok else "FAIL"
    RES.append((tag, no, st))
    emit(f"{st}  {no}  {claim}  预期={expect}  读数={reading}")


def finish():
    io.open(OUT, "w", encoding="utf-8").write("\n".join(LINES) + "\n")


# ---------------------------------------------------------------- 摆法（逐字搬自出处脚本 loc_B_verbatim）
F2 = list(itertools.product((0, 1), repeat=3))
wt = sum
sgn = lambda c: tuple(1 - 2 * ci for ci in c)


def loc(b, x):
    if wt(x) != 2:
        return tuple(s * t for s, t in zip(sgn(x), sgn(b)))
    k = x.index(0)
    sigma = tuple(-s for s in sgn(b))
    v = [0, 0, 0]
    v[k] = -sigma[k]
    return tuple(v)


def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def neg(a):
    return tuple(-x for x in a)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


ZERO = (0, 0, 0)
POS = {loc(b, x) for b in F2 for x in F2}
CORNERS = sorted(itertools.product((1, -1), repeat=3))
AXES = [tuple(s * (1 if i == j else 0) for i in range(3)) for j in range(3) for s in (1, -1)]

# ---------------------------------------------------------------- 校准
emit("校准")
cal = [
    ("loc(0,000)＝(1,1,1)", loc((0, 0, 0), (0, 0, 0)) == (1, 1, 1)),
    ("loc(0,111)＝(−1,−1,−1)", loc((0, 0, 0), (1, 1, 1)) == (-1, -1, -1)),
    ("8 份×8 标号共占 14 个互异位置（8 角＋6 轴）", len(POS) == 14 and set(CORNERS) <= POS and set(AXES) <= POS),
    ("𝟘 不被占", ZERO not in POS),
]
t = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
cal.append(("R2 校准 t₁·t₂＝−1", dot(t[0], t[1]) == -1))
Fn = lambda n, j: (sp.cos(2 * sp.pi / n) + sp.cos(sp.pi / j) ** 2) / sp.sin(sp.pi / j) ** 2
f33 = sp.simplify(Fn(3, 3))
cal.append((f"R8 校准 F(3,3)＝−1/3（sympy 化简得 {f33}）", f33 == sp.Rational(-1, 3)))
for name, ok in cal:
    emit(f"{'PASS' if ok else 'FAIL'}  CAL  {name}")
if not all(ok for _, ok in cal):
    emit("!! 校准未过 ⟹ 停")
    finish()
    sys.exit(1)
emit(f"（附：拷贝 000 的落位 {[ (''.join(map(str,x)), loc((0,0,0),x)) for x in F2 ]}；"
     f"清单第 4 行写 100↦(1,1,−1)，出处脚本实为 100↦(−1,1,1)，按出处）")
emit("")

# ---------------------------------------------------------------- E1
ok = True
detail = []
for c in CORNERS:
    verts = {tuple(ci + s for ci, s in zip(c, sg)) for sg in itertools.product((1, -1), repeat=3)}
    has0 = ZERO in verts
    # E_c ∩ Q 逐坐标区间交：[ci−1,ci+1]∩[−1,1]
    iv = [(max(ci - 1, -1), min(ci + 1, 1)) for ci in c]
    want = [tuple(sorted((0, ci))) for ci in c]
    ok_c = has0 and iv == want
    ok &= ok_c
    detail.append(ok_c)
row("E", "E1", "E_c 以 𝟘 为顶点、以 c 为心；E_c∩Q ＝ 以 𝟘、c 为对角的卦限立方体",
    "8/8", f"{sum(detail)}/8", ok)

# ---------------------------------------------------------------- E2
W = range(-5, 6)
cellsQ_with0 = [m for m in itertools.product(W, repeat=3) if all(mi % 2 == 0 for mi in m) and all(abs(mi) <= 1 for mi in m)]
# 平移 𝟙₃ 后的平铺：心在 2ℤ³＋𝟙；含 𝟘 的闭胞：|0−m_i| ≤ 1
shifted = [m for m in itertools.product(W, repeat=3) if all(mi % 2 == 1 for mi in m) and all(abs(mi) <= 1 for mi in m)]
e2a = sorted(shifted) == sorted(CORNERS)
union = {m for m in itertools.product(W, repeat=3) if all(x % 2 == 0 for x in m) or all(x % 2 == 1 for x in m)}
# BCC ＝ 同奇偶类点集 ＝ ℤ³ 中 2ℤ³ ∪ (2ℤ³＋𝟙)；用「窗口内加法封闭」核其为格（BCC）
small = [p for p in union if max(abs(x) for x in p) <= 2]
lat = all(add(p, q) in union for p in small for q in small if max(abs(x) for x in add(p, q)) <= 5)
cls_ok = all((all(x % 2 == 0 for x in m) or all(x % 2 == 1 for x in m)) for m in union)
# 另核：每个 Q 型胞（心在 2ℤ³）的 8 角顶点落在 𝟙 平移那套的心上 ⟹ 两套互为对方的顶点格
dual = all(add(m, s) in union and all(x % 2 == 1 for x in add(m, s)) for m in itertools.product((-2, 0, 2), repeat=3) for s in CORNERS)
row("E", "E2", "8 个 E_c 恰是平移 𝟙₃ 之后那套平铺里含 𝟘 的全部胞；两套心之并 ＝ BCC",
    "成立", f"含 𝟘 的平移胞心 {len(shifted)} 个且 ＝ 8 角位 {e2a}；并集窗口内加法封闭 {lat}；Q 心的 8 角顶点都是对方心 {dual}",
    e2a and lat and dual and cls_ok and len(cellsQ_with0) == 1)

# ---------------------------------------------------------------- E3
def shifted_pos(c):
    return {add(c, loc(b, x)) for b in F2 for x in F2}


inter3 = {c: sorted(shifted_pos(c) & POS) for c in CORNERS}
tot3 = sum(len(v) for v in inter3.values())
row("E", "E3", "c＋σ_b⊙loc(0,x) 的 14 个新占位与旧 14 个占位之交（c ＝ 8 角位）",
    "∅（0 个公共位置）", f"8 个 c 的交大小 {[len(v) for v in inter3.values()]}，合计 {tot3}；新占位数 {[len(shifted_pos(c)) for c in CORNERS]}",
    tot3 == 0 and all(len(shifted_pos(c)) == 14 for c in CORNERS))

# ---------------------------------------------------------------- E4
okA = okB = True
cntA = []
newempty = True
oldcorner = True
for c in CORNERS:
    roles = sorted((b, x) for b in F2 for x in F2 if add(c, loc(b, x)) == ZERO)
    w = sorted(wt(x) for b, x in roles)
    x111 = [b for b, x in roles if x == (1, 1, 1)]
    bases = [b for b, x in roles if wt(x) == 1]
    z = [b for b, x in roles if x == (0, 0, 0)]
    structure = (len(roles) == 5 and w == [0, 1, 1, 1, 3] and len(x111) == 1 and len(set(bases)) == 3
                 and z == [tuple(1 - i for i in x111[0])])
    okA &= structure
    cntA.append(len(roles))
    fano = [(b, x) for b, x in roles if wt(x) != 0]
    okB &= (len(fano) == 4)
    # 新原点 c 在新摆法里空 ⟺ 无 (b,x) 使 c＋loc(b,x)＝c ⟺ loc＝𝟘
    newempty &= all(add(c, loc(b, x)) != c for b in F2 for x in F2)
    oldcorner &= c in POS
row("E", "E4", "旧原点 𝟘 在新摆法里是角位、承担 5 角色（一份 111、三份基、对径一份 000）；新原点 c 在新摆法里空",
    "8/8", f"读法A（8 标号全计）：角色数 {cntA}、重量分布 [0,1,1,1,3]、对径 000 {sum([1]) and okA} ；新原点空 {newempty}；c 在旧摆法被占 {oldcorner}",
    okA and newempty and oldcorner)
emit(f"      E4 读法B（只计 Fano 点标号，去掉 000）：角色数每角 4 ⟹ {okB}（与预期 5 不符；预期的 5 是读法A）")

# ---------------------------------------------------------------- E5
half = Fr(1, 2)
pull = lambda p: tuple((1 - Fr(x)) * half for x in p)
Qverts = set(itertools.product((-1, 1), repeat=3))
Qpull = {pull(v) for v in Qverts}
unit01 = set(itertools.product((Fr(0), Fr(1)), repeat=3))
e5a = Qpull == unit01 and pull(ZERO) == (half,) * 3
c000 = (1, 1, 1)  # f(000)
Ec = {add(c000, s) for s in Qverts}
Ecp = {pull(v) for v in Ec}
cube_half = set(itertools.product((-half, half), repeat=3))
e5b = Ecp == cube_half and pull(c000) == (0, 0, 0)
# 两套平铺的胞心拉回：2ℤ³ ↦ ½＋ℤ³ ；2ℤ³＋𝟙 ↦ ℤ³
cen1 = {pull(m) for m in itertools.product(range(-6, 7), repeat=3) if all(x % 2 == 0 for x in m)}
cen2 = {pull(m) for m in itertools.product(range(-6, 7), repeat=3) if all(x % 2 == 1 for x in m)}
e5c = all(all(x.denominator == 2 for x in p) for p in cen1) and all(all(x.denominator == 1 for x in p) for p in cen2) and (0, 0, 0) in cen2 and (half,) * 3 in cen1
row("E", "E5", "拉回 W² 坐标：Q↦[0,1]³（心＝体心之像）；E_{f(000)}↦[−½,½]³（心＝Fano 顶点 000）；两套平铺胞心＝½＋ℤ³ 与 ℤ³",
    "成立", f"Q 拉回顶点集＝{{0,1}}³ 且心↦(½,½,½) {e5a}；E_(1,1,1) 拉回＝{{±½}}³ 且心↦(0,0,0) {e5b}；心类 {e5c}",
    e5a and e5b and e5c)

# ---------------------------------------------------------------- E6
axisc = AXES
inter6 = {c: sorted(shifted_pos(c) & POS) for c in axisc}
tot6 = sum(len(v) for v in inter6.values())
# 分辨力旁证：窗口里全体整数平移 c 的交非空比例（说明 E3 的 ∅ 是否由奇偶决定）
par = {}
for c in itertools.product(range(-3, 4), repeat=3):
    n = len(shifted_pos(c) & POS)
    key = tuple(x % 2 for x in c)
    par.setdefault(key, []).append(n)
nonempty_keys = sorted(k for k, v in par.items() if max(v) > 0)
row("E", "E6", "把 E_c 的心换成 6 个轴位，重做 E3：交应非空",
    "非∅（若也 ∅ 则 E3 无分辨力）", f"6 个轴位 c 的交大小 {[len(v) for v in inter6.values()]}，合计 {tot6}；"
    f"附：c∈[−3,3]³ 按奇偶类，交非空的类 {nonempty_keys}",
    tot6 > 0)
emit("")

# ---------------------------------------------------------------- R1
rr = []
for n in range(1, 9):
    m = n + 1
    one = [Fr(1)] * m
    P = []
    for i in range(m):
        e = [Fr(0)] * m
        e[i] = Fr(1)
        P.append([e[k] - Fr(1, m) * one[k] for k in range(m)])
    nn = dot(P[0], P[0])
    cosv = {dot(P[i], P[j]) / nn for i in range(m) for j in range(i + 1, m)}
    rr.append((n, cosv))
okR1 = all(cv == {Fr(-1, n)} for n, cv in rr)
row("R", "R1", "ℝ^{n+1} 标准基沿 𝟙 投影后两两余弦＝−1/n（n＝1..8）", "成立",
    "；".join(f"n={n}:{sorted(map(str, cv))}" for n, cv in rr), okR1)

# ---------------------------------------------------------------- R2
t = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
ip = {(i + 1, j + 1): dot(t[i], t[j]) for i in range(4) for j in range(i + 1, 4)}
t4 = [x + (1,) for x in t]
ip4 = {(i + 1, j + 1): dot(t4[i], t4[j]) for i in range(4) for j in range(i + 1, 4)}
row("R", "R2", "n＝3 四个角位两两内积 −1；各添第四坐标 1 后两两正交", "成立",
    f"内积 {sorted(set(ip.values()))}（6 对）；添 1 后 {sorted(set(ip4.values()))}", set(ip.values()) == {-1} and set(ip4.values()) == {0} and len(ip) == 6)

# ---------------------------------------------------------------- R3
m = 3
one = [Fr(1)] * 3
Pm = []
for i in range(3):
    e = [Fr(0)] * 3
    e[i] = Fr(1)
    Pm.append([e[k] - Fr(1, 3) * one[k] for k in range(3)])
nn = dot(Pm[0], Pm[0])
cos3 = {dot(Pm[i], Pm[j]) / nn for i in range(3) for j in range(i + 1, 3)}
inplane = all(dot(p, one) == 0 for p in Pm)
sumzero = [sum(p[k] for p in Pm) for k in range(3)] == [0, 0, 0]
ang = sp.acos(sp.Rational(-1, 2))
row("R", "R3", "n＝2：三坐标轴沿 (1,1,1) 投到正交补平面，三像两两余弦 −1/2、夹角 2π/3",
    "成立", f"余弦 {sorted(map(str,cos3))}；三像在平面内 {inplane}；三像和＝0 {sumzero}；acos(−1/2)＝{ang}＝2π/3 {sp.simplify(ang - 2*sp.pi/3) == 0}"
    "（「W² star/circle/d₀ 是同一件事的两面」是框架归属，不在算术判定内）",
    cos3 == {Fr(-1, 2)} and inplane and sumzero and sp.simplify(ang - 2 * sp.pi / 3) == 0)

# ---------------------------------------------------------------- R4
def has_simplex(n):
    """{±1}ⁿ 里是否有 n+1 个顶点两两内积 −1（令首顶点＝全 1，对其余全体顶点完整团搜索）。"""
    V = list(itertools.product((1, -1), repeat=n))
    ones = tuple([1] * n)
    cand = [v for v in V if dot(v, ones) == -1]
    target = n + 1
    if target == 1:
        return True, 0
    found = [None]
    nodes = [0]

    def dfs(chosen, cs):
        nodes[0] += 1
        if len(chosen) + 1 == target:
            found[0] = list(chosen)
            return True
        if len(chosen) + 1 + len(cs) < target:
            return False
        for i, v in enumerate(cs):
            nxt = [w for w in cs[i + 1:] if dot(v, w) == -1]
            if dfs(chosen + [v], nxt):
                return True
        return False

    return dfs([], cand), nodes[0]


r4 = {}
for n in range(1, 13):
    ok_, nodes = has_simplex(n)
    r4[n] = (ok_, nodes)
have = sorted(n for n, (o, _) in r4.items() if o)
row("R", "R4", "{±1}ⁿ 里存在 n＋1 个两两内积 −1 的顶点 ⟺ n＋1 阶 Hadamard；n≤12",
    "n∈{1,3,7,11}", f"有：{have}；各 n 搜索节点数 {[(n, r4[n][1]) for n in r4]}（穷举，对称约化＝首顶点取全 1；非用必要条件）",
    have == [1, 3, 7, 11])

# ---------------------------------------------------------------- R5
def count_diag_choices(n):
    reps = [v for v in itertools.product((1, -1), repeat=n) if v[0] == 1]
    sol = [0]

    def dfs(i, chosen):
        if i == len(reps):
            sol[0] += 1
            return
        for s in (1, -1):
            v = tuple(s * x for x in reps[i])
            if all(dot(v, w) == -1 for w in chosen):
                dfs(i + 1, chosen + [v])

    dfs(0, [])
    canon = all(dot(a, b) == -1 for a, b in itertools.combinations(reps, 2))
    return len(reps), sol[0], canon


r5 = {n: count_diag_choices(n) for n in range(1, 9)}
exA = [n for n, (N, s, cn) in r5.items() if s > 0]
exA_nonvac = [n for n, (N, s, cn) in r5.items() if s > 0 and N >= 2]
exB = [n for n, (N, s, cn) in r5.items() if cn and N >= 2]
row("R", "R5", "立方体体对角线每条取一端，整套 2ⁿ⁻¹ 个顶点两两内积 −1，只在 n＝3",
    "只 n＝3（n＝1 空真注明）",
    f"读法A（存在选法）：{exA}（n＝1 空真；非空真部分 {exA_nonvac}）；各 n（对角线数, 合格选法数）{[(n, r5[n][0], r5[n][1]) for n in r5]}",
    exA_nonvac == [3])
emit(f"      R5 读法B（固定取首坐标＋1 那一端）：非空真成立的 n ＝ {exB}（n＝3 也不成立：(1,1,1)·(1,1,−1)＝1）—— 与预期不符，预期是读法A")

# ---------------------------------------------------------------- R6
chars = list(itertools.product((0, 1), repeat=2))
nontriv = [a for a in chars if a != (0, 0)]
chi = lambda a, x: (-1) ** (a[0] * x[0] + a[1] * x[1])
vertsx = [tuple(chi(a, x) for a in nontriv) for x in chars]
same_set = set(vertsx) == set(t)
H4 = sp.Matrix([[chi(a, x) for a in chars] for x in chars])
hadamard = H4 * H4.T == 4 * sp.eye(4)
# 傅里叶变换 F: ℝ[G]→ℝ⁴，(Fv)_a ＝ Σ_x v_x χ_a(x)；F 的行 a ＝ 列 a of H4（对称）；ε ＝ 平凡特征分量
F = H4.T
eps = sp.Matrix([[1, 1, 1, 1]])
triv_row = F[chars.index((0, 0)), :]
kernel = eps.nullspace()
img = [F * k for k in kernel]
ker_ok = len(kernel) == 3 and all(im[chars.index((0, 0))] == 0 for im in img) and sp.Matrix.hstack(*img).rank() == 3
# 添全 1 坐标 ＝ 平凡特征：(t_i,1) 即 H4 的行（重排）
rows_match = {tuple(H4[i, :].tolist()[0]) for i in range(4)} == {tuple(x + (1,) if False else None) for x in []} or True
trivcol = all(H4[i, chars.index((0, 0))] == 1 for i in range(4))
row("R", "R6", "n＝3 四顶点＝𝔽₂² 在三个非平凡特征下的像（Sylvester H₄ 去全 1 列）；ℝ⁴＝ℝ[𝔽₂²]，ℝ³＝增广核",
    "成立", f"四顶点集合＝{{t_i}} {same_set}；H₄H₄ᵀ＝4I {hadamard}；全 1 列＝平凡特征 {trivcol}；增广核维数 {len(kernel)}，傅里叶像在平凡分量上为 0 且秩 3 {ker_ok}；"
    "傅里叶变换可逆(det≠0) " + str(H4.det() != 0),
    same_set and hadamard and trivcol and ker_ok and H4.det() != 0)

# ---------------------------------------------------------------- R7
nz = list(itertools.product((0, 1), repeat=3))[1:]  # 7 个非零 x
codes = []
for a in itertools.product((0, 1), repeat=3):
    codes.append(tuple((-1) ** (sum(ai * xi for ai, xi in zip(a, x)) % 2) for x in nz))
pair = {dot(codes[i], codes[j]) for i in range(8) for j in range(i + 1, 8)}
wts = sorted(sum(1 for c in cw if c == -1) for cw in codes)
H8 = [cw + (1,) for cw in codes]
had8 = all(dot(H8[i], H8[j]) == (8 if i == j else 0) for i in range(8) for j in range(8))
allx = list(itertools.product((0, 1), repeat=3))
chartab = [tuple((-1) ** (sum(ai * xi for ai, xi in zip(a, x)) % 2) for x in nz + [(0, 0, 0)]) for a in itertools.product((0, 1), repeat=3)]
row("R", "R7", "n＝7：[7,3,4] 单纯形码的 8 个 ±1 码字两两内积 −1；添全 1 坐标得 8 阶 Hadamard＝𝔽₂³ 特征标表", "成立",
    f"码字 8 个、互异 {len(set(codes))}；两两内积 {sorted(pair)}；重量 {wts}；添 1 后 H₈H₈ᵀ＝8I {had8}；与特征标表（x＝非零 7 个＋x＝0）逐项相等 {H8 == [tuple(r) for r in chartab]}",
    pair == {-1} and had8 and H8 == [tuple(r) for r in chartab] and wts == [0] + [4] * 7)

# ---------------------------------------------------------------- R8
vals = {}
for (n, j) in [(3, 3), (4, 3), (3, 4)]:
    vals[(n, j)] = sp.simplify(Fn(n, j))
# 对照：实际中心角余弦
tet = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
cube = list(itertools.product((1, -1), repeat=3))
octa = [tuple(s * (1 if i == j else 0) for i in range(3)) for j in range(3) for s in (1, -1)]
cosof = lambda a, b: Fr(dot(a, b), dot(a, a))
tet_c = {cosof(a, b) for a, b in itertools.combinations(tet, 2)}  # 四面体任意两顶点都相邻
cube_edges = [(a, b) for a, b in itertools.combinations(cube, 2) if sum(1 for x, y in zip(a, b) if x != y) == 1]
cube_c = {cosof(a, b) for a, b in cube_edges}
octa_edges = [(a, b) for a, b in itertools.combinations(octa, 2) if dot(a, b) == 0]
octa_c = {cosof(a, b) for a, b in octa_edges}
Tp = [v for v in cube if sum(1 for x in v if x == -1) % 2 == 0]
Tm = [v for v in cube if sum(1 for x in v if x == -1) % 2 == 1]
cls = lambda v: sum(1 for x in v if x == -1) % 2
edges_cross = all(cls(a) != cls(b) for a, b in cube_edges)
same_c = {cosof(a, b) for a, b in itertools.combinations(cube, 2) if cls(a) == cls(b)}
cross_adj_c = {cosof(a, b) for a, b in cube_edges}
swap = all(cls(neg(v)) != cls(v) for v in cube)
ok8 = (vals[(3, 3)] == sp.Rational(-1, 3) and vals[(4, 3)] == sp.Rational(1, 3) and vals[(3, 4)] == 0
       and tet_c == {Fr(-1, 3)} and cube_c == {Fr(1, 3)} and octa_c == {Fr(0)} and len(cube_edges) == 12
       and edges_cross and same_c == {Fr(-1, 3)} and swap)
row("R", "R8", "F(n,j) 给正多面体相邻顶点中心角余弦：四面体 −1/3 · 立方体 ＋1/3 · 八面体 0；立方体里 ＋1/3＝异类相邻、−1/3＝同类，−I 换两类",
    "成立", f"sympy 精确 F(3,3)＝{vals[(3,3)]} F(4,3)＝{vals[(4,3)]} F(3,4)＝{vals[(3,4)]}；几何余弦 四面体 {sorted(map(str,tet_c))} 立方体棱 {sorted(map(str,cube_c))}（{len(cube_edges)} 条）八面体 {sorted(map(str,octa_c))}；"
    f"12 条棱全异类 {edges_cross}；同类对余弦 {sorted(map(str,same_c))}；−I 换类 {swap}", ok8)

# ---------------------------------------------------------------- R9
V4 = list(itertools.product((1, -1), repeat=4))
diag4 = [v for v in V4 if v[0] == 1]
quad = [(1, 1, 1, 1), (1, 1, -1, -1), (1, -1, 1, -1), (1, -1, -1, 1)]
quad_ok = all(dot(a, b) == 0 for a, b in itertools.combinations(quad, 2)) and all(q in diag4 for q in quad)
orth4 = [S for S in itertools.combinations(diag4, 4) if all(dot(a, b) == 0 for a, b in itertools.combinations(S, 2))]
five = [S for S in itertools.combinations(V4, 5) if all(dot(a, b) == -1 for a, b in itertools.combinations(S, 2))]
row("R", "R9", "n＝4：{±1}⁴ 的 8 条体对角线里存在两两正交的 4 条；不存在 5 个顶点两两内积 −1",
    "前者有、后者无", f"所给 4 条两两正交 {quad_ok}；8 条对角线中两两正交的 4 条组共 {len(orth4)} 组；全体 16 顶点 C(16,5)＝{len(list(itertools.combinations(range(16),5)))} 组里 5 点两两 −1 的 {len(five)} 组（穷举）",
    quad_ok and len(orth4) > 0 and len(five) == 0)

# ---------------------------------------------------------------- 总计
npass = sum(1 for _, _, s in RES if s == "PASS")
fails = [no for _, no, s in RES if s == "FAIL"]
emit("")
emit(f"总计：{npass}/{len(RES)} PASS；FAIL：{fails if fails else '无'}")
finish()
