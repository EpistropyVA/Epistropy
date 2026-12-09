"""
which_spheres_are_round_stretched_or_flattened.py

算什么：W³ 刚性摆法 T 的 ℤ 2-闭链中，几何上「填什么」的三类：
  ① 八面体 O（上游 `how_do_the_two_splittings_of_29_cross.py` 的 O，G-不变）与四面体球面 S₊、S₋（4 张大面）的
     支集顶点、映射度向量（在 `what_are_the_genus_and_crossing_of_the_rigid_complex.py` 的 72 区域上）。
  ② 穿越看不见的 8 维（映射度在全部采样点为 0 的闭链）：其支集是否全落在 12 张共线三点「面」上。
     支集取 𝔽₂ 约化后的面集（O、S± 上游以 𝔽₂ 位掩码给出；ℤ 提升取其按排序定向的 ±1 解，若不存在则照报）。
辖域：典范标号；区域为 1/4 网格加扰动采样，小区域可能漏（映射度读数为下界）。
预注册（运行前写）：
  R1 O 的顶点恰为 6 个轴点，ℤ 上可定向（存在 ±1 系数的闭链提升），映射度只在一个区域族取 ±1、其余 0
     （「正球面」只填一层）。FAIL 格：照报。
  R2 映射度核（8 维）可由只支在共线面上的闭链张成。FAIL 格：照报核中闭链在非共线面上的支集大小。
"""
import io
import builtins
import runpy
import contextlib
import itertools

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT = BASE + "/which_spheres_are_round_stretched_or_flattened_results.txt"
_LOG = []


def log(m=""):
    print(m, flush=True)
    _LOG.append(str(m))


_real_open, _real_bopen = io.open, builtins.open


def _guard_open(path, mode="r", *a, **k):
    if "w" in mode and str(path).startswith(BASE):
        return io.StringIO()
    return _real_open(path, mode, *a, **k)


io.open = builtins.open = _guard_open
try:
    with contextlib.redirect_stdout(io.StringIO()):
        G = runpy.run_path(BASE + "/what_are_the_genus_and_crossing_of_the_rigid_complex.py")
        U = runpy.run_path(BASE + "/how_do_the_two_splittings_of_29_cross.py")
finally:
    io.open, builtins.open = _real_open, _real_bopen

FACES, BD, NF, kernel_mod, group_size = G["FACES"], G["BD"], G["NF"], G["kernel_mod"], G["group_size"]
ROWS, reps, deg, cross, sub, Zg = G["ROWS"], G["reps"], G["deg"], G["cross"], G["sub"], G["Zg"]
ALLU = U["ALL"]
# 上游位掩码的面序 ＝ sorted(ALL, key=sorted)；本处 FACES ＝ 同序各面排序后的三元组
assert [tuple(sorted(f)) for f in ALLU] == FACES
O = U["O"]
big = [i for i, f in enumerate(FACES) if all(all(c != 0 for c in p) for p in f)]
sph = {}
for i in big:
    s = {p[0] * p[1] * p[2] for p in FACES[i]}
    if len(s) == 1:
        sph.setdefault(s.pop(), []).append(i)
COL = [i for i, f in enumerate(FACES) if cross(sub(f[1], f[0]), sub(f[2], f[0])) == (0, 0, 0)]


def lift(support):
    """支集上的 ℤ 闭链（系数 ±1）：在支集列上解 ∂x ＝ 0，返回一个全 ±1 的解或 None。"""
    cols = sorted(support)
    subm = [[row[j] for j in cols] for row in BD]
    K = kernel_mod(subm, len(cols), 0)
    for k in K:
        if all(abs(x) == 1 for x in k):
            v = [0] * NF
            for t, j in enumerate(cols):
                v[j] = k[t]
            return v
    return None, len(K)


def dvec(z):
    return [deg(z, ROWS[q]) for q in reps]


def report(name, support):
    verts = sorted({p for i in support for p in FACES[i]})
    z = lift(support)
    if isinstance(z, tuple):
        log(f"{name}：{len(support)} 面 · 顶点 {len(verts)} · ℤ 上无 ±1 提升（支集上核维 {z[1]}）")
        return None
    d = dvec(z)
    hist = {v: d.count(v) for v in sorted(set(d))}
    log(f"{name}：{len(support)} 面 · 顶点 {len(verts)} {verts if len(verts) <= 8 else ''} · 映射度分布（区域数）{hist}")
    return z, verts, hist


Osup = [i for i in range(NF) if (O >> i) & 1]
ro = report("八面体 O", Osup)
report("四面体球面 S₊", sph[1])
report("四面体球面 S₋", sph[-1])
axis = sorted(p for p in {q for f in FACES for q in f} if sum(1 for c in p if c != 0) == 1)
r1 = ro is not None and ro[1] == axis and set(ro[2]) <= {-1, 0, 1} and len([v for v in ro[2] if v != 0]) >= 1
log(f"R1 O 顶点 ＝ 6 轴点、可定向、只填一层 : {'PASS' if r1 else 'FAIL'}")

# 映射度核
D = [dvec(z) for z in Zg]
# 核：Σ c_i D_i ＝ 0 的整数组合
T = [[D[i][r] for i in range(len(Zg))] for r in range(len(reps))]
Kc = kernel_mod(T, len(Zg), 0)
ker = []
for c in Kc:
    v = [0] * NF
    for i, ci in enumerate(c):
        if ci:
            for j in range(NF):
                v[j] += ci * Zg[i][j]
    ker.append(v)
colset = set(COL)
off = [sum(1 for j in range(NF) if v[j] and j not in colset) for v in ker]
# 只支在共线面上的闭链张成的维数
colcyc = kernel_mod([[row[j] for j in COL] for row in BD], len(COL), 0)
log(f"\n映射度核 秩 {len(ker)} · 共线面 {len(COL)} 张 · 只支在共线面上的闭链 秩 {len(colcyc)}")
log(f"核生成元在非共线面上的支集大小：{off}")
r2 = len(colcyc) == len(ker) and all(x == 0 for x in off)
log(f"R2 核 ＝ 共线面上的闭链 : {'PASS' if r2 else 'FAIL'}")
log(f"共线面：{[FACES[i] for i in COL]}")
io.open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")


# ── 核的实物：每个核生成元是否为共面的 S⁰∗S⁰∗S⁰（6 顶点分三对、面集 ＝ 三对之积）
def join3(idx):
    fs = {tuple(sorted(FACES[i])) for i in idx}
    vs = sorted({p for i in idx for p in FACES[i]})
    if len(vs) != 6:
        return None
    for a in itertools.permutations(vs):
        prs = [a[0:2], a[2:4], a[4:6]]
        if {tuple(sorted(t)) for t in itertools.product(*prs)} == fs:
            return prs
    return None


def coplanar(idx):
    vs = sorted({p for i in idx for p in FACES[i]})
    for b, c in itertools.combinations(vs[1:], 2):
        n = cross(sub(b, vs[0]), sub(c, vs[0]))
        if n != (0, 0, 0):
            return all(sum(x * y for x, y in zip(n, sub(p, vs[0]))) == 0 for p in vs)
    return True


kj = [(join3([i for i in range(NF) if v[i]]) is not None, coplanar([i for i in range(NF) if v[i]])) for v in ker]
log(f"\n核生成元（join 结构, 共面）：{kj}")
log(f"O 的三对：{join3(Osup)}")
log(f"R3（运行后补，探索）核 ＝ 8 个共面 S⁰∗S⁰∗S⁰ : {'是' if all(a and b for a, b in kj) else '否'}")
io.open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")
