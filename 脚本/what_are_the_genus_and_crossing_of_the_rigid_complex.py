"""
what_are_the_genus_and_crossing_of_the_rigid_complex.py

算什么：W³ 刚性摆法 T（88 张三角面，顶点 ⊂ {−1,0,1}³，边取全部点对）上 H² 两常性的读数。
  亏格侧：2-复形的 H₁（ℤ 与 𝔽₂）＝ 闭而非边的 1-圈；χ ＝ V − E ＋ F。
  穿越侧：ℤ 2-闭链 z 绕点 p 的映射度 deg_p(z) ＝ 从 p 出发的射线带号穿过 z 的次数
         （面按顶点排序定向，法向 (b−a)×(c−a)，与射线同向记 ＋1）。精确有理求交；射线擦到棱／顶点即换方向。
         p 取 8 个卦限体心 (±½)³。H₂(ℝ³) ＝ 0 ⟹ z ＝ ∂(3-链)，deg_p ＝ 该 3-链在 p 处的重数。
辖域：典范标号；ℤ 与 𝔽₂；p 只取体心与对照点。
预注册（运行前写）：
  D0 远点 (5,5,5)：全部闭链映射度 0（闭链在 ℝ³ 中是边）。FAIL ⟹ 求交或定向错，以下作废。
  D1 两个射线方向给同一映射度。FAIL ⟹ 实现错。
  D2 E ＝ 坐标变号群等变：deg_{g p}(g z) ＝ det(g) · deg_p(z)（g 带号作用于面）。FAIL ⟹ 定向约定与上游不一致。
  D3（W³「每个体心一个 S²」的整数版）映射度 Z → ℤ⁸ 满射（秩 8、指数 1）。FAIL 格：照报秩与对角元。
  ⚠ 运行后：体心落在穿原点面上，D3 前提不成立而作废；改为探索——一般位置点按映射度向量分区域，报 Z 在区域上的像。
  探索不预注册：H₁ 的秩与挠；映射度在 P（不含穿原点面）、B（两类拷贝闭链）上的像。
"""
import io
import builtins
import runpy
import contextlib
import itertools
from fractions import Fraction as Fr

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT = BASE + "/what_are_the_genus_and_crossing_of_the_rigid_complex_results.txt"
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
        S = runpy.run_path(BASE + "/which_sign_characters_carry_the_residue_on_f2_cubed.py")
finally:
    io.open, builtins.open = _real_open, _real_bopen

BD, NF, kernel_mod, group_size, diag_cols, apply, flip = S["BD"], S["NF"], S["kernel_mod"], S["group_size"], S["S"]["diag_cols"], S["apply"], S["flip"]
FACES, EDGES, QS = S["S"]["FACES"], S["S"]["EDGES"], S["QS"]
VERTS = sorted({p for f in FACES for p in f})
vi = {p: i for i, p in enumerate(VERTS)}

# ── 亏格侧：H₁
D1M = [[0] * len(EDGES) for _ in VERTS]
for j, (a, b) in enumerate(EDGES):
    D1M[vi[b]][j] += 1
    D1M[vi[a]][j] -= 1
d1, _ = diag_cols(D1M, len(EDGES))
d2, _ = diag_cols(BD, NF)
r1, r2 = len(d1), len(d2)
b1 = len(EDGES) - r1 - r2
tors = sorted(abs(x) for x in d2 if abs(x) > 1)
r1_2 = sum(1 for x in d1 if x % 2)
r2_2 = sum(1 for x in d2 if x % 2)
b1_2 = len(EDGES) - r1_2 - r2_2
log(f"V {len(VERTS)} · E {len(EDGES)} · F {NF} · χ ＝ {len(VERTS) - len(EDGES) + NF}")
log(f"H₁(ℤ)：秩 {b1} · 挠 {tors if tors else '无'} · H₁(𝔽₂) 维 {b1_2} · H₂ 秩 {NF - r2}")


# ── 穿越侧：射线求交
def sub(u, v):
    return tuple(x - y for x, y in zip(u, v))


def cross(u, v):
    return (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])


def dot(u, v):
    return sum(x * y for x, y in zip(u, v))


def hit(face, p, d):
    """射线 p ＋ t d（t > 0）与三角形：返回 ±1／0；擦边或共面返回 None。"""
    a, b, c = face
    n = cross(sub(b, a), sub(c, a))
    if n == (0, 0, 0):
        return 0   # 三点共线：零面积，几何边界亦为零，射线一般不交
    den = dot(n, d)
    if den == 0:
        return None if dot(n, sub(p, a)) == 0 else 0
    t = Fr(dot(n, sub(a, p)), den)
    if t < 0:
        return 0
    q = tuple(Fr(x) + t * y for x, y in zip(p, d))
    s = [dot(cross(sub(v2, v1), sub(q, v1)), n) for v1, v2 in ((a, b), (b, c), (c, a))]
    if t == 0:
        # p 在面所在平面上：落在闭三角形内 ⟹ p 在面上（映射度无定义）；在外 ⟹ 射线离开平面，不交
        return None if all(x >= 0 for x in s) or all(x <= 0 for x in s) else 0
    if any(x == 0 for x in s):
        return None
    if all(x > 0 for x in s) or all(x < 0 for x in s):
        return 1 if den > 0 else -1
    return 0


DIRS = [(7, 11, 13), (-5, 3, 17), (2, -9, 5)]


def crossings(p):
    """每张面对射线的带号交（取第一个无擦边的方向）及所用方向；同时给第二个方向的结果作对照。"""
    out = []
    for d in DIRS:
        row = [hit(f, p, d) for f in FACES]
        if all(x is not None for x in row):
            out.append(row)
        if len(out) == 2:
            return out
    raise RuntimeError(f"点 {p} 三个方向都擦边")


def deg(z, row):
    return sum(x * y for x, y in zip(z, row))


Zg = kernel_mod(BD, NF, 0)
H2 = Fr(1, 2)
pts = [(Fr(4 * i + 1, 16) + Fr(1, 97), Fr(4 * j + 1, 16) + Fr(1, 89), Fr(4 * k + 1, 16) + Fr(1, 83))
       for i in range(-5, 5) for j in range(-5, 5) for k in range(-5, 5)]
ok = True
NCOL = [f for f in FACES if cross(sub(f[1], f[0]), sub(f[2], f[0])) == (0, 0, 0)]
log(f"共线三点「面」{len(NCOL)} 张")
on3 = [f for f in FACES if hit(f, (H2, H2, H2), (7, 11, 13)) is None]
log(f"体心 (½,½,½) 落在 {len(on3)} 张面上（皆穿原点）⟹ 原 D3（绕体心的映射度）前提不成立，作废；改撒一般位置点")
far = crossings((13, 29, 47))
d0 = all(deg(z, far[0]) == 0 for z in Zg)
ok &= d0
log(f"\nD0 远点 (13,29,47) 映射度全 0 : {'PASS' if d0 else 'FAIL'}")
ROWS, d1ok = {}, True
for q in pts:
    r = crossings(q)
    d1ok &= all(deg(z, r[0]) == deg(z, r[1]) for z in Zg)
    ROWS[q] = r[0]
ok &= d1ok
log(f"D1 两方向一致（{len(pts)} 点 × 29 闭链）: {'PASS' if d1ok else 'FAIL'}")
d2ok = True
for q in pts[::97]:
    for x in range(1, 8):
        gp = flip(x)
        det = -1 if bin(x).count("1") % 2 else 1
        gq = tuple(-c if (x >> i) & 1 else c for i, c in enumerate(q))
        rg = crossings(gq)[0]
        d2ok &= all(deg(apply(gp, z), rg) == det * deg(z, ROWS[q]) for z in Zg)
ok &= d2ok
log(f"D2 E 等变 deg_gq(gz) ＝ det(g)·deg_q(z)（抽 {len(pts[::97])} 点 × 7 元）: {'PASS' if d2ok else 'FAIL'}")
REG = {}
for q in pts:
    key = tuple(deg(z, ROWS[q]) for z in Zg)
    REG.setdefault(key, []).append(q)
nz = [k for k in REG if any(k)]
log(f"\n区域（按映射度向量分类）：{len(REG)} 类，其中非零 {len(nz)} 类 · 零类含点 {len(REG.get(tuple([0] * len(Zg)), []))}")
reps = [REG[k][0] for k in nz]


def image(gens):
    vecs = [[deg(z, ROWS[q]) for q in reps] for z in gens]
    return group_size(vecs, len(reps), 0), vecs


(rk, cov), vecs = image(Zg)
log(f"Z → ℤ^区域 像：秩 {rk} · 余体积 {cov} · 映射度取值范围 [{min(min(v) for v in vecs)}, {max(max(v) for v in vecs)}]")
for name in ("P", "B"):
    (rq, cq), _ = image(QS[(name, 0)])
    log(f"   {name} → 像：秩 {rq} · 余体积 {cq}")
log(f"\n预注册总判 D0–D2 : {'PASS' if ok else 'FAIL（见上）'}")
io.open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")
