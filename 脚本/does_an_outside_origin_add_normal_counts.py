"""
does_an_outside_origin_add_normal_counts.py

算什么：W³ 刚性摆法 T（2-复形 X，88 面，H₁ ＝ 0，H₂ 秩 29；穿越即映射度，见
        `what_are_the_genus_and_crossing_of_the_rigid_complex.py`：像秩 21、核 8 ＝ 8 个共面的 S⁰∗S⁰∗S⁰）
        在**外部**加一个原点 o 后的法向计数。
  A 法向普查：X 的非退化面的法线（本原整向量，模 ±）有几条、各几张面。
  B 锥：X' ＝ X ∪ {o} ∪ {o∗e : e 为 X 的边}（每条边与 o 成一张新三角面）。读 b₂(X')、
    穿越像秩与核秩（采样点：内网格 1/4 步 ＋ 外网格 1/2 步覆盖 [−3,3]³，加扰动；落在面上的点弃用）。
  C 抬起：8 个压扁 join S ＝ A∗B∗C 的每个顶点 c 换成 o（S' ＝ 支集换顶点后解 ±1 闭链），读 S' 非零映射度的区域数。
辖域：典范标号；ℤ；o 取 (3,0,0)、(2,2,2)、(5/2,7/3,11/5)；区域数为采样下界。
预注册（运行前写）：
  P1 b₂(X') ＝ 29 ＋ 59 ＝ 88（X 的 1-圈秩 ＝ E − rank ∂₁ ＝ 72 − 13）。FAIL ⟹ 搭法错，以下作废。
  P2 一般位置 o：穿越核仍为 8（只剩旧的压扁 join），像秩 ＝ 80。FAIL 格：照报。
  P3 一般位置 o：48 个抬起的 S' 全部有厚度（非零区域数 ≥ 1）。FAIL 格：照报几个仍为 0。
  特殊位置（轴向、体对角）不预注册，照报。
"""
import io
import builtins
import runpy
import contextlib
import itertools
from fractions import Fraction as Fr
from collections import Counter
from math import gcd

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT = BASE + "/does_an_outside_origin_add_normal_counts_results.txt"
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
        R = runpy.run_path(BASE + "/which_spheres_are_round_stretched_or_flattened.py")
finally:
    io.open, builtins.open = _real_open, _real_bopen

G = R["G"]
FACES, EDGES, kernel_mod, group_size, diag_cols = G["FACES"], G["EDGES"], G["kernel_mod"], G["group_size"], G["diag_cols"]
cross, sub, dot, hit, DIRS = G["cross"], G["sub"], G["dot"], G["hit"], G["DIRS"]
KER = R["ker"]   # 8 个压扁 join（ℤ 闭链，按 FACES 下标）
NF = len(FACES)

# ── A 法向普查
def prim(v):
    g = 0
    for x in v:
        g = gcd(g, abs(x))
    v = tuple(x // g for x in v)
    for x in v:
        if x:
            return v if x > 0 else tuple(-y for y in v)
    return v


normals = Counter()
for f in FACES:
    n = cross(sub(f[1], f[0]), sub(f[2], f[0]))
    if n != (0, 0, 0):
        normals[prim(n)] += 1
log("A 法向普查：非退化面 %d 张 · 法线 %d 条" % (sum(normals.values()), len(normals)))
bytype = Counter()
for n, c in normals.items():
    t = tuple(sorted(abs(x) for x in n))
    bytype[t] += 1
for t, c in sorted(bytype.items()):
    log(f"   型 {t}：{c} 条法线 · 面数 {[normals[n] for n in normals if tuple(sorted(abs(x) for x in n)) == t]}")
flatn = Counter()
for v in KER:
    idx = [i for i in range(NF) if v[i]]
    f = FACES[idx[0]]
    flatn[prim(cross(sub(f[1], f[0]), sub(f[2], f[0])))] += 1
log(f"   8 个压扁 join 所在平面的法线：{dict(flatn)}")


def build(o):
    verts = sorted({p for f in FACES for p in f})
    faces = list(FACES) + [tuple(sorted((a, b, o))) for a, b in EDGES]
    edges = sorted({tuple(sorted((f[i], f[j]))) for f in faces for i, j in ((0, 1), (0, 2), (1, 2))})
    ei = {e: i for i, e in enumerate(edges)}
    bd = [[0] * len(faces) for _ in edges]
    for j, (a, b, c) in enumerate(faces):
        bd[ei[(b, c)]][j] += 1
        bd[ei[(a, c)]][j] -= 1
        bd[ei[(a, b)]][j] += 1
    return faces, bd


def rows_at(faces, pts):
    out = {}
    for q in pts:
        for d in DIRS:
            r = [hit(f, q, d) for f in faces]
            if all(x is not None for x in r):
                out[q] = r
                break
    return out


eps = (Fr(1, 97), Fr(1, 89), Fr(1, 83))
inner = [(Fr(4 * i + 1, 16) + eps[0], Fr(4 * j + 1, 16) + eps[1], Fr(4 * k + 1, 16) + eps[2])
         for i in range(-5, 5) for j in range(-5, 5) for k in range(-5, 5)]
outer = [(Fr(2 * i + 1, 4) + eps[0], Fr(2 * j + 1, 4) + eps[1], Fr(2 * k + 1, 4) + eps[2])
         for i in range(-6, 6) for j in range(-6, 6) for k in range(-6, 6)
         if max(abs(Fr(2 * i + 1, 4)), abs(Fr(2 * j + 1, 4)), abs(Fr(2 * k + 1, 4))) > 1]
PTS = inner + outer


def lift(bd, nfaces, support):
    cols = sorted(support)
    subm = [[row[j] for j in cols] for row in bd]
    for k in kernel_mod(subm, len(cols), 0):
        if all(abs(x) == 1 for x in k):
            v = [0] * nfaces
            for t, j in enumerate(cols):
                v[j] = k[t]
            return v
    return None


ORIGINS = [("一般位置", (Fr(5, 2), Fr(7, 3), Fr(11, 5))), ("轴向外", (3, 0, 0)), ("体对角向外", (2, 2, 2))]
ok = True
for name, o in ORIGINS:
    faces, bd = build(o)
    fi = {f: i for i, f in enumerate(faces)}
    Z = kernel_mod(bd, len(faces), 0)
    p1 = len(Z) == 88
    rows = rows_at(faces, PTS)
    D = [[sum(x * y for x, y in zip(z, rows[q])) for q in rows] for z in Z]
    reg = Counter(tuple(D[i][t] for i in range(len(Z))) for t in range(len(rows)))
    T = [[D[i][t] for i in range(len(Z))] for t in range(len(rows))]
    kr = len(kernel_mod(T, len(Z), 0))
    rk = len(Z) - kr
    # C 抬起
    lifted = []
    for v in KER:
        idx = [i for i in range(NF) if v[i]]
        verts = sorted({p for i in idx for p in FACES[i]})
        for c in verts:
            sup = {fi[tuple(sorted(o if p == c else p for p in FACES[i]))] for i in idx}
            s2 = lift(bd, len(faces), sup)
            if s2 is None:
                lifted.append(None)
                continue
            dv = [sum(x * y for x, y in zip(s2, rows[q])) for q in rows]
            lifted.append(len({tuple(D_ for D_ in [dv[t]]) for t in range(len(rows)) if dv[t]}) and sum(1 for t in range(len(rows)) if dv[t]))
    thick = sum(1 for x in lifted if x)
    log(f"\nB/C o ＝ {name} {tuple(str(c) for c in o)}：b₂(X') {len(Z)} —— P1 {'PASS' if p1 else 'FAIL'}")
    log(f"   采样点 {len(rows)}／{len(PTS)}（余者落面上弃用）· 区域 {len(reg)} 类")
    log(f"   穿越 像秩 {rk} · 核秩 {kr}（X 时 21／8）")
    log(f"   抬起的 S'：{len(lifted)} 个 · 有厚度 {thick} · 无 ±1 提升 {sum(1 for x in lifted if x is None)} · 非零采样点数范围 {min(x for x in lifted if x) if thick else '—'}–{max(x for x in lifted if x) if thick else '—'}")
    if name == "一般位置":
        p2 = kr == 8 and rk == 80
        p3 = thick == 48
        ok &= p1 and p2 and p3
        log(f"   P2 核 8／像 80 : {'PASS' if p2 else 'FAIL'} · P3 48 个全有厚度 : {'PASS' if p3 else 'FAIL'}")
log(f"\n预注册总判 : {'PASS' if ok else 'FAIL（见上）'}")
io.open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")
