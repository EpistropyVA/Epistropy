"""
what_lies_inside_the_defect_octahedron.py

算什么：`W³ §1.6` 的缺陷八面体（|x|+|y|+|z| ≤ 1，孤面 8 张为其边界）内部有哪些元素。
        逐项：14 个位置中落在闭八面体内/上的 · T 的 88 张面与其棱各自与八面体内部相交否 ·
        12 张穿原点共享面与闭八面体的交集形状 · 这些交集把八面体切成几块。
辖域：典范标号、正规基，构造取自 `why_the_rigid_shell_cannot_close_orbit_reading.py`。精确有理算术（Fraction）。
预注册（写于运行前）：
  R1 14 个位置无一在开八面体内部；原点不是位置。
  R2 只有 12 张穿原点面进入内部；面的棱无一进入内部。
  R3 每张穿原点面 ∩ 闭八面体 ＝ 该 σ_d 平面对八面体的截面（菱形：两个八面体顶点 ＋ 两个八面体棱中点）；同一 σ_d 上的两张面在八面体内重合于同一菱形。
  R4 六个菱形共含八面体全部 12 个棱中点、全部 8 个面心、体心（原点）。
  R5 六张 σ_d 平面把开八面体切成 24 块。
证伪臂：R3 换成随机一个过原点平面，截面不落在任何 T 面内。
"""
import io
import itertools
import random
from fractions import Fraction as Fr
from collections import Counter

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
SRC = BASE + "/why_the_rigid_shell_cannot_close_orbit_reading.py"
OUT_PATH = BASE + "/what_lies_inside_the_defect_octahedron_results.txt"
_LOG = []


def log(msg=""):
    print(str(msg), flush=True)
    _LOG.append(str(msg))


src = io.open(SRC, encoding="utf-8").read()
MARK = "print(" + chr(34) + chr(92) + "n[G1]"
ns = {"itertools": itertools, "Counter": Counter}
exec(compile(src[src.index("def f8mul("):src.index(MARK)], SRC, "exec"), ns)
loc_B, T = ns["loc_B"], ns["T"]
LOC = [[tuple(Fr(c) for c in loc_B(b, x)[1:]) for x in range(8)] for b in range(8)]
POS = sorted({p for row in LOC for p in row})
FACES = sorted({frozenset(LOC[b][x] for x in L) for b in range(8) for L in T}, key=sorted)


def l1(p):
    return sum(abs(c) for c in p)


def sub(a, b):
    return tuple(a[i] - b[i] for i in range(3))


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def dot(a, b):
    return sum(a[i] * b[i] for i in range(3))


def lerp(a, b, t):
    return tuple(a[i] + (b[i] - a[i]) * t for i in range(3))


def in_triangle(p, tri):
    a, b, c = tri
    n = cross(sub(b, a), sub(c, a))
    if n == (0, 0, 0) or dot(n, sub(p, a)) != 0:
        return False
    s = [dot(cross(sub(v, u), sub(p, u)), n) for u, v in ((a, b), (b, c), (c, a))]
    return all(x >= 0 for x in s) or all(x <= 0 for x in s)


# 八面体的特殊点
OCT_V = [tuple(Fr(s) if i == k else Fr(0) for i in range(3)) for k in range(3) for s in (1, -1)]
OCT_EDGES = [(a, b) for a, b in itertools.combinations(OCT_V, 2) if l1(sub(a, b)) == 2 and a != tuple(-c for c in b)]
OCT_E = [tuple((a[i] + b[i]) / 2 for i in range(3)) for a, b in OCT_EDGES]
OCT_F = [tuple(Fr(s, 3) for s in sg) for sg in itertools.product((1, -1), repeat=3)]
O = (Fr(0),) * 3

log(f"位置 {len(POS)} · T 面 {len(FACES)} · 八面体顶点 {len(OCT_V)} 棱中点 {len(OCT_E)} 面心 {len(OCT_F)}")

# R1
inside = [p for p in POS if l1(p) < 1]
on = [p for p in POS if l1(p) == 1]
r1 = not inside and O not in POS
log(f"R1 位置在开八面体内 {len(inside)} · 在边界上 {len(on)}（{sorted(on)}）· 原点是位置 {O in POS} : {'PASS' if r1 else 'FAIL'}")

# R2：面/棱进入内部（采样有理网格点，精确判定）
N = 12
def face_enters(f):
    a, b, c = sorted(f)
    for i in range(N + 1):
        for j in range(N + 1 - i):
            p = tuple(a[k] + (b[k] - a[k]) * Fr(i, N) + (c[k] - a[k]) * Fr(j, N) for k in range(3))
            if l1(p) < 1:
                return True
    return False


def edge_enters(a, b):
    return any(l1(lerp(a, b, Fr(i, 4 * N))) < 1 for i in range(4 * N + 1))


enter_faces = [f for f in FACES if face_enters(f)]
edges = {frozenset(e) for f in FACES for e in itertools.combinations(sorted(f), 2)}
enter_edges = [e for e in edges if edge_enters(*sorted(e))]
through = [f for f in FACES if in_triangle(O, sorted(f))]
r2 = len(enter_faces) == 12 and set(enter_faces) == set(through) and not enter_edges
log(f"R2 进入内部的面 {len(enter_faces)}（其中穿原点 {len(set(enter_faces) & set(through))}）· 进入内部的棱 {len(enter_edges)} : {'PASS' if r2 else 'FAIL'}")

# R3：截面菱形
def normal(f):
    a, b, c = sorted(f)
    return cross(sub(b, a), sub(c, a))


planes = {}
for f in through:
    n = normal(f)
    g = next(x for x in n if x)
    n = tuple(x / g for x in n)
    planes.setdefault(n, []).append(f)
r3_all = True
for n, fs in sorted(planes.items()):
    rhomb = [p for p in OCT_V + OCT_E if dot(p, n) == 0]
    cover = [all(in_triangle(p, sorted(f)) for p in rhomb) for f in fs]
    kinds = Counter("顶点" if p in OCT_V else "棱中点" for p in rhomb)
    ok = len(rhomb) == 4 and kinds == Counter({"顶点": 2, "棱中点": 2}) and all(cover)
    r3_all &= ok
    log(f"  σ_d 法向 {tuple(int(x) for x in n)}: 截面顶点 {sorted(tuple(str(c) for c in p) for p in rhomb)} · 两面各含整个截面 {cover}")
log(f"R3 每面 ∩ 八面体 ＝ σ_d 截面菱形，同平面两面重合于此 : {'PASS' if r3_all else 'FAIL'}")

# R4
on_rh = lambda p: any(dot(p, n) == 0 for n in planes)
cE = sum(on_rh(p) for p in OCT_E)
cF = sum(on_rh(p) for p in OCT_F)
fmult = Counter(sum(dot(p, n) == 0 for n in planes) for p in OCT_F)
r4 = cE == 12 and cF == 8 and on_rh(O)
log(f"R4 菱形上的八面体棱中点 {cE}/12 · 面心 {cF}/8（每面心所在菱形数 {dict(fmult)}）· 原点 {on_rh(O)} : {'PASS' if r4 else 'FAIL'}")

# R5：σ_d 平面切开八面体的块数 ＝ 开八面体内符号向量的种数（有理网格采样）
M = 9
sig = set()
for p in itertools.product(range(-M, M + 1), repeat=3):
    q = tuple(Fr(c, M + 1) for c in p)
    if l1(q) >= 1:
        continue
    s = tuple((dot(q, n) > 0) - (dot(q, n) < 0) for n in planes)
    if 0 not in s:
        sig.add(s)
r5 = len(sig) == 24
log(f"R5 六张 σ_d 平面切开八面体的块数 {len(sig)} : {'PASS' if r5 else 'FAIL'}")

# 证伪臂
def section(n):
    """过原点平面 n·x=0 与八面体 12 条棱的交点（截面多边形顶点）。"""
    pts = set()
    for a, b in OCT_EDGES:
        da, db = dot(a, n), dot(b, n)
        if da == 0:
            pts.add(a)
        if db == 0:
            pts.add(b)
        if da * db < 0:
            pts.add(lerp(a, b, da / (da - db)))
    return pts


assert all(section(n) == {p for p in OCT_V + OCT_E if dot(p, n) == 0} for n in planes), "截面函数与 R3 不一致"
rng = random.Random(1)
hits = tried = 0
while tried < 20:
    n = tuple(Fr(rng.randint(-5, 5)) for _ in range(3))
    if n == O or any(cross(n, m) == O for m in planes):
        continue
    tried += 1
    sec = section(n)
    if any(all(in_triangle(p, sorted(f)) for p in sec) for f in FACES):
        hits += 1
log(f"证伪臂：随机过原点平面（非 σ_d）的真截面落在某一张 T 面内 {hits}/{tried}（预期 0）")
io.open(OUT_PATH, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")
