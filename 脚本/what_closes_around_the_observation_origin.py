"""
what_closes_around_the_observation_origin.py

算什么：W³ 刚性八卦限摆法（W³ §1.6）里，观察原点 (0,0,0)（三距离壳 1/√2/√3 的中心，W³ §0）
        被哪些闭曲面（mod 2 的 2-闭链）闭合。两个面集：
          FANO（2-胞层，32 张互异面）· T（3-胞层，FANO ∪ 乘法孪生，88 张）。
        每条闭链分三类：原点在内（射线奇偶 = 1）· 原点在面上（某面含原点）· 原点在外。
        并记顶点组成（角 = 体对角位 (±1,±1,±1)，轴 = 面轴位 ±eᵢ）、面数、χ。
辖域：闭链按顶点子集穷举，顶点数 4..8；更大的闭链只由 P3 的张成秩间接读出。
      精确有理算术。射线方向取两个不同的有理方向，读数须一致。退化面（三点共线）面积为零，
      不参与射线计数。
预注册：
  P1  FANO 的闭链空间维数 1，唯一非零闭链 ＝ 8 张孤面，原点在内。
  P2  T 里原点在内的最小构形，除八面体外含「4 个同宇称角点」的正四面体边界；
      若乘法孪生面中不存在「3 个同宇称角点」型三角形，则 P2 FAIL。
  P3  顶点数 ≤ 8 的闭链张满 T 的全部闭链空间（29 维）。
判据自检：八面体 ⟹ 原点在内；平移到别处的一个四面体边界 ⟹ 原点在外；两方向一致。
"""
import io
import itertools
from collections import Counter, defaultdict
from fractions import Fraction as Fr

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
SRC = BASE + "/why_the_rigid_shell_cannot_close_orbit_reading.py"
OUT_PATH = BASE + "/what_closes_around_the_observation_origin_results.txt"
_LOG = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


src = io.open(SRC, encoding="utf-8").read()
MARK = "print(" + chr(34) + chr(92) + "n[G1]"
ns = {"itertools": itertools, "Counter": Counter}
exec(compile(src[src.index("def f8mul("):src.index(MARK)], SRC, "exec"), ns)
loc_B, FANO, T = ns["loc_B"], ns["FANO"], ns["T"]


def faceset(lines):
    fc = Counter()
    for b in range(8):
        for L in lines:
            fc[frozenset(loc_B(b, x)[1:] for x in L)] += 1
    return fc


def is_corner(v):
    return all(c != 0 for c in v)


def sub(a, b):
    return tuple(a[i] - b[i] for i in range(3))


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def dot(a, b):
    return sum(a[i] * b[i] for i in range(3))


def degenerate(f):
    p, q, r = sorted(f)
    return cross(sub(q, p), sub(r, p)) == (0, 0, 0)


def contains_origin(f):
    if degenerate(f):
        p, q, r = sorted(f)
        # 线段含原点？（三点共线时取两端）
        pts = sorted(f)
        for a, b in itertools.combinations(pts, 2):
            if cross(a, b) == (0, 0, 0) and dot(a, b) < 0:
                return True
        return False
    p, q, r = [tuple(Fr(c) for c in v) for v in sorted(f)]
    n = cross(sub(q, p), sub(r, p))
    if dot(n, p) != 0:
        return False
    # 原点在平面内：看重心坐标
    def area(a, b, c):
        return dot(cross(sub(b, a), sub(c, a)), n)
    o = (Fr(0), Fr(0), Fr(0))
    A = area(p, q, r)
    l1, l2, l3 = area(o, q, r) / A, area(p, o, r) / A, area(p, q, o) / A
    return l1 >= 0 and l2 >= 0 and l3 >= 0


def ray_hits(f, d):
    """射线 t·d (t>0) 与三角形 f 的交点个数（0/1）；擦边返回 None。"""
    if degenerate(f):
        return 0
    p, q, r = [tuple(Fr(c) for c in v) for v in sorted(f)]
    n = cross(sub(q, p), sub(r, p))
    den = dot(n, d)
    if den == 0:
        return 0
    t = dot(n, p) / den
    if t <= 0:
        return 0
    x = tuple(t * c for c in d)
    def area(a, b, c):
        return dot(cross(sub(b, a), sub(c, a)), n)
    A = area(p, q, r)
    ls = (area(x, q, r) / A, area(p, x, r) / A, area(p, q, x) / A)
    if any(l == 0 for l in ls):
        return None
    return 1 if all(l > 0 for l in ls) else 0


DIRS = [(Fr(1), Fr(1, 3), Fr(1, 7)), (Fr(-2, 5), Fr(1), Fr(3, 11))]


def classify(cyc):
    if any(contains_origin(f) for f in cyc):
        return "原点在面上"
    reads = []
    for d in DIRS:
        hs = [ray_hits(f, d) for f in cyc]
        if any(h is None for h in hs):
            reads.append(None)
        else:
            reads.append(sum(hs) % 2)
    reads = [r for r in reads if r is not None]
    if not reads or len(set(reads)) != 1:
        return "判不了"
    return "原点在内" if reads[0] == 1 else "原点在外"


def boundary_edges(faces):
    c = Counter()
    for f in faces:
        for p in itertools.combinations(sorted(f), 2):
            c[frozenset(p)] += 1
    return c


def cycles_on_vertex_set(Fs, vs):
    """顶点子集 vs 上、只用 Fs 中全落在 vs 里的面，列出全部非零 mod 2 闭链（每条用全部顶点）。"""
    fs = [f for f in Fs if f <= vs]
    if len(fs) < 4:
        return []
    E = sorted({frozenset(p) for f in fs for p in itertools.combinations(sorted(f), 2)}, key=sorted)
    ei = {e: i for i, e in enumerate(E)}
    cols = []
    for f in fs:
        m = 0
        for p in itertools.combinations(sorted(f), 2):
            m |= 1 << ei[frozenset(p)]
        cols.append(m)
    # 求零空间（按面编号的比特向量）
    basis = []   # (edge_mask, face_mask)
    kernel = []
    for j, m in enumerate(cols):
        fm = 1 << j
        for bm, bf in basis:
            if m & (bm & -bm):
                m ^= bm
                fm ^= bf
        if m == 0:
            kernel.append(fm)
        else:
            # 保持主元为最低位
            basis.append((m, fm))
            basis.sort(key=lambda t: t[0] & -t[0])
    out = []
    k = len(kernel)
    if k > 16:
        return None
    for mask in range(1, 1 << k):
        fm = 0
        for i in range(k):
            if mask >> i & 1:
                fm ^= kernel[i]
        cyc = frozenset(fs[i] for i in range(len(fs)) if fm >> i & 1)
        if {v for f in cyc for v in f} == set(vs):
            out.append(cyc)
    return out


def describe(cyc):
    V = {v for f in cyc for v in f}
    E = boundary_edges(cyc)
    nc = sum(1 for v in V if is_corner(v))
    chi = len(V) - len(E) + len(cyc)
    ndeg = sum(1 for f in cyc if degenerate(f))
    parity = Counter()
    for v in V:
        if is_corner(v):
            parity["角+" if v[0] * v[1] * v[2] > 0 else "角−"] += 1
    return (len(V), nc, len(V) - nc, len(cyc), ndeg, chi, tuple(sorted(parity.items())))


def rank_of(Fs, cycles):
    idx = {f: i for i, f in enumerate(Fs)}
    rows = []
    for c in cycles:
        m = 0
        for f in c:
            m |= 1 << idx[f]
        rows.append(m)
    basis = {}
    for m in rows:
        while m:
            h = m.bit_length() - 1
            if h in basis:
                m ^= basis[h]
            else:
                basis[h] = m
                break
    return len(basis)


log("=" * 78)
log("what_closes_around_the_observation_origin")
log("=" * 78)

# ── 判据自检 ──
octa = frozenset(frozenset([(s1, 0, 0), (0, s2, 0), (0, 0, s3)])
                 for s1 in (1, -1) for s2 in (1, -1) for s3 in (1, -1))
shift = (5, 5, 5)
tet = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
tet_far = frozenset(frozenset(tuple(v[i] + shift[i] for i in range(3)) for v in c)
                    for c in itertools.combinations(tet, 3))
tet_here = frozenset(frozenset(c) for c in itertools.combinations(tet, 3))
g_oct, g_far, g_here = classify(octa), classify(tet_far), classify(tet_here)
ok_self = (g_oct, g_far, g_here) == ("原点在内", "原点在外", "原点在内")
log(f"G0 判据自检 · 八面体 {g_oct} · 远处四面体 {g_far} · 原点四面体 {g_here}  "
    f"{'PASS' if ok_self else 'FAIL'}")

for name, lines, expect_dim in (("FANO", FANO, 1), ("T", T, 29)):
    fc = faceset(lines)
    Fs = list(fc)
    V = sorted({v for f in Fs for v in f})
    log()
    log(f"── {name} · 互异面 {len(Fs)} · 退化面 {sum(1 for f in Fs if degenerate(f))} · "
        f"含原点的面 {sum(1 for f in Fs if contains_origin(f))}")
    # 面型：顶点组成
    comp = Counter()
    for f in Fs:
        nc = sum(1 for v in f if is_corner(v))
        tag = f"{nc}角{3 - nc}轴"
        if nc == 3:
            prods = {v[0] * v[1] * v[2] for v in f}
            tag += "·同宇称" if len(prods) == 1 else "·混宇称"
        if degenerate(f):
            tag += "·退化"
        if contains_origin(f):
            tag += "·含原点"
        comp[tag] += 1
    log(f"   面型 = {dict(sorted(comp.items()))}")

    allc = set()
    skipped = 0
    for k in range(4, 9):
        for vs in itertools.combinations(V, k):
            got = cycles_on_vertex_set(Fs, frozenset(vs))
            if got is None:
                skipped += 1
                continue
            allc.update(got)
    log(f"   顶点数 4..8 上的闭链 {len(allc)} 条（跳过核维数 >16 的顶点子集 {skipped} 个）")
    # 只报「极小」闭链：不真包含更小的非零闭链
    allc_sorted = sorted(allc, key=len)
    minimal = []
    for c in allc_sorted:
        if not any(m < c for m in minimal):
            minimal.append(c)
    table = defaultdict(int)
    for c in minimal:
        table[(describe(c), classify(c))] += 1
    log(f"   极小闭链 {len(minimal)} 条，按（顶点数, 角, 轴, 面数, 退化面, χ, 角宇称）× 原点位置:")
    for (desc, cl), n in sorted(table.items()):
        log(f"     {desc}  {cl}: {n}")
    r_all = rank_of(Fs, allc)
    log(f"   这些闭链张成的秩 = {r_all}  (闭链空间维数 {expect_dim})  "
        f"P3{'（仅 T）' if name == 'T' else ''}: {'张满' if r_all == expect_dim else '未张满'}")
    if name == "FANO":
        lone = frozenset(f for f, v in fc.items() if v == 1)
        ok_p1 = len(allc) == 1 and next(iter(allc)) == lone and classify(lone) == "原点在内"
        log(f"   P1 唯一闭链 ＝ 8 张孤面且原点在内 ? {'PASS' if ok_p1 else 'FAIL'}")
    else:
        tets = [c for c in minimal if describe(c)[0] == 4 and describe(c)[1] == 4
                and classify(c) == "原点在内"]
        log(f"   P2 原点在内的 4 角点正四面体边界 {len(tets)} 个  {'PASS' if tets else 'FAIL'}")

with io.open(OUT_PATH, "w", encoding="utf-8") as fh:
    fh.write("\n".join(_LOG) + "\n")
log(f"\n结果已写入 {OUT_PATH}")


# ── 原点在内的闭链：几何上围出的是哪一块 ──
def plane_of(f):
    p, q, r = sorted(f)
    n = cross(sub(q, p), sub(r, p))
    g = 0
    for c in n:
        g = abs(c) if g == 0 else __import__("math").gcd(g, abs(c))
    n = tuple(c // g for c in n)
    k = dot(n, p)
    if k < 0 or (k == 0 and n < tuple(-c for c in n)):
        n, k = tuple(-c for c in n), -k
    return n, k


fcT = faceset(T)
FsT = list(fcT)
encl = set()
for k in range(4, 9):
    for vs in itertools.combinations(sorted({v for f in FsT for v in f}), k):
        for c in cycles_on_vertex_set(FsT, frozenset(vs)) or []:
            if classify(c) == "原点在内":
                encl.add(c)
OCT_PLANES = {(tuple(s), 1) for s in itertools.product((1, -1), repeat=3)}
body = Counter()
bad = 0
for c in encl:
    planes = {plane_of(f) for f in c if not degenerate(f)}
    if not planes <= OCT_PLANES:
        bad += 1
        continue
    sig = frozenset(n for n, _ in planes)
    prods = {n[0] * n[1] * n[2] for n in sig}
    if len(sig) == 8:
        body["八面体（8 平面）"] += 1
    elif len(sig) == 4 and len(prods) == 1:
        body[f"正四面体（4 平面，法向积 {prods.pop():+d}）"] += 1
    else:
        body[f"其他 {len(sig)} 平面"] += 1
log()
log(f"Y1 原点在内的闭链（顶点 ≤ 8）共 {len(encl)} 条；非退化面不全在 ±x±y±z=1 上的 {bad} 条")
log(f"Y1 按所用平面归类 = {dict(body)}")
cross_par = sum(1 for f in FsT for a, b in itertools.combinations(sorted(f), 2)
                if is_corner(a) and is_corner(b) and a[0] * a[1] * a[2] != b[0] * b[1] * b[2])
log(f"Y2 T 复形里异宇称角点之间的棱（＝ 立方体棱）数 = {cross_par}")
with io.open(OUT_PATH, "w", encoding="utf-8") as fh:
    fh.write("\n".join(_LOG) + "\n")


def inside(cyc, P):
    P = tuple(Fr(c) for c in P)
    moved = [frozenset(tuple(Fr(v[i]) - P[i] for i in range(3)) for v in f) for f in cyc]
    reads = set()
    for d in DIRS:
        hs = [ray_hits(f, d) for f in moved]
        if any(h is None for h in hs):
            continue
        reads.add(sum(hs) % 2)
    return reads.pop() if len(reads) == 1 else None


corners_all = list(itertools.product((1, -1), repeat=3))
tips = {v: tuple(Fr(c, 2) for c in v) for v in corners_all}   # 角尖 {v, 三个相邻轴点} 的重心方向上取 v/2
body2 = Counter()
for c in encl:
    planes = {plane_of(f) for f in c if not degenerate(f)}
    if len(planes) != 5:
        continue
    got = tuple(sorted(("+" if v[0] * v[1] * v[2] > 0 else "−") for v in corners_all
                       if inside(c, tips[v]) == 1))
    body2[got] += 1
log()
log(f"Y3 「5 平面」闭链内部含哪些角尖（测试点 v/2，v 为角点）= {dict(body2)}")
chk = {"八面体": inside(octa, (Fr(1, 2),) * 3), "T+": inside(tet_here, (Fr(1, 2),) * 3)}
log(f"Y3 自检 · 测试点 (½,½,½) 在八面体内 ? {chk['八面体']}（须 0）· 在 T+ 内 ? {chk['T+']}（须 1）")
with io.open(OUT_PATH, "w", encoding="utf-8") as fh:
    fh.write("\n".join(_LOG) + "\n")
