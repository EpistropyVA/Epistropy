"""
do_the_24_chambers_kill_the_handshake_cycles.py

算什么：把 `W³ §1.6` 的 T 面集（88 张互异面）按几何点集取公共细分，得 2-复形 K′；
        把缺陷八面体 |x|+|y|+|z|<1 被六张 σ_d 截面菱形切出的 24 室当作 3-胞贴上，
        在 𝔽₂ 上读：dim Z₂(K′) · 贴 24 室后 dim H₂ · 「经原点」12 维的残余 · 八面体类是否被杀。
辖域：典范标号、正规基；T 面与坐标取自 `why_the_rigid_shell_cannot_close_orbit_reading.py`
      （与 `what_lies_inside_the_defect_octahedron.py` 同一构造）。精确有理算术（Fraction）。
      K′ ＝ 88 张面作为 ℝ³ 点集之并的公共细分：每张非退化面按「所有其他面与其所在平面的交线」
      切开；共面重叠区域按点集取同一组小块（取法 A，主读数）。12 张退化面（三点共线）在 K′
      中只贡献 1-胞，其 2-链像为 0。取法 B（双层）：穿原点面的小块按所属原面各留一份，
      24 室在每张 σ_d 上选两层之一贴，2⁶ 种选法全扫。
      「经原点残余」两种读法都报：
        严格读法 ＝ rank(φZ_T + B) − rank(φZ_17 + B)（Z_T 的 29 维模平面 17 维，在 H₂ 中还剩几维）；
        推离读法 ＝ φZ_T 在八面体开内部小块上的投影，模 B 的同一投影，剩几维
                   （＝ 有几维经原点闭链不能靠 3-胞推出八面体内部）。
预注册（运行前写定）：
  调用方预测：加 24 室后经原点 12 维全部被杀（剩 0），八面体类也被杀，H₂ 降到 ≤ 17。
               FAIL 格：经原点残余 > 0。
  本脚本补充：
  Q1 严格读法残余 ＝ 12，调用方预测该格 FAIL。机制：每张穿原点面在八面体外有自己独占的小块，
     该小块系数是 C₂(K′) 上的线性泛函，在全部室边界上为 0（室边界支撑在闭八面体内），
     在 φZ_17 上为 0，而限制映射 Z_T → 𝔽₂¹² 满秩（§1.6 已测）⟹ 残余 12 与贴哪些室无关。
  Q2 复现闸「dim Z₂(K′) ＝ 29」预期不成立：几何并不是抽象复形的嵌入（六个菱形在八面体内两两
     相交于过原点的弦），K′ 多出每室一个球面；预测 dim Z₂(K′) ＝ 29 − 1 + 24 ＝ 52，
     且 Z₂(K′) ＝ φZ_T ＋ B（φ 在 Z_T 上单）。若读数 ≠ 52，先查细分（面积和、每面 χ=1）。
  Q3 24 个室边界线性无关（rank B ＝ 24），贴后 dim H₂ ＝ 28（＝ 29 减八面体）。
  Q4 八面体类（8 张孤面之和）在 B 中：被杀。
  Q5 推离读法：贴全部 24 室残余 0；只贴一半（T 轨道 12 室 / 随机 12 室）残余 > 0。
  Q6 取法 B：Q1 的严格残余在 64 种层选择下恒为 12。
证伪臂：只贴 24 室中的一半（纯转动群 T 作用下一个室的轨道，12 室；另加随机 12 室）：
        推离残余应 > 0；严格残余应仍为 12（若严格残余在半数时降了而全数时不降 ⟹ 读数逻辑错）。
𝔽₂ 秩两臂：手写位掩码消元 ＋ galois。
"""
import io
import itertools
import random
import functools
from fractions import Fraction as Fr
from collections import Counter, defaultdict

import numpy as np
import galois

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
SRC = BASE + "/why_the_rigid_shell_cannot_close_orbit_reading.py"
OUT_PATH = BASE + "/do_the_24_chambers_kill_the_handshake_cycles_results.txt"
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
FACES = sorted({frozenset(LOC[b][x] for x in L) for b in range(8) for L in T}, key=sorted)
FACES = [tuple(sorted(f)) for f in FACES]
O = (Fr(0),) * 3

# ---------------------------------------------------------------- 向量工具
sub = lambda a, b: tuple(a[i] - b[i] for i in range(len(a)))
add = lambda a, b: tuple(a[i] + b[i] for i in range(len(a)))
mul = lambda a, t: tuple(x * t for x in a)
dot = lambda a, b: sum(a[i] * b[i] for i in range(len(a)))
l1 = lambda p: sum(abs(c) for c in p)


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


cr2 = lambda a, b: a[0] * b[1] - a[1] * b[0]


def normalize(v):
    g = next(x for x in v if x)
    return tuple(x / g for x in v)


def plane_of(f):
    a, b, c = f
    n = cross(sub(b, a), sub(c, a))
    if n == O:
        return None
    n = normalize(n)
    return (n, dot(n, a))


# ---------------------------------------------------------------- 抽象复形 T
def bdry_abs(f):
    return [frozenset(e) for e in itertools.combinations(f, 2)]


PL = [plane_of(f) for f in FACES]
DEG = [i for i, p in enumerate(PL) if p is None]
THRU = [i for i, f in enumerate(FACES) if PL[i] is not None and PL[i][1] == 0]
EIGHT = {}
for s in itertools.product((1, -1), repeat=3):
    n = tuple(Fr(x) for x in s)
    g = n[next(i for i in range(3) if n[i])]
    EIGHT[(normalize(n), Fr(1) / g)] = s
ONPLANE = [i for i, f in enumerate(FACES) if (PL[i] is None) or PL[i] in EIGHT]
ISO = [i for i, f in enumerate(FACES) if all(l1(p) == 1 for p in f)]  # 中·中·中 孤面
log(f"T 面 {len(FACES)} · 退化 {len(DEG)} · 穿原点 {len(THRU)} · 落在 8 平面上 {len(ONPLANE)}（含退化）· 孤面 {len(ISO)}")

# ---------------------------------------------------------------- 𝔽₂ 位掩码消元
def rank_bits(vecs):
    piv = {}
    r = 0
    for v in vecs:
        while v:
            h = v.bit_length() - 1
            if h in piv:
                v ^= piv[h]
            else:
                piv[h] = v
                r += 1
                break
    return r


def reduce_by(piv, v):
    while v:
        h = v.bit_length() - 1
        if h in piv:
            v ^= piv[h]
        else:
            return v
    return 0


def span_basis(vecs):
    piv = {}
    for v in vecs:
        v = reduce_by(piv, v)
        if v:
            piv[v.bit_length() - 1] = v
    return piv


def nullspace_bits(rows_of_cols, ncols):
    """列向量 cols[j]（位掩码，行索引）；返回 ker 的基（位掩码，列索引）。"""
    piv = {}  # pivot bit -> (vec, combo)
    basis = []
    for j in range(ncols):
        v, c = rows_of_cols[j], 1 << j
        while v:
            h = v.bit_length() - 1
            if h in piv:
                pv, pc = piv[h]
                v ^= pv
                c ^= pc
            else:
                piv[h] = (v, c)
                break
        if not v:
            basis.append(c)
    return basis


# 抽象 Z_T
AE = sorted({e for f in FACES for e in bdry_abs(f)}, key=lambda e: sorted(e))
AEi = {e: i for i, e in enumerate(AE)}
colsT = [sum(1 << AEi[e] for e in bdry_abs(f)) for f in FACES]
ZT = nullspace_bits(colsT, len(FACES))
Z17 = nullspace_bits([colsT[i] for i in ONPLANE], len(ONPLANE))
Z17 = [sum(1 << ONPLANE[j] for j in range(len(ONPLANE)) if (z >> j) & 1) for z in Z17]
thru_mask = sum(1 << i for i in THRU)
restr_rank = rank_bits([z & thru_mask for z in ZT])
log(f"抽象：dim Z_T = {len(ZT)} · 平面子空间 dim Z_17 = {len(Z17)} · 限制到 12 张穿原点面的秩 = {restr_rank}")

# ---------------------------------------------------------------- 逐面平面排列
def proj_axis(n):
    return max(range(3), key=lambda k: abs(n[k]))


def to2(p, k):
    return tuple(p[i] for i in range(3) if i != k)


def to3(q, k, n, d):
    idx = [i for i in range(3) if i != k]
    p = [None] * 3
    p[idx[0]], p[idx[1]] = q
    p[k] = (d - n[idx[0]] * q[0] - n[idx[1]] * q[1]) / n[k]
    return tuple(p)


def clip_to_tri(P, Q, tri2):
    """2D 线段 PQ 裁到三角形内（闭），返回 (P',Q') 或 None。"""
    a, b, c = tri2
    lo, hi = Fr(0), Fr(1)
    for u, v, w in ((a, b, c), (b, c, a), (c, a, b)):
        e = sub(v, u)
        s = 1 if cr2(e, sub(w, u)) > 0 else -1
        f0 = s * cr2(e, sub(P, u))
        f1 = s * cr2(e, sub(Q, u))
        if f0 < 0 and f1 < 0:
            return None
        if f0 >= 0 and f1 >= 0:
            continue
        t = f0 / (f0 - f1)
        if f0 < 0:
            lo = max(lo, t)
        else:
            hi = min(hi, t)
        if lo > hi:
            return None
    P2, Q2 = add(P, mul(sub(Q, P), lo)), add(P, mul(sub(Q, P), hi))
    return None if P2 == Q2 else (P2, Q2)


def plane_cut(f, n, d):
    """三角形 f（3D）与平面 n·x=d 的交：返回 ('seg',A,B) / ('pt',A) / ('co',) / None。"""
    ds = [dot(n, p) - d for p in f]
    if all(x == 0 for x in ds):
        return ('co',)
    pts = set(p for p, x in zip(f, ds) if x == 0)
    for i, j in ((0, 1), (1, 2), (0, 2)):
        if ds[i] * ds[j] < 0:
            t = ds[i] / (ds[i] - ds[j])
            pts.add(add(f[i], mul(sub(f[j], f[i]), t)))
    pts = sorted(pts)
    if len(pts) == 2:
        return ('seg', pts[0], pts[1])
    if len(pts) == 1:
        return ('pt', pts[0])
    return None


def seg_points(segs, extra_pts):
    """每条线段上的全部切点（与其他线段的交点 ＋ 落在其上的附加点）。"""
    cuts = [set([s[0], s[1]]) for s in segs]
    for i in range(len(segs)):
        p1, p2 = segs[i]
        r = sub(p2, p1)
        for j in range(i + 1, len(segs)):
            q1, q2 = segs[j]
            s = sub(q2, q1)
            den = cr2(r, s)
            qp = sub(q1, p1)
            if den != 0:
                t = cr2(qp, s) / den
                u = cr2(qp, r) / den
                if 0 <= t <= 1 and 0 <= u <= 1:
                    X = add(p1, mul(r, t))
                    cuts[i].add(X)
                    cuts[j].add(X)
            elif cr2(qp, r) == 0:  # 共线
                for X in (q1, q2):
                    t = dot(sub(X, p1), r) / dot(r, r)
                    if 0 <= t <= 1:
                        cuts[i].add(X)
                for X in (p1, p2):
                    u = dot(sub(X, q1), s) / dot(s, s)
                    if 0 <= u <= 1:
                        cuts[j].add(X)
        for X in extra_pts:
            if cr2(sub(X, p1), r) == 0:
                t = dot(sub(X, p1), r) / dot(r, r)
                if 0 < t < 1:
                    cuts[i].add(X)
    edges = set()
    for (p1, p2), cs in zip(segs, cuts):
        r = sub(p2, p1)
        cs = sorted(cs, key=lambda X: dot(sub(X, p1), r))
        for a, b in zip(cs, cs[1:]):
            if a != b:
                edges.add(frozenset((a, b)))
    return edges


def faces_of_arrangement(edges):
    adj = defaultdict(list)
    for e in edges:
        a, b = tuple(e)
        adj[a].append(b)
        adj[b].append(a)

    def half(v):
        return 0 if (v[1] > 0 or (v[1] == 0 and v[0] > 0)) else 1

    def cmp(u, w):
        hu, hw = half(u), half(w)
        if hu != hw:
            return hu - hw
        c = cr2(u, w)
        return -1 if c > 0 else (1 if c < 0 else 0)

    order = {}
    for v, nb in adj.items():
        nb.sort(key=functools.cmp_to_key(lambda a, b: cmp(sub(a, v), sub(b, v))))
        order[v] = {w: i for i, w in enumerate(nb)}
    # 连通性
    seen, comp = set(), 0
    for v in adj:
        if v in seen:
            continue
        comp += 1
        st = [v]
        seen.add(v)
        while st:
            x = st.pop()
            for y in adj[x]:
                if y not in seen:
                    seen.add(y)
                    st.append(y)
    used = set()
    faces = []
    for a in adj:
        for b in adj[a]:
            if (a, b) in used:
                continue
            walk = []
            u, v = a, b
            while (u, v) not in used:
                used.add((u, v))
                walk.append(u)
                nb = adj[v]
                i = order[v][u]
                w = nb[(i - 1) % len(nb)]  # 顺时针方向下一条 ⟹ 面在左侧
                u, v = v, w
            area = sum(cr2(walk[i], walk[(i + 1) % len(walk)]) for i in range(len(walk))) / 2
            faces.append((walk, area))
    return faces, comp, len(adj)


# 每个非退化面的切割
PIECES = {}          # key -> dict(plane, verts3 cycle)
FACE_PIECES = {}     # 原面 i -> [key]
checks = []
ALLV = set()
for i, f in enumerate(FACES):
    if PL[i] is None:
        continue
    n, d = PL[i]
    k = proj_axis(n)
    tri2 = [to2(p, k) for p in f]
    segs2 = [(tri2[0], tri2[1]), (tri2[1], tri2[2]), (tri2[0], tri2[2])]
    extra = []
    for j, g in enumerate(FACES):
        if j == i:
            continue
        if PL[j] is None:  # 退化面：视作线段
            gs = sorted(set(g))
            ends = (gs[0], gs[-1])
            ds = [dot(n, p) - d for p in ends]
            if ds[0] == 0 and ds[1] == 0:
                c = clip_to_tri(to2(ends[0], k), to2(ends[1], k), tri2)
                if c:
                    segs2.append(c)
            elif ds[0] * ds[1] <= 0:
                t = ds[0] / (ds[0] - ds[1])
                extra.append(to2(add(ends[0], mul(sub(ends[1], ends[0]), t)), k))
            continue
        cut = plane_cut(g, n, d)
        if cut is None:
            continue
        if cut[0] == 'co':
            g2 = [to2(p, k) for p in g]
            for a, b in ((g2[0], g2[1]), (g2[1], g2[2]), (g2[0], g2[2])):
                c = clip_to_tri(a, b, tri2)
                if c:
                    segs2.append(c)
        elif cut[0] == 'seg':
            c = clip_to_tri(to2(cut[1], k), to2(cut[2], k), tri2)
            if c:
                segs2.append(c)
        else:
            extra.append(to2(cut[1], k))
    edges = seg_points(segs2, extra)
    fcs, comp, nv = faces_of_arrangement(edges)
    bounded = [(w, a) for w, a in fcs if a > 0]
    outer = [(w, a) for w, a in fcs if a <= 0]
    tri_area = abs(cr2(sub(tri2[1], tri2[0]), sub(tri2[2], tri2[0]))) / 2
    chi = nv - len(edges) + len(bounded)
    checks.append((comp == 1, len(outer) == 1, sum(a for _, a in bounded) == tri_area, chi == 1))
    keys = []
    for w, a in bounded:
        w3 = [to3(q, k, n, d) for q in w]
        ALLV.update(w3)
        key = (PL[i], frozenset(w3))
        if key not in PIECES:
            PIECES[key] = {"plane": PL[i], "walk": w3, "area2": a, "k": k}
        keys.append(key)
    FACE_PIECES[i] = keys
    for q in (to3(p, k, n, d) for e in edges for p in e):
        ALLV.add(q)

okc = [all(c[j] for c in checks) for j in range(4)]
log(f"细分自检（76 张非退化面）：排列连通 {okc[0]} · 恰一外面 {okc[1]} · 小块面积和 ＝ 原面积 {okc[2]} · 每面 χ＝1 {okc[3]}")

# 退化面的端点也入顶点集
for i in DEG:
    ALLV.update(FACES[i])

# ---------------------------------------------------------------- 全局棱细分
LINES = defaultdict(set)   # line key -> 点集
RAW_EDGES = []


def line_key(a, b):
    dvec = normalize(sub(b, a))
    foot = sub(a, mul(dvec, dot(a, dvec) / dot(dvec, dvec)))
    return (dvec, foot)


for key, pc in PIECES.items():
    w = pc["walk"]
    for a, b in zip(w, w[1:] + w[:1]):
        LINES[line_key(a, b)].update((a, b))
for i in DEG:
    gs = sorted(set(FACES[i]))
    LINES[line_key(gs[0], gs[-1])].update(gs)
ALLV = sorted(ALLV)
for lk, pts in LINES.items():
    dvec, foot = lk
    for v in ALLV:
        if cross(sub(v, foot), dvec) == O:
            pts.add(v)
LINEORD = {lk: sorted(pts, key=lambda X: dot(X, lk[0])) for lk, pts in LINES.items()}
LINEIDX = {lk: {p: j for j, p in enumerate(ps)} for lk, ps in LINEORD.items()}


def refine(a, b):
    lk = line_key(a, b)
    ps, ix = LINEORD[lk], LINEIDX[lk]
    i, j = sorted((ix[a], ix[b]))
    return [frozenset((ps[t], ps[t + 1])) for t in range(i, j)]


EDGES_K = set()
PKEYS = sorted(PIECES, key=lambda kk: (kk[0], sorted(kk[1])))
PIDX = {kk: i for i, kk in enumerate(PKEYS)}
PBD = []
for kk in PKEYS:
    w = PIECES[kk]["walk"]
    c = Counter()
    for a, b in zip(w, w[1:] + w[:1]):
        for e in refine(a, b):
            c[e] += 1
    bd = [e for e, m in c.items() if m % 2]
    PBD.append(bd)
    EDGES_K.update(c)
for i in DEG:
    gs = sorted(set(FACES[i]))
    EDGES_K.update(refine(gs[0], gs[-1]))
EK = sorted(EDGES_K, key=lambda e: sorted(e))
EKi = {e: i for i, e in enumerate(EK)}
VK = sorted({p for e in EK for p in e})
nV, nE, nF = len(VK), len(EK), len(PKEYS)
log(f"K′：V = {nV} · E = {nE} · F = {nF} · χ = {nV - nE + nF}")
log(f"  每张原面的小块数分布（非退化 76 张）：{dict(sorted(Counter(len(FACE_PIECES[i]) for i in FACE_PIECES).items()))}")
pc_owner = Counter(kk for i in FACE_PIECES for kk in FACE_PIECES[i])
log(f"  小块被几张原面覆盖（点集取同一组）：{dict(sorted(Counter(pc_owner.values()).items()))}")

colsK = [sum(1 << EKi[e] for e in bd) for bd in PBD]


def phi(mask_T):
    """抽象 2-链（88 位）→ K′ 2-链（小块位掩码）。"""
    v = 0
    for i in range(len(FACES)):
        if (mask_T >> i) & 1 and i in FACE_PIECES:
            for kk in FACE_PIECES[i]:
                v ^= 1 << PIDX[kk]
    return v


def bd_K(v, cols=colsK):
    r = 0
    j = 0
    while v:
        if v & 1:
            r ^= cols[j]
        v >>= 1
        j += 1
    return r


rank_d2 = rank_bits(colsK)
dimZK = nF - rank_d2
phiZT = [phi(z) for z in ZT]
phiZ17 = [phi(z) for z in Z17]
log(f"dim Z₂(K′) = {dimZK} · φ 为链映射（φZ_T 全为闭链）{all(bd_K(v) == 0 for v in phiZT)} · rank φZ_T = {rank_bits(phiZT)} · rank φZ_17 = {rank_bits(phiZ17)}")

# ---------------------------------------------------------------- 24 室
SIGD = sorted({PL[i] for i in THRU})
NS = [n for n, _ in SIGD]
EPS = Fr(1, 10 ** 6)


def centroid(w):
    return tuple(sum(p[t] for p in w) / len(w) for t in range(3))


def sigvec(p):
    s = tuple((dot(p, n) > 0) - (dot(p, n) < 0) for n in NS)
    return s


INOCT = [kk for kk in PKEYS if all(l1(p) <= 1 for p in PIECES[kk]["walk"])]
INTERIOR = [kk for kk in INOCT if l1(centroid(PIECES[kk]["walk"])) < 1]
SURFACE = [kk for kk in INOCT if l1(centroid(PIECES[kk]["walk"])) == 1]
log(f"闭八面体内的小块 {len(INOCT)} ＝ 内部（菱形小块）{len(INTERIOR)} ＋ 表面 {len(SURFACE)}；表面小块面积（2D 投影和）按平面检查见下")
chambers = defaultdict(list)
bad = 0
for kk in INOCT:
    c = centroid(PIECES[kk]["walk"])
    n = kk[0][0]
    for side in (1, -1):
        p = add(c, mul(n, EPS * side))
        if l1(p) >= 1:
            continue
        s = sigvec(p)
        if 0 in s:
            bad += 1
            continue
        chambers[s].append(kk)
CH = sorted(chambers)
Bvec = [sum(1 << PIDX[kk] for kk in chambers[s]) for s in CH]
log(f"室数 {len(CH)} · 判侧失败 {bad} · 每室边界小块数分布 {dict(Counter(len(chambers[s]) for s in CH))} · 室边界全为闭链 {all(bd_K(b) == 0 for b in Bvec)}")
rkB = rank_bits(Bvec)
octv = phi(sum(1 << i for i in ISO))
Bpiv = span_basis(Bvec)
oct_killed = reduce_by(Bpiv, octv) == 0
log(f"rank B = {rkB} · 八面体 φ(Σ孤面) 为闭链 {bd_K(octv) == 0} · ∈ B（被杀）{oct_killed} · Σ全部室边界 ＝ 八面体 {functools.reduce(lambda a, b: a ^ b, Bvec) == octv}")

# Z(K′) 与 φZ_T + B 的关系
rk_ZT_B = rank_bits(phiZT + Bvec)
log(f"rank(φZ_T + B) = {rk_ZT_B}（与 dim Z₂(K′) = {dimZK} 比：相等 ⟹ Z₂(K′) ＝ φZ_T ＋ B）· φZ_T ∩ B 维数 = {rank_bits(phiZT) + rkB - rk_ZT_B}")

INT_MASK = sum(1 << PIDX[kk] for kk in INTERIOR)


def readings(Bsel, phZT=phiZT, phZ17=phiZ17, intmask=INT_MASK, cols=colsK, dz=dimZK):
    rB = rank_bits(Bsel)
    H2 = dz - rB
    strict = rank_bits(phZT + Bsel) - rank_bits(phZ17 + Bsel)
    push = rank_bits([v & intmask for v in phZT] + [b & intmask for b in Bsel]) - rank_bits([b & intmask for b in Bsel])
    return rB, H2, strict, push


rB, H2a, strict_all, push_all = readings(Bvec)
_, H2_0, strict_0, push_0 = readings([])
log(f"无 3-胞：dim H₂(K′) = {H2_0} · 严格残余 {strict_0} · 推离残余（经原点闭链在内部的投影秩）{push_0}")
log(f"贴 24 室：dim H₂ = {H2a} · 严格残余 {strict_all} · 推离残余 {push_all}")
# 严格残余的机制：外部独占小块
priv = []
for i in THRU:
    own = [kk for kk in FACE_PIECES[i] if pc_owner[kk] == 1 and kk not in INOCT]
    priv.append(own[0] if own else None)
log(f"  机制核对：12 张穿原点面各有八面体外独占小块 {sum(p is not None for p in priv)}/12 · 该坐标在全部室边界上为 0 {all(all(not (b >> PIDX[p]) & 1 for b in Bvec) for p in priv if p)} · φZ_T 在这 12 个坐标上的秩 {rank_bits([sum(((v >> PIDX[p]) & 1) << t for t, p in enumerate(priv) if p) for v in phiZT])}")

# ---------------------------------------------------------------- 证伪臂：半数室
def rot_ok(M):
    return round(np.linalg.det(np.array(M, dtype=float))) == 1


PERMS = []
for perm in itertools.permutations(range(3)):
    for sg in itertools.product((1, -1), repeat=3):
        M = [[sg[r] if c == perm[r] else 0 for c in range(3)] for r in range(3)]
        PERMS.append(M)


def app(M, p):
    return tuple(sum(M[r][c] * p[c] for c in range(3)) for r in range(3))


def chamber_pt(s):
    return centroid([centroid(PIECES[kk]["walk"]) for kk in chambers[s]])


cpts = {s: chamber_pt(s) for s in CH}
assert all(sigvec(cpts[s]) == s for s in CH)
# 纯转动群 T（阶 12）＝ 行列式 1 且符号积 ＋1 的带符号置换中的偶置换部分
def perm_parity(M):
    p = [next(c for c in range(3) if M[r][c]) for r in range(3)]
    inv = sum(1 for a in range(3) for b in range(a + 1, 3) if p[a] > p[b])
    return inv % 2


Tgrp = [M for M in PERMS if perm_parity(M) == 0 and np.prod([M[r][c] for r in range(3) for c in range(3) if M[r][c]]) == 1]
assert len(Tgrp) == 12
orbit = {sigvec(app(M, cpts[CH[0]])) for M in Tgrp}
halfT = [Bvec[CH.index(s)] for s in sorted(orbit)]
r_half = readings(halfT)
log(f"证伪臂 · T 轨道 {len(orbit)} 室：rank B = {r_half[0]} · dim H₂ = {r_half[1]} · 严格残余 {r_half[2]} · 推离残余 {r_half[3]}")
rng = random.Random(7)
rand_reads = []
for _ in range(20):
    sel = rng.sample(range(24), 12)
    rand_reads.append(readings([Bvec[j] for j in sel]))
log(f"证伪臂 · 随机 12 室 ×20：严格残余 {sorted(Counter(r[2] for r in rand_reads).items())} · 推离残余 {sorted(Counter(r[3] for r in rand_reads).items())} · dim H₂ {sorted(Counter(r[1] for r in rand_reads).items())}")
# 推离残余随所贴室数（全部子集太多，按 k 抽样）
prog = []
for kc in (0, 6, 12, 18, 22, 23, 24):
    vals = Counter(readings([Bvec[j] for j in rng.sample(range(24), kc)])[3] for _ in range(8))
    prog.append((kc, dict(vals)))
log(f"推离残余 vs 贴室数（每档抽 8）：{prog}")

# ---------------------------------------------------------------- galois 臂
GF2 = galois.GF(2)


def rank_gal(vecs, nbits):
    if not vecs:
        return 0
    A = np.zeros((len(vecs), nbits), dtype=np.uint8)
    for r, v in enumerate(vecs):
        j = 0
        while v:
            if v & 1:
                A[r, j] = 1
            v >>= 1
            j += 1
    return int(np.linalg.matrix_rank(GF2(A)))


gal = []
gal.append(("rank ∂₂(K′)", rank_d2, rank_gal(colsK, nE)))
gal.append(("rank φZ_T", rank_bits(phiZT), rank_gal(phiZT, nF)))
gal.append(("rank B", rkB, rank_gal(Bvec, nF)))
gal.append(("rank(φZ_T+B)", rk_ZT_B, rank_gal(phiZT + Bvec, nF)))
gal.append(("rank(φZ_17+B)", rank_bits(phiZ17 + Bvec), rank_gal(phiZ17 + Bvec, nF)))
gal.append(("rank(B+oct)", rank_bits(Bvec + [octv]), rank_gal(Bvec + [octv], nF)))
gal.append(("rank(φZ_T+halfT)", rank_bits(phiZT + halfT), rank_gal(phiZT + halfT, nF)))
gal.append(("rank(φZ_17+halfT)", rank_bits(phiZ17 + halfT), rank_gal(phiZ17 + halfT, nF)))
gal.append(("rank 内部投影(φZ_T+B)", rank_bits([v & INT_MASK for v in phiZT + Bvec]), rank_gal([v & INT_MASK for v in phiZT + Bvec], nF)))
gal.append(("rank 抽象 ∂(T)", len(FACES) - len(ZT), rank_gal(colsT, len(AE))))
dis = [g for g in gal if g[1] != g[2]]
for g in gal:
    log(f"  秩两臂 {g[0]}: 位掩码 {g[1]} · galois {g[2]}")
log(f"秩两臂不一致 {len(dis)}/{len(gal)}")

# ---------------------------------------------------------------- 取法 B：双层
# 穿原点面的小块按所属原面各留一份；室在每张 σ_d 上选一层贴
thru_set = set(THRU)
keyB = {}
pk2 = []
for kk in PKEYS:
    owners = [i for i in FACE_PIECES if kk in FACE_PIECES[i]]
    if kk[0] in SIGD:
        for i in owners:
            keyB[(kk, i)] = len(pk2)
            pk2.append((kk, i))
    else:
        keyB[(kk, None)] = len(pk2)
        pk2.append((kk, None))
colsB = []
for kk, i in pk2:
    colsB.append(colsK[PIDX[kk]])
nF2 = len(pk2)


def phiB(mask_T):
    v = 0
    for i in range(len(FACES)):
        if (mask_T >> i) & 1 and i in FACE_PIECES:
            for kk in FACE_PIECES[i]:
                v ^= 1 << keyB[(kk, i if kk[0] in SIGD else None)]
    return v


phiZT_B = [phiB(z) for z in ZT]
phiZ17_B = [phiB(z) for z in Z17]
dimZ_B = nF2 - rank_bits(colsB)
own_by_plane = {pl: sorted(i for i in THRU if PL[i] == pl) for pl in SIGD}
INT_MASK_B = sum(1 << keyB[(kk, i)] for (kk, i) in pk2 if kk in set(INTERIOR))
resB = Counter()
for choice in itertools.product((0, 1), repeat=len(SIGD)):
    lay = {pl: own_by_plane[pl][c] for pl, c in zip(SIGD, choice)}
    BB = []
    for s in CH:
        v = 0
        for kk in chambers[s]:
            v ^= 1 << keyB[(kk, lay[kk[0]] if kk[0] in SIGD else None)]
        BB.append(v)
    assert all(bd_K(b, colsB) == 0 for b in BB)
    r = readings(BB, phiZT_B, phiZ17_B, INT_MASK_B, colsB, dimZ_B)
    resB[r] += 1
log(f"取法 B（双层）：F = {nF2} · dim Z₂ = {dimZ_B} · rank φZ_T = {rank_bits(phiZT_B)}")
log(f"  64 种层选择的 (rank B, dim H₂, 严格残余, 推离残余) 分布：{dict(resB)}")
_, H2B0, sB0, pB0 = readings([], phiZT_B, phiZ17_B, INT_MASK_B, colsB, dimZ_B)
log(f"  取法 B 无 3-胞：dim H₂ = {H2B0} · 严格残余 {sB0} · 推离残余 {pB0}")

# ---------------------------------------------------------------- φ 的核与 T-闭链的像
kerphi = nullspace_bits(phiZT, len(ZT))
kervecs = []
for c in kerphi:
    v = 0
    for j in range(len(ZT)):
        if (c >> j) & 1:
            v ^= ZT[j]
    kervecs.append(v)
kpl = []
for v in kervecs:
    pls = {PL[i] for i in range(len(FACES)) if (v >> i) & 1 and PL[i] is not None}
    kpl.append(len(pls))
flat = rank_bits(kervecs)
flat_in17 = rank_bits(Z17 + kervecs) == len(Z17)
log(f"φ 在 Z_T 上的核：dim {flat} · 全在平面子空间 Z_17 内 {flat_in17} · 核生成元的非退化面所占平面数 {Counter(kpl)}")
per_plane = Counter()
for pl in EIGHT:
    idx = [i for i in range(len(FACES)) if PL[i] == pl or (PL[i] is None and all(dot(pl[0], q) == pl[1] for q in FACES[i]))]
    zz = [z for z in nullspace_bits([colsT[i] for i in idx], len(idx))]
    zz = [sum(1 << idx[j] for j in range(len(idx)) if (z >> j) & 1) for z in zz]
    per_plane[(len(zz), sum(1 for z in zz if phi(z) == 0))] += 1
log(f"  逐平面：（该平面内抽象闭链维数, 其中 φ 像为 0 的）→ 平面数 {dict(per_plane)}")
log(f"贴 24 室后 T-闭链的像：dim (φZ_T+B)/B = {rk_ZT_B - rkB} · 其中平面部分 (φZ_17+B)/B = {rank_bits(phiZ17 + Bvec) - rkB}")
log(f"Z₂(K′) 超出 φZ_T+B 的维数 = {dimZK - rk_ZT_B}（读法：K′ 是 ℝ³ 中的 2-复形，Alexander 对偶 dim H₂ ＝ 补集有界分量数；本脚本未独立数分量）")

# ---------------------------------------------------------------- 判定汇总
def pf(b):
    return "PASS" if b else "FAIL"


log("—" * 60)
log("预注册判定：")
log(f"  调用方 · 经原点残余（严格）= 0 : {pf(strict_all == 0)}（读数 {strict_all}）")
log(f"  调用方 · 八面体被杀 : {pf(oct_killed)}")
log(f"  调用方 · 贴后 dim H₂ ≤ 17 : {pf(H2a <= 17)}（读数 {H2a}）")
log(f"  复现闸 · dim Z₂(K′) = 29 : {pf(dimZK == 29)}（读数 {dimZK}）")
log(f"  Q1 严格残余 = 12 : {pf(strict_all == 12)}")
log(f"  Q2 dim Z₂(K′) = 52 且 φ 在 Z_T 上单 : {pf(dimZK == 52 and flat == 0)}")
log(f"  Q3 rank B = 24 且 贴后 H₂ = 28 : {pf(rkB == 24 and H2a == 28)}")
log(f"  Q4 八面体被杀 : {pf(oct_killed)}")
log(f"  Q5 推离：全 24 室残余 0，半数 > 0 : {pf(push_all == 0 and r_half[3] > 0 and all(r[3] > 0 for r in rand_reads))}")
log(f"  Q6 取法 B 严格残余恒 12 : {pf(all(k[2] == 12 for k in resB))}")
log(f"  证伪臂 · 半数室严格残余仍 12 : {pf(r_half[2] == 12 and all(r[2] == 12 for r in rand_reads))}")

io.open(OUT_PATH, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")
