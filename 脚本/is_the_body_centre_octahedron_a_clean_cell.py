"""
is_the_body_centre_octahedron_a_clean_cell.py

算什么：刚性八卦限摆法的面复形（FANO 面集，32 张互异面 · 72 条棱）里，
        有没有面或棱进入体心正八面体的开内部 {|x|+|y|+|z| < 1}。
        若为 0，则该八面体（顶点 = 六个面轴位）可作为一个 3-胞加入而不与既有胞相交，
        且无需把体心 (0,0,0) 作为顶点。
辖域：只测 FANO 面集（2-胞层）。3-胞层的 T 面集（88 张，含乘法孪生）未测。
      精确有理算术（Fraction），无浮点。
判据：L¹ 范数是凸的分段线性函数 ⟹ 在一个凸多边形上的最小值落在
      「多边形 × 坐标平面排布」的某个顶点上。候选点 ＝ 多边形顶点
      ∪ 边与坐标平面 x_i=0 的交点 ∪ 面与坐标轴 x_i=x_j=0 的交点。
预注册：进入开内部的面 0 · 棱 0；8 张孤面的最小 L¹ 恰为 1（贴边界）。
证伪臂：直径段 e₁→−e₁、过体心的三角形 {e₁,−e₁,e₂} 必须判为进入内部（最小 L¹ = 0）；
        否则判据坏了。
复现闸：孤面数 8、互异面 32、棱 72 须与 W³ §1.6 逐字相同。
"""
import io
import itertools
from collections import Counter
from fractions import Fraction as Fr

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
SRC = BASE + "/why_the_rigid_shell_cannot_close_orbit_reading.py"
OUT_PATH = BASE + "/is_the_body_centre_octahedron_a_clean_cell_results.txt"
_LOG = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


src = io.open(SRC, encoding="utf-8").read()
MARK = "print(" + chr(34) + chr(92) + "n[G1]"
ns = {"itertools": itertools, "Counter": Counter}
exec(compile(src[src.index("def f8mul("):src.index(MARK)], SRC, "exec"), ns)
loc_B, FANO_S = ns["loc_B"], ns["FANO_S"]

LOC = [[loc_B(b, x) for x in range(8)] for b in range(8)]
fc = Counter()
for b in range(8):
    for ln in [sorted(L) for L in FANO_S]:
        fc[frozenset(tuple(LOC[b][x][1:]) for x in ln)] += 1
faces = list(fc)
lone = {f for f, v in fc.items() if v == 1}
edges = {frozenset(p) for f in faces for p in itertools.combinations(sorted(f), 2)}


def l1(p):
    return sum(abs(c) for c in p)


def seg_candidates(a, b):
    a = [Fr(c) for c in a]
    b = [Fr(c) for c in b]
    out = [tuple(a), tuple(b)]
    for i in range(3):
        if a[i] != b[i]:
            t = a[i] / (a[i] - b[i])
            if 0 <= t <= 1:
                out.append(tuple(a[k] + t * (b[k] - a[k]) for k in range(3)))
    return out


def tri_candidates(p, q, r):
    P = [[Fr(c) for c in v] for v in (p, q, r)]
    out = []
    for u, v in itertools.combinations(P, 2):
        out += seg_candidates(u, v)
    # 面与坐标轴 x_i = x_j = 0 的交点：解 α,β,γ ≥ 0, α+β+γ = 1
    for i, j in itertools.combinations(range(3), 2):
        A = [[P[0][i], P[1][i], P[2][i]],
             [P[0][j], P[1][j], P[2][j]],
             [Fr(1), Fr(1), Fr(1)]]
        rhs = [Fr(0), Fr(0), Fr(1)]
        det = (A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1])
               - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0])
               + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]))
        if det == 0:
            continue
        sol = []
        for col in range(3):
            M = [row[:] for row in A]
            for rr in range(3):
                M[rr][col] = rhs[rr]
            d = (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
                 - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
                 + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]))
            sol.append(d / det)
        if all(s >= 0 for s in sol):
            out.append(tuple(sum(sol[k] * P[k][m] for k in range(3)) for m in range(3)))
    return out


def min_l1_seg(e):
    a, b = sorted(e)
    return min(l1(c) for c in seg_candidates(a, b))


def min_l1_tri(f):
    p, q, r = sorted(f)
    return min(l1(c) for c in tri_candidates(p, q, r))


log("=" * 78)
log("is_the_body_centre_octahedron_a_clean_cell")
log("=" * 78)

ok_rep = len(faces) == 32 and len(edges) == 72 and len(lone) == 8
log(f"G1 复现闸 · 互异面 {len(faces)} (期望 32) · 棱 {len(edges)} (期望 72) · "
    f"孤面 {len(lone)} (期望 8)  {'PASS' if ok_rep else 'FAIL'}")

e1, me1, e2 = (1, 0, 0), (-1, 0, 0), (0, 1, 0)
f1 = min_l1_seg(frozenset([e1, me1]))
f2 = min_l1_tri(frozenset([e1, me1, e2]))
ok_fals = f1 == 0 and f2 == 0
log(f"G2 证伪臂 · 直径段 e1→−e1 最小 L¹ = {f1} (须 0) · "
    f"三角形 {{e1,−e1,e2}} 最小 L¹ = {f2} (须 0)  {'PASS' if ok_fals else 'FAIL'}")

lone_min = sorted(set(min_l1_tri(f) for f in lone))
log(f"G3 孤面最小 L¹ 取值 = {lone_min} (预注册 [1])  "
    f"{'PASS' if lone_min == [1] else 'FAIL'}")

bad_f = [f for f in faces if min_l1_tri(f) < 1]
bad_e = [e for e in edges if min_l1_seg(e) < 1]
log(f"Y1 进入开内部的面 = {len(bad_f)} / {len(faces)}  (预注册 0)  "
    f"{'PASS' if not bad_f else 'FAIL'}")
log(f"Y2 进入开内部的棱 = {len(bad_e)} / {len(edges)}  (预注册 0)  "
    f"{'PASS' if not bad_e else 'FAIL'}")
for f in bad_f[:5]:
    log(f"    面 {sorted(f)} 最小 L¹ = {min_l1_tri(f)}")
for e in bad_e[:5]:
    log(f"    棱 {sorted(e)} 最小 L¹ = {min_l1_seg(e)}")

touch = Counter(min_l1_tri(f) for f in faces)
log(f"Y3 全部 32 张面的最小 L¹ 分布 = {dict(sorted(touch.items()))}")


def origin_bary(f):
    # 第二臂：直接解 α p + β q + γ r = 0, α+β+γ = 1（与 L¹ 候选点法不同源）
    p, q, r = [[Fr(c) for c in v] for v in sorted(f)]
    for i, j in itertools.combinations(range(3), 2):
        # 取两行坐标方程 ＋ 归一化方程
        A = [[p[i], q[i], r[i]], [p[j], q[j], r[j]], [Fr(1)] * 3]
        rhs = [Fr(0), Fr(0), Fr(1)]
        det = (A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1])
               - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0])
               + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]))
        if det == 0:
            continue
        sol = []
        for col in range(3):
            M = [row[:] for row in A]
            for rr in range(3):
                M[rr][col] = rhs[rr]
            sol.append((M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
                        - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
                        + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])) / det)
        k = [m for m in range(3) if m not in (i, j)][0]
        if sum(sol[n] * (p, q, r)[n][k] for n in range(3)) == 0 and all(s >= 0 for s in sol):
            return tuple(sol)
    return None


thru = [f for f in faces if origin_bary(f) is not None]
log()
log(f"Y4 第二臂（重心坐标直解）· 含体心的面 = {len(thru)}  · 与 Y1 集合相同 ? "
    f"{set(thru) == set(bad_f)}")
log(f"Y5 这些面的拷贝重数分布 = {dict(Counter(fc[f] for f in thru))}  (2 = 共用面, 1 = 孤面)")


def vtype(v):
    return "体对角" if all(c != 0 for c in v) else "面轴"


log(f"Y6 顶点类型组成 = {dict(Counter(tuple(sorted(vtype(v) for v in f)) for f in thru))}")
log(f"Y7 体心在这些面上的重心坐标 = {sorted(set(tuple(sorted(origin_bary(f))) for f in thru))}")

# ── 与 `边界层析` 面复形逐面对照 ──
# 该复形（单胞，加倍坐标）经 x ↦ 2x−1 送入本坐标：角点 → {±1}³，bc → 0。
# 其 20 面 ＝ 纯角点面 8（同一四面体的 3 个角点）＋ 含 bc 面 12（bc ＋ 同一四面体的 2 个角点）。
# 同一四面体 ⟺ 符号积相同 ⟺ 两角点差偶数位 ⟺ 面对角线（12 条）。
def corner_pair_type(p, q):
    d = sum(1 for i in range(3) if p[i] != q[i])
    return {1: "棱", 2: "面对角", 3: "体对角"}[d]


def corners_of(f):
    return [v for v in f if all(c != 0 for c in v)]


FACE_DIAG = {frozenset((p, q)) for p in itertools.product((1, -1), repeat=3)
             for q in itertools.product((1, -1), repeat=3)
             if p < q and sum(1 for i in range(3) if p[i] != q[i]) == 2}
pairs_thru = [frozenset(corners_of(f)) for f in thru]
log()
log(f"Y8 穿心面的角点对 · 互异 {len(set(pairs_thru))} / {len(pairs_thru)} · "
    f"集合 == 12 条面对角线 ? {set(pairs_thru) == FACE_DIAG}  (面对角线共 {len(FACE_DIAG)})")
shared_other = [f for f in faces if fc[f] == 2 and f not in set(thru)]
log(f"Y8 证伪臂 · 其余共用面 {len(shared_other)} 张的顶点组成 = "
    f"{dict(Counter(tuple(sorted('角' if all(c != 0 for c in v) else '轴' for v in f)) for f in shared_other))}")
log(f"Y8 证伪臂 · 其余共用面的角点对类型 = "
    f"{dict(Counter(corner_pair_type(*corners_of(f)) for f in shared_other if len(corners_of(f)) == 2))}")
comp_all = Counter(tuple(sorted('角' if all(c != 0 for c in v) else '轴' for v in f)) for f in faces)
log(f"Y9 全部 32 面顶点组成 = {dict(comp_all)}  (纯角点面若有，才可对 `边界层析` 那 8 张)")

log()
log("判定")
if ok_rep and ok_fals and not bad_f and not bad_e:
    log("  ⟹ FANO 面复形与体心八面体开内部不相交：该八面体可作一个 3-胞加入，")
    log("     其边界恰为 8 张孤面，顶点恰为六个面轴位，体心不必成为顶点。")
    log("  辖域：仅 FANO 面集（2-胞层）；T 面集（3-胞层）未测。")
else:
    log("  ⟹ 至少一格不过，见上。")

with io.open(OUT_PATH, "w", encoding="utf-8") as fh:
    fh.write("\n".join(_LOG) + "\n")
log(f"\n结果已写入 {OUT_PATH}")


def axis_relation(f):
    cs = corners_of(f)
    a = [v for v in f if v not in cs][0]
    mid = tuple((cs[0][i] + cs[1][i]) // 2 for i in range(3))
    if a == mid:
        return "轴点 = 角点对中点（三点共线，退化）"
    if a == tuple(-c for c in mid):
        return "轴点 = 中点的对径（面穿体心）"
    return "轴点 ⟂ 中点方向"


log()
log(f"Y10 24 张共用面按「轴点与角点对中点」分类 = "
    f"{dict(Counter(axis_relation(f) for f in faces if fc[f] == 2))}")
log(f"Y10 其中穿心的 12 张 = {dict(Counter(axis_relation(f) for f in thru))}")


def label_type(x):
    # 标号是 F₈ 元素；类型按正规基坐标的汉明重取（源脚本 wt = sum(lab[x])）：1 基 · 2 中点 · 3 e7
    return {1: "基", 2: "中", 3: "e7"}[ns["wt"](x)]


by_label = Counter()
for b in range(8):
    for ln in [sorted(L) for L in FANO_S]:
        f = frozenset(tuple(LOC[b][x][1:]) for x in ln)
        lt = tuple(sorted(label_type(x) for x in ln))
        rel = "孤面" if fc[f] == 1 else axis_relation(f).split("（")[1].rstrip("）")
        by_label[(lt, rel)] += 1
log()
log("Y11 按 Fano 线标号型 × 几何关系（8 份拷贝 × 7 线 = 56 次出现）:")
for k, v in sorted(by_label.items()):
    log(f"    {k}: {v}")
with io.open(OUT_PATH, "w", encoding="utf-8") as fh:
    fh.write("\n".join(_LOG) + "\n")
