# -*- coding: utf-8 -*-
"""
does_point_gluing_only_add_loops.py

算什么：取 W³ 刚性摆法 T 面集复形（88 张互异面，14 个顶点 = 8 体对角 {±1}³ + 6 面轴
{±e_i}；构造照搬 `why_the_rigid_shell_cannot_close_orbit_reading.py` 的 loc_B / T，
先复现 H₂ 维 = 29 作为复现闸）的两份不交拷贝 X、Y（顶点用 ('X', p) / ('Y', p) 打标签，
点集不交），按下列方式把 Y 的若干顶点与 X 的若干顶点认同，在 F₂ 上算并集复形的
dim H₁、dim H₂（对比 X、Y 各自之和），报 ΔH₁、ΔH₂：

  g1  1 点   —— e7 位 (-1,-1,-1)
  g2  2 点   —— 一对对径体对角位 ±t₁ = (1,1,1) 与 (-1,-1,-1)（即一条桥的两端，见
                bridge_as_diameter_three_levels.py 的 W³ 行）
  g3  3 点   —— g2 的 2 点 + 一个面轴位 (1,0,0)
  g4  阳性对照 —— 取 T 面集里的一张具体三角面 f0（在 X、Y 里都是面，因为 X、Y 是
                同一复形的两份拷贝），认同它的 3 个顶点，并显式认同它的 3 条棱。
  g5  1 条棱 —— 取 T 面集里的一条具体棱 e0（在 X、Y 里都存在），认同它的 2 个端点
                与那条棱本身。

⚠ **边不随顶点认同自动合并**（v1 实现的 bug，已在本版修正）：v1 把边表示成
"（重映射后的）端点对"，导致 g1/g2/g3 只要两个被认同的点在两侧各自都另有一条
公共边（哪怕与题意的"只认同点"无关），那条边也会被静默合并——g3 的 3 点里
`(1,0,0)` 恰好分别与 `(1,1,1)`、`(-1,-1,-1)` 各有一条边，v1 因此把 g3 误判成
带 1 条额外边黏合的对象。v2 起，边是独立打标的胞（`(tag, base_edge)`），默认
X 侧与 Y 侧的边永不合并；只有 g4（3 条棱）、g5（1 条棱）显式把指定的边对做
并查集合并，其余黏合只做点级认同。

预注册（先写在这里，再跑）：
  g1 (ΔH1, ΔH2) = (0, 0)
  g2 (ΔH1, ΔH2) = (1, 0)
  g3 (ΔH1, ΔH2) = (2, 0)
  g4 (ΔH1, ΔH2) = (0, 1)
  g5 (ΔH1, ΔH2) = (0, 0)
FAIL 信号写死：如果秩的实现有 bug，最先暴露的格是 g4 的 ΔH2——正确实现应读到 1，
错误实现最可能读到 0（两张面被误判为同一 2-胞，坍缩掉了新气泡）或读到别的整数。

秩用两条独立实现：手写 𝔽₂ 位掩码消元 + `galois`（GF(2) 矩阵秩）。两臂不一致即报。
实测与预注册不符照实报，不调参。
"""
import io
import itertools
from collections import Counter

import numpy as np
import galois

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT_PATH = BASE + "/does_point_gluing_only_add_loops_results.txt"
_LOG = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


# ---------------------------------------------------------------------------
# Base complex: T face set on 14 positions, reproduced from loc_B (not retyped).
# ---------------------------------------------------------------------------
src = io.open(BASE + "/why_the_rigid_shell_cannot_close_orbit_reading.py", encoding="utf-8").read()
MARK = "print(" + chr(34) + chr(92) + "n[G1]"
ns = {"itertools": itertools, "Counter": Counter}
exec(compile(src[src.index("def f8mul("):src.index(MARK)], "loc_src", "exec"), ns)
loc_B, T = ns["loc_B"], ns["T"]

fc = Counter()
for b in range(8):
    for L in T:
        fc[frozenset(loc_B(b, x)[1:] for x in L)] += 1
F0 = sorted(fc, key=lambda f: sorted(f))          # 88 distinct faces, each a frozenset of 3 base points
E0 = sorted({frozenset(p) for f in F0 for p in itertools.combinations(sorted(f), 2)}, key=sorted)
V0 = sorted({v for f in F0 for v in f})

GF2 = galois.GF(2)


# ---------------------------------------------------------------------------
# GF(2) rank -- arm 1: hand-written bit-mask elimination.
# ---------------------------------------------------------------------------
def rank_bitmask(cols, nrows):
    """cols: list of ints, each bit i = row i.  Returns rank over GF(2) via
    standard row-echelon elimination keyed by highest set bit."""
    basis_by_pivot = {}
    r = 0
    for m in cols:
        cur = m
        while cur:
            p = cur.bit_length() - 1
            if p in basis_by_pivot:
                cur ^= basis_by_pivot[p]
            else:
                basis_by_pivot[p] = cur
                r += 1
                break
    return r


def rank_galois(cols, nrows):
    if not cols:
        return 0
    M = np.zeros((nrows, len(cols)), dtype=np.uint8)
    for j, m in enumerate(cols):
        i = 0
        while m:
            if m & 1:
                M[i, j] = 1
            m >>= 1
            i += 1
    Mg = GF2(M)
    return int(np.linalg.matrix_rank(Mg))


def build_and_rank(vertices, edge_cells, edge_boundary, faces, face_boundary):
    """vertices: list of hashable vertex ids.
    edge_cells: list of hashable edge-cell ids (each a distinct 1-cell; two
        edges sharing the same endpoint pair are NOT the same cell unless
        the caller has already merged their ids upstream).
    edge_boundary: dict edge_cell_id -> frozenset of its 2 (already remapped)
        vertex ids.
    faces: list of hashable face-cell ids (each a distinct 2-cell; two faces
        sharing the same boundary are NOT the same cell -- kept distinct on
        purpose, see g4).
    face_boundary: dict face_cell_id -> list of 3 edge_cell_id (its boundary,
        already resolved through any edge-level identification)."""
    vidx = {v: i for i, v in enumerate(vertices)}
    eidx = {e: i for i, e in enumerate(edge_cells)}
    nV, nE, nF = len(vertices), len(edge_cells), len(faces)

    # d1: columns = edges, each column an int bitmask over vertex rows
    d1_cols = []
    for e in edge_cells:
        u, w = tuple(edge_boundary[e])
        m = (1 << vidx[u]) | (1 << vidx[w])
        d1_cols.append(m)

    # d2: columns = faces, each column an int bitmask over edge rows (xor of the 3 boundary edges)
    d2_cols = []
    for fc in faces:
        m = 0
        for ec in face_boundary[fc]:
            m ^= (1 << eidx[ec])
        d2_cols.append(m)

    r1_bm = rank_bitmask(d1_cols, nV)
    r2_bm = rank_bitmask(d2_cols, nE)
    r1_ga = rank_galois(d1_cols, nV)
    r2_ga = rank_galois(d2_cols, nE)
    if r1_bm != r1_ga or r2_bm != r2_ga:
        log(f"  !! 两臂不一致: rank(d1) bitmask={r1_bm} galois={r1_ga}  rank(d2) bitmask={r2_bm} galois={r2_ga}")
    r1, r2 = r1_bm, r2_bm

    b0 = nV - r1
    b1 = (nE - r1) - r2
    b2 = nF - r2
    return dict(nV=nV, nE=nE, nF=nF, r1=r1, r2=r2, b0=b0, b1=b1, b2=b2)


def single_copy_complex():
    vertices = list(V0)
    edge_cells = list(E0)
    edge_boundary = {e: e for e in E0}
    faces = list(range(len(F0)))
    face_boundary = {}
    for i, f in enumerate(F0):
        face_boundary[i] = [frozenset(p) for p in itertools.combinations(sorted(f), 2)]
    return vertices, edge_cells, edge_boundary, faces, face_boundary


# ---------------------------------------------------------------------------
# 复现闸: single copy, H2 should be 29.
# ---------------------------------------------------------------------------
single = build_and_rank(*single_copy_complex())
log("=" * 70)
log("复现闸：单份 T 面集复形")
log("=" * 70)
log(f"  V={single['nV']} E={single['nE']} F={single['nF']}  rank(d1)={single['r1']} rank(d2)={single['r2']}")
log(f"  b0={single['b0']} b1={single['b1']} b2={single['b2']}  (期望 b2=29)")
gate_pass = single['b2'] == 29
log(f"  复现闸 b2==29 : {'PASS' if gate_pass else 'FAIL'}")
if not gate_pass:
    log("  复现闸未过，按指令要求停下报告，不继续往下算 Δ 表。")
    with io.open(OUT_PATH, "w", encoding="utf-8") as fh:
        fh.write("\n".join(_LOG) + "\n")
    raise SystemExit(0)


# ---------------------------------------------------------------------------
# Build X, Y as tagged disjoint copies; general "identify some point pairs" machinery.
# ---------------------------------------------------------------------------
def tagged(tag, v):
    return (tag, v)


class UF:
    def __init__(self, items):
        self.parent = {x: x for x in items}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def build_union(identify_points, identify_edges=(), tagX="X", tagY="Y"):
    """identify_points: list of base points p in V0 -- glue ('X',p) to ('Y',p).
    identify_edges: list of base edges e in E0 -- ADDITIONALLY glue the edge
        CELL (tag=X, e) to the edge cell (tag=Y, e) (both endpoints of e must
        already be in identify_points, or the two cells' resolved boundaries
        would disagree).  Edges not listed here stay as two separate parallel
        1-cells even if their (remapped) endpoints coincide -- that is the
        whole point of this falsification arm (0D gluing must not silently
        become 1D gluing)."""
    vuf = UF([tagged(tagX, p) for p in V0] + [tagged(tagY, p) for p in V0])
    for p in identify_points:
        vuf.union(tagged(tagX, p), tagged(tagY, p))

    def vremap(v):
        return vuf.find(v)

    vertices = sorted({vremap(v) for v in vuf.parent})

    euf = UF([(tagX, e) for e in E0] + [(tagY, e) for e in E0])
    for e in identify_edges:
        euf.union((tagX, e), (tagY, e))

    edge_boundary = {}
    for tag in (tagX, tagY):
        for e in E0:
            u, w = tuple(e)
            eid = euf.find((tag, e))
            edge_boundary[eid] = frozenset({vremap(tagged(tag, u)), vremap(tagged(tag, w))})
    edge_cells = sorted(edge_boundary, key=lambda x: (x[0], sorted(x[1], key=str)))

    faces = []
    face_boundary = {}
    fid = 0
    for tag in (tagX, tagY):
        for f in F0:
            faces.append(fid)
            face_boundary[fid] = [euf.find((tag, frozenset(p))) for p in itertools.combinations(sorted(f), 2)]
            fid += 1
    return vertices, edge_cells, edge_boundary, faces, face_boundary


def betti_of_union(identify_points, identify_edges=()):
    return build_and_rank(*build_union(identify_points, identify_edges))


b_single = single  # X and Y are isomorphic copies of the same complex
sumB1 = 2 * b_single['b1']
sumB2 = 2 * b_single['b2']

log("\n" + "=" * 70)
log("五种 0D/1D 黏合 · Δ 表")
log("=" * 70)
log(f"单份复形 betti: b0={b_single['b0']} b1={b_single['b1']} b2={b_single['b2']}")
log(f"两份不交并（不认同任何点）作为 0-点基线: b1 应为 2*b1(单份)={sumB1}, b2 应为 2*b2(单份)={sumB2}")
baseline = betti_of_union([], [])
log(f"  实测（0 点认同）: b0={baseline['b0']} b1={baseline['b1']} b2={baseline['b2']}"
    f"  (b0 应为 2, 即两个连通分支)")

E7 = (-1, -1, -1)
P000 = (1, 1, 1)
AXIS = (1, 0, 0)

# g4: pick a concrete shared triangular face f0 from F0 -- identify its 3
# vertices AND its 3 edges (explicit edge identification, not automatic).
f0 = F0[0]
g4_points = list(f0)
g4_edges = [frozenset(p) for p in itertools.combinations(sorted(f0), 2)]
# g5: pick a concrete shared edge e0 from E0 -- identify its 2 endpoints AND
# that edge itself.
e0 = E0[0]
g5_points = list(e0)
g5_edges = [e0]

glue_specs = {
    "g1": ([E7], []),
    "g2": ([P000, E7], []),
    "g3": ([P000, E7, AXIS], []),
    "g4": (g4_points, g4_edges),
    "g5": (g5_points, g5_edges),
}

registered = {
    "g1": (0, 0),
    "g2": (1, 0),
    "g3": (2, 0),
    "g4": (0, 1),
    "g5": (0, 0),
}

results = {}
log(f"\ng4 选用的三角面 f0 = {sorted(f0)}  ·  其 3 条棱一并显式认同")
log(f"g5 选用的棱 e0 = {sorted(e0)}  ·  该棱本身一并显式认同")

for name in ("g1", "g2", "g3", "g4", "g5"):
    pts, edgs = glue_specs[name]
    r = betti_of_union(pts, edgs)
    dH1 = r['b1'] - sumB1
    dH2 = r['b2'] - sumB2
    results[name] = (dH1, dH2, r)
    reg = registered[name]
    match = (dH1, dH2) == reg
    log(f"  {name}: 认同点数={len(pts)} 认同棱数={len(edgs)}  实测(ΔH1,ΔH2)=({dH1},{dH2})  预注册={reg}"
        f"  {'MATCH' if match else 'MISMATCH'}"
        f"   [b0={r['b0']} b1={r['b1']} b2={r['b2']} V={r['nV']} E={r['nE']} F={r['nF']}]")

log("\n" + "=" * 70)
log("汇总 Δ 表")
log("=" * 70)
log(f"{'黏合':6s} {'认同点数':>8s} {'认同棱数':>8s} {'ΔH1 实测':>10s} {'ΔH1 预注册':>12s} {'ΔH2 实测':>10s} {'ΔH2 预注册':>12s} {'是否匹配':>8s}")
for name in ("g1", "g2", "g3", "g4", "g5"):
    pts, edgs = glue_specs[name]
    dH1, dH2, r = results[name]
    reg = registered[name]
    match = (dH1, dH2) == reg
    log(f"{name:6s} {len(pts):>8d} {len(edgs):>8d} {dH1:>10d} {reg[0]:>12d} {dH2:>10d} {reg[1]:>12d}"
        f" {'是' if match else '否':>8s}")

with io.open(OUT_PATH, "w", encoding="utf-8") as fh:
    fh.write("\n".join(_LOG) + "\n")
log(f"\n结果已写入 {OUT_PATH}")
