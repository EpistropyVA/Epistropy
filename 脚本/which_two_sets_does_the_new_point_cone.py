# -*- coding: utf-8 -*-
"""
which_two_sets_does_the_new_point_cone.py

算什么：给定复形 K，加一个新顶点 O，取两个不相交非空顶点集 A、B（无序对），
令 L = K u (O*K[A]) u (O*K[B])（K[.] 为导出子复形，O* 为锥，两个锥共享顶点 O）。
对每个 (A,B) 报连接映射 delta_{k+1}: H_{k+1}(L,K) -> H_k(K) 的秩 proj_k
（k=0,1,2，F2 系数，k=0 用约化同调 H~_0）与 dim ker(delta_k) =: new_k（k=1,2,3）。
四个复形（W³₈ / W²₁ / W¹ / W¹/σ）各自全量穷举全部不相交非空 (A,B) 无序对，
汇总为 (proj_0,proj_1,proj_2,new_1,new_2) 分布表，并单列 "恰一个 proj_k=2、
其余 proj=0、new_1=1、其余 new=0" 的成员。另算 L_B（W³₈ 中 A=T+,B=T- 的那一个
L）在 epsilon(x->-x, O 固定) 作用下取商（先重心细分再单纯商）的 Z 同调。

辖域：只算、只报读数。读数的解释、对框架文档的改动不在本
脚本范围内。某个读数"看起来有意义"只写进结果文件的"观察"一栏，不据此改
算法或加推论。会遇到判据结构性不在证据面内的条目，标 unjudged，不算失败。

proj_0 的处理：本脚本四个 K 全部连通（b0(K)=1，逐一核验），约化 H~_0(K)=0
（0 维空间），任何线性映射打进 0 维空间秩必为 0 ⟹ proj_0 恒为 0，不必另建约
化链复形，此性质对连通复形恒真，属拓扑事实非计算捷径。

F2 秩两条独立实现（手写位掩码消元 + galois GF(2)），不一致即在结果里显式标
注 "!! 两臂不一致"，不静默取其一。Z 同调（complex4 的 W^1/sigma、L_B/epsilon
的商）用 sympy Smith 标准形（domain=ZZ），d(d(.))=0 逐矩阵作第一道闸。

W³₈ 复形与 K[T+]/K[T-] 坐标 verbatim 复用
`what_the_new_whole_projects_down.py` / `does_the_origin_loop_need_both_tetrahedra.py`
的 loc_B/T 抽取路径；W²₁ (K1, K7 环面) verbatim 复用同一份 does_the_origin
脚本里的 E7/fano_lines/second_set 构造。均不重新转录坐标。
"""
import io
import itertools
import time
from collections import Counter

import numpy as np
import galois
from sympy import Matrix, ZZ
from sympy.matrices.normalforms import smith_normal_form

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT_PATH = BASE + "/which_two_sets_does_the_new_point_cone_results.txt"
_LOG = []
_MISMATCH = []
_UNJUDGED = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


def note_unjudged(tag, reason):
    _UNJUDGED.append((tag, reason))
    log(f"  \u2b1c 未判 [{tag}]: {reason}")


GF2 = galois.GF(2)

# =============================================================================
# Section 0: F2 rank utilities, two independent arms (verbatim in spirit from
# what_the_new_whole_projects_down.py / does_the_origin_loop_need_both_tetrahedra.py).
# =============================================================================


def rank_bitmask(cols):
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
    return r, basis_by_pivot


def cols_to_matrix(cols, nrows):
    if not cols:
        return GF2(np.zeros((nrows, 0), dtype=np.uint8))
    M = np.zeros((nrows, len(cols)), dtype=np.uint8)
    for j, m in enumerate(cols):
        i = 0
        while m:
            if m & 1:
                M[i, j] = 1
            m >>= 1
            i += 1
    return GF2(M)


def rank_galois(cols, nrows):
    if not cols:
        return 0
    return int(np.linalg.matrix_rank(cols_to_matrix(cols, nrows)))


def dual_rank(cols, nrows, tag=""):
    r_bm, basis = rank_bitmask(cols)
    r_ga = rank_galois(cols, nrows)
    if r_bm != r_ga:
        _MISMATCH.append(tag)
        log(f"  !! 两臂不一致 [{tag}]: bitmask={r_bm} galois={r_ga}")
    return r_bm, basis


def apply_map(cols, vec_bits, ncols):
    r = 0
    for j in range(ncols):
        if (vec_bits >> j) & 1:
            r ^= cols[j]
    return r


# =============================================================================
# Section 1: generic simplicial-complex chain-complex tools, verbatim in spirit
# from does_the_origin_loop_need_both_tetrahedra.py's Section 1.
# =============================================================================


def boundary_cols(cells_k, index_km1, k):
    cols = []
    for c in cells_k:
        m = 0
        for sub in itertools.combinations(c, k):
            m ^= (1 << index_km1[frozenset(sub)])
        cols.append(m)
    return cols


def make_index(cells):
    return {c: i for i, c in enumerate(cells)}


def betti_from_ranks(ncells, ranks):
    b = {}
    top = max(ncells)
    for k in range(0, top + 1):
        rk = ranks.get(k, 0)
        rk1 = ranks.get(k + 1, 0)
        b[k] = ncells.get(k, 0) - rk - rk1
    for k in range(top + 1, 5):
        b[k] = 0
    return b


def induced_subcomplex(vsub, E_all, F_all):
    vsub = set(vsub)
    E_s = [e for e in E_all if all(v in vsub for v in e)]
    F_s = [f for f in F_all if all(v in vsub for v in f)]
    return E_s, F_s


def build_new_cells(base_vertex_groups):
    """base_vertex_groups: list of (vertices, edges, faces) tuples, each the data
    of one induced subcomplex to be coned over a SHARED apex O. Groups' cell
    sets are pairwise disjoint whenever the vertex groups are disjoint."""
    new0 = [frozenset({"O"})]
    new1, new2, new3 = [], [], []
    seen1, seen2, seen3 = set(), set(), set()
    for verts, edges, faces in base_vertex_groups:
        for p in verts:
            c = frozenset({"O", p})
            if c not in seen1:
                seen1.add(c)
                new1.append(c)
        for e in edges:
            c = frozenset({"O"}) | e
            if c not in seen2:
                seen2.add(c)
                new2.append(c)
        for f in faces:
            c = frozenset({"O"}) | f
            if c not in seen3:
                seen3.add(c)
                new3.append(c)
    return {0: new0, 1: new1, 2: new2, 3: new3}


def full_analysis(tier_name, K_cells, K_index, K_ncells, dK, rK, new_cells):
    """Cone-over-(possibly several disjoint groups) analysis: L = K u new_cells
    (shared apex O). Returns Betti(L), rank(delta_k) k=1..4, dim ker(delta_k)."""
    L_cells = {k: K_cells.get(k, []) + new_cells.get(k, []) for k in range(4)}
    nOld = {k: K_ncells.get(k, 0) for k in range(4)}
    nNew = {k: len(new_cells.get(k, [])) for k in range(4)}
    L_index = {k: make_index(L_cells[k]) for k in range(4)}
    L_ncells = {k: len(L_cells[k]) for k in range(4)}

    dL = {}
    rL = {0: 0}
    for k in (1, 2, 3):
        if L_ncells[k] == 0:
            dL[k] = []
            rL[k] = 0
            continue
        dL[k] = boundary_cols(L_cells[k], L_index[k - 1], k)
        rL[k], _ = dual_rank(dL[k], L_ncells[k - 1], tag=f"{tier_name}:dL{k}")
    rL[4] = 0
    betti_L = betti_from_ranks(L_ncells, rL)

    Bmat, Nmat = {}, {}
    for k in (1, 2, 3):
        Bcols, Ncols = [], []
        if nNew[k] == 0:
            Bmat[k], Nmat[k] = [], []
            continue
        for c in new_cells[k]:
            full = 0
            for sub in itertools.combinations(c, k):
                full ^= (1 << L_index[k - 1][frozenset(sub)])
            old_part = full & ((1 << nOld[k - 1]) - 1)
            new_part = full >> nOld[k - 1]
            Bcols.append(old_part)
            Ncols.append(new_part)
        Bmat[k], Nmat[k] = Bcols, Ncols
    Nmat[0] = Bmat[0] = Nmat[4] = Bmat[4] = []

    rN = {0: 0}
    for k in (1, 2, 3):
        rN[k], _ = dual_rank(Nmat[k], nNew[k - 1], tag=f"{tier_name}:N{k}")
    rN[4] = 0

    dimHrel = {}
    for k in range(0, 5):
        nk = nNew.get(k, 0)
        dimHrel[k] = nk - rN.get(k, 0) - rN.get(k + 1, 0)

    rank_delta = {0: 0}
    ker_delta_dim = {}
    for k in (1, 2, 3, 4):
        nk = nNew.get(k, 0)
        if nk == 0:
            rank_delta[k] = 0
            ker_delta_dim[k] = dimHrel[k] - rank_delta[k]
            continue
        Mn = cols_to_matrix(Nmat[k], nNew[k - 1])
        Zbasis = Mn.null_space() if Mn.shape[1] > 0 else GF2(np.zeros((0, nk), dtype=np.uint8))
        Bk_cols = Bmat[k]
        F_cols = []
        for row in np.array(Zbasis):
            z = int("".join(str(int(b)) for b in row[::-1]), 2) if nk > 0 else 0
            y = apply_map(Bk_cols, z, nk)
            F_cols.append(y)
        Wk_cols = dK.get(k, [])
        nrows_km1_K = K_ncells.get(k - 1, 0)
        combined = Wk_cols + F_cols
        r_comb, _ = dual_rank(combined, nrows_km1_K, tag=f"{tier_name}:comb{k}")
        r_W, _ = dual_rank(Wk_cols, nrows_km1_K, tag=f"{tier_name}:W{k}")
        rank_delta[k] = r_comb - r_W
        ker_delta_dim[k] = dimHrel[k] - rank_delta[k]
    ker_delta_dim[0] = dimHrel[0] - rank_delta[0]

    return dict(L_ncells=L_ncells, nNew=nNew, betti_L=betti_L, dimHrel=dimHrel,
                rank_delta=rank_delta, ker_delta_dim=ker_delta_dim)


def chain_complex(cells_by_dim, top_dim, tag=""):
    index = {k: make_index(cells_by_dim.get(k, [])) for k in range(top_dim + 2)}
    ncells = {k: len(cells_by_dim.get(k, [])) for k in range(top_dim + 2)}
    d = {}
    r = {0: 0}
    for k in range(1, top_dim + 1):
        d[k] = boundary_cols(cells_by_dim.get(k, []), index[k - 1], k)
        r[k], _ = dual_rank(d[k], ncells[k - 1], tag=f"{tag}:d{k}")
    r[top_dim + 1] = 0
    betti = betti_from_ranks(ncells, r)
    return dict(index=index, ncells=ncells, d=d, r=r, betti=betti)


def proj_new_from_res(res):
    """Map full_analysis's rank_delta/ker_delta_dim to the paper's (proj_k, new_k)
    naming: proj_k = rank(delta_{k+1}: H_{k+1}(L,K)->H_k(K)), k=0,1,2 (proj_0
    forced 0 by connectivity, see module docstring); new_k = dim ker(delta_k),
    k=1,2,3."""
    proj0 = 0
    proj1 = res['rank_delta'].get(2, 0)
    proj2 = res['rank_delta'].get(3, 0)
    new1 = res['ker_delta_dim'].get(1, 0)
    new2 = res['ker_delta_dim'].get(2, 0)
    new3 = res['ker_delta_dim'].get(3, 0)
    return proj0, proj1, proj2, new1, new2, new3


def enumerate_disjoint_pairs(universe):
    """All unordered pairs (A,B) of disjoint nonempty subsets of `universe`."""
    universe = list(universe)
    n = len(universe)
    seen = set()
    out = []
    # enumerate by assigning each element to {A, B, neither}; skip A empty or B empty;
    # dedupe unordered by canonical (frozenset A, frozenset B) with sorted-by-repr order.
    for assign in itertools.product((0, 1, 2), repeat=n):
        if 0 not in assign or 1 not in assign:
            continue
        A = frozenset(universe[i] for i in range(n) if assign[i] == 0)
        B = frozenset(universe[i] for i in range(n) if assign[i] == 1)
        key = tuple(sorted([tuple(sorted(A, key=str)), tuple(sorted(B, key=str))], key=str))
        if key in seen:
            continue
        seen.add(key)
        pair = (A, B) if str(tuple(sorted(A, key=str))) <= str(tuple(sorted(B, key=str))) else (B, A)
        out.append(pair)
    return out


def summarize_distribution(records):
    """records: list of (A,B,proj0,proj1,proj2,new1,new2,new3). Returns Counter
    keyed by (proj0,proj1,proj2,new1,new2) per spec (new3 tracked separately)."""
    dist = Counter()
    for (_A, _B, p0, p1, p2, n1, n2, n3) in records:
        dist[(p0, p1, p2, n1, n2)] += 1
    return dist


def find_target_members(records):
    """(A,B) with exactly one proj_k==2 (others 0), new_1==1, new_2==0, new_3==0."""
    out = []
    for rec in records:
        A, B, p0, p1, p2, n1, n2, n3 = rec
        projs = [p0, p1, p2]
        twos = [i for i, v in enumerate(projs) if v == 2]
        others_zero = all(v == 0 for i, v in enumerate(projs) if i not in twos)
        if len(twos) == 1 and others_zero and n1 == 1 and n2 == 0 and n3 == 0:
            out.append((rec, twos[0]))
    return out


def print_distribution(name, records):
    log("\n" + "=" * 78)
    log(f"{name}：分布表 (proj_0,proj_1,proj_2,new_1,new_2) -> 出现的 (A,B) 个数")
    log("=" * 78)
    log(f"  (A,B) 无序对总数 = {len(records)}")
    dist = summarize_distribution(records)
    for key in sorted(dist.keys()):
        log(f"  {key} : {dist[key]}")
    targets = find_target_members(records)
    log(f"\n  恰一个 proj_k=2、其余 proj=0、new_1=1、其余 new=0 的成员数 = {len(targets)}")
    for (rec, k_idx) in targets:
        A, B, p0, p1, p2, n1, n2, n3 = rec
        log(f"    proj_{k_idx}=2  A={sorted(A, key=str)}  B={sorted(B, key=str)}")
    return dist, targets


# =============================================================================
# Complex 1: W^3_8 -- T-face-set complex K (V=14,E=72,F=88,b2=29), P = 8 body
# diagonal positions. Verbatim reconstruction path from
# what_the_new_whole_projects_down.py.
# =============================================================================
log("#" * 78)
log("复形 1 · W^3_8")
log("#" * 78)

src = io.open(BASE + "/why_the_rigid_shell_cannot_close_orbit_reading.py", encoding="utf-8").read()
MARK = "print(" + chr(34) + chr(92) + "n[G1]"
ns = {"itertools": itertools, "Counter": Counter}
exec(compile(src[src.index("def f8mul("):src.index(MARK)], "loc_src", "exec"), ns)
loc_B, T = ns["loc_B"], ns["T"]

fc = Counter()
for b in range(8):
    for Lface in T:
        fc[frozenset(loc_B(b, x)[1:] for x in Lface)] += 1
F0 = sorted(fc, key=lambda f: sorted(f))
E0 = sorted({frozenset(p) for f in F0 for p in itertools.combinations(sorted(f), 2)}, key=sorted)
V0 = sorted({v for f in F0 for v in f})
assert len(V0) == 14 and len(E0) == 72 and len(F0) == 88

P8 = sorted(v for v in V0 if all(c != 0 for c in v))
assert len(P8) == 8

K1_cells = {0: [frozenset({v}) for v in V0], 1: [frozenset(e) for e in E0],
            2: [frozenset(f) for f in F0], 3: []}
K1_index = {k: make_index(K1_cells[k]) for k in range(4)}
K1_ncells = {k: len(K1_cells[k]) for k in range(4)}
dK1, rK1 = {}, {0: 0}
for k in (1, 2):
    dK1[k] = boundary_cols(K1_cells[k], K1_index[k - 1], k)
    rK1[k], _ = dual_rank(dK1[k], K1_ncells[k - 1], tag=f"W3_8:K:d{k}")
dK1[3] = []
rK1[3] = rK1[4] = 0
betti_K1 = betti_from_ranks(K1_ncells, rK1)
log(f"  V={K1_ncells[0]} E={K1_ncells[1]} F={K1_ncells[2]}  betti_K = {betti_K1}")
gate_1_0 = betti_K1[2] == 29 and betti_K1[0] == 1
log(f"  复现闸 b2==29, b0==1 (连通) : {'PASS' if gate_1_0 else 'FAIL'}")


def prod3(v):
    return v[0] * v[1] * v[2]


T_plus = sorted(v for v in P8 if prod3(v) == 1)
T_minus = sorted(v for v in P8 if prod3(v) == -1)
expect_plus = {(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)}
gate_1_1 = set(T_plus) == expect_plus
log(f"  T+ = {T_plus}  与题面 t1..t4 核对: {gate_1_1}")

E_Tp, F_Tp = induced_subcomplex(T_plus, E0, F0)
E_Tm, F_Tm = induced_subcomplex(T_minus, E0, F0)
new_gate1 = build_new_cells([(T_plus, E_Tp, F_Tp), (T_minus, E_Tm, F_Tm)])
res_gate1 = full_analysis("W3_8:gate", K1_cells, K1_index, K1_ncells, dK1, rK1, new_gate1)
p0, p1, p2, n1, n2, n3 = proj_new_from_res(res_gate1)
gate_1_2 = (p2 == 2 and p0 == 0 and p1 == 0 and n1 == 1)
log(f"  复现闸 A=T+,B=T-: proj=({p0},{p1},{p2}) new=({n1},{n2},{n3})"
    f"  期望 proj_2=2 其余0, new_1=1 : {'PASS' if gate_1_2 else 'FAIL'}")

gate1_all = gate_1_0 and gate_1_1 and gate_1_2
if not gate1_all:
    log("  复现闸未过，按指令要求停下，不继续穷举复形1。")

records_1 = []
t0 = time.time()
if gate1_all:
    pairs_1 = enumerate_disjoint_pairs(P8)
    log(f"\n  P8 上不相交非空 (A,B) 无序对总数 = {len(pairs_1)}"
        f"  (期望 (3^8-2^9+1)/2 = {(3**8 - 2**9 + 1)//2})")
    for (A, B) in pairs_1:
        E_A, F_A = induced_subcomplex(A, E0, F0)
        E_B, F_B = induced_subcomplex(B, E0, F0)
        new_cells = build_new_cells([(A, E_A, F_A), (B, E_B, F_B)])
        res = full_analysis("W3_8", K1_cells, K1_index, K1_ncells, dK1, rK1, new_cells)
        p0, p1, p2, n1, n2, n3 = proj_new_from_res(res)
        records_1.append((A, B, p0, p1, p2, n1, n2, n3))
    log(f"  穷举用时 = {time.time() - t0:.1f}s")
    dist_1, targets_1 = print_distribution("复形1 W^3_8", records_1)
else:
    note_unjudged("complex1:sweep", "复现闸未过，未穷举")


# =============================================================================
# Complex 2: W^2_1 -- single-copy K1 (7-point K7 torus). Verbatim reconstruction
# from does_the_origin_loop_need_both_tetrahedra.py.
# =============================================================================
log("\n" + "#" * 78)
log("复形 2 · W^2_1 (K7 环面单份拷贝)")
log("#" * 78)

E7 = {1: (1, 0, 0), 2: (0, 1, 0), 3: (1, 1, 0), 4: (0, 0, 1),
      5: (1, 0, 1), 6: (0, 1, 1), 7: (1, 1, 1)}
verts7 = list(range(1, 8))


def xor3(a, b):
    return tuple(x ^ y for x, y in zip(a, b))


fano_lines = []
for i, j, k in itertools.combinations(verts7, 3):
    if xor3(xor3(E7[i], E7[j]), E7[k]) == (0, 0, 0):
        fano_lines.append(tuple(sorted((i, j, k))))
assert len(fano_lines) == 7
second_set = ((1, 2, 4), (1, 3, 6), (1, 5, 7), (2, 3, 7), (2, 5, 6), (3, 4, 5), (4, 6, 7))
faces14 = [frozenset(f) for f in fano_lines] + [frozenset(f) for f in second_set]
V2 = list(verts7)
E2 = sorted({frozenset(p) for p in itertools.combinations(V2, 2)}, key=sorted)
F2f = sorted(faces14, key=sorted)
assert len(V2) == 7 and len(E2) == 21 and len(F2f) == 14

K2_cells = {0: [frozenset({v}) for v in V2], 1: [frozenset(e) for e in E2],
            2: F2f, 3: []}
K2_index = {k: make_index(K2_cells[k]) for k in range(4)}
K2_ncells = {k: len(K2_cells[k]) for k in range(4)}
dK2, rK2 = {}, {0: 0}
for k in (1, 2):
    dK2[k] = boundary_cols(K2_cells[k], K2_index[k - 1], k)
    rK2[k], _ = dual_rank(dK2[k], K2_ncells[k - 1], tag=f"W2_1:K:d{k}")
dK2[3] = []
rK2[3] = rK2[4] = 0
betti_K2 = betti_from_ranks(K2_ncells, rK2)
log(f"  V={K2_ncells[0]} E={K2_ncells[1]} F={K2_ncells[2]}  betti_K = {betti_K2}")
gate_2_0 = betti_K2[0] == 1
log(f"  复现闸 b0==1 (连通) : {'PASS' if gate_2_0 else 'FAIL'}")

T_odd = frozenset([1, 2, 4, 7])
T_36 = frozenset([3, 5, 6])
E_odd, F_odd = induced_subcomplex(T_odd, E2, F2f)
E_36, F_36 = induced_subcomplex(T_36, E2, F2f)
new_gate2 = build_new_cells([(T_odd, E_odd, F_odd), (T_36, E_36, F_36)])
res_gate2 = full_analysis("W2_1:gate", K2_cells, K2_index, K2_ncells, dK2, rK2, new_gate2)
p0, p1, p2, n1, n2, n3 = proj_new_from_res(res_gate2)
gate_2_1 = (p1 == 2 and p0 == 0 and p2 == 0 and n1 == 1)
log(f"  复现闸 A={{1,2,4,7}},B={{3,5,6}}: proj=({p0},{p1},{p2}) new=({n1},{n2},{n3})"
    f"  期望 proj_1=2 其余0, new_1=1 : {'PASS' if gate_2_1 else 'FAIL'}")

gate2_all = gate_2_0 and gate_2_1
if not gate2_all:
    log("  复现闸未过，按指令要求停下，不继续穷举复形2。")

records_2 = []
t0 = time.time()
if gate2_all:
    pairs_2 = enumerate_disjoint_pairs(V2)
    log(f"\n  7 个标号上不相交非空 (A,B) 无序对总数 = {len(pairs_2)}"
        f"  (期望 (3^7-2*2^7+1)/2 = {(3**7 - 2 * 2**7 + 1)//2})")
    for (A, B) in pairs_2:
        E_A, F_A = induced_subcomplex(A, E2, F2f)
        E_B, F_B = induced_subcomplex(B, E2, F2f)
        new_cells = build_new_cells([(A, E_A, F_A), (B, E_B, F_B)])
        res = full_analysis("W2_1", K2_cells, K2_index, K2_ncells, dK2, rK2, new_cells)
        p0, p1, p2, n1, n2, n3 = proj_new_from_res(res)
        records_2.append((A, B, p0, p1, p2, n1, n2, n3))
    log(f"  穷举用时 = {time.time() - t0:.1f}s")
    dist_2, targets_2 = print_distribution("复形2 W^2_1", records_2)
else:
    note_unjudged("complex2:sweep", "复现闸未过，未穷举")


# =============================================================================
# Complex 3: W^1 -- CW model of S^2. Vertices P0(=(0,0,0)), P7(=(1,1,1)), hex
# points 1..6 (E7[1..6]). Edges: e_h = P0-h, f_h = h-P7 (12 edges/spokes).
# Faces: quads Q(h,h') = P0-h-P7-h' for cyclically adjacent (h,h') in the
# hexagon order 1,3,2,6,4,5 (6 quads/crescents).
#
# Generic F2 cone-chain engine: for any cell c with F2-boundary bits(c) (set
# of lower-dimensional cell ids), cone(c)'s F2 boundary = {c} xor {cone(x) :
# x in bits(c)} (standard algebraic cone/cofiber recursion, reduces to the
# usual simplicial formula when cells are simplices; here cells are CW cells
# -- quads are NOT simplices, so the combinatorial "all k-subsets" boundary
# formula used for complexes 1/2 does not apply and is not used here).
# =============================================================================
log("\n" + "#" * 78)
log("复形 3 · W^1 (CW, 8 顶点 / 12 边 / 6 面)")
log("#" * 78)

P0v, P7v = "P0", "P7"
hexpts = [1, 2, 3, 4, 5, 6]
hex_cyc = [1, 3, 2, 6, 4, 5]
adj_pairs = [(hex_cyc[i], hex_cyc[(i + 1) % 6]) for i in range(6)]

V3 = [P0v, P7v] + hexpts
E3_ids = [("e", h) for h in hexpts] + [("f", h) for h in hexpts]
F3_ids = [("Q", h, hp) for (h, hp) in adj_pairs]

# F2 boundary (bit-sets over lower dim, by id)
K3_index = {0: make_index(V3), 1: make_index(E3_ids), 2: make_index(F3_ids)}
K3_ncells = {0: len(V3), 1: len(E3_ids), 2: len(F3_ids), 3: 0}


def edge_bnd_f2(eid):
    kind, h = eid
    if kind == "e":
        return {P0v, h}
    else:
        return {h, P7v}


def quad_bnd_f2(qid):
    _, h, hp = qid
    return {("e", h), ("f", h), ("f", hp), ("e", hp)}


dK3 = {0: []}
dK3[1] = []
for eid in E3_ids:
    bits = edge_bnd_f2(eid)
    col = 0
    for v in bits:
        col ^= (1 << K3_index[0][v])
    dK3[1].append(col)
dK3[2] = []
for qid in F3_ids:
    bits = quad_bnd_f2(qid)
    col = 0
    for e in bits:
        col ^= (1 << K3_index[1][e])
    dK3[2].append(col)
dK3[3] = []
rK3 = {0: 0}
rK3[1], _ = dual_rank(dK3[1], K3_ncells[0], tag="W1:K:d1")
rK3[2], _ = dual_rank(dK3[2], K3_ncells[1], tag="W1:K:d2")
rK3[3] = rK3[4] = 0
betti_K3 = betti_from_ranks(K3_ncells, rK3)
log(f"  V={K3_ncells[0]} E={K3_ncells[1]} F={K3_ncells[2]}  betti_K = {betti_K3}  (期望 S^2: 1,0,1)")
gate_3_0 = betti_K3 == {0: 1, 1: 0, 2: 1, 3: 0, 4: 0}
log(f"  复现闸 betti_K == (1,0,1) : {'PASS' if gate_3_0 else 'FAIL'}")


def vertices_of_edge(eid):
    kind, h = eid
    return {P0v, h} if kind == "e" else {h, P7v}


def vertices_of_quad(qid):
    _, h, hp = qid
    return {P0v, P7v, h, hp}


def induced_subcomplex_cw(vsub):
    vsub = set(vsub)
    E_s = [eid for eid in E3_ids if vertices_of_edge(eid) <= vsub]
    F_s = [qid for qid in F3_ids if vertices_of_quad(qid) <= vsub]
    return E_s, F_s


def cone_group_f2_bits(apex, verts, edges, faces, dK_bits_local, K_index_local, K_ncells_local):
    """Build one cone-group's new cells (0/1/2/3-dim) as F2 bit columns already
    expressed over the COMBINED (old-then-new) index space, using the generic
    recursive cone rule bits(cone(c)) = {c} xor {cone(x): x in bits(c)}.
    Returns (new_cells_ids_by_dim, combined_bits_by_dim) for this ONE group;
    caller merges groups (disjoint vertex groups -> disjoint cell id sets)."""
    new0 = [apex]
    new1 = [("cone", "v", v) for v in verts]
    new2 = [("cone", "e", eid) for eid in edges]
    new3 = [("cone", "f", fid) for fid in faces]
    # cone-of-vertex v: new edge (apex,v). F2 boundary bits over OLD 0-cells + NEW 0-cells(apex)
    # represent boundary as (old_bits, new_bits) pair of plain python sets of ids, resolved to
    # combined int columns at the end using nOld/nNew counts supplied by caller context.
    cone1_bits = {}  # id -> dict{'old': set(old 0-cell ids), 'new': set(new 0-cell ids)}
    for v in verts:
        cone1_bits[("cone", "v", v)] = {"old": {v}, "new": {apex}}
    cone2_bits = {}
    for eid in edges:
        # bits(cone(e)) = {e} (old 1-cell) xor {cone(v): v in F2-boundary(e)} (new 1-cells)
        new_part = set()
        for v in vertices_of_edge(eid):
            new_part.symmetric_difference_update({("cone", "v", v)})
        cone2_bits[("cone", "e", eid)] = {"old": {eid}, "new": new_part}
    cone3_bits = {}
    for fid in faces:
        old_part = {fid}
        new_part = set()
        for eid in quad_bnd_f2(fid):
            new_part.symmetric_difference_update({("cone", "e", eid)})
        cone3_bits[("cone", "f", fid)] = {"old": old_part, "new": new_part}
    return new0, new1, new2, new3, cone1_bits, cone2_bits, cone3_bits


def cw_two_cone_full_analysis(tier_name, A, B):
    E_A, F_A = induced_subcomplex_cw(A)
    E_B, F_B = induced_subcomplex_cw(B)
    a0, a1, a2, a3, ca1, ca2, ca3 = cone_group_f2_bits("O", A, E_A, F_A, dK3, K3_index, K3_ncells)
    b0, b1, b2, b3, cb1, cb2, cb3 = cone_group_f2_bits("O", B, E_B, F_B, dK3, K3_index, K3_ncells)
    # merge groups; apex "O" shared -> only one O vertex in new0
    new0 = ["O"]
    new1 = a1 + b1
    new2 = a2 + b2
    new3 = a3 + b3
    nNew = {0: 1, 1: len(new1), 2: len(new2), 3: len(new3)}
    new1_index = make_index(new1)
    new2_index = make_index(new2)
    new3_index = make_index(new3)
    all_cone1 = {**ca1, **cb1}
    all_cone2 = {**ca2, **cb2}
    all_cone3 = {**ca3, **cb3}

    nOld = {0: K3_ncells[0], 1: K3_ncells[1], 2: K3_ncells[2], 3: 0}

    # combined bit columns for new cells, old-bits-then-new-bits packing (matches
    # full_analysis's convention: bit i<nOld[k-1] old cell i; bit i>=nOld[k-1] new cell).
    def combined_col(bitsdict, old_index, new_index, nOld_km1):
        col = 0
        for oid in bitsdict["old"]:
            col ^= (1 << old_index[oid])
        for nid in bitsdict["new"]:
            col ^= (1 << (nOld_km1 + new_index[nid]))
        return col

    Bmat, Nmat = {}, {}
    dNew_combined = {1: [], 2: [], 3: []}
    # dim1 new cells: boundary over (old 0-cells, new 0-cell={"O"})
    for nid in new1:
        b = all_cone1[nid]
        col = combined_col(b, K3_index[0], {"O": 0}, nOld[0])
        dNew_combined[1].append(col)
    # dim2 new cells: boundary over (old 1-cells, new 1-cells)
    for nid in new2:
        b = all_cone2[nid]
        col = combined_col(b, K3_index[1], new1_index, nOld[1])
        dNew_combined[2].append(col)
    # dim3 new cells: boundary over (old 2-cells, new 2-cells)
    for nid in new3:
        b = all_cone3[nid]
        col = combined_col(b, K3_index[2], new2_index, nOld[2])
        dNew_combined[3].append(col)

    # Now mirror full_analysis's core logic using precomputed combined columns.
    for k in (1, 2, 3):
        Bcols, Ncols = [], []
        nk = nNew[k]
        if nk == 0:
            Bmat[k], Nmat[k] = [], []
            continue
        mask = (1 << nOld[k - 1]) - 1
        for full in dNew_combined[k]:
            old_part = full & mask
            new_part = full >> nOld[k - 1]
            Bcols.append(old_part)
            Ncols.append(new_part)
        Bmat[k], Nmat[k] = Bcols, Ncols
    Nmat[0] = Bmat[0] = Nmat[4] = Bmat[4] = []

    rN = {0: 0}
    for k in (1, 2, 3):
        rN[k], _ = dual_rank(Nmat[k], nNew[k - 1], tag=f"{tier_name}:N{k}")
    rN[4] = 0

    dimHrel = {}
    for k in range(0, 5):
        nk = nNew.get(k, 0)
        dimHrel[k] = nk - rN.get(k, 0) - rN.get(k + 1, 0)

    rank_delta = {0: 0}
    ker_delta_dim = {}
    for k in (1, 2, 3, 4):
        nk = nNew.get(k, 0)
        if nk == 0:
            rank_delta[k] = 0
            ker_delta_dim[k] = dimHrel[k] - rank_delta[k]
            continue
        Mn = cols_to_matrix(Nmat[k], nNew[k - 1])
        Zbasis = Mn.null_space() if Mn.shape[1] > 0 else GF2(np.zeros((0, nk), dtype=np.uint8))
        Bk_cols = Bmat[k]
        F_cols = []
        for row in np.array(Zbasis):
            z = int("".join(str(int(b)) for b in row[::-1]), 2) if nk > 0 else 0
            y = apply_map(Bk_cols, z, nk)
            F_cols.append(y)
        Wk_cols = dK3.get(k, [])
        nrows_km1_K = K3_ncells.get(k - 1, 0)
        combined = Wk_cols + F_cols
        r_comb, _ = dual_rank(combined, nrows_km1_K, tag=f"{tier_name}:comb{k}")
        r_W, _ = dual_rank(Wk_cols, nrows_km1_K, tag=f"{tier_name}:W{k}")
        rank_delta[k] = r_comb - r_W
        ker_delta_dim[k] = dimHrel[k] - rank_delta[k]
    ker_delta_dim[0] = dimHrel[0] - rank_delta[0]

    return dict(nNew=nNew, dimHrel=dimHrel, rank_delta=rank_delta, ker_delta_dim=ker_delta_dim)


# gate: reproduce the same style of check used for complexes 1/2 is not
# pre-specified for W^1 by the instructions; just run one concrete pair as an
# internal consistency spot-check (rank_delta sums <= available dims) rather
# than a numeric pre-registration (none given for complex 3).
res_gate3 = cw_two_cone_full_analysis("W1:gate", frozenset({1, 3}), frozenset({2, 6}))
p0, p1, p2, n1, n2, n3 = proj_new_from_res(res_gate3)
log(f"  内部核验 (非预注册) A={{1,3}} B={{2,6}}: proj=({p0},{p1},{p2}) new=({n1},{n2},{n3})")

records_3 = []
t0 = time.time()
if gate_3_0:
    pairs_3 = enumerate_disjoint_pairs(V3)
    log(f"\n  8 个顶点上不相交非空 (A,B) 无序对总数 = {len(pairs_3)}")
    for (A, B) in pairs_3:
        res = cw_two_cone_full_analysis("W1", A, B)
        p0, p1, p2, n1, n2, n3 = proj_new_from_res(res)
        records_3.append((A, B, p0, p1, p2, n1, n2, n3))
    log(f"  穷举用时 = {time.time() - t0:.1f}s")
    dist_3, targets_3 = print_distribution("复形3 W^1", records_3)
else:
    note_unjudged("complex3:sweep", "复现闸(Betti)未过，未穷举")


# =============================================================================
# Complex 4: W^1/sigma. sigma: h -> h xor 7 (hex label xor 7, i.e. 1<->6, 2<->5,
# 3<->4), P0<->P7. Verified free on all cells of W^1 (0/1/2-dim) via explicit
# sign-tracking chain map (no fixed cells) before quotienting.
# =============================================================================
log("\n" + "#" * 78)
log("复形 4 · W^1/sigma")
log("#" * 78)


def sigma_vertex(v):
    if v == P0v:
        return P7v
    if v == P7v:
        return P0v
    return v ^ 7


def perm_sign_of_ranks(ranks):
    arr = list(ranks)
    n = len(arr)
    sign = 1
    for i in range(n):
        for j in range(n - 1 - i):
            if arr[j] > arr[j + 1]:
                arr[j], arr[j + 1] = arr[j + 1], arr[j]
                sign = -sign
    return sign


def sigma_edge(eid):
    """sigma applied to directed edge eid, returns (image_eid, sign) where sign
    tells whether sigma's pushforward of eid's canonical orientation equals
    +1 or -1 times image_eid's own canonical orientation."""
    kind, h = eid
    if kind == "e":  # e_h : P0 -> h canonically
        a, b = P0v, h
    else:  # f_h : h -> P7
        a, b = h, P7v
    sa, sb = sigma_vertex(a), sigma_vertex(b)
    # is (sa,sb) an e-type edge (P0,x) or an f-type edge (x,P7)?
    if sa == P0v:
        return ("e", sb), 1
    if sb == P0v:
        return ("e", sa), -1
    if sb == P7v:
        return ("f", sa), 1
    if sa == P7v:
        return ("f", sb), -1
    raise AssertionError(f"sigma_edge: no match for ({sa},{sb})")


def sigma_quad(qid):
    _, h, hp = qid
    # canonical cycle P0 -> h -> P7 -> hp -> P0 ; apply sigma to each vertex
    cyc = [P0v, h, P7v, hp]
    img = [sigma_vertex(v) for v in cyc]  # e.g. [P7, sigma(h), P0, sigma(hp)]
    # rotate so P0 is first
    i0 = img.index(P0v)
    rot = img[i0:] + img[:i0]
    a, b = rot[1], rot[3]
    if ("Q", a, b) in F3_ids:
        return ("Q", a, b), 1
    if ("Q", b, a) in F3_ids:
        return ("Q", b, a), -1
    raise AssertionError(f"sigma_quad: no match for rotated {rot}")


# freeness check (all dims of complex 3)
fixed_v = [v for v in V3 if sigma_vertex(v) == v]
fixed_e = [eid for eid in E3_ids if sigma_edge(eid)[0] == eid]
fixed_q = [qid for qid in F3_ids if sigma_quad(qid)[0] == qid]
gate_4_free = (not fixed_v) and (not fixed_e) and (not fixed_q)
log(f"  sigma 不动胞: 顶点={fixed_v} 边={fixed_e} 面={fixed_q}")
log(f"  sigma 在复形3全部胞上自由(无不动胞) : {'PASS' if gate_4_free else 'FAIL'}")

if not gate_4_free:
    note_unjudged("complex4:free", "sigma 非自由，quotient 构造按本脚本写法不适用")

# build quotient cells: orbit reps + sign-to-canonical map, per dimension.
V4, sign_v, canon_v = [], {}, {}
seen = set()
for v in V3:
    if v in seen:
        continue
    sv = sigma_vertex(v)
    seen.add(v)
    seen.add(sv)
    rep = min(v, sv, key=str)
    V4.append(rep)
    canon_v[v], sign_v[v] = rep, 1
    canon_v[sv], sign_v[sv] = rep, 1  # 0-cell orientation sign trivial

E4, sign_e, canon_e = [], {}, {}
seen = set()
for eid in E3_ids:
    if eid in seen:
        continue
    img, s = sigma_edge(eid)
    seen.add(eid)
    seen.add(img)
    rep = min(eid, img, key=str)
    E4.append(rep)
    if eid == rep:
        canon_e[eid], sign_e[eid] = rep, 1
        canon_e[img], sign_e[img] = rep, s
    else:
        canon_e[img], sign_e[img] = rep, 1
        canon_e[eid], sign_e[eid] = rep, s

F4, sign_f, canon_f = [], {}, {}
seen = set()
for qid in F3_ids:
    if qid in seen:
        continue
    img, s = sigma_quad(qid)
    seen.add(qid)
    seen.add(img)
    rep = min(qid, img, key=str)
    F4.append(rep)
    if qid == rep:
        canon_f[qid], sign_f[qid] = rep, 1
        canon_f[img], sign_f[img] = rep, s
    else:
        canon_f[img], sign_f[img] = rep, 1
        canon_f[qid], sign_f[qid] = rep, s

log(f"  商复形 W^1/sigma 胞数: V={len(V4)} E={len(E4)} F={len(F4)}  (期望 4,6,3)")

V4_index = make_index(V4)
E4_index = make_index(E4)
F4_index = make_index(F4)


def quotient_boundary_Z(rep_qid_or_eid, kind):
    """Integer boundary chain of a quotient-cell, expressed in canonical basis,
    pushed forward from the ORIGINAL (pre-quotient) integer boundary via the
    orbit sign maps. kind: 'e' (edge->vertices) or 'q' (quad->edges)."""
    if kind == "e":
        k_, h = rep_qid_or_eid
        a, b = (P0v, h) if k_ == "e" else (h, P7v)
        terms = [(b, 1), (a, -1)]
        out = {}
        for v, c in terms:
            rv, sv = canon_v[v], sign_v[v]
            out[rv] = out.get(rv, 0) + c * sv
        return out
    else:
        _, h, hp = rep_qid_or_eid
        terms = [(("e", h), 1), (("f", h), 1), (("f", hp), -1), (("e", hp), -1)]
        out = {}
        for e, c in terms:
            re_, se = canon_e[e], sign_e[e]
            out[re_] = out.get(re_, 0) + c * se
        return out


D1_4 = Matrix.zeros(len(V4), len(E4))
for j, eid in enumerate(E4):
    for v, c in quotient_boundary_Z(eid, "e").items():
        D1_4[V4_index[v], j] += c
D2_4 = Matrix.zeros(len(E4), len(F4))
for j, qid in enumerate(F4):
    for e, c in quotient_boundary_Z(qid, "q").items():
        D2_4[E4_index[e], j] += c

dd_4 = D1_4 * D2_4
gate_4_dd = dd_4.is_zero_matrix
log(f"  闸 d1*d2==0 (W^1/sigma) : {'PASS' if gate_4_dd else 'FAIL'}")


def snf_ranks_and_torsion(M):
    r = M.rank()
    if r == 0:
        return 0, []
    D = smith_normal_form(M, domain=ZZ)
    diag = [D[i, i] for i in range(min(D.shape))]
    nz = [abs(x) for x in diag if x != 0]
    assert len(nz) == r
    torsion = [x for x in nz if x != 1]
    return r, torsion


r1_4, _ = snf_ranks_and_torsion(D1_4)
r2_4, tors2_4 = snf_ranks_and_torsion(D2_4)
H1_4_free = len(E4) - r1_4 - r2_4
H1_4_tors = tors2_4
H2_4_free = len(F4) - r2_4
H2_4_tors = []
log(f"  H1(W^1/sigma;Z) = Z^{H1_4_free} \u2295 (挠 {H1_4_tors if H1_4_tors else '无'})  [rank d1={r1_4} rank d2={r2_4}]")
log(f"  H2(W^1/sigma;Z) = Z^{H2_4_free} \u2295 (挠 {H2_4_tors if H2_4_tors else '无'})  [rank d2={r2_4}]")
gate_4_rp2 = (H1_4_free == 0 and H1_4_tors == [2])
log(f"  阳性对照闸 H1==Z/2 (RP^2 期望) : {'PASS' if gate_4_rp2 else 'FAIL'}")

# F2 Betti of the quotient (independent of the Z sign-tracking above; parity-only).
dK4 = {0: []}
dK4[1] = []
for eid in E4:
    col = 0
    for v, c in quotient_boundary_Z(eid, "e").items():
        if c % 2:
            col ^= (1 << V4_index[v])
    dK4[1].append(col)
dK4[2] = []
for qid in F4:
    col = 0
    for e, c in quotient_boundary_Z(qid, "q").items():
        if c % 2:
            col ^= (1 << E4_index[e])
    dK4[2].append(col)
dK4[3] = []
K4_ncells = {0: len(V4), 1: len(E4), 2: len(F4), 3: 0}
rK4 = {0: 0}
rK4[1], _ = dual_rank(dK4[1], K4_ncells[0], tag="W1sigma:K:d1")
rK4[2], _ = dual_rank(dK4[2], K4_ncells[1], tag="W1sigma:K:d2")
rK4[3] = rK4[4] = 0
betti_K4 = betti_from_ranks(K4_ncells, rK4)
log(f"  betti(W^1/sigma; F2) = {betti_K4}  (期望 RP^2: 1,1,1)")
gate_4_f2 = betti_K4 == {0: 1, 1: 1, 2: 1, 3: 0, 4: 0}
log(f"  F2 Betti 阳性对照闸 : {'PASS' if gate_4_f2 else 'FAIL'}")

gate4_all = gate_4_free and gate_4_dd and gate_4_rp2 and gate_4_f2
records_4 = []
if gate4_all:
    K4_cells = {0: [frozenset({v}) for v in V4]}  # not used by CW engine below directly
    K4_index0 = V4_index
    hexpts4 = [h for h in V4 if h not in (P0v, P7v)]

    def vertices_of_edge4(eid):
        kind, h = eid
        raw = {P0v, h} if kind == "e" else {h, P7v}
        return {canon_v.get(x, x) for x in raw}

    def vertices_of_quad4(qid):
        _, h, hp = qid
        return {P0v, P7v, canon_v.get(h, h), canon_v.get(hp, hp)}

    def induced_subcomplex_cw4(vsub):
        vsub = set(vsub)
        E_s = [eid for eid in E4 if vertices_of_edge4(eid) <= vsub]
        F_s = [qid for qid in F4 if vertices_of_quad4(qid) <= vsub]
        return E_s, F_s

    def cw4_bnd_edge_f2(eid):
        return set(quotient_boundary_Z(eid, "e").keys())

    def cw4_bnd_quad_f2(qid):
        return set(quotient_boundary_Z(qid, "q").keys())

    def cone_group_f2_bits4(apex, verts, edges, faces):
        new1 = [("cone", "v", v) for v in verts]
        new2 = [("cone", "e", eid) for eid in edges]
        new3 = [("cone", "f", fid) for fid in faces]
        cone1_bits = {("cone", "v", v): {"old": {v}, "new": {apex}} for v in verts}
        cone2_bits = {}
        for eid in edges:
            new_part = set()
            for v in cw4_bnd_edge_f2(eid):
                new_part.symmetric_difference_update({("cone", "v", v)})
            cone2_bits[("cone", "e", eid)] = {"old": {eid}, "new": new_part}
        cone3_bits = {}
        for fid in faces:
            new_part = set()
            for eid in cw4_bnd_quad_f2(fid):
                new_part.symmetric_difference_update({("cone", "e", eid)})
            cone3_bits[("cone", "f", fid)] = {"old": {fid}, "new": new_part}
        return new1, new2, new3, cone1_bits, cone2_bits, cone3_bits

    def cw4_two_cone_full_analysis(A, B):
        E_A, F_A = induced_subcomplex_cw4(A)
        E_B, F_B = induced_subcomplex_cw4(B)
        a1, a2, a3, ca1, ca2, ca3 = cone_group_f2_bits4("O", A, E_A, F_A)
        b1, b2, b3, cb1, cb2, cb3 = cone_group_f2_bits4("O", B, E_B, F_B)
        new1 = a1 + b1
        new2 = a2 + b2
        new3 = a3 + b3
        nNew = {0: 1, 1: len(new1), 2: len(new2), 3: len(new3)}
        new1_index = make_index(new1)
        new2_index = make_index(new2)
        all_cone1 = {**ca1, **cb1}
        all_cone2 = {**ca2, **cb2}
        all_cone3 = {**ca3, **cb3}
        nOld = {0: K4_ncells[0], 1: K4_ncells[1], 2: K4_ncells[2], 3: 0}

        def combined_col(bitsdict, old_index, new_index, nOld_km1):
            col = 0
            for oid in bitsdict["old"]:
                col ^= (1 << old_index[oid])
            for nid in bitsdict["new"]:
                col ^= (1 << (nOld_km1 + new_index[nid]))
            return col

        dNew_combined = {1: [], 2: [], 3: []}
        for nid in new1:
            dNew_combined[1].append(combined_col(ca1.get(nid, cb1.get(nid)), V4_index, {"O": 0}, nOld[0]))
        for nid in new2:
            b = all_cone2[nid]
            dNew_combined[2].append(combined_col(b, E4_index, new1_index, nOld[1]))
        for nid in new3:
            b = all_cone3[nid]
            dNew_combined[3].append(combined_col(b, F4_index, new2_index, nOld[2]))

        Bmat, Nmat = {}, {}
        for k in (1, 2, 3):
            nk = nNew[k]
            if nk == 0:
                Bmat[k], Nmat[k] = [], []
                continue
            mask = (1 << nOld[k - 1]) - 1
            Bcols, Ncols = [], []
            for full in dNew_combined[k]:
                Bcols.append(full & mask)
                Ncols.append(full >> nOld[k - 1])
            Bmat[k], Nmat[k] = Bcols, Ncols
        Nmat[0] = Bmat[0] = Nmat[4] = Bmat[4] = []

        rN = {0: 0}
        for k in (1, 2, 3):
            rN[k], _ = dual_rank(Nmat[k], nNew[k - 1], tag=f"W1sigma:N{k}")
        rN[4] = 0
        dimHrel = {k: nNew.get(k, 0) - rN.get(k, 0) - rN.get(k + 1, 0) for k in range(5)}
        rank_delta = {0: 0}
        ker_delta_dim = {}
        for k in (1, 2, 3, 4):
            nk = nNew.get(k, 0)
            if nk == 0:
                rank_delta[k] = 0
                ker_delta_dim[k] = dimHrel[k] - rank_delta[k]
                continue
            Mn = cols_to_matrix(Nmat[k], nNew[k - 1])
            Zbasis = Mn.null_space() if Mn.shape[1] > 0 else GF2(np.zeros((0, nk), dtype=np.uint8))
            F_cols = []
            for row in np.array(Zbasis):
                z = int("".join(str(int(b)) for b in row[::-1]), 2) if nk > 0 else 0
                F_cols.append(apply_map(Bmat[k], z, nk))
            Wk_cols = dK4.get(k, [])
            nrows_km1_K = K4_ncells.get(k - 1, 0)
            combined = Wk_cols + F_cols
            r_comb, _ = dual_rank(combined, nrows_km1_K, tag=f"W1sigma:comb{k}")
            r_W, _ = dual_rank(Wk_cols, nrows_km1_K, tag=f"W1sigma:W{k}")
            rank_delta[k] = r_comb - r_W
            ker_delta_dim[k] = dimHrel[k] - rank_delta[k]
        ker_delta_dim[0] = dimHrel[0] - rank_delta[0]
        return dict(nNew=nNew, dimHrel=dimHrel, rank_delta=rank_delta, ker_delta_dim=ker_delta_dim)

    pairs_4 = enumerate_disjoint_pairs(V4)
    log(f"\n  4 个顶点上不相交非空 (A,B) 无序对总数 = {len(pairs_4)}")
    for (A, B) in pairs_4:
        res = cw4_two_cone_full_analysis(A, B)
        p0, p1, p2, n1, n2, n3 = proj_new_from_res(res)
        records_4.append((A, B, p0, p1, p2, n1, n2, n3))
    dist_4, targets_4 = print_distribution("复形4 W^1/sigma", records_4)
else:
    note_unjudged("complex4:sweep", "复现闸(自由性/dd=0/H1=Z2/F2 Betti)未全过，未穷举")
    log("  按指令：这一格 FAIL 时不再跑 L_B/epsilon。")


# =============================================================================
# L_B / epsilon: L_B = K1(W^3_8) u (O*K1[T+]) u (O*K1[T-]) (the (A,B)=(T+,T-)
# member of complex 1's sweep). epsilon: x -> -x, O fixed. Barycentric
# subdivision then simplicial quotient (per instruction; rationale for doing
# subdivision before a simplicial quotient with a fixed point: memory
# product/math/（工具）同名登记·一名多物.md lines 73-83, "粗商会把 RP^2 做成圆盘").
# =============================================================================
log("\n" + "#" * 78)
log("L_B / epsilon")
log("#" * 78)

if not gate4_all:
    note_unjudged("LB_eps", "阳性对照(复形4 W^1/sigma H1=Z/2)未过，按指令不跑这一格。")
else:
    V_LB = list(V0) + ["O"]
    E_LB = list(E0) + [frozenset({"O", p}) for p in P8]
    F_LB = list(F0) + [frozenset({"O"}) | e for e in (E_Tp + E_Tm)]
    T_LB = [frozenset({"O"}) | f for f in (F_Tp + F_Tm)]
    log(f"  L_B 胞数: V={len(V_LB)} E={len(E_LB)} F={len(F_LB)} T(3-cell)={len(T_LB)}"
        f"  (核对: 与旧脚本 K u O*K[P] 应完全一致，因 K[T+],K[T-] 恰好划分 K[P])")

    Vidx = {v: i for i, v in enumerate(V_LB)}

    def eps_vertex(v):
        return "O" if v == "O" else tuple(-c for c in v)

    def is_automorphism(vertex_map, cellsets_by_dim):
        ok, bad = True, []
        for k, cells in cellsets_by_dim.items():
            cellset = set(cells)
            for c in cells:
                img = frozenset(vertex_map(v) for v in c)
                if len(img) != len(c) or img not in cellset:
                    ok = False
                    bad.append((k, tuple(sorted(c, key=str))))
        return ok, bad

    LB_cells_by_dim = {0: [frozenset({v}) for v in V_LB], 1: E_LB, 2: F_LB, 3: T_LB}
    eps_ok, eps_bad = is_automorphism(eps_vertex, LB_cells_by_dim)
    log(f"  step1: epsilon 是 L_B 的单纯自同构 : {'PASS' if eps_ok else 'FAIL'}"
        + ("" if eps_ok else f"  违规胞(前5个)={eps_bad[:5]}"))

    if not eps_ok:
        note_unjudged("LB_eps:auto", "epsilon 不是 L_B 的单纯自同构，后续不可判")
    else:
        # all faces of L_B (every dimension, needed as Sd(L_B)'s vertex set).
        ALL_FACES = [frozenset({v}) for v in V_LB] + list(E_LB) + list(F_LB) + list(T_LB)
        assert len(ALL_FACES) == len(set(ALL_FACES))
        log(f"  L_B 全部面(任意维)总数 = {len(ALL_FACES)} (= Sd(L_B) 的顶点数)")

        # which faces are setwise fixed by epsilon (diagnostic only).
        fixed_faces = [f for f in ALL_FACES if frozenset(eps_vertex(v) for v in f) == f]
        log(f"  epsilon 设集固定的面(任意维)数 = {len(fixed_faces)}  代表(至多5个) = {fixed_faces[:5]}")

        # barycentric subdivision: chains of faces under strict inclusion.
        t0 = time.time()
        by_len = {1: [(f,) for f in ALL_FACES]}
        maxlen = max(len(f) for f in ALL_FACES)  # up to 4 (tetrahedra)
        for k in range(2, maxlen + 1):
            prev = by_len[k - 1]
            new_chains = []
            for chain in prev:
                last = chain[-1]
                for g in ALL_FACES:
                    if len(g) > len(last) and last < g:
                        new_chains.append(chain + (g,))
            by_len[k] = new_chains
        log(f"  重心细分链计数: " + ", ".join(f"len{k}={len(by_len[k])}" for k in sorted(by_len)))
        log(f"  重心细分构造用时 = {time.time() - t0:.1f}s")

        Sd_cells = {d: [frozenset(c) for c in by_len[d + 1]] for d in range(maxlen)}
        Sd_index = {d: make_index(Sd_cells[d]) for d in Sd_cells}
        Sd_ncells = {d: len(Sd_cells[d]) for d in Sd_cells}
        log(f"  Sd(L_B) 胞数(按维): " + ", ".join(f"{d}:{Sd_ncells[d]}" for d in sorted(Sd_ncells)))

        # epsilon induced on Sd: elementwise map each face in the chain.
        def eps_face(f):
            return frozenset(eps_vertex(v) for v in f)

        def eps_sd_cell(chain_fs):
            return frozenset(eps_face(f) for f in chain_fs)

        # global order on Sd-vertices (= faces of L_B) for orientation: by (dim, sorted tuple).
        def face_key(f):
            return (len(f), tuple(sorted(Vidx[v] for v in f)))

        sd_vertex_order = sorted(ALL_FACES, key=face_key)
        SdV_rank = {f: i for i, f in enumerate(sd_vertex_order)}

        # freeness check on Sd (vertex-level, i.e. length-1 chains = faces themselves).
        sd_fixed_vertices = [f for f in ALL_FACES if eps_face(f) == f]
        log(f"  epsilon 在 Sd(L_B) 顶点(=L_B 任意维面)上的不动点数 = {len(sd_fixed_vertices)}"
            f"  (非零则 Sd 上的作用非自由；此为诊断读数，按指令仍继续做单纯商)")

        # dd=0 style gate + boundary maps for Sd (F2, using existing generic combinatorial
        # simplicial machinery: Sd is a genuine simplicial complex, standard combinations apply).
        dSd = {0: []}
        rSd = {0: 0}
        for d in range(1, maxlen):
            dSd[d] = boundary_cols(Sd_cells[d], Sd_index[d - 1], d)
            rSd[d], _ = dual_rank(dSd[d], Sd_ncells[d - 1], tag=f"Sd:d{d}")
        betti_Sd = betti_from_ranks(Sd_ncells, rSd)
        log(f"  betti(Sd(L_B); F2) = {betti_Sd}  (细分不改变同调，应与 L_B 的 F2 Betti 一致)")

        # quotient of Sd(L_B) by epsilon: orbit reps per dimension, canonical map + sign.
        # Sign is computed by comparing chain-of-faces order (each chain element's L_B-face
        # is intrinsically unordered; orientation of a Sd-simplex uses sd_vertex_order, so the
        # sign of eps's pushforward on a Sd d-simplex = sign of the permutation that resorts
        # eps_sd_cell(chain) back into sd_vertex_order.)
        def sd_cell_sign_and_canon(dim, cell_fs, canon_map_lower=None):
            img = eps_sd_cell(cell_fs)
            if img == cell_fs:
                return cell_fs, 1, True  # fixed
            rep = min(cell_fs, img, key=lambda c: tuple(sorted(SdV_rank[f] for f in c)))
            return rep, None, (rep == cell_fs)

        canon_Sd = {d: {} for d in Sd_cells}
        sign_Sd = {d: {} for d in Sd_cells}
        Q_cells = {d: [] for d in Sd_cells}
        for d in sorted(Sd_cells):
            seen_d = set()
            for c in Sd_cells[d]:
                if c in seen_d:
                    continue
                img = eps_sd_cell(c)
                seen_d.add(c)
                seen_d.add(img)
                fixed = (img == c)
                rep = c if fixed else min(c, img, key=lambda cc: tuple(sorted(SdV_rank[f] for f in cc)))
                Q_cells[d].append(rep)
                if fixed:
                    canon_Sd[d][c] = rep
                    sign_Sd[d][c] = 1
                else:
                    other = img if rep == c else c
                    canon_Sd[d][rep] = rep
                    sign_Sd[d][rep] = 1
                    canon_Sd[d][other] = rep
                    # sign for the non-canonical element determined below via boundary compare
                    sign_Sd[d][other] = None

        n_fixed_by_dim = {d: sum(1 for c in Sd_cells[d] if eps_sd_cell(c) == c) for d in Sd_cells}
        log(f"  Sd(L_B) 各维不动胞数(严格 setwise fixed): "
            + ", ".join(f"{d}:{n_fixed_by_dim[d]}" for d in sorted(n_fixed_by_dim)))
        log(f"  商复形 Sd(L_B)/epsilon 胞数(按维): "
            + ", ".join(f"{d}:{len(Q_cells[d])}" for d in sorted(Q_cells)))

        # Determine sign_Sd[d][other] by orientation-permutation-parity: represent a Sd d-cell
        # as an ORDERED tuple sorted by sd_vertex_order (global rank), then eps maps each
        # element's underlying L_B-face to its eps-image face; the images, resorted into
        # sd_vertex_order, give a permutation of the original order whose parity is the sign.
        for d in Sd_cells:
            for c in Sd_cells[d]:
                if sign_Sd[d].get(c) is not None:
                    continue
                ordered = sorted(c, key=lambda f: SdV_rank[f])
                img_faces = [eps_face(f) for f in ordered]
                ranks = [SdV_rank[f] for f in img_faces]
                sign_Sd[d][c] = perm_sign_of_ranks(ranks)

        # sanity: canon_Sd/sign_Sd fully populated
        for d in Sd_cells:
            assert all(c in canon_Sd[d] for c in Sd_cells[d])
            assert all(c in sign_Sd[d] and sign_Sd[d][c] is not None for c in Sd_cells[d])

        Qidx = {d: make_index(Q_cells[d]) for d in Q_cells}

        def quotient_int_boundary(d, rep_cell):
            """Integer boundary of a quotient d-simplex `rep_cell` (a Sd d-chain,
            i.e. frozenset of d+1 L_B-faces), pushed to the quotient (d-1)-basis,
            using the STANDARD simplicial orientation (sort by sd_vertex_order,
            alternating sign by omitted position) on the ORIGINAL Sd cell, then
            each omitted-vertex-subset mapped to its canonical rep with sign."""
            ordered = sorted(rep_cell, key=lambda f: SdV_rank[f])
            out = {}
            for i in range(len(ordered)):
                sub = frozenset(ordered[:i] + ordered[i + 1:])
                coeff = (-1) ** i
                rc = canon_Sd[d - 1][sub]
                sc = sign_Sd[d - 1][sub]
                out[rc] = out.get(rc, 0) + coeff * sc
            return out

        Dq = {}
        for d in range(1, maxlen):
            M = Matrix.zeros(len(Q_cells[d - 1]), len(Q_cells[d]))
            for j, rep in enumerate(Q_cells[d]):
                for lower, c in quotient_int_boundary(d, rep).items():
                    M[Qidx[d - 1][lower], j] += c
            Dq[d] = M

        dd_checks = []
        for d in range(2, maxlen):
            dd_checks.append((d, (Dq[d - 1] * Dq[d]).is_zero_matrix))
        log(f"  闸 d(d(.))=0 逐级: " + ", ".join(f"d{d-1}d{d}={'PASS' if ok else 'FAIL'}" for d, ok in dd_checks))
        gate_dd_LBeps = all(ok for _, ok in dd_checks)

        if not gate_dd_LBeps:
            note_unjudged("LB_eps:dd", "商复形边界算子 d(d(.))!=0，构造有误，同调读数不可信")
        else:
            r1q, _ = snf_ranks_and_torsion(Dq[1])
            r2q, tors2q = snf_ranks_and_torsion(Dq[2])
            r3q, tors3q = snf_ranks_and_torsion(Dq[3]) if 3 in Dq else (0, [])
            H1free = len(Q_cells[1]) - r1q - r2q
            H2free = len(Q_cells[2]) - r2q - r3q
            log(f"  H1(Sd(L_B)/epsilon;Z) = Z^{H1free} \u2295 (挠 {tors2q if tors2q else '无'})"
                f"  [rank d1={r1q} rank d2={r2q}]")
            log(f"  H2(Sd(L_B)/epsilon;Z) = Z^{H2free} \u2295 (挠 {tors3q if tors3q else '无'})"
                f"  [rank d2={r2q} rank d3={r3q}]")
            reg = (2 in tors2q)
            log(f"  预注册: H1 含 Z/2  实测: {'MATCH' if reg else 'MISMATCH'}")


# =============================================================================
log("\n" + "#" * 78)
log("两臂不一致清单 (F2)")
log("#" * 78)
log(f"  共 {len(_MISMATCH)} 处: {_MISMATCH}" if _MISMATCH else "  无（手写位掩码消元与 galois 全部一致）")

log("\n" + "#" * 78)
log("未判条目清单")
log("#" * 78)
if _UNJUDGED:
    for tag, reason in _UNJUDGED:
        log(f"  [{tag}] {reason}")
else:
    log("  无")

with io.open(OUT_PATH, "w", encoding="utf-8") as fh:
    fh.write("\n".join(_LOG) + "\n")
log(f"\n结果已写入 {OUT_PATH}")
