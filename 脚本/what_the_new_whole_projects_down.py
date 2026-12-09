# -*- coding: utf-8 -*-
"""
what_the_new_whole_projects_down.py

算什么：K = W^3 刚性摆法的 T 面集复形（V=14, E=72, F=88, dim H2(F2)=29），构造直接
复用 `does_point_gluing_only_add_loops.py` / `why_the_rigid_shell_cannot_close_orbit_reading.py`
的 loc_B(b,x)[1:] 坐标口径（不重新转录坐标，通过 exec 抽取源码里的 loc_B/T 再重建
F0/E0/V0）。O = 新加顶点 (0,0,0) 之外的一个独立符号 'O'（不与 V0 中任何坐标冲突）。
P = V0 中全部坐标非零的 8 个体对角位（{±1}^3）。

三档扩张 L ⊇ K（O 到 P 的锥 / 到 K 在 P 上导出子复形 K[P] 的锥 / 到整个 K 的锥）：
  A: L = K ∪ {O} ∪ {8 条边 O-p : p∈P}                          （只加 0/1 维新胞）
  B: L = K ∪ (O * K[P])   K[P] = K 在 P 上的导出子复形（两端/三端都在 P 的边/面）
  C: L = O * K            （整个 K 的锥，可能到 3 维四面体）

每档报（F2 系数，k=0..4，本构造从不产生 4 维胞，k=4 行恒为 0，仍照报）：
  1. dim H_k(K), dim H_k(L), dim H_k(L,K)
  2. rank(delta_k): H_k(L,K) -> H_{k-1}(K)  （连接同态的秩，k=1..4）
  3. dim ker(delta_k)  （留在 L 里、不来自 K 的"新类"）
  4. 长正合列核对：dim H_k(L) =?= (dim H_k(K) - rank delta_{k+1}) + dim ker delta_k
  5. 仅 B 档：delta 的像在 H2(K)、H1(K) 里各张成多少维（= rank delta_3 / rank delta_2，
     此处复用第 2 项的读数）；再把 K[P] 的顶点次序换 3 种全序，比较 "W + F 的像空间"
     （column_space 的行最简形）是否随次序变。

预注册（先写在这里，再跑）：
  A: H1 增 7，H2 不变，rank(delta_k) 全 0（新胞只是 8 条挂在 O 上的悬边，K 是可缩的
     "8 片扇形" 的公共端点之外没有任何东西投回 K；ΔH1 = +7 因为 8 条边 + 1 个新点
     构成一个 8 叶菊花图，b1(菊花)=7，且它与 K 用一个公共黏合点相连不改变各自 b1）
  C: L 的（未约化）同调 H_0=1, H_k=0 (k>=1)（O*K 可缩），
     rank(delta_{k+1}) = dim H~_k(K)（K 的约化同调维数：H~_0 = dim H_0(K)-1，H~_k=dim H_k(K) k>=1）
  B: 不预注册，标为探索。

哪一格会 FAIL 写死：如果秩或锥构造有错，最先暴露的是 C 档 "L 的约化同调全 0" 与第 4
条长正合列核对在 C 档任一 k 不闭合。

秩用两条独立实现（手写位掩码消元 + galois GF(2)），凡本脚本报出的秩，两臂不一致即
在结果里显式标注 "!! 两臂不一致"，不静默取其一。

辖域：只算、只报读数。读数的解释、对框架文档的改动不在本脚本范围
内。某个读数"看起来有意义"只写进结果文件的"观察"一栏，不据此改算法或加推论。
"""
import io
import itertools
from collections import Counter

import numpy as np
import galois

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT_PATH = BASE + "/what_the_new_whole_projects_down_results.txt"
_LOG = []
_MISMATCH = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


GF2 = galois.GF(2)

# ---------------------------------------------------------------------------
# Base complex K: T face set on 14 positions, reproduced from loc_B (not retyped).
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
assert len(V0) == 14 and len(E0) == 72 and len(F0) == 88

O = "O"  # new vertex, distinct type from the coordinate tuples in V0 -- no collision possible
P = sorted(v for v in V0 if all(c != 0 for c in v))
assert len(P) == 8, f"P should have 8 body-diagonal positions, got {len(P)}"
E_P = [e for e in E0 if all(v in P for v in e)]
F_P = [f for f in F0 if all(v in P for v in f)]
log(f"P (8 体对角位) = {P}")
log(f"K[P] 导出子复形: |V|=8 |E|={len(E_P)} |F|={len(F_P)}")


# ---------------------------------------------------------------------------
# GF(2) rank -- two independent arms.
# ---------------------------------------------------------------------------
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
    """Apply the linear map given by `cols` (list of int columns) to the
    vector encoded by `vec_bits` (an int whose bit j selects column j)."""
    r = 0
    for j in range(ncols):
        if (vec_bits >> j) & 1:
            r ^= cols[j]
    return r


def reduce_mod_basis(basis_by_pivot, v):
    cur = v
    while cur:
        p = cur.bit_length() - 1
        if p in basis_by_pivot:
            cur ^= basis_by_pivot[p]
        else:
            break
    return cur


# ---------------------------------------------------------------------------
# Generic boundary map: k-cell = frozenset of k+1 vertices; its boundary
# faces are all size-k subsets (omit one vertex each).  0-cells are wrapped
# as frozenset({v}) so the same code handles every dimension uniformly.
# ---------------------------------------------------------------------------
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
    # ranks[k] = rank(d_k), ranks[0] treated as 0 (no d_0)
    b = {}
    top = max(ncells)
    for k in range(0, top + 1):
        rk = ranks.get(k, 0)
        rk1 = ranks.get(k + 1, 0)
        b[k] = ncells.get(k, 0) - rk - rk1
    for k in range(top + 1, 5):
        b[k] = 0
    return b


# ---------------------------------------------------------------------------
# K's own chain complex (dims 0,1,2; no 3-cells).
# ---------------------------------------------------------------------------
K_cells = {
    0: [frozenset({v}) for v in V0],
    1: [frozenset(e) for e in E0],
    2: [frozenset(f) for f in F0],
    3: [],
}
K_index = {k: make_index(K_cells[k]) for k in range(4)}
K_ncells = {k: len(K_cells[k]) for k in range(4)}

dK = {}
rK = {0: 0}
for k in (1, 2):
    dK[k] = boundary_cols(K_cells[k], K_index[k - 1], k)
    rK[k], _ = dual_rank(dK[k], K_ncells[k - 1], tag=f"K:d{k}")
dK[3] = []
rK[3] = 0
rK[4] = 0

betti_K = betti_from_ranks(K_ncells, rK)
log("=" * 78)
log("复现闸：单份 T 面集复形 K")
log("=" * 78)
log(f"  V={K_ncells[0]} E={K_ncells[1]} F={K_ncells[2]}  rank(d1)={rK[1]} rank(d2)={rK[2]}")
log(f"  betti_K = {betti_K}  (期望 b2=29)")
gate_pass = betti_K[2] == 29
log(f"  复现闸 b2==29 : {'PASS' if gate_pass else 'FAIL'}")
if not gate_pass:
    log("  复现闸未过，按指令要求停下报告，不继续往下算三档扩张。")
    with io.open(OUT_PATH, "w", encoding="utf-8") as fh:
        fh.write("\n".join(_LOG) + "\n")
    raise SystemExit(0)


# ---------------------------------------------------------------------------
# Build a tier's new cells: cone O * (base_vertices, base_edges, base_faces).
# ---------------------------------------------------------------------------
def build_new_cells(base_vertices, base_edges, base_faces):
    new0 = [frozenset({O})]
    new1 = [frozenset({O, p}) for p in base_vertices]
    new2 = [frozenset({O}) | e for e in base_edges]
    new3 = [frozenset({O}) | f for f in base_faces]
    return {0: new0, 1: new1, 2: new2, 3: new3}


def full_analysis(tier_name, new_cells, dK, rK, K_ncells, K_index, K_cells, betti_K, report_les=True):
    L_cells = {k: K_cells[k] + new_cells[k] for k in range(4)}
    nOld = {k: K_ncells[k] for k in range(4)}
    nNew = {k: len(new_cells[k]) for k in range(4)}
    L_index = {k: make_index(L_cells[k]) for k in range(4)}
    L_ncells = {k: len(L_cells[k]) for k in range(4)}

    # L's own boundary maps (dims 1..3; dim4 trivially empty).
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

    # sanity: old-cell columns of dL must have zero "new" component (K is a subcomplex)
    for k in (1, 2, 3):
        if not dL.get(k):
            continue
        for j in range(nOld[k]):
            m = dL[k][j]
            newpart = m >> nOld[k - 1]
            if newpart:
                log(f"  !! 子复形完整性坏了 [{tier_name}] k={k} old-col j={j} 泄漏进 new 行")

    # split new-cell columns into (old part -> B_k, new part -> N_k)
    Bmat = {}   # new_k -> old_{k-1}  (int columns, bit space = K_index[k-1])
    Nmat = {}   # new_k -> new_{k-1}  (int columns, bit space = new index at k-1)
    for k in (1, 2, 3):
        Bcols, Ncols = [], []
        if nNew[k] == 0:
            Bmat[k] = []
            Nmat[k] = []
            continue
        for c in new_cells[k]:
            full = 0
            for sub in itertools.combinations(c, k):
                full ^= (1 << L_index[k - 1][frozenset(sub)])
            old_part = full & ((1 << nOld[k - 1]) - 1)
            new_part = full >> nOld[k - 1]
            Bcols.append(old_part)
            Ncols.append(new_part)
        Bmat[k] = Bcols
        Nmat[k] = Ncols
    Nmat[0] = []
    Bmat[0] = []
    Nmat[4] = []
    Bmat[4] = []

    rN = {0: 0}
    for k in (1, 2, 3):
        rN[k], _ = dual_rank(Nmat[k], nNew[k - 1], tag=f"{tier_name}:N{k}")
    rN[4] = 0

    dimHrel = {}
    for k in range(0, 5):
        nk = nNew.get(k, 0)
        dimHrel[k] = nk - rN.get(k, 0) - rN.get(k + 1, 0)

    # delta_k : H_k(L,K) -> H_{k-1}(K),  k = 1..4
    rank_delta = {0: 0}
    ker_delta_dim = {}
    delta_image_reps = {}   # k -> (F_cols, W_cols, nrows) for later use (tier B, item5)
    for k in (1, 2, 3, 4):
        nk = nNew.get(k, 0)
        if nk == 0:
            rank_delta[k] = 0
            delta_image_reps[k] = ([], dK.get(k, []), K_ncells.get(k - 1, 0))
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
        # sanity: each F_col must be a cycle in K at level k-1 (d_{k-1}^K applied = 0)
        d_km1 = dK.get(k - 1, [])
        if k - 1 >= 1 and d_km1:
            for y in F_cols:
                # apply d_{k-1}^K to y (y indexes K_cells[k-1])
                chk = apply_map(d_km1, y, K_ncells[k - 1])
                if chk != 0:
                    log(f"  !! [{tier_name}] delta_{k} 像不是 K 的 {k-1} 维闭链，检查构造")
        combined = Wk_cols + F_cols
        r_comb, _ = dual_rank(combined, nrows_km1_K, tag=f"{tier_name}:comb{k}")
        r_W, _ = dual_rank(Wk_cols, nrows_km1_K, tag=f"{tier_name}:W{k}")
        rank_delta[k] = r_comb - r_W
        ker_delta_dim[k] = dimHrel[k] - rank_delta[k]
        delta_image_reps[k] = (F_cols, Wk_cols, nrows_km1_K)

    ker_delta_dim[0] = dimHrel[0] - rank_delta[0]

    return dict(
        L_cells=L_cells, L_ncells=L_ncells, nOld=nOld, nNew=nNew,
        betti_L=betti_L, dimHrel=dimHrel, rank_delta=rank_delta,
        ker_delta_dim=ker_delta_dim, delta_image_reps=delta_image_reps,
        rN=rN, rL=rL,
    )


def print_tier_table(tier_name, res, betti_K):
    log("\n" + "=" * 78)
    log(f"档 {tier_name}")
    log("=" * 78)
    log(f"  新胞数: dim0={res['nNew'][0]} dim1={res['nNew'][1]} dim2={res['nNew'][2]} dim3={res['nNew'][3]}")
    log(f"  L 总胞数: dim0={res['L_ncells'][0]} dim1={res['L_ncells'][1]} dim2={res['L_ncells'][2]} dim3={res['L_ncells'][3]}")
    log(f"  {'k':>2s} {'dimHk(K)':>9s} {'dimHk(L)':>9s} {'dimHk(L,K)':>11s} {'rank d_k':>9s} {'dim ker d_k':>12s} {'LES(k) 闭合':>11s}")
    for k in range(0, 5):
        hk_K = betti_K.get(k, 0)
        hk_L = res['betti_L'].get(k, 0)
        hrel = res['dimHrel'].get(k, 0)
        rdk = res['rank_delta'].get(k, 0)
        kerdk = res['ker_delta_dim'].get(k, 0)
        rdk1 = res['rank_delta'].get(k + 1, 0)
        rhs = (hk_K - rdk1) + kerdk
        ok = (hk_L == rhs)
        log(f"  {k:>2d} {hk_K:>9d} {hk_L:>9d} {hrel:>11d} {rdk:>9d} {kerdk:>12d} "
            f"{('PASS(' + str(hk_L) + '==' + str(rhs) + ')') if ok else ('FAIL(' + str(hk_L) + '!=' + str(rhs) + ')'):>11s}")


# ---------------------------------------------------------------------------
# Tier A: L = K u {O} u 8 edges O-p, p in P.  Only 0/1-dim new cells.
# ---------------------------------------------------------------------------
new_A = build_new_cells(P, [], [])
res_A = full_analysis("A", new_A, dK, rK, K_ncells, K_index, K_cells, betti_K)
print_tier_table("A", res_A, betti_K)

reg_A = dict(dH1=7, dH2=0)
dH1_A = res_A['betti_L'][1] - betti_K[1]
dH2_A = res_A['betti_L'][2] - betti_K[2]
log(f"\n  预注册(A): ΔH1={reg_A['dH1']} ΔH2={reg_A['dH2']}  实测: ΔH1={dH1_A} ΔH2={dH2_A}"
    f"  {'MATCH' if (dH1_A, dH2_A) == (reg_A['dH1'], reg_A['dH2']) else 'MISMATCH'}")
log(f"  A 档 rank(delta_k) 全为 0 的预注册: {[res_A['rank_delta'][k] for k in (1,2,3,4)]}"
    f"  {'MATCH' if all(res_A['rank_delta'][k] == 0 for k in (1,2,3,4)) else 'MISMATCH'}")

# ---------------------------------------------------------------------------
# Tier C: L = O * K, the full cone.  Predicted: L contractible.
# ---------------------------------------------------------------------------
new_C = build_new_cells(V0, E0, F0)
res_C = full_analysis("C", new_C, dK, rK, K_ncells, K_index, K_cells, betti_K)
print_tier_table("C", res_C, betti_K)

betti_L_C = res_C['betti_L']
contractible = (betti_L_C[0] == 1 and all(betti_L_C[k] == 0 for k in (1, 2, 3, 4)))
log(f"\n  预注册(C): L 的（未约化）同调 H0=1, Hk=0(k>=1)  实测: {betti_L_C}"
    f"  {'MATCH' if contractible else 'MISMATCH'}")
# reduced homology of K: H~_0 = b0(K)-1, H~_k = b_k(K) for k>=1
red_K = {0: betti_K[0] - 1, 1: betti_K[1], 2: betti_K[2], 3: betti_K[3], 4: betti_K[4]}
reg_rank_delta_C = {k: red_K.get(k - 1, 0) for k in (1, 2, 3, 4)}
match_rank_C = all(res_C['rank_delta'][k] == reg_rank_delta_C[k] for k in (1, 2, 3, 4))
log(f"  预注册(C): rank(delta_k) = dim H~_(k-1)(K) : {reg_rank_delta_C}"
    f"  实测: {{k: res_C['rank_delta'][k] for k in (1,2,3,4)}}" if False else
    f"  预注册(C): rank(delta_k)=H~_(k-1)(K)={reg_rank_delta_C}  实测={ {k: res_C['rank_delta'][k] for k in (1,2,3,4)} }"
    f"  {'MATCH' if match_rank_C else 'MISMATCH'}")

# ---------------------------------------------------------------------------
# Tier B: L = K u (O * K[P]).  Exploratory, no pre-registration.
# ---------------------------------------------------------------------------
new_B = build_new_cells(P, E_P, F_P)
res_B = full_analysis("B", new_B, dK, rK, K_ncells, K_index, K_cells, betti_K)
print_tier_table("B", res_B, betti_K)
log("\n  B 档不预注册，上表即探索性实测读数。")

# ---------------------------------------------------------------------------
# Item 5 (tier B only): dims of image(delta) in H2(K), H1(K); order-invariance
# of the image space under 3 different total orders of P used to build K[P]'s
# cone edges (the vertex order that lists O-p edges and, transitively, the
# column order fed into every downstream matrix).
# ---------------------------------------------------------------------------
log("\n" + "=" * 78)
log("B 档 item5：delta 的像 与 K[P] 顶点次序无关性")
log("=" * 78)
dim_img_H2 = res_B['rank_delta'][3]   # delta_3 : H_3(L,K) -> H_2(K)
dim_img_H1 = res_B['rank_delta'][2]   # delta_2 : H_2(L,K) -> H_1(K)
log(f"  dim(image(delta_3) in H2(K)) = rank(delta_3) = {dim_img_H2}  (H2(K) 维数 = {betti_K[2]})")
log(f"  dim(image(delta_2) in H1(K)) = rank(delta_2) = {dim_img_H1}  (H1(K) 维数 = {betti_K[1]})")

orders = {
    "order1_sorted": sorted(P),
    "order2_reversed": sorted(P, reverse=True),
    "order3_rotated": sorted(P)[3:] + sorted(P)[:3],
}
canon_spaces = {}  # name -> (k=2 combined space matrix, k=3 combined space matrix)
for oname, porder in orders.items():
    assert set(porder) == set(P) and len(porder) == 8
    new_B_o = build_new_cells(porder, E_P, F_P)
    res_B_o = full_analysis(f"B[{oname}]", new_B_o, dK, rK, K_ncells, K_index, K_cells, betti_K)
    spaces = {}
    for k in (2, 3):
        F_cols, W_cols, nrows = res_B_o['delta_image_reps'][k]
        combined_cols = W_cols + F_cols
        M = cols_to_matrix(combined_cols, nrows)
        spaces[k] = M.column_space() if combined_cols else GF2(np.zeros((0, nrows), dtype=np.uint8))
    canon_spaces[oname] = spaces
    log(f"  {oname}: P 序 = {porder}")
    log(f"    rank(delta_2)={res_B_o['rank_delta'][2]}  rank(delta_3)={res_B_o['rank_delta'][3]}")

names = list(orders.keys())
for k in (2, 3):
    base = canon_spaces[names[0]][k]
    same_all = True
    for nm in names[1:]:
        other = canon_spaces[nm][k]
        eq = (base.shape == other.shape) and bool((base == other).all())
        if not eq:
            same_all = False
        log(f"  k={k}: column_space({names[0]}) == column_space({nm}) : {eq}")
    log(f"  k={k}: 三种次序像空间(含 W)一致 : {'相同' if same_all else '不同'}")

log("\n" + "=" * 78)
log("两臂不一致清单")
log("=" * 78)
log(f"  共 {len(_MISMATCH)} 处: {_MISMATCH}" if _MISMATCH else "  无（手写位掩码消元与 galois 全部一致）")

with io.open(OUT_PATH, "w", encoding="utf-8") as fh:
    fh.write("\n".join(_LOG) + "\n")
log(f"\n结果已写入 {OUT_PATH}")
