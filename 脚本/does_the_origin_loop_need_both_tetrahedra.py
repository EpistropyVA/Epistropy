# -*- coding: utf-8 -*-
"""
does_the_origin_loop_need_both_tetrahedra.py

算什么：两件精确算术的机械活，围绕 B 档 L_B = K u (O * K[P]) 展开
（K, P, T+, T- 的定义与坐标 verbatim 复用 what_the_new_whole_projects_down.py /
why_the_rigid_shell_cannot_close_orbit_reading.py，不重新转录）。

件 1 · 只锥一个四面体，与单份拷贝对照
  1a: L = K u (O * K[T+])，T+ = {(1,1,1),(1,-1,-1),(-1,1,-1),(-1,-1,1)}（8 体对角位
      中 “坐标乘积 = +1” 的 4 个点，与题面给出的 t1..t4 坐标核对一致）。
  1b: K1 = 单份拷贝的 14 面复形（7 个标号点 1..7，坐标取自
      cone_over_dual_fano_torus.py 的 E 字典，7 条 FANO 线 + 7 条乘法孪生三角形，
      即 K7 环面）。T_odd = {1,2,4,7}（坐标 popcount 奇），T_36 = {3,5,6}
      （K7 剩余 3 点）。L1 = K1 u (O*K1[T_odd]) u (O*K1[T_36])（两个锥共享顶点 O，
      两个导出子复形的胞集不相交，直接并）。
  1c: L1' = K1 u (O*K1[T_odd])（只锥一类）。
  每档报 dim H1(F2), dim H2(F2)（K 与 L 两侧）、连接映射秩 rank(delta_k)
  （k=1..4，同 what_the_new_whole_projects_down.py 的表格式）；1b 额外报
  K1[T_odd]、K1[T_36] 各自的独立 Betti（不加 O，就地算）。

件 2 · ε 在 B 档那个圈上的 Z 作用
  ε：位置坐标 x -> -x，O 固定。
  step1：核 ε 是否把 L_B（= K u O*K[P]，P = 全部 8 体对角位）的每个单形送到
         L_B 的一个单形（单纯自同构判据）。
  step2：Z 系数（有序单形，全局顶点序 = V0 排序表 + [O] 在最后，标准交错边界，
         这一约定下 d(d(.))=0 对任意抽象复形自动成立，作为闸打出来），Smith
         标准形算 H1(K;Z)、H1(L_B;Z)、H2(L_B;Z)，报自由秩与挠系数。
  step3：取 H1(L_B;Z) 自由部分一个代表闭链 gamma（有理核空间基向量，投影掉
         im(d2) 分量取原; 在预注册"无挠"下这就是 Z 生成元的一个有理倍数代表），
         解线性方程 ε(gamma) - c*gamma = d2 * mu，报 c。
  证伪臂：ε -> 恒等，核验同一套流程给出 c=+1；再试一个"保 T+/T- 不交换"的
         候选自同构（若存在），报其 c。

辖域：只算、只报读数。读数的解释、对框架文档的改动不在本脚本
范围内。某个读数"看起来有意义"只写进结果文件的"观察"一栏，不据此改算法或加
推论。

秩（F2）用两条独立实现（手写位掩码消元 + galois GF(2)），凡本脚本报出的 F2 秩，
两臂不一致即在结果里显式标注 "!! 两臂不一致"，不静默取其一。
Z 系数用 sympy 的 Smith 标准形（domain=ZZ），rank 交叉核对用 sympy 的 .rank()。
"""
import io
import itertools
from collections import Counter
from fractions import Fraction

import numpy as np
import galois
from sympy import Matrix, ZZ
from sympy.matrices.normalforms import smith_normal_form

BASE = "D:/AI thoery/有趣的拓扑和几何的互洽"
BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT_PATH = BASE + "/does_the_origin_loop_need_both_tetrahedra_results.txt"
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
# Section 0: F2 rank utilities (two independent arms), verbatim in spirit from
# what_the_new_whole_projects_down.py.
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
# Section 1: generic simplicial-complex chain-complex tools (F2), verbatim in
# spirit from what_the_new_whole_projects_down.py's full_analysis machinery.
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


def chain_complex(cells_by_dim, top_dim, tag=""):
    """Build F2 boundary columns + ranks + Betti for an abstract complex given
    as {0: [frozenset({v})...], 1: [frozenset(edge)...], 2: [...], 3: [...]}."""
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


def induced_subcomplex(vsub, E_all, F_all):
    vsub = set(vsub)
    E_s = [e for e in E_all if all(v in vsub for v in e)]
    F_s = [f for f in F_all if all(v in vsub for v in f)]
    return E_s, F_s


def build_new_cells(base_vertex_groups):
    """base_vertex_groups: list of (vertices, edges, faces) tuples, each the
    data of one induced subcomplex to be coned over a SHARED apex O. Groups'
    cell sets must be pairwise disjoint (true whenever the vertex groups are
    disjoint, since edges/faces are entirely within one group's vertex set)."""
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
    """Cone-over-subcomplex analysis: L = K u new_cells (apex O). Returns Betti(L),
    rank(delta_k) k=1..4, dim ker(delta_k), and an LES-closure check per k."""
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

    for k in (1, 2, 3):
        if not dL.get(k):
            continue
        for j in range(nOld[k]):
            m = dL[k][j]
            newpart = m >> nOld[k - 1]
            if newpart:
                log(f"  !! 子复形完整性坏了 [{tier_name}] k={k} old-col j={j} 泄漏进 new 行")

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
        d_km1 = dK.get(k - 1, [])
        if k - 1 >= 1 and d_km1:
            for y in F_cols:
                chk = apply_map(d_km1, y, K_ncells[k - 1])
                if chk != 0:
                    log(f"  !! [{tier_name}] delta_{k} 像不是 K 的 {k-1} 维闭链")
        combined = Wk_cols + F_cols
        r_comb, _ = dual_rank(combined, nrows_km1_K, tag=f"{tier_name}:comb{k}")
        r_W, _ = dual_rank(Wk_cols, nrows_km1_K, tag=f"{tier_name}:W{k}")
        rank_delta[k] = r_comb - r_W
        ker_delta_dim[k] = dimHrel[k] - rank_delta[k]
    ker_delta_dim[0] = dimHrel[0] - rank_delta[0]

    return dict(L_ncells=L_ncells, nNew=nNew, betti_L=betti_L, dimHrel=dimHrel,
                rank_delta=rank_delta, ker_delta_dim=ker_delta_dim)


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


# =============================================================================
# Section 2: reconstruct K = W^3 rigid-layout T-face-set complex (verbatim
# extraction path from what_the_new_whole_projects_down.py).
# =============================================================================
src = io.open(BASE + "/why_the_rigid_shell_cannot_close_orbit_reading.py", encoding="utf-8").read()
MARK = "print(" + chr(34) + chr(92) + "n[G1]"
ns = {"itertools": itertools, "Counter": Counter}
exec(compile(src[src.index("def f8mul("):src.index(MARK)], "loc_src", "exec"), ns)
loc_B, T = ns["loc_B"], ns["T"]

fc = Counter()
for b in range(8):
    for L in T:
        fc[frozenset(loc_B(b, x)[1:] for x in L)] += 1
F0 = sorted(fc, key=lambda f: sorted(f))
E0 = sorted({frozenset(p) for f in F0 for p in itertools.combinations(sorted(f), 2)}, key=sorted)
V0 = sorted({v for f in F0 for v in f})
assert len(V0) == 14 and len(E0) == 72 and len(F0) == 88

O = "O"
P = sorted(v for v in V0 if all(c != 0 for c in v))
assert len(P) == 8

K_cells = {0: [frozenset({v}) for v in V0], 1: [frozenset(e) for e in E0],
           2: [frozenset(f) for f in F0], 3: []}
K_index = {k: make_index(K_cells[k]) for k in range(4)}
K_ncells = {k: len(K_cells[k]) for k in range(4)}
dK, rK = {}, {0: 0}
for k in (1, 2):
    dK[k] = boundary_cols(K_cells[k], K_index[k - 1], k)
    rK[k], _ = dual_rank(dK[k], K_ncells[k - 1], tag=f"K:d{k}")
dK[3] = []
rK[3] = rK[4] = 0
betti_K = betti_from_ranks(K_ncells, rK)

log("=" * 78)
log("复现闸 1：单份 T 面集复形 K（W^3 刚性摆法）")
log("=" * 78)
log(f"  V={K_ncells[0]} E={K_ncells[1]} F={K_ncells[2]}  rank(d1)={rK[1]} rank(d2)={rK[2]}")
log(f"  betti_K = {betti_K}  (期望 b2=29)")
gate1 = betti_K[2] == 29
log(f"  复现闸 b2(K)==29 : {'PASS' if gate1 else 'FAIL'}")

# reproduce L_B = K u (O * K[P]) and its F2 Betti, as the B-tier gate.
E_P, F_P = induced_subcomplex(P, E0, F0)
new_B = build_new_cells([(P, E_P, F_P)])
res_B = full_analysis("B(gate)", K_cells, K_index, K_ncells, dK, rK, new_B)
gate2 = (res_B['betti_L'][1] == 1 and res_B['betti_L'][2] == 27)
log(f"  L_B = K u O*K[P]: dim H1(F2)={res_B['betti_L'][1]} dim H2(F2)={res_B['betti_L'][2]}"
    f"  (期望 1, 27)  复现闸: {'PASS' if gate2 else 'FAIL'}")

if not (gate1 and gate2):
    log("\n  复现闸未过，按指令要求停下报告，不继续往下算。")
    with io.open(OUT_PATH, "w", encoding="utf-8") as fh:
        fh.write("\n".join(_LOG) + "\n")
    raise SystemExit(0)


# =============================================================================
# Item 1a: L = K u (O * K[T+]), T+ = 8 体对角位中坐标乘积 = +1 的 4 个点.
# =============================================================================
def prod3(v):
    return v[0] * v[1] * v[2]


T_plus = sorted(v for v in P if prod3(v) == 1)
T_minus = sorted(v for v in P if prod3(v) == -1)
expect_plus = {(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)}
log("\n" + "=" * 78)
log("件 1a：L = K u (O * K[T+])")
log("=" * 78)
log(f"  T+ (坐标乘积=+1) = {T_plus}  与题面 t1..t4 核对: {set(T_plus) == expect_plus}")
log(f"  T- (坐标乘积=-1) = {T_minus}")

E_Tp, F_Tp = induced_subcomplex(T_plus, E0, F0)
log(f"  K[T+] 导出子复形: |V|=4 |E|={len(E_Tp)} |F|={len(F_Tp)}")
new_1a = build_new_cells([(T_plus, E_Tp, F_Tp)])
res_1a = full_analysis("1a", K_cells, K_index, K_ncells, dK, rK, new_1a)
print_tier_table("1a", res_1a, betti_K)

reg_1a = dict(dH1=0, H2=28)
dH1_1a = res_1a['betti_L'][1] - betti_K[1]
H2_1a = res_1a['betti_L'][2]
log(f"\n  预注册(1a): 新 H1=0 (dH1={reg_1a['dH1']}), H2: 29->{reg_1a['H2']}"
    f"  实测: dH1={dH1_1a} H2={H2_1a}"
    f"  {'MATCH' if (dH1_1a, H2_1a) == (reg_1a['dH1'], reg_1a['H2']) else 'MISMATCH'}")


# =============================================================================
# Item 1b/1c: single-copy K7 torus K1 (verbatim base data from
# cone_over_dual_fano_torus.py), T_odd = {1,2,4,7}, T_36 = {3,5,6}.
# =============================================================================
E7 = {1: (1, 0, 0), 2: (0, 1, 0), 3: (1, 1, 0), 4: (0, 0, 1),
      5: (1, 0, 1), 6: (0, 1, 1), 7: (1, 1, 1)}
verts7 = list(range(1, 8))


def xor3(a, b):
    return tuple(x ^ y for x, y in zip(a, b))


fano_lines = []
for i, j, k in itertools.combinations(verts7, 3):
    if xor3(xor3(E7[i], E7[j]), E7[k]) == (0, 0, 0):
        fano_lines.append(tuple(sorted((i, j, k))))
assert len(fano_lines) == 7, "base Fano-line recompute mismatch"
second_set = ((1, 2, 4), (1, 3, 6), (1, 5, 7), (2, 3, 7), (2, 5, 6), (3, 4, 5), (4, 6, 7))
faces14 = [frozenset(f) for f in fano_lines] + [frozenset(f) for f in second_set]
V1 = list(verts7)
E1 = sorted({frozenset(p) for p in itertools.combinations(V1, 2)}, key=sorted)
F1 = sorted(faces14, key=sorted)
assert len(V1) == 7 and len(E1) == 21 and len(F1) == 14

K1_cells = {0: [frozenset({v}) for v in V1], 1: [frozenset(e) for e in E1],
            2: F1, 3: []}
K1_index = {k: make_index(K1_cells[k]) for k in range(4)}
K1_ncells = {k: len(K1_cells[k]) for k in range(4)}
dK1, rK1 = {}, {0: 0}
for k in (1, 2):
    dK1[k] = boundary_cols(K1_cells[k], K1_index[k - 1], k)
    rK1[k], _ = dual_rank(dK1[k], K1_ncells[k - 1], tag=f"K1:d{k}")
dK1[3] = []
rK1[3] = rK1[4] = 0
betti_K1 = betti_from_ranks(K1_ncells, rK1)

log("\n" + "=" * 78)
log("件 1b/1c：单份拷贝 K1（K7 环面：7 FANO 线 + 7 乘法孪生三角形）")
log("=" * 78)
log(f"  V={K1_ncells[0]} E={K1_ncells[1]} F={K1_ncells[2]}  betti_K1={betti_K1}")

T_odd = [1, 2, 4, 7]
T_36 = [3, 5, 6]
E_odd, F_odd = induced_subcomplex(T_odd, E1, F1)
E_36, F_36 = induced_subcomplex(T_36, E1, F1)
log(f"  K1[T_odd={T_odd}] 导出子复形: |V|=4 |E|={len(E_odd)} |F|={len(F_odd)}  面={sorted(F_odd, key=sorted)}")
log(f"  K1[T_36={T_36}]   导出子复形: |V|=3 |E|={len(E_36)} |F|={len(F_36)}  面={sorted(F_36, key=sorted)}")

# standalone Betti of each induced subcomplex (own chain complex, no O).
cc_odd = chain_complex({0: [frozenset({v}) for v in T_odd], 1: [frozenset(e) for e in E_odd],
                         2: [frozenset(f) for f in F_odd]}, top_dim=2, tag="K1[T_odd]")
cc_36 = chain_complex({0: [frozenset({v}) for v in T_36], 1: [frozenset(e) for e in E_36],
                        2: [frozenset(f) for f in F_36]}, top_dim=2, tag="K1[T_36]")
log(f"  K1[T_odd] 独立 Betti (F2) = {cc_odd['betti']}")
log(f"  K1[T_36]  独立 Betti (F2) = {cc_36['betti']}")

new_1b = build_new_cells([(T_odd, E_odd, F_odd), (T_36, E_36, F_36)])
res_1b = full_analysis("1b", K1_cells, K1_index, K1_ncells, dK1, rK1, new_1b)
print_tier_table("1b", res_1b, betti_K1)
log("\n  1b 不预注册，上表即探索性实测读数。")

new_1c = build_new_cells([(T_odd, E_odd, F_odd)])
res_1c = full_analysis("1c", K1_cells, K1_index, K1_ncells, dK1, rK1, new_1c)
print_tier_table("1c", res_1c, betti_K1)
reg_1c = dict(dH1=0)
dH1_1c = res_1c['betti_L'][1] - betti_K1[1]
log(f"\n  预注册(1c): 新 H1=0 (dH1={reg_1c['dH1']})  实测: dH1={dH1_1c}"
    f"  {'MATCH' if dH1_1c == reg_1c['dH1'] else 'MISMATCH'}")


# =============================================================================
# Item 2: epsilon action on H1(L_B; Z).
# =============================================================================
log("\n" + "=" * 78)
log("件 2：epsilon (x -> -x, O 固定) 在 H1(L_B;Z) 上的作用")
log("=" * 78)

# explicit L_B cell lists (K u O*K[P]), same P/E_P/F_P as the gate above.
V_LB = list(V0) + [O]
E_LB = list(E0) + [frozenset({O, p}) for p in P]
F_LB = list(F0) + [frozenset({O}) | e for e in E_P]
T_LB = [frozenset({O}) | f for f in F_P]
log(f"  L_B 胞数: V={len(V_LB)} E={len(E_LB)} F={len(F_LB)} T(3-cell)={len(T_LB)}")

Vidx = {v: i for i, v in enumerate(V_LB)}  # global vertex order, defines all orientations


def eps_vertex(v):
    return O if v == O else tuple(-c for c in v)


# step 1: is epsilon a simplicial automorphism of L_B?
def is_automorphism(vertex_map, cellsets_by_dim):
    ok = True
    bad = []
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
    note_unjudged("item2", "epsilon 不是 L_B 的单纯自同构，后续 step2/3 不可判")
else:
    # step 2: integer boundary maps with the global increasing-vertex-order
    # orientation convention (this convention makes d(d(.))=0 automatic; the
    # dd=0 check below is a sanity gate, not expected to fail).
    def oriented(cell):
        return sorted(cell, key=lambda v: Vidx[v])

    Eidx = {frozenset(e): i for i, e in enumerate(E_LB)}
    Fidx = {frozenset(f): i for i, f in enumerate(F_LB)}
    Tidx = {frozenset(t): i for i, t in enumerate(T_LB)}

    def d1_col(e):
        a, b = oriented(e)
        col = [0] * len(V_LB)
        col[Vidx[b]] += 1
        col[Vidx[a]] -= 1
        return col

    def d2_col(f):
        a, b, c = oriented(f)
        col = [0] * len(E_LB)
        col[Eidx[frozenset((b, c))]] += 1
        col[Eidx[frozenset((a, c))]] -= 1
        col[Eidx[frozenset((a, b))]] += 1
        return col

    def d3_col(t):
        a, b, c, d = oriented(t)
        col = [0] * len(F_LB)
        col[Fidx[frozenset((b, c, d))]] += 1
        col[Fidx[frozenset((a, c, d))]] -= 1
        col[Fidx[frozenset((a, b, d))]] += 1
        col[Fidx[frozenset((a, b, c))]] -= 1
        return col

    D1_LB = Matrix([[d1_col(e)[i] for e in E_LB] for i in range(len(V_LB))])
    D2_LB = Matrix([[d2_col(f)[i] for f in F_LB] for i in range(len(E_LB))])
    D3_LB = Matrix([[d3_col(t)[i] for t in T_LB] for i in range(len(F_LB))])
    # K's own d1,d2 are the old-column, old-row submatrices of L_B's (same
    # vertex order restricted to V0, same orientation convention).
    D1_K = D1_LB[:len(V0), :len(E0)]
    D2_K = D2_LB[:len(E0), :len(F0)]

    dd_K = D1_K * D2_K
    dd_LB_12 = D1_LB * D2_LB
    dd_LB_23 = D2_LB * D3_LB
    gate_dd = (dd_K.is_zero_matrix and dd_LB_12.is_zero_matrix and dd_LB_23.is_zero_matrix)
    log(f"  step2 闸: d1(K)d2(K)=0 {dd_K.is_zero_matrix}, d1(LB)d2(LB)=0 {dd_LB_12.is_zero_matrix},"
        f" d2(LB)d3(LB)=0 {dd_LB_23.is_zero_matrix}  总闸: {'PASS' if gate_dd else 'FAIL'}")

    def snf_ranks_and_torsion(M, tag):
        r = M.rank()
        D = smith_normal_form(M, domain=ZZ)
        diag = [D[i, i] for i in range(min(D.shape))]
        nz = [abs(x) for x in diag if x != 0]
        assert len(nz) == r, f"[{tag}] SNF 非零对角数 {len(nz)} != rank {r}"
        torsion = [x for x in nz if x != 1]
        return r, torsion

    r1_K, _ = snf_ranks_and_torsion(D1_K, "d1(K)")
    r2_K, tors2_K = snf_ranks_and_torsion(D2_K, "d2(K)")
    r1_LB, _ = snf_ranks_and_torsion(D1_LB, "d1(LB)")
    r2_LB, tors2_LB = snf_ranks_and_torsion(D2_LB, "d2(LB)")
    r3_LB, tors3_LB = snf_ranks_and_torsion(D3_LB, "d3(LB)")

    H1_K_free = len(E0) - r1_K - r2_K
    H1_K_tors = tors2_K
    H1_LB_free = len(E_LB) - r1_LB - r2_LB
    H1_LB_tors = tors2_LB
    H2_LB_free = len(F_LB) - r2_LB - r3_LB
    H2_LB_tors = tors3_LB

    log(f"  H1(K;Z)  = Z^{H1_K_free} \u2295 (挠 {H1_K_tors if H1_K_tors else '无'})"
        f"   [rank d1={r1_K} rank d2={r2_K}]")
    log(f"  H1(L_B;Z) = Z^{H1_LB_free} \u2295 (挠 {H1_LB_tors if H1_LB_tors else '无'})"
        f"   [rank d1={r1_LB} rank d2={r2_LB}]")
    log(f"  H2(L_B;Z) = Z^{H2_LB_free} \u2295 (挠 {H2_LB_tors if H2_LB_tors else '无'})"
        f"   [rank d2={r2_LB} rank d3={r3_LB}]")

    reg2 = dict(H1_K=(0, []), H1_LB=(1, []))
    m1 = (H1_K_free, H1_K_tors) == reg2['H1_K']
    m2 = (H1_LB_free, H1_LB_tors) == reg2['H1_LB']
    log(f"  预注册: H1(K;Z)=0 实测={'MATCH' if m1 else 'MISMATCH'};"
        f" H1(L_B;Z)=Z 实测={'MATCH' if m2 else 'MISMATCH'}")

    # step 3: explicit generator gamma of H1(L_B;Z)'s free part (rational
    # kernel vector of D1_LB, not in the Q-column-space of D2_LB), then solve
    # eps(gamma) - c*gamma = D2_LB * mu  for c.
    def rational_nullspace(M):
        return M.nullspace()  # list of sympy column vectors over QQ

    ker1 = rational_nullspace(D1_LB)
    log(f"  ker(d1_LB) 有理维数 = {len(ker1)}  (预期 = |E_LB| - rank d1_LB = {len(E_LB) - r1_LB})")

    col_d2 = D2_LB
    gamma = None
    for v in ker1:
        aug = col_d2.row_join(v)
        if aug.rank() > col_d2.rank():
            gamma = v
            break
    if gamma is None and H1_LB_free > 0:
        note_unjudged("item2.step3", "在 ker(d1_LB) 的给定基里没找到不落在 im(d2_LB) 里的向量"
                       "（基选取问题，需要换基搜索，本轮未及）")
    elif H1_LB_free == 0:
        note_unjudged("item2.step3", "H1(L_B;Z) 自由秩为 0，没有自由部分生成元可取")
    else:
        # clear denominators to get a primitive-ish integer representative.
        denom_lcm = 1
        for x in gamma:
            if x != 0:
                fr = Fraction(x.p, x.q) if hasattr(x, 'p') else Fraction(x)
                denom_lcm = np.lcm(denom_lcm, fr.denominator)
        gamma_int = Matrix([int(x * denom_lcm) for x in gamma])
        gdim = len(V_LB)
        log(f"  gamma (H1(L_B;Z) 自由部分代表元, 整数化, denom_lcm={denom_lcm}):")
        nz_gamma = [(E_LB[i], int(gamma_int[i])) for i in range(len(E_LB)) if gamma_int[i] != 0]
        log(f"    非零边数={len(nz_gamma)}  {nz_gamma}")

        def eps_chain_on_E(vec):
            """Apply epsilon's induced signed permutation to a chain vector over
            basis E_LB, respecting the canonical (increasing global order)
            orientation of each target edge."""
            out = [0] * len(E_LB)
            for i, e in enumerate(E_LB):
                coeff = vec[i]
                if coeff == 0:
                    continue
                a, b = oriented(e)
                ea, eb = eps_vertex(a), eps_vertex(b)
                if Vidx[ea] < Vidx[eb]:
                    img, sign = frozenset((ea, eb)), 1
                else:
                    img, sign = frozenset((ea, eb)), -1
                out[Eidx[img]] += sign * coeff
            return Matrix(out)

        eps_gamma = eps_chain_on_E(gamma_int)

        def solve_for_c(target_vec, base_vec, D2, tag):
            """Solve target = c*base + D2*mu for c (and mu), report whether c is
            uniquely pinned down by the linear system (checked by inspecting
            which free (tau) symbols the c-component of the general solution
            depends on)."""
            A = D2.row_join(base_vec)  # columns: mu-columns then the base column
            # target = D2*mu + c*base  <=>  [D2 | base] * [mu; c] = target
            gensol, params, free_idx = A.gauss_jordan_solve(target_vec, freevar=True)
            c_idx = A.cols - 1
            c_expr = gensol[c_idx]
            free_syms = set(params) if hasattr(params, '__iter__') else set(params.free_symbols)
            c_varies = bool(c_expr.free_symbols & free_syms) if hasattr(c_expr, 'free_symbols') else False
            if c_idx in free_idx and not c_varies:
                # c itself is an unconstrained free column but happened not to
                # appear symbolically (e.g. its own tau canceled) -- still
                # flag it as not pinned down.
                c_varies = True
            c_particular = c_expr.subs({s: 0 for s in free_syms}) if free_syms else c_expr
            return c_particular, c_varies, len(free_idx)

        c_val, c_varies, nfree = solve_for_c(eps_gamma, gamma_int, D2_LB, "eps")
        log(f"  解 eps(gamma) = c*gamma + d2_LB*mu : c = {c_val}"
            f"  (自由参数数={nfree}, c 在零空间方向上{'变化' if c_varies else '不变'})")
        if c_varies:
            note_unjudged("item2.step3.c", "c 在解空间里不唯一（零空间某方向改变 c 分量），"
                           "读数报particular solution但不保证唯一性")
        reg3 = -1
        log(f"  预注册: c = {reg3}  实测: c = {c_val}"
            f"  {'MATCH' if c_val == reg3 else 'MISMATCH'}")

        # falsification arm 1: epsilon -> identity, expect c = +1.
        c_id, c_id_varies, _ = solve_for_c(gamma_int, gamma_int, D2_LB, "identity")
        log(f"  证伪臂(恒等映射): c = {c_id}  预期 c=+1  {'MATCH' if c_id == 1 else 'MISMATCH'}")

        # falsification arm 2: try a candidate symmetry that fixes T+ and T-
        # setwise (does not swap them), if it is a simplicial automorphism of
        # L_B at all.
        candidates = {
            "rot_z_90: (x,y,z)->(-y,x,z)": lambda v: (-v[1], v[0], v[2]) if v != O else O,
            "flip_xy: (x,y,z)->(-x,-y,z)": lambda v: (-v[0], -v[1], v[2]) if v != O else O,
            "cyc: (x,y,z)->(y,z,x)": lambda v: (v[1], v[2], v[0]) if v != O else O,
        }
        found_candidate = False
        for name, fn in candidates.items():
            def vmap(v, fn=fn):
                return O if v == O else fn(v)
            ok, bad = is_automorphism(vmap, LB_cells_by_dim)
            if not ok:
                log(f"  证伪臂候选 [{name}]: 不是 L_B 的自同构，跳过")
                continue
            tp_image = {fn(v) for v in T_plus}
            preserves_Tp = (tp_image == set(T_plus))
            log(f"  证伪臂候选 [{name}]: 是自同构；T+ 像 = T+ (不交换) : {preserves_Tp}")
            if not preserves_Tp:
                continue
            found_candidate = True

            def d1_col_cand(e):
                a, b = oriented(e)
                col = [0] * len(V_LB)
                col[Vidx[b]] += 1
                col[Vidx[a]] -= 1
                return col

            def cand_chain_on_E(vec, vmap=vmap):
                out = [0] * len(E_LB)
                for i, e in enumerate(E_LB):
                    coeff = vec[i]
                    if coeff == 0:
                        continue
                    a, b = oriented(e)
                    ea, eb = vmap(a), vmap(b)
                    if Vidx[ea] < Vidx[eb]:
                        img, sign = frozenset((ea, eb)), 1
                    else:
                        img, sign = frozenset((ea, eb)), -1
                    out[Eidx[img]] += sign * coeff
                return Matrix(out)

            cand_gamma = cand_chain_on_E(gamma_int)
            c_cand, c_cand_varies, _ = solve_for_c(cand_gamma, gamma_int, D2_LB, name)
            log(f"    -> c({name}) = {c_cand}  (c 在零空间方向上{'变化' if c_cand_varies else '不变'})")
            break
        if not found_candidate:
            note_unjudged("item2.falsify2", "候选自同构里没有一个既是 L_B 自同构又保 T+/T- 不交换"
                           "（试了 rot_z_90 / flip_xy / cyc 三个，具体哪个失败见上面日志行）")


# =============================================================================
log("\n" + "=" * 78)
log("两臂不一致清单 (F2)")
log("=" * 78)
log(f"  共 {len(_MISMATCH)} 处: {_MISMATCH}" if _MISMATCH else "  无（手写位掩码消元与 galois 全部一致）")

log("\n" + "=" * 78)
log("未判条目清单")
log("=" * 78)
if _UNJUDGED:
    for tag, reason in _UNJUDGED:
        log(f"  [{tag}] {reason}")
else:
    log("  无")

with io.open(OUT_PATH, "w", encoding="utf-8") as fh:
    fh.write("\n".join(_LOG) + "\n")
log(f"\n结果已写入 {OUT_PATH}")
