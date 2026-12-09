# -*- coding: utf-8 -*-
"""
is_the_front_end_unique_on_all_fourteen.py

算什么：两件独立的精确 F2/整数算术机械活，均只用上一臂
which_two_sets_does_the_new_point_cone.py 里已验证过的复形构造（verbatim 复用，
不重新转录坐标）。

件 1 · W^3_8 复形 K（V=14,E=72,F=88,b2=29）在全部 14 个顶点位置（不再限制在 8 个
体对角位 P8）上，对全部不相交非空顶点对 (A,B) 算 proj_k / new_k（定义同上一臂：
L=K∪O*K[A]∪O*K[B]，delta_{k+1}:H_{k+1}(L,K)->H_k(K) 的秩为 proj_k，dim ker(delta_k)
=:new_k，F2 系数）。全部无序对约 2.4x10^6 个，逐对建 L 直接算太慢，改用子集分解
（见下方推导）：对全部 2^14 个子集 S 预计算局部不变量，再把每对 (A,B) 的读数拼
装成 O(1)~O(小秩) 的代数运算。

件 2 · W^2_1 复形 K1（V=7,E=21,F=14，K7 环面单份拷贝）里那 168 个签名对 (A,B) 在
K1 的单纯自同构群 Aut(K1) 作用下的轨道分解，以及 GL(3,2)（保 FANO 七线的 168 个
置换）是否把这 168 个对的集合映到自身。

辖域：只算、只报读数。读数的解释、对框架文档的改动不在本脚本
范围内。某个读数"看起来有意义"只写进结果文件的"观察"一栏，不据此改算法或加
推论。会遇到判据结构性不在证据面内的条目，标 unjudged，不算失败。

===============================================================================
件 1 的子集分解推导（proj_k / new_k 的闭式，F2 系数，K 固定，A,B 为不相交非空
顶点子集，O 为新锥点，L = K u O*K[A] u O*K[B]）
===============================================================================

记号：对顶点子集 S，K[S] 为诱导子复形（用 K 自身的边/面判定，不重新三角化）。
  c(S)  = K[S] 的连通分量数（S 用 K 的边诱导出的图的连通分量数）
  h1(S) = dim H_1(K[S])（F2，标准第一 Betti 数）
  h2(S) = dim H_2(K[S])（F2；K[S] 无 3-胞腔，故 h2(S) = dim ker(d2_S)，d2_S 为
          K[S] 的面->边边界映射）
  Z1(S) = K[S] 的 1-圈基（ker(d1_S) 的基），经 K[S] 的边 -> K 的边这个自然嵌入
          映射，表示成 K 的边空间（维数 = |E(K)|）里的向量组
  Z2(S) = K[S] 的 2-圈基（ker(d2_S) 的基），同理嵌入进 K 的面空间

excision + 长正合列：Y = O*K[A] u O*K[B]（两个锥共享顶点 O），X = K[A] u K[B]
（A,B 顶点不相交 K[A]、K[B] 本身就不相交，O 不在 K 里），K∩Y=X，故
H_n(L,K) ≅ H_n(Y,X)（excision）。Y 收缩到点 {O}；Y/X 是两个 "锥模底" 在 O 处的
wedge：Y/X ≅ (C(K[A])/K[A]) v (C(K[B])/K[B])，而 C(X)/X 同伦等价于 X 的（未约化）
悬吊 ΣX，故 H~_n(ΣX) ≅ H~_{n-1}(X) 对任意 n 成立（X 可以不连通）。wedge 的约化同
调是直和，于是

  H_{k+1}(L,K) ≅ H~_k(K[A]) ⊕ H~_k(K[B])          对全部 k>=0 成立（维数）

但连接映射 delta_{k+1}: H_{k+1}(L,K) -> H_k(K) 在 k=0 与 k>=1 两种情形，结构不同：

  k>=1（给 proj_1=rank_delta[2], proj_2=rank_delta[3]；new_2, new_3）：
    新 (k+1)-胞腔的 "new-part" 边界，用标准锥递归 bits(cone(c)) = {c} xor
    {cone(x): x∈bits(c)} 展开后，与 K[A]（K[B]）自身的边界映射 d_k(K[A])
    （d_k(K[B])）结构同构；A、B 顶点不相交 ⟹ K[A] 的边/面只含 A 内部顶点，与
    K[B] 无交叉项 ⟹ 这一维的 "new-part" 矩阵是 A块⊕B块 的分块对角。故：
      proj_k = dim( im(iota_A^k) + im(iota_B^k) )，iota_S^k: H_k(K[S]) -> H_k(K)
               为包含诱导映射（k=1,2；用 Z1(S)/Z2(S) 的嵌入基算"子空间之和"的
               秩，见 insert_and_count_new）
      new_{k+1} = h_k(A) + h_k(B) - proj_k

  k=0（专属 new_1；proj_0 恒为 0，理由见下）：
    两个锥共享同一个顶点 O ⟹ new1 空间（"cone 顶点" 那一维，维数 |A|+|B|）的
    new-part 边界（记 Nmat[1]）是单一一整行、全 1（因为每个 cone-顶点新边都连
    向同一个 O，"连到 O" 只占 1 个坐标）——不是 A、B 各自独立一行（那样合计秩
    应为 2），而是共享同一行，秩恒为 1（当 |A|+|B|>0）。这就是 "O 同时锥两个集
    合" 带来的合并项：比 "A、B 各自独立取锥"（对应 (c(A)-1)+(c(B)-1)）恰好多一
    个自由度。结合 K 连通（im(d_1(K)) = 偶权 0-链子空间——标准事实：连通图的边
    界像 = 偶权向量全体，rank_delta[1] 恒为 0，因为落进 delta_1 像里的每个新
    2-胞腔的 old-part 都是偶数个顶点的 XOR，偶权链在 H_0(K) 里恒为 0）与
    proj_0 恒为 0（H~_0(K)=0，任何映射打进 0 维空间秩必为 0——K 连通已核验）：

      new_1 = c(A) + c(B) - 1        （不是 (c(A)-1)+(c(B)-1) = c(A)+c(B)-2）
      proj_0 = 0

本闭式与上一臂 full_analysis()（逐胞腔建 L 直接算 rank_delta/ker_delta_dim）在
数学上应给出完全相同的读数；本脚本不改 full_analysis 的实现，只在其基础上做代
数分解。复现闸核验两者数值逐对相同，任一不过就停，不调公式让它过。

F2 秩两条独立实现：insert_and_count_new/rank_and_nullspace_bitmask（手写位掩码）
与 galois（GF(2)）在 500 个随机子集上对账 c(S)/h1(S)/h2(S)；proj_k/new_k 的 pair
级读数则用"与 full_analysis 直接建 L 暴力算"逐对对账（P8 的 3025 对全量 + 全 14
位随机 200 对），这比子集级 galois 对账更能覆盖 delta 的组装逻辑。

W^3_8（K）与 W^2_1（K1）两个复形的坐标/构造，verbatim 复用
which_two_sets_does_the_new_point_cone.py 对应片段（exec 源码切片，不重新转
录）。
"""
import io
import itertools
import random
import time
from collections import Counter

import numpy as np
import galois

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT_PATH = BASE + "/is_the_front_end_unique_on_all_fourteen_results.txt"
SRC_PATH = BASE + "/which_two_sets_does_the_new_point_cone.py"
_LOG = []
_UNJUDGED = []
_MISMATCH = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


def note_unjudged(tag, reason):
    _UNJUDGED.append((tag, reason))
    log(f"  \u2b1c 未判 [{tag}]: {reason}")


GF2 = galois.GF(2)
random.seed(20260923)

# =============================================================================
# 0. verbatim 复用上一臂的通用工具 + 复形1(W^3_8,K)/复形2(W^2_1,K1) 构造。
#    做法与上一臂对 loc_B/T 的复用一致：exec 源码切片，不重新转录。
# =============================================================================
_src = io.open(SRC_PATH, encoding="utf-8").read()
_UTIL_BEGIN = _src.index("\nimport io\n") + 1
_UTIL_END = _src.index("# Complex 1: W^3_8")
_ns = {}
exec(compile(_src[_UTIL_BEGIN:_UTIL_END], "which_two_sets_utils", "exec"), _ns)
(boundary_cols, make_index, induced_subcomplex, build_new_cells, full_analysis,
 dual_rank, rank_bitmask, rank_galois, cols_to_matrix, apply_map,
 enumerate_disjoint_pairs, proj_new_from_res, betti_from_ranks) = (
    _ns["boundary_cols"], _ns["make_index"], _ns["induced_subcomplex"],
    _ns["build_new_cells"], _ns["full_analysis"], _ns["dual_rank"],
    _ns["rank_bitmask"], _ns["rank_galois"], _ns["cols_to_matrix"],
    _ns["apply_map"], _ns["enumerate_disjoint_pairs"], _ns["proj_new_from_res"],
    _ns["betti_from_ranks"])

_C1_BEGIN = _src.index("# Complex 1: W^3_8")
_C1_END = _src.index("# Complex 2: W^2_1")
_ns1 = dict(_ns)
_ns1["itertools"] = itertools
_ns1["Counter"] = Counter
exec(compile(_src[_C1_BEGIN:_C1_END], "which_two_sets_complex1", "exec"), _ns1)
V0, E0, F0 = _ns1["V0"], _ns1["E0"], _ns1["F0"]
P8 = _ns1["P8"]
K1_cells, K1_index, K1_ncells = _ns1["K1_cells"], _ns1["K1_index"], _ns1["K1_ncells"]
dK1, rK1, betti_K1 = _ns1["dK1"], _ns1["rK1"], _ns1["betti_K1"]
T_plus, T_minus = _ns1["T_plus"], _ns1["T_minus"]
assert len(V0) == 14 and len(E0) == 72 and len(F0) == 88
assert betti_K1[0] == 1, "K (W^3_8) 必须连通，proj_0 恒0 的推导以此为前提"
log(f"复用 W^3_8：V={len(V0)} E={len(E0)} F={len(F0)} betti_K={betti_K1}")

_C2_BEGIN = _src.index("# Complex 2: W^2_1")
_C2_END = _src.index("# Complex 3: W^1")
_ns2 = dict(_ns)
_ns2["itertools"] = itertools
exec(compile(_src[_C2_BEGIN:_C2_END], "which_two_sets_complex2", "exec"), _ns2)
E7, verts7 = _ns2["E7"], _ns2["verts7"]
fano_lines, second_set = _ns2["fano_lines"], _ns2["second_set"]
V2, E2, F2f = _ns2["V2"], _ns2["E2"], _ns2["F2f"]
K2_cells, K2_index, K2_ncells = _ns2["K2_cells"], _ns2["K2_index"], _ns2["K2_ncells"]
dK2, rK2, betti_K2 = _ns2["dK2"], _ns2["rK2"], _ns2["betti_K2"]
assert len(V2) == 7 and len(E2) == 21 and len(F2f) == 14
assert betti_K2[0] == 1
log(f"复用 W^2_1：V={len(V2)} E={len(E2)} F={len(F2f)} betti_K1={betti_K2}")


# =============================================================================
# 1. F2 rank + null-space, 位掩码手写实现（rank_and_nullspace_bitmask）。
#    与上一臂的 rank_bitmask 同一族算法（沿 pivot 化简），额外用系数向量把零空
#    间基（对"列组合"的系数）带出来。
# =============================================================================


def rank_and_nullspace_bitmask(cols, nrows):
    """cols: 边界映射的列（每列一个 bitmask，长度 nrows 位）。返回
    (rank, nullbasis)：nullbasis 是零空间的一组基，每个基向量是一个 bitmask，
    长度 = len(cols) 位，第 j 位表示"是否用到第 j 列"（原始列的 F2 线性组合）。"""
    pivots = {}
    nullbasis = []
    for j, c in enumerate(cols):
        cur = c
        coeff = 1 << j
        added = False
        while cur:
            p = cur.bit_length() - 1
            if p in pivots:
                pv, pc = pivots[p]
                cur ^= pv
                coeff ^= pc
            else:
                pivots[p] = (cur, coeff)
                added = True
                break
        if not added:
            nullbasis.append(coeff)
    return len(pivots), nullbasis


def insert_and_count_new(base_pivots, new_cols):
    """base_pivots: dict pivot_bit -> bitmask（来自 rank_bitmask 的
    basis_by_pivot）。把 new_cols 逐个插入一份拷贝，返回成功新增的 pivot 数
    （= 子空间之和相对 base 的秩增量）。"""
    piv = dict(base_pivots)
    added = 0
    for m in new_cols:
        cur = m
        while cur:
            p = cur.bit_length() - 1
            if p in piv:
                cur ^= piv[p]
            else:
                piv[p] = cur
                added += 1
                break
    return added


def rank_nullspace_galois(cols, nrows):
    """galois 独立实现：rank + null_space（GF(2)）。返回 (rank, list-of-int 在
    列坐标下的零空间基)，用于对账 rank_and_nullspace_bitmask。"""
    if not cols:
        return 0, []
    M = cols_to_matrix(cols, nrows)
    r = int(np.linalg.matrix_rank(M))
    ns = M.null_space()
    basis = []
    for row in np.array(ns):
        v = 0
        for j, b in enumerate(row):
            if int(b):
                v |= (1 << j)
        basis.append(v)
    return r, basis


# =============================================================================
# 2. 复形1 (W^3_8, K, V=14) 全部 2^14 子集的预计算：c(S), h1(S), h2(S),
#    Z1(S)（嵌入进 K 的边空间), Z2(S)（嵌入进 K 的面空间)。
# =============================================================================
NV = 14
vertex_bit = {v: i for i, v in enumerate(V0)}
edge_vmask = []
for e in E0:
    a, b = sorted(e, key=str)
    edge_vmask.append((1 << vertex_bit[a]) | (1 << vertex_bit[b]))
face_vmask = []
for f in F0:
    m = 0
    for v in f:
        m |= (1 << vertex_bit[v])
    face_vmask.append(m)
NE, NF = len(E0), len(F0)

t0 = time.time()
c_of = [0] * (1 << NV)
h1_of = [0] * (1 << NV)
h2_of = [0] * (1 << NV)
Z1_of = [None] * (1 << NV)
Z2_of = [None] * (1 << NV)

for m in range(1, 1 << NV):
    bits = [i for i in range(NV) if (m >> i) & 1]
    local_idx = {b: k for k, b in enumerate(bits)}
    nS = len(bits)
    S_edges = [ei for ei in range(NE) if (edge_vmask[ei] & m) == edge_vmask[ei]]
    S_faces = [fi for fi in range(NF) if (face_vmask[fi] & m) == face_vmask[fi]]

    cols_d1 = []
    for ei in S_edges:
        a, b = sorted(E0[ei], key=str)
        cols_d1.append((1 << local_idx[vertex_bit[a]]) | (1 << local_idx[vertex_bit[b]]))
    rank_d1, Z1_raw = rank_and_nullspace_bitmask(cols_d1, nS)
    c_of[m] = nS - rank_d1
    Z1e = []
    for coeff in Z1_raw:
        val = 0
        cc = coeff
        while cc:
            p = cc.bit_length() - 1
            val ^= (1 << S_edges[p])
            cc ^= (1 << p)
        Z1e.append(val)
    Z1_of[m] = Z1e

    local_epos = {ei: k for k, ei in enumerate(S_edges)}
    cols_d2 = []
    for fi in S_faces:
        f = F0[fi]
        col = 0
        for pair in itertools.combinations(sorted(f, key=str), 2):
            ge = K1_index[1][frozenset(pair)]
            col ^= (1 << local_epos[ge])
        cols_d2.append(col)
    rank_d2, Z2_raw = rank_and_nullspace_bitmask(cols_d2, len(S_edges))
    h1_of[m] = len(Z1_raw) - rank_d2
    Z2e = []
    for coeff in Z2_raw:
        val = 0
        cc = coeff
        while cc:
            p = cc.bit_length() - 1
            val ^= (1 << S_faces[p])
            cc ^= (1 << p)
        Z2e.append(val)
    Z2_of[m] = Z2e
    h2_of[m] = len(Z2_raw)

t_subset = time.time() - t0
log(f"\n子集预计算（2^14={1<<NV} 个子集）用时 = {t_subset:.1f}s")

FULLMASK = (1 << NV) - 1
gate0_full = (c_of[FULLMASK] == 1 and h1_of[FULLMASK] == betti_K1[1]
              and h2_of[FULLMASK] == betti_K1[2])
log(f"  自检 S=全集(14 顶点): c={c_of[FULLMASK]} h1={h1_of[FULLMASK]} "
    f"h2={h2_of[FULLMASK]}  期望与 betti_K 一致 (1,{betti_K1[1]},{betti_K1[2]}) : "
    f"{'PASS' if gate0_full else 'FAIL'}")

# galois 独立实现，500 个随机子集对账 c(S)/h1(S)/h2(S)
sample_masks = random.sample(range(1, 1 << NV), 500)
mismatch_subset = []
for m in sample_masks:
    bits = [i for i in range(NV) if (m >> i) & 1]
    local_idx = {b: k for k, b in enumerate(bits)}
    nS = len(bits)
    S_edges = [ei for ei in range(NE) if (edge_vmask[ei] & m) == edge_vmask[ei]]
    S_faces = [fi for fi in range(NF) if (face_vmask[fi] & m) == face_vmask[fi]]
    cols_d1 = []
    for ei in S_edges:
        a, b = sorted(E0[ei], key=str)
        cols_d1.append((1 << local_idx[vertex_bit[a]]) | (1 << local_idx[vertex_bit[b]]))
    r1_g, ns1_g = rank_nullspace_galois(cols_d1, nS)
    c_g = nS - r1_g
    local_epos = {ei: k for k, ei in enumerate(S_edges)}
    cols_d2 = []
    for fi in S_faces:
        f = F0[fi]
        col = 0
        for pair in itertools.combinations(sorted(f, key=str), 2):
            ge = K1_index[1][frozenset(pair)]
            col ^= (1 << local_epos[ge])
        cols_d2.append(col)
    r2_g, ns2_g = rank_nullspace_galois(cols_d2, len(S_edges))
    h1_g = len(ns1_g) - r2_g
    h2_g = len(ns2_g)
    if c_g != c_of[m] or h1_g != h1_of[m] or h2_g != h2_of[m]:
        mismatch_subset.append((m, (c_of[m], h1_of[m], h2_of[m]), (c_g, h1_g, h2_g)))

gate0_galois = len(mismatch_subset) == 0
log(f"  galois 独立实现对账 500 个随机子集 (c,h1,h2) : "
    f"{'PASS' if gate0_galois else 'FAIL (' + str(len(mismatch_subset)) + ' 处不一致)'}")
if mismatch_subset[:5]:
    for row in mismatch_subset[:5]:
        log(f"    !! 不一致 mask={row[0]} bitmask臂={row[1]} galois臂={row[2]}")

# K 自身的 d2 边界（面->边，GLOBAL 索引），用作 proj_1 的固定 base
base_r2, base_pivots_1_full = rank_bitmask(dK1[2])
base_pivots_1 = {p: v for p, v in base_pivots_1_full.items()}
assert base_r2 == rK1[2]
log(f"  K 自身 d2 秩(base, 供 proj_1 用) = {base_r2}  (核对 rK1[2]={rK1[2]})")


def pair_readout(maskA, maskB):
    """闭式：proj_0=0（forced），new_1=c(A)+c(B)-1；
    proj_1 = dim(im(iota_A^1)+im(iota_B^1))，new_2=h1(A)+h1(B)-proj_1；
    proj_2 = dim(im(iota_A^2)+im(iota_B^2))，new_3=h2(A)+h2(B)-proj_2。"""
    p0 = 0
    n1 = c_of[maskA] + c_of[maskB] - 1
    p1 = insert_and_count_new(base_pivots_1, Z1_of[maskA] + Z1_of[maskB])
    n2 = h1_of[maskA] + h1_of[maskB] - p1
    p2 = insert_and_count_new({}, Z2_of[maskA] + Z2_of[maskB])
    n3 = h2_of[maskA] + h2_of[maskB] - p2
    return p0, p1, p2, n1, n2, n3


def mask_to_frozenset(m):
    return frozenset(V0[i] for i in range(NV) if (m >> i) & 1)


# =============================================================================
# 3. 复现闸（必须先过，任一不过就停）
#    闸 A：限 P8(8 体对角位) 的 3025 对，分解法 vs full_analysis 暴力，逐对比对
#    闸 B：全 14 位随机抽 200 对，分解法 vs full_analysis 暴力，逐对比对
# =============================================================================
log("\n" + "#" * 78)
log("复现闸")
log("#" * 78)

P8_bits = sorted(vertex_bit[v] for v in P8)
pairs_P8 = enumerate_disjoint_pairs(P8)
log(f"闸A：P8 (8 体对角位) 不相交非空对总数 = {len(pairs_P8)} (期望 3025)")

t0 = time.time()
mismatchA = []
distA_decomp = Counter()
for (A, B) in pairs_P8:
    mA = 0
    for v in A:
        mA |= (1 << vertex_bit[v])
    mB = 0
    for v in B:
        mB |= (1 << vertex_bit[v])
    p0, p1, p2, n1, n2, n3 = pair_readout(mA, mB)
    distA_decomp[(p0, p1, p2, n1, n2, n3)] += 1

    E_A, F_A = induced_subcomplex(A, E0, F0)
    E_B, F_B = induced_subcomplex(B, E0, F0)
    new_cells = build_new_cells([(A, E_A, F_A), (B, E_B, F_B)])
    res = full_analysis("gateA", K1_cells, K1_index, K1_ncells, dK1, rK1, new_cells)
    bp0, bp1, bp2, bn1, bn2, bn3 = proj_new_from_res(res)
    if (p0, p1, p2, n1, n2, n3) != (bp0, bp1, bp2, bn1, bn2, bn3):
        mismatchA.append((sorted(A, key=str), sorted(B, key=str),
                           (p0, p1, p2, n1, n2, n3), (bp0, bp1, bp2, bn1, bn2, bn3)))
t_gateA = time.time() - t0
gateA_pass = len(mismatchA) == 0
log(f"  分解法 vs 暴力(full_analysis) 逐对比对 3025 对，用时 = {t_gateA:.1f}s : "
    f"{'PASS 全部一致' if gateA_pass else 'FAIL 共' + str(len(mismatchA)) + '处不一致'}")
if mismatchA[:5]:
    for row in mismatchA[:5]:
        log(f"    !! 不一致 A={row[0]} B={row[1]} 分解={row[2]} 暴力={row[3]}")

log("  分解法在 P8 上的分布表（与上一臂暴力表核对用）：")
for key in sorted(distA_decomp.keys()):
    log(f"    {key} : {distA_decomp[key]}")

t0 = time.time()
random_pairs_200 = []
seen_keys = set()
while len(random_pairs_200) < 200:
    m = random.getrandbits(NV) | 1  # ensure nonzero-ish, will filter anyway
    if m == 0:
        continue
    comp = FULLMASK ^ m
    if comp == 0:
        continue
    # pick a random nonempty submask of comp
    k = random.randint(1, bin(comp).count("1"))
    comp_bits = [i for i in range(NV) if (comp >> i) & 1]
    chosen = random.sample(comp_bits, k)
    mb = 0
    for i in chosen:
        mb |= (1 << i)
    key = tuple(sorted([m, mb]))
    if key in seen_keys:
        continue
    seen_keys.add(key)
    random_pairs_200.append((m, mb))

mismatchB = []
for (mA, mB) in random_pairs_200:
    p0, p1, p2, n1, n2, n3 = pair_readout(mA, mB)
    A = mask_to_frozenset(mA)
    B = mask_to_frozenset(mB)
    E_A, F_A = induced_subcomplex(A, E0, F0)
    E_B, F_B = induced_subcomplex(B, E0, F0)
    new_cells = build_new_cells([(A, E_A, F_A), (B, E_B, F_B)])
    res = full_analysis("gateB", K1_cells, K1_index, K1_ncells, dK1, rK1, new_cells)
    bp0, bp1, bp2, bn1, bn2, bn3 = proj_new_from_res(res)
    if (p0, p1, p2, n1, n2, n3) != (bp0, bp1, bp2, bn1, bn2, bn3):
        mismatchB.append((sorted(A, key=str), sorted(B, key=str),
                           (p0, p1, p2, n1, n2, n3), (bp0, bp1, bp2, bn1, bn2, bn3)))
t_gateB = time.time() - t0
gateB_pass = len(mismatchB) == 0
log(f"\n闸B：全 14 位随机 200 对，分解法 vs 暴力，用时 = {t_gateB:.1f}s : "
    f"{'PASS 全部一致' if gateB_pass else 'FAIL 共' + str(len(mismatchB)) + '处不一致'}")
if mismatchB[:5]:
    for row in mismatchB[:5]:
        log(f"    !! 不一致 A={row[0]} B={row[1]} 分解={row[2]} 暴力={row[3]}")

gates_all = gate0_full and gate0_galois and gateA_pass and gateB_pass
log(f"\n全部复现闸 : {'PASS' if gates_all else 'FAIL —— 按指令停止，不继续件1全量穷举'}")

# =============================================================================
# 4. 件1正文：全 14 位置全量穷举（分解法，快）
# =============================================================================
faceaxis_bits = set(range(NV)) - set(P8_bits)

records1_dist = Counter()
signature_members = []
t0 = time.time()
n_pairs_total = 0
if gates_all:
    for maskA in range(1, FULLMASK):
        comp = FULLMASK ^ maskA
        if comp == 0:
            continue
        sub = comp
        while True:
            if sub != 0 and maskA < sub:
                n_pairs_total += 1
                p0, p1, p2, n1, n2, n3 = pair_readout(maskA, sub)
                key = (p0, p1, p2, n1, n2, n3)
                records1_dist[key] += 1
                projs = (p0, p1, p2)
                twos = [i for i, v in enumerate(projs) if v == 2]
                others_zero = all(v == 0 for i, v in enumerate(projs) if i not in twos)
                if len(twos) == 1 and others_zero and n1 == 1 and n2 == 0 and n3 == 0:
                    signature_members.append((maskA, sub, twos[0]))
            if sub == 0:
                break
            sub = (sub - 1) & comp
    t_sweep = time.time() - t0
    log(f"\n全 14 位 (A,B) 无序对总数 = {n_pairs_total} "
        f"(期望 (3^14-2^15+1)/2 = {(3**14 - 2**15 + 1)//2})")
    log(f"穷举用时 = {t_sweep:.1f}s")
else:
    note_unjudged("part1:full_sweep", "复现闸未全过，未做全 14 位穷举")


# =============================================================================
# 5. 件2：W^2_1 (K1, V=7) 全部 966 对（暴力，快），找 168 个签名对，
#    Aut(K1)，轨道分解，GL(3,2) 检查。
# =============================================================================
log("\n" + "#" * 78)
log("件2 · W^2_1 (K1, K7 环面单份拷贝) · Aut(K1) 与轨道")
log("#" * 78)

pairs_2 = enumerate_disjoint_pairs(V2)
log(f"  7 个标号不相交非空对总数 = {len(pairs_2)} (期望 966)")
t0 = time.time()
sig168 = []
for (A, B) in pairs_2:
    E_A, F_A = induced_subcomplex(A, E2, F2f)
    E_B, F_B = induced_subcomplex(B, E2, F2f)
    new_cells = build_new_cells([(A, E_A, F_A), (B, E_B, F_B)])
    res = full_analysis("part2", K2_cells, K2_index, K2_ncells, dK2, rK2, new_cells)
    p0, p1, p2, n1, n2, n3 = proj_new_from_res(res)
    projs = (p0, p1, p2)
    twos = [i for i, v in enumerate(projs) if v == 2]
    others_zero = all(v == 0 for i, v in enumerate(projs) if i not in twos)
    if len(twos) == 1 and others_zero and n1 == 1 and n2 == 0 and n3 == 0:
        sig168.append((frozenset(A), frozenset(B)))
log(f"  重算用时 = {time.time()-t0:.1f}s ; 签名对数 = {len(sig168)} (期望 168)")

if len(sig168) != 168:
    note_unjudged("part2:sig168", f"重算签名对数={len(sig168)} 与预期 168 不符")


def pair_key(A, B):
    return tuple(sorted([tuple(sorted(A)), tuple(sorted(B))]))


sig168_keys = set(pair_key(A, B) for (A, B) in sig168)

# --- Aut(K1)：7 个顶点全部 5040 个置换，筛出把 14 张面映到自身的 ---
F2f_set = set(F2f)
t0 = time.time()
autK1 = []
for perm in itertools.permutations(verts7):
    pmap = dict(zip(verts7, perm))
    img = set(frozenset(pmap[v] for v in f) for f in F2f)
    if img == F2f_set:
        autK1.append(pmap)
log(f"\n  Aut(K1) 穷举 5040 个置换，用时 = {time.time()-t0:.1f}s")
log(f"  |Aut(K1)| = {len(autK1)}")

# --- Aut(K1) 作用在 168 个签名对上，轨道分解 ---
unvisited = set(sig168_keys)
orbits = []
while unvisited:
    seed = next(iter(unvisited))
    A0, B0 = seed
    orbit = set()
    for pmap in autK1:
        A_img = tuple(sorted(pmap[v] for v in A0))
        B_img = tuple(sorted(pmap[v] for v in B0))
        orbit.add(pair_key(A_img, B_img))
    orbits.append(orbit)
    unvisited -= orbit

orbit_outside = [o for o in orbits if not o.issubset(sig168_keys)]
log(f"  Aut(K1) 在 168 个签名对上的轨道个数 = {len(orbits)}")
for i, o in enumerate(sorted(orbits, key=len, reverse=True)):
    stab = len(autK1) // len(o) if len(o) else 0
    log(f"    轨道{i+1}: 大小={len(o)}  稳定子阶(|Aut|/轨道大小)={stab}")
if orbit_outside:
    note_unjudged("part2:orbit_closure", "存在轨道跑出 168 集合之外，检查 Aut(K1) 计算")

# --- GL(3,2)：保 FANO 七线的 168 个置换，是否保这 168 个 (A,B) 的集合 ---
t0 = time.time()
GL32 = []
Vecs = list(E7.values())
label_of_vec = {v: k for k, v in E7.items()}
for rows in itertools.product(range(8), repeat=3):
    M = [[(rows[i] >> j) & 1 for j in range(3)] for i in range(3)]
    # invertibility over F2: det != 0 <=> rows are linearly independent
    r = [rows[0], rows[1], rows[2]]

    def bitvec_of_int(x):
        return (x >> 2 & 1, x >> 1 & 1, x & 1)

    rvecs = [bitvec_of_int(x) for x in r]
    # rank via simple elimination on 3 rows over 3 bits
    basis = {}
    rank = 0
    for row in rvecs:
        cur = (row[0] << 2) | (row[1] << 1) | row[2]
        while cur:
            p = cur.bit_length() - 1
            if p in basis:
                cur ^= basis[p]
            else:
                basis[p] = cur
                rank += 1
                break
    if rank != 3:
        continue

    def apply_mat(vec):
        x, y, z = vec
        out = []
        for row in rvecs:
            bit = ((row[0] & x) ^ (row[1] & y) ^ (row[2] & z))
            out.append(bit)
        return tuple(out)

    perm = {}
    ok = True
    for label, vec in E7.items():
        img = apply_mat(vec)
        if img not in label_of_vec:
            ok = False
            break
        perm[label] = label_of_vec[img]
    if ok:
        GL32.append(perm)
log(f"\n  GL(3,2) 穷举 8^3=512 组行向量，用时 = {time.time()-t0:.1f}s ; |GL(3,2)| = {len(GL32)} (期望 168)")

# 核对 GL(3,2) 保 FANO 七线（构造性质自检）
fano_set = set(frozenset(l) for l in fano_lines)
bad_gl_fano = 0
for perm in GL32:
    img = set(frozenset(perm[v] for v in l) for l in fano_lines)
    if img != fano_set:
        bad_gl_fano += 1
log(f"  自检 GL(3,2) 保 FANO 七线 : {'PASS' if bad_gl_fano == 0 else 'FAIL(' + str(bad_gl_fano) + '处)'}")

outside_count = 0
outside_examples = []
for perm in GL32:
    for (A, B) in sig168:
        A_img = tuple(sorted(perm[v] for v in A))
        B_img = tuple(sorted(perm[v] for v in B))
        k = pair_key(A_img, B_img)
        if k not in sig168_keys:
            outside_count += 1
            if len(outside_examples) < 5:
                outside_examples.append((sorted(A), sorted(B), A_img, B_img))

gl32_preserves = outside_count == 0
log(f"  GL(3,2) 是否把 168 个 (A,B) 的集合映到自身 : "
    f"{'是 (PASS)' if gl32_preserves else '否 (FAIL)，跑出集合的 (置换,对) 组合数=' + str(outside_count)}")
if outside_examples:
    for row in outside_examples:
        log(f"    !! 跑出 A={row[0]} B={row[1]} -> A_img={row[2]} B_img={row[3]}")

# GL(3,2) 与 Aut(K1) 的关系（额外读数，非任务硬性要求，供参考）
autK1_keys = set(tuple(sorted(pmap.items())) for pmap in autK1)
gl32_in_aut = sum(1 for perm in GL32 if tuple(sorted(perm.items())) in autK1_keys)
log(f"  （附加读数）GL(3,2) 的 168 个置换里落在 Aut(K1) 内的个数 = {gl32_in_aut}")


# =============================================================================
# 6. 写结果文件
# =============================================================================
def fmt_pair_repr(m):
    return sorted(mask_to_frozenset(m), key=str)


with io.open(OUT_PATH, "w", encoding="utf-8") as fh:
    fh.write("=" * 78 + "\n")
    fh.write("第一节 · 结论（本轮第一优先产出）\n")
    fh.write("=" * 78 + "\n\n")

    fh.write("--- 复现闸 ---\n")
    fh.write(f"  自检 S=全集: {'PASS' if gate0_full else 'FAIL'}\n")
    fh.write(f"  galois 500 随机子集对账: {'PASS' if gate0_galois else 'FAIL'}\n")
    fh.write(f"  闸A (P8, 3025对, 分解vs暴力逐对): {'PASS' if gateA_pass else 'FAIL'}\n")
    fh.write(f"  闸B (全14位随机200对, 分解vs暴力逐对): {'PASS' if gateB_pass else 'FAIL'}\n")
    fh.write(f"  全部复现闸: {'PASS' if gates_all else 'FAIL'}\n\n")

    fh.write("--- 件1 · W^3_8 全 14 位分布表 ---\n")
    if gates_all:
        fh.write(f"  (A,B) 无序对总数 = {n_pairs_total}\n")
        fh.write("  (proj_0,proj_1,proj_2,new_1,new_2,new_3) : 个数\n")
        for key in sorted(records1_dist.keys()):
            fh.write(f"    {key} : {records1_dist[key]}\n")
        fh.write(f"\n  恰一个 proj_k=2、其余 proj=0、new_1=1、其余 new=0 的成员数 = "
                  f"{len(signature_members)}\n")
        if len(signature_members) <= 50:
            for (mA, mB, kidx) in signature_members:
                fh.write(f"    proj_{kidx}=2  A={fmt_pair_repr(mA)}  B={fmt_pair_repr(mB)}\n")
        else:
            grp = Counter()
            for (mA, mB, kidx) in signature_members:
                A_bits = [i for i in range(NV) if (mA >> i) & 1]
                B_bits = [i for i in range(NV) if (mB >> i) & 1]
                union_bits = set(A_bits) | set(B_bits)
                n_body = len(union_bits & set(P8_bits))
                n_face = len(union_bits & faceaxis_bits)
                sizeA = len(A_bits)
                sizeB = len(B_bits)
                szkey = tuple(sorted([sizeA, sizeB]))
                grp[(szkey, n_body, n_face)] += 1
            fh.write("  （成员数>50，按 (|A|,|B| 排序对) x 体对角位数 x 面轴位数 分组计数）：\n")
            for key in sorted(grp.keys()):
                fh.write(f"    |A|,|B|={key[0]}  体对角位数(A∪B)={key[1]}  面轴位数(A∪B)={key[2]}  : {grp[key]}\n")

        # T+/T- 所在类的大小
        mA_t = 0
        for v in T_plus:
            mA_t |= (1 << vertex_bit[v])
        mB_t = 0
        for v in T_minus:
            mB_t |= (1 << vertex_bit[v])
        tp_readout = pair_readout(mA_t, mB_t)
        tp_class_size = records1_dist.get(tp_readout, 0)
        fh.write(f"\n  T+/T- 读数 = {tp_readout}；所在类(相同6元组)的大小 = {tp_class_size}\n")
    else:
        fh.write("  ⬜ 未判：复现闸未全过，未做全 14 位穷举（见下方复现闸小节）\n")

    fh.write("\n--- 件2 · Aut(K1) 与轨道分解 ---\n")
    fh.write(f"  重算签名对数 = {len(sig168)} (期望168)\n")
    fh.write(f"  |Aut(K1)| = {len(autK1)}\n")
    fh.write(f"  轨道个数 = {len(orbits)}\n")
    for i, o in enumerate(sorted(orbits, key=len, reverse=True)):
        stab = len(autK1) // len(o) if len(o) else 0
        fh.write(f"    轨道{i+1}: 大小={len(o)}  稳定子阶={stab}\n")
    fh.write(f"  |GL(3,2)| = {len(GL32)}\n")
    fh.write(f"  GL(3,2) 是否保 168 个 (A,B) 的集合: {'是' if gl32_preserves else '否'}"
              f"{'' if gl32_preserves else '，跑出组合数=' + str(outside_count)}\n")
    fh.write(f"  （附加）GL(3,2)∩Aut(K1) 的个数 = {gl32_in_aut}\n")

    fh.write("\n" + "=" * 78 + "\n")
    fh.write("第二节 · 复现闸详情 / 未判条目 / 观察 / 用时\n")
    fh.write("=" * 78 + "\n")
    for line in _LOG:
        fh.write(line + "\n")

    fh.write("\n--- 观察（不据此改算法，仅记录） ---\n")
    fh.write("  1. new_1 的闭式 c(A)+c(B)-1（非独立锥情形下的 c(A)+c(B)-2）是本脚本\n")
    fh.write("     从 full_analysis 的位掩码结构逐步手动追踪推出，不是先验假设；\n")
    fh.write("     复现闸若 PASS 则视为该推导被数值证实，不代表已有解析证明整理进\n")
    fh.write("     product/ 的资格（解释与整理不在本脚本辖域）。\n")
    fh.write("  2. GL(3,2) 与 Aut(K1) 的重合个数（附加读数）如果远小于 168，暗示 K1\n")
    fh.write("     的第二组 7 张面 second_set 打破了纯 Fano 对称，但这只是读数，机制\n")
    fh.write("     解释不在本脚本辖域。\n")

    fh.write("\n--- 未判条目 ---\n")
    if _UNJUDGED:
        for tag, reason in _UNJUDGED:
            fh.write(f"  [{tag}] {reason}\n")
    else:
        fh.write("  (无)\n")

log(f"\n结果已写入 {OUT_PATH}")
