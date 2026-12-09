# -*- coding: utf-8 -*-
"""
how_the_W2_168_split_by_parity_and_rank.py

算什么：对 W^2_1 单份复形 K1 (K7 环面单份拷贝, V=7,E=21,F=14) 里那 168 个签名对
(A,B)（定义：K1 顶点集 {1..7} 的全部无序、不相交、非空子集对，且满足
is_the_front_end_unique_on_all_fourteen.py 里 sig168 的拓扑签名 proj/new 判据），
逐个算纯组合读数（顶点 i 读作 E7[i] ∈ F2^3 的位向量）：重量奇偶构成、XOR 和、
是否 AG(3,2) 仿射平面、F2 秩、可达性 A→B/B→A、是否含 Fano 线。全部精确整数，
不涉几何、不涉 R^3 坐标。

辖域：只算、只报读数。读数的解释、对框架文档的改动不在本脚本
范围内。判据结构性不在证据面内的条目，标 unjudged，不算失败。

复现闸（不过就停，不调算法让它过）：
  - 168 个签名对重算数目 == 168
  - Aut(K1) 作用在 168 个对上的轨道分解 == 6 条，大小 {42,42,42,21,14,7}
sig168 与 Aut(K1)/轨道的算法逐字复用 is_the_front_end_unique_on_all_fourteen.py
（该脚本又 verbatim 复用 which_two_sets_does_the_new_point_cone.py 的 K1 构造），
本脚本用 exec 源码切片复用，不重新转录坐标/判据。
"""
import io
import itertools
import time
from collections import Counter

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT_PATH = BASE + "/how_the_W2_168_split_by_parity_and_rank_results.txt"
SRC_PATH = BASE + "/which_two_sets_does_the_new_point_cone.py"

_LOG = []
_UNJUDGED = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


def note_unjudged(tag, reason):
    _UNJUDGED.append((tag, reason))
    log(f"  \u2b1c 未判 [{tag}]: {reason}")


# =============================================================================
# 0. verbatim 复用：K1 构造 + 通用拓扑工具（仅用来重算 sig168 与 Aut(K1)/轨道这
#    两件"复现闸"；168 个对确定之后，正文的组合读数不再需要这些工具）。
# =============================================================================
_src = io.open(SRC_PATH, encoding="utf-8").read()
_UTIL_BEGIN = _src.index("\nimport io\n") + 1
_UTIL_END = _src.index("# Complex 1: W^3_8")
_ns = {}
exec(compile(_src[_UTIL_BEGIN:_UTIL_END], "which_two_sets_utils", "exec"), _ns)
(induced_subcomplex, build_new_cells, full_analysis, enumerate_disjoint_pairs,
 proj_new_from_res) = (
    _ns["induced_subcomplex"], _ns["build_new_cells"], _ns["full_analysis"],
    _ns["enumerate_disjoint_pairs"], _ns["proj_new_from_res"])

_C2_BEGIN = _src.index("# Complex 2: W^2_1")
_C2_END = _src.index("# Complex 3: W^1")
_ns2 = dict(_ns)
_ns2["itertools"] = itertools
exec(compile(_src[_C2_BEGIN:_C2_END], "which_two_sets_complex2", "exec"), _ns2)
E7, verts7 = _ns2["E7"], _ns2["verts7"]
V2, E2, F2f = _ns2["V2"], _ns2["E2"], _ns2["F2f"]
K2_cells, K2_index, K2_ncells = _ns2["K2_cells"], _ns2["K2_index"], _ns2["K2_ncells"]
dK2, rK2, betti_K2 = _ns2["dK2"], _ns2["rK2"], _ns2["betti_K2"]
assert len(V2) == 7 and len(E2) == 21 and len(F2f) == 14
log(f"复用 W^2_1：V={len(V2)} E={len(E2)} F={len(F2f)} betti_K1={betti_K2}")
log(f"E7 = {E7}")

# --- 重算 sig168（逐字沿用 is_the_front_end_unique_on_all_fourteen.py 的判据）---
t0 = time.time()
pairs_2 = enumerate_disjoint_pairs(V2)
log(f"7 个标号不相交非空(无序)对总数 = {len(pairs_2)} (期望 966)")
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
log(f"重算用时 = {time.time()-t0:.1f}s ; 签名对数 = {len(sig168)} (期望 168)")
gate_168 = len(sig168) == 168
log(f"复现闸 168 == {len(sig168)} : {'PASS' if gate_168 else 'FAIL'}")
if not gate_168:
    note_unjudged("gate:168", f"重算得 {len(sig168)}，与预期 168 不符，按指令停下")


def pair_key(A, B):
    return tuple(sorted([tuple(sorted(A)), tuple(sorted(B))]))


sig168_keys = sorted(set(pair_key(A, B) for (A, B) in sig168))

# --- 重算 Aut(K1)（7 个顶点全部 5040 个置换，筛出把 14 张面映到自身的） ---
F2f_set = set(F2f)
t0 = time.time()
autK1 = []
for perm in itertools.permutations(verts7):
    pmap = dict(zip(verts7, perm))
    img = set(frozenset(pmap[v] for v in f) for f in F2f)
    if img == F2f_set:
        autK1.append(pmap)
log(f"Aut(K1) 穷举 5040 个置换，用时 = {time.time()-t0:.1f}s ; |Aut(K1)| = {len(autK1)}")

# --- Aut(K1) 在 168 个签名对上的轨道分解 ---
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
orbit_sizes = sorted((len(o) for o in orbits), reverse=True)
log(f"Aut(K1) 在 168 个签名对上的轨道个数 = {len(orbits)} ; 大小 = {orbit_sizes}")
gate_orbits = (len(orbits) == 6 and orbit_sizes == [42, 42, 42, 21, 14, 7])
log(f"复现闸 6 条轨道 {{42,42,42,21,14,7}} : {'PASS' if gate_orbits else 'FAIL'}")
if not gate_orbits:
    note_unjudged("gate:orbits", f"重算轨道={orbit_sizes}，与预期不符，按指令停下")

gate_all = gate_168 and gate_orbits


# =============================================================================
# 1. 纯组合读数（不再需要拓扑工具，只用 E7 / F2^3 位向量运算）。
# =============================================================================
def xor3(a, b):
    return tuple(x ^ y for x, y in zip(a, b))


def xor_sum(vecs):
    s = (0, 0, 0)
    for v in vecs:
        s = xor3(s, v)
    return s


def weight(v):
    return sum(v)


def rank_f2_3(vecs):
    """F2^3 中一组向量张成子空间的维数（0..3），手写高斯消元。
    pivot_basis: pivot 位(0/1/2) -> 该 pivot 下的基向量（最高置位固定为 pivot，
    严格行阶梯，不是"随手找一个共同置位就消"——后者不保证收敛到 0，会把线性相关
    的向量组误判成满秩。"""
    def highest_bit(v):
        for bit in range(3):
            if v[bit] == 1:
                return bit
        return None

    pivot_basis = {}
    for v in vecs:
        cur = v
        while True:
            hb = highest_bit(cur)
            if hb is None:
                break
            if hb in pivot_basis:
                cur = xor3(cur, pivot_basis[hb])
            else:
                pivot_basis[hb] = cur
                break
    return len(pivot_basis)


def rank_aff_f2_3(vecs):
    """F2^3 中一组向量的仿射张成维数（affine hull 的维数，0..3），与向量顺序、
    参照点选取无关：取任一 v0 in vecs，rank_aff := rank_lin({v xor v0 : v in vecs})。
    对空集约定为 -1（无点，无仿射维数）；单点集为 0。"""
    if not vecs:
        return -1
    v0 = vecs[0]
    diffs = [xor3(v, v0) for v in vecs[1:]]
    return rank_f2_3(diffs)


def is_affine_plane(vec_set):
    """AG(3,2) 仿射平面判据（按指令字面定义）：4 点且 XOR 和为 0。"""
    vs = list(vec_set)
    return len(vs) == 4 and xor_sum(vs) == (0, 0, 0)


ZERO = (0, 0, 0)
label_of_vec = {v: k for k, v in E7.items()}

# 7 条 Fano 线（3 点 xor 和为 0），沿用 is_the_front_end_unique... 的算法重算一遍
fano_lines_check = []
for i, j, k in itertools.combinations(verts7, 3):
    if xor3(xor3(E7[i], E7[j]), E7[k]) == ZERO:
        fano_lines_check.append(frozenset((i, j, k)))
gate_fano7 = len(fano_lines_check) == 7
log(f"复现闸 Fano 线数 == 7 : {'PASS' if gate_fano7 else 'FAIL'} (重算={len(fano_lines_check)})")


def is_fano_line(label_set):
    vs = [E7[x] for x in label_set]
    return len(vs) == 3 and xor_sum(vs) == ZERO


def contains_fano_line(label_set):
    for line in fano_lines_check:
        if line.issubset(label_set):
            return True
    return False


def reachable(label_set):
    """{a xor a' : a != a' in label_set} 映回标号（7 点非零向量与 1..7 一一对应，
    a xor a' 对 a!=a' 恒非零，故恒落在 7 点集合内，此处仍显式取交集以贴合定义）。"""
    labs = list(label_set)
    out = set()
    for a, b in itertools.combinations(labs, 2):
        v = xor3(E7[a], E7[b])
        if v in label_of_vec:
            out.add(label_of_vec[v])
    return out


def analyze_pair(A, B):
    A, B = frozenset(A), frozenset(B)
    vA, vB = [E7[x] for x in A], [E7[x] for x in B]
    union7 = (A | B) == frozenset(verts7)
    wA_odd = sum(1 for x in A if weight(E7[x]) % 2 == 1)
    wA_even = len(A) - wA_odd
    wB_odd = sum(1 for x in B if weight(E7[x]) % 2 == 1)
    wB_even = len(B) - wB_odd
    xsA, xsB = xor_sum(vA), xor_sum(vB)
    apA, apB = is_affine_plane(vA), is_affine_plane(vB)
    apA0 = is_affine_plane(vA + [ZERO])
    apB0 = is_affine_plane(vB + [ZERO])
    rA, rB = rank_f2_3(vA), rank_f2_3(vB)
    rAB = rank_f2_3(vA + vB)
    rA_aff, rB_aff = rank_aff_f2_3(vA), rank_aff_f2_3(vB)
    RA, RB = reachable(A), reachable(B)
    A_to_B = B.issubset(RA)
    B_to_A = A.issubset(RB)
    flineA = is_fano_line(A)
    flineB = is_fano_line(B)
    cflineA = contains_fano_line(A)
    cflineB = contains_fano_line(B)
    # 全 A/全 B 是否各自恰为一个奇/偶权重类（{1,2,4,7} 或 {3,5,6}，任一顺序）
    odd_class = frozenset(x for x in verts7 if weight(E7[x]) % 2 == 1)
    even_class = frozenset(x for x in verts7 if weight(E7[x]) % 2 == 0)
    parity_split = (A == odd_class and B == even_class) or (A == even_class and B == odd_class)
    return dict(
        A=A, B=B, sizeA=len(A), sizeB=len(B), union7=union7,
        wA_odd=wA_odd, wA_even=wA_even, wB_odd=wB_odd, wB_even=wB_even,
        xsA=xsA, xsB=xsB, apA=apA, apB=apB, apA0=apA0, apB0=apB0,
        rA=rA, rB=rB, rAB=rAB, rA_aff=rA_aff, rB_aff=rB_aff,
        A_to_B=A_to_B, B_to_A=B_to_A,
        flineA=flineA, flineB=flineB, cflineA=cflineA, cflineB=cflineB,
        parity_split=parity_split,
    )


records = [analyze_pair(A, B) for (A, B) in sig168_keys]

# =============================================================================
# 1b. 全 966 个不相交非空无序对的基准率（不限于拓扑签名 168）：同样的可达组合
#     (A->B, B->A)，按 (min,max) 尺寸分组，与 168 并排比较。纯组合，用 pairs_2
#     （enumerate_disjoint_pairs(V2) 已产出的 966 对，无需拓扑机器）。
# =============================================================================
def reach_only(A, B):
    A, B = frozenset(A), frozenset(B)
    RA, RB = reachable(A), reachable(B)
    return B.issubset(RA), A.issubset(RB)


all966_keys = sorted(set(pair_key(A, B) for (A, B) in pairs_2))
gate_966 = len(all966_keys) == 966
log(f"复现闸 966 == {len(all966_keys)} : {'PASS' if gate_966 else 'FAIL'}")

records_966 = []
for (A, B) in all966_keys:
    a2b, b2a = reach_only(A, B)
    sA, sB = len(A), len(B)
    records_966.append(dict(A=A, B=B, sizeA=sA, sizeB=sB, A_to_B=a2b, B_to_A=b2a))

sig168_key_set = set(sig168_keys)


def size_group(rec):
    return (min(rec["sizeA"], rec["sizeB"]), max(rec["sizeA"], rec["sizeB"]))


def exactly_one(rec):
    return rec["A_to_B"] != rec["B_to_A"]


def bigger_covers_smaller(rec):
    """尺寸不等时：较大集合的两两 XOR 闭包是否覆盖较小集合。尺寸相等时未定义
    （谁是"较大"不可数地确定），返回 None，由调用方按"尺寸相等单列"处理。"""
    if rec["sizeA"] > rec["sizeB"]:
        return rec["A_to_B"]
    if rec["sizeB"] > rec["sizeA"]:
        return rec["B_to_A"]
    return None


groups_966 = sorted(set(size_group(r) for r in records_966))
baseline_table = []  # (group, n168, n966, ratio168, ratio966, cover168, cover966, note)
for g in groups_966:
    recs_g_966 = [r for r in records_966 if size_group(r) == g]
    recs_g_168 = [r for r in records if (min(r["sizeA"], r["sizeB"]), max(r["sizeA"], r["sizeB"])) == g]
    n966 = len(recs_g_966)
    n168 = len(recs_g_168)
    eo_966 = sum(1 for r in recs_g_966 if exactly_one(r))
    eo_168 = sum(1 for r in recs_g_168 if exactly_one(r))
    if g[0] == g[1]:
        # 尺寸相等：不定义"较大覆盖较小"，单列 A_to_B / B_to_A 各自比例
        a2b_966 = sum(1 for r in recs_g_966 if r["A_to_B"])
        b2a_966 = sum(1 for r in recs_g_966 if r["B_to_A"])
        a2b_168 = sum(1 for r in recs_g_168 if r["A_to_B"])
        b2a_168 = sum(1 for r in recs_g_168 if r["B_to_A"])
        note = (f"尺寸相等,单列: 966 A->B={a2b_966}/{n966} B->A={b2a_966}/{n966} ; "
                f"168 A->B={a2b_168}/{n168 if n168 else 0} B->A={b2a_168}/{n168 if n168 else 0}")
        cover168 = cover966 = None
    else:
        cv_966 = sum(1 for r in recs_g_966 if bigger_covers_smaller(r))
        cv_168 = sum(1 for r in recs_g_168 if bigger_covers_smaller(r))
        cover966 = (cv_966, n966)
        cover168 = (cv_168, n168)
        note = ""
    baseline_table.append(dict(
        group=g, n168=n168, n966=n966,
        eo168=eo_168, eo966=eo_966,
        cover168=cover168, cover966=cover966, note=note,
    ))

R1_pass = sum(t["eo168"] for t in baseline_table) == 168 and \
    all(t["n168"] == 0 or t["eo168"] == t["n168"] for t in baseline_table)

# =============================================================================
# 2. Q1 复现闸：({1,2,4,7},{3,5,6}) 单例核验
# =============================================================================
q1_key = pair_key(frozenset([1, 2, 4, 7]), frozenset([3, 5, 6]))
q1_in_168 = q1_key in set(sig168_keys)
if q1_in_168:
    r = analyze_pair(frozenset(q1_key[0]), frozenset(q1_key[1]))
    # 按定义对齐 A={1,2,4,7} B={3,5,6}（若 pair_key 顺序相反则互换读数）
    if r["A"] == frozenset([1, 2, 4, 7]):
        rA, rB, A2B, B2A = r["rA"], r["rB"], r["A_to_B"], r["B_to_A"]
    else:
        rA, rB, A2B, B2A = r["rB"], r["rA"], r["B_to_A"], r["A_to_B"]
    q1_pass = (r["sizeA"] + r["sizeB"] == 7 and r["union7"] and
               {r["sizeA"], r["sizeB"]} == {4, 3} and
               rA == 3 and rB == 2 and A2B and not B2A)
else:
    q1_pass = False

# =============================================================================
# 3. Q2：并非全部 168 个都是奇偶二分（该结构只占少数轨道）
# =============================================================================
n_parity_split = sum(1 for r in records if r["parity_split"])
q2_pass = 0 < n_parity_split < 168

# =============================================================================
# 4. 证伪臂：把 E7 标号换成一个非线性随机置换，重算第2-4项，奇偶类二分计数应变化
# =============================================================================
import random
random.seed(20260923)
perm_labels = list(verts7)
random.shuffle(perm_labels)
RELABEL = dict(zip(verts7, perm_labels))  # 旧标号 -> 新标号（对向量的映射不再是线性的
# ，因为 E7 的向量结构固定，而标号被重新打乱，标号与向量的对应关系改变，破坏 F2 结构）
E7_shuffled = {RELABEL[k]: v for k, v in E7.items()}
log(f"证伪臂：标号置换 RELABEL = {RELABEL}")


def analyze_pair_shuffled(A, B):
    A, B = frozenset(A), frozenset(B)
    vA, vB = [E7_shuffled[x] for x in A], [E7_shuffled[x] for x in B]
    wA_odd = sum(1 for x in A if weight(E7_shuffled[x]) % 2 == 1)
    wB_odd = sum(1 for x in B if weight(E7_shuffled[x]) % 2 == 1)
    odd_class = frozenset(x for x in verts7 if weight(E7_shuffled[x]) % 2 == 1)
    even_class = frozenset(x for x in verts7 if weight(E7_shuffled[x]) % 2 == 0)
    parity_split = (A == odd_class and B == even_class) or (A == even_class and B == odd_class)
    rA, rB = rank_f2_3(vA), rank_f2_3(vB)
    return dict(parity_split=parity_split, rA=rA, rB=rB)


records_shuf = [analyze_pair_shuffled(A, B) for (A, B) in sig168_keys]
n_parity_split_shuf = sum(1 for r in records_shuf if r["parity_split"])
falsify_pass = (n_parity_split_shuf != n_parity_split)
log(f"证伪臂：原标号奇偶二分计数={n_parity_split} ; 置换后={n_parity_split_shuf} ; "
    f"应不同 : {'PASS(确实依赖F2结构)' if falsify_pass else 'FAIL(读数与F2结构无关，需报告)'}")

# =============================================================================
# 5. 汇总：按 Aut(K1) 6 条轨道分组，代表元逐项打印；分布表（全量 + 按轨道）
# =============================================================================
orbit_list = sorted(orbits, key=len, reverse=True)
orbit_of_key = {}
for i, o in enumerate(orbit_list):
    for k in o:
        orbit_of_key[k] = i

rec_by_key = {pair_key(r["A"], r["B"]): r for r in records}


def fmt_bool(b):
    return "T" if b else "F"


def fmt_rec(key, r):
    A, B = key
    return (f"A={list(A)} B={list(B)} |A|={r['sizeA']} |B|={r['sizeB']} "
            f"union7={fmt_bool(r['union7'])} | "
            f"wA(odd/even)={r['wA_odd']}/{r['wA_even']} wB(odd/even)={r['wB_odd']}/{r['wB_even']} | "
            f"xsA={r['xsA']} xsB={r['xsB']} apA={fmt_bool(r['apA'])} apB={fmt_bool(r['apB'])} "
            f"apA+0={fmt_bool(r['apA0'])} apB+0={fmt_bool(r['apB0'])} | "
            f"rank_lin(A,B,AB)={r['rA']},{r['rB']},{r['rAB']} "
            f"rank_aff(A,B)={r['rA_aff']},{r['rB_aff']} | "
            f"A->B={fmt_bool(r['A_to_B'])} B->A={fmt_bool(r['B_to_A'])} | "
            f"flineA={fmt_bool(r['flineA'])} flineB={fmt_bool(r['flineB'])} "
            f"cflineA={fmt_bool(r['cflineA'])} cflineB={fmt_bool(r['cflineB'])} | "
            f"parity_split={fmt_bool(r['parity_split'])}")


# 按 (rank A, rank B) 分布（无序对，取 sorted tuple 以免 A/B 命名任意性造成重复计数分裂）
rank_pair_dist = Counter()
for r in records:
    rank_pair_dist[tuple(sorted([r["rA"], r["rB"]]))] += 1
rank_aff_pair_dist = Counter()
for r in records:
    rank_aff_pair_dist[tuple(sorted([r["rA_aff"], r["rB_aff"]]))] += 1

# A->B / B->A 四种组合计数
reach_combo_dist = Counter()
for r in records:
    reach_combo_dist[(r["A_to_B"], r["B_to_A"])] += 1

size_dist = Counter((min(r["sizeA"], r["sizeB"]), max(r["sizeA"], r["sizeB"])) for r in records)
union7_count = sum(1 for r in records if r["union7"])
apA_count = sum(1 for r in records if r["apA"])
apB_count = sum(1 for r in records if r["apB"])
apA0_count = sum(1 for r in records if r["apA0"])
apB0_count = sum(1 for r in records if r["apB0"])
flineA_count = sum(1 for r in records if r["flineA"])
flineB_count = sum(1 for r in records if r["flineB"])
cflineA_count = sum(1 for r in records if r["cflineA"])
cflineB_count = sum(1 for r in records if r["cflineB"])

# =============================================================================
# 6. 写结果文件
# =============================================================================
with io.open(OUT_PATH, "w", encoding="utf-8") as fh:
    fh.write("how_the_W2_168_split_by_parity_and_rank — 结果\n")
    fh.write("=" * 78 + "\n")
    fh.write("辖域：纯组合、精确整数，不涉几何。只算只报，解读交给主线程。\n\n")

    fh.write("--- 预注册 ---\n")
    fh.write(f"Q1 (单例复现闸 {{1,2,4,7}}/{{3,5,6}}, 按 rank_lin 判): "
              f"{'PASS' if q1_pass else 'FAIL'}\n")
    fh.write(f"Q2 (并非全部168个都是奇偶二分, 0<n<168): {'PASS' if q2_pass else 'FAIL'} "
              f"(n_parity_split={n_parity_split}/168)\n")
    fh.write(f"证伪臂 (随机置换标号后奇偶二分计数应变化): "
              f"{'PASS' if falsify_pass else 'FAIL'} "
              f"(原={n_parity_split}, 置换后={n_parity_split_shuf}, RELABEL={RELABEL})\n")
    fh.write(f"R1 (168 内「恰单向」==168/168, 复现上一轮): {'PASS' if R1_pass else 'FAIL'} "
              f"(合计 {sum(t['eo168'] for t in baseline_table)}/168)\n")
    fh.write("R2 (主线程预测，不设 PASS/FAIL")
    fh.write("): min<=2 的尺寸组 966 内「恰单向」比例应接近 168 组的比例"
              "（由尺寸逼出）；(3,4) 组有无分辨力，不预测方向——见下方基准率表\n\n")

    fh.write("--- rank 定义更正（第二轮）---\n")
    fh.write("第一轮 rank_f2_3 的高斯消元没有为每个基向量固定 pivot 位，"
              "遇到线性相关的向量组不保证消到 0，会把秩误判偏高（甚至能报出 >3，"
              "在 F2^3 里这本身就是不可能值，例如 {1,2,4,6} 曾被误判秩为 4）。"
              "已改为标准 pivot 消元（rank_f2_3，即下表 rank_lin，0..3，与顺序无关）。\n")
    fh.write("第二轮另加 rank_aff：仿射张成维数（affine hull 维数），"
              "取任一参照点 v0 属于该集合，rank_aff := rank_lin({v xor v0})，"
              "与参照点选取、元素顺序无关，值域 -1(空集)/0(单点)/1/2/3。"
              "⚠ 这不是字面保留第一轮那个 buggy 数值——那个数值本身就不是任何"
              "参照点/顺序不变的量（同一集合换个枚举顺序会给出不同结果，且能超出"
              "3 维环境的合法秩上界），无法作为一个可信字段原样保留；"
              "rank_aff 是能对应上「仿射」这个名字的、唯一有明确定义的量。\n\n")

    fh.write("--- 复现闸 ---\n")
    fh.write(f"7 顶点不相交非空无序对总数 = {len(pairs_2)} (期望 966)\n")
    fh.write(f"重算 sig168 数目 = {len(sig168)} (期望 168) : {'PASS' if gate_168 else 'FAIL'}\n")
    fh.write(f"重算全量 966 键数目 = {len(all966_keys)} (期望 966) : "
              f"{'PASS' if gate_966 else 'FAIL'}\n")
    fh.write(f"|Aut(K1)| = {len(autK1)}\n")
    fh.write(f"轨道个数 = {len(orbits)} 大小 = {orbit_sizes} "
              f"(期望 6 条 {{42,42,42,21,14,7}}) : {'PASS' if gate_orbits else 'FAIL'}\n")
    fh.write(f"重算 Fano 线数 = {len(fano_lines_check)} (期望 7) : "
              f"{'PASS' if gate_fano7 else 'FAIL'}\n")
    fh.write(f"总闸: "
              f"{'PASS，继续正文' if gate_all and gate_fano7 and gate_966 else 'FAIL，仅报已算出部分'}\n\n")

    fh.write("--- 基准率：168 内 vs 966 内（同 (min,max) 尺寸组并排）---\n")
    fh.write("列: 尺寸组(min,max) | n(168) | n(966) | 恰单向168/n168 | 恰单向966/n966 | "
              "较大覆盖较小: 168 / 966（尺寸相等组无此列，改列 A->B/B->A 各自比例）\n")
    for t in baseline_table:
        g = t["group"]
        r168 = f"{t['eo168']}/{t['n168']}" if t["n168"] else "n/a(0)"
        r966 = f"{t['eo966']}/{t['n966']}"
        if t["cover168"] is None:
            fh.write(f"  {g}: n168={t['n168']} n966={t['n966']} "
                      f"恰单向168={r168} 恰单向966={r966} | {t['note']}\n")
        else:
            c168 = f"{t['cover168'][0]}/{t['cover168'][1]}" if t['cover168'][1] else "n/a(0)"
            c966 = f"{t['cover966'][0]}/{t['cover966'][1]}"
            fh.write(f"  {g}: n168={t['n168']} n966={t['n966']} "
                      f"恰单向168={r168} 恰单向966={r966} | "
                      f"较大覆盖较小168={c168} 较大覆盖较小966={c966}\n")
    fh.write("\n")

    if not (gate_all and gate_fano7):
        fh.write("\u2b1c 复现闸未全过，正文按指令仍照算已得数据，但结论不可信，见上。\n\n")

    fh.write("--- 按 Aut(K1) 轨道分组：每条轨道取一个代表逐项打印 ---\n")
    for i, o in enumerate(orbit_list):
        rep_key = sorted(o)[0]
        r = rec_by_key[rep_key]
        fh.write(f"轨道{i+1} (大小={len(o)}, 稳定子阶={len(autK1)//len(o)}):\n")
        fh.write(f"  代表 {fmt_rec(rep_key, r)}\n")
    fh.write("\n")

    fh.write("--- 分布表：全量 168 ---\n")
    fh.write(f"|A|,|B| (min,max) 分布: {dict(sorted(size_dist.items()))}\n")
    fh.write(f"A⊔B==全部7点 的成员数: {union7_count}/168\n")
    fh.write(f"apA (A为仿射平面) 计数: {apA_count}/168 ; apB: {apB_count}/168\n")
    fh.write(f"apA∪{{0}} 为仿射平面 计数: {apA0_count}/168 ; apB∪{{0}}: {apB0_count}/168\n")
    fh.write(f"flineA (A恰为Fano线) 计数: {flineA_count}/168 ; flineB: {flineB_count}/168\n")
    fh.write(f"cflineA (A含Fano线) 计数: {cflineA_count}/168 ; cflineB: {cflineB_count}/168\n")
    fh.write(f"(rank_lin A,B) 无序分布: {dict(sorted(rank_pair_dist.items()))}\n")
    fh.write(f"(rank_aff A,B) 无序分布: {dict(sorted(rank_aff_pair_dist.items()))}\n")
    fh.write(f"(A->B, B->A) 四组合分布: "
              f"{{ {', '.join(f'{k}: {v}' for k, v in sorted(reach_combo_dist.items()))} }}\n")
    fh.write(f"奇偶二分 ({{1,2,4,7}}/{{3,5,6}} 或反序) 成员数: {n_parity_split}/168\n\n")

    fh.write("--- 分布表：按轨道 ---\n")
    for i, o in enumerate(orbit_list):
        keys = sorted(o)
        recs_o = [rec_by_key[k] for k in keys]
        size_dist_o = Counter((min(r["sizeA"], r["sizeB"]), max(r["sizeA"], r["sizeB"])) for r in recs_o)
        rank_dist_o = Counter(tuple(sorted([r["rA"], r["rB"]])) for r in recs_o)
        reach_dist_o = Counter((r["A_to_B"], r["B_to_A"]) for r in recs_o)
        parity_o = sum(1 for r in recs_o if r["parity_split"])
        fh.write(f"轨道{i+1} (大小={len(o)}): size={dict(size_dist_o)} "
                  f"rank(A,B)={dict(rank_dist_o)} reach(A->B,B->A)={dict(reach_dist_o)} "
                  f"parity_split={parity_o}\n")
    fh.write("\n")

    fh.write("--- 全部 168 个成员逐条读数 ---\n")
    for k in sig168_keys:
        r = rec_by_key[k]
        fh.write(f"[轨道{orbit_of_key[k]+1}] {fmt_rec(k, r)}\n")
    fh.write("\n")

    if _UNJUDGED:
        fh.write("--- 未判条目 ---\n")
        for tag, reason in _UNJUDGED:
            fh.write(f"  \u2b1c [{tag}] {reason}\n")
        fh.write("\n")

    fh.write("--- 日志 ---\n")
    for line in _LOG:
        fh.write(line + "\n")

log(f"\n结果已写入 {OUT_PATH}")
