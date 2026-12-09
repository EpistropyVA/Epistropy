# -*- coding: utf-8 -*-
"""
which_new_wholes_fit_in_three_space.py

算什么：给定 W^3_8 复形 K（V=14: 8 个体对角位 {±1}^3 + 6 个面轴位 ±e_i；
E=72；F=88）与新锥点 O=(0,0,0)，对上一臂 is_the_front_end_unique_on_all_fourteen.py
已筛出的"签名类"15063 个不相交非空顶点对 (A,B)（proj 恰一个=2 其余=0、
new_1=1 其余=0），逐个判定它是否能在 R^3 里"实在化"：把 L=K∪O*K[A]∪O*K[B]
里新增的全部锥胞（O*v 线段 14 个、O*e 三角形 72 个、O*f 四面体 88 个，共 174
个候选锥胞）当作 R^3 里的真实几何单形（顶点坐标取自 K 的既有坐标 + O），检验
① 每个用到的候选锥胞本身是否退化（仿射相关）② 候选锥胞与 K 自身既有胞腔
（不含 K 内部的双层重叠）的相对内部是否相交（除非交集恰为二者公共面）③ 用
到的候选锥胞两两之间是否有相对内部相交（除非交集恰为二者公共面）。全程精确
有理数算术（fractions.Fraction）。

辖域：只算、只报读数。读数的解释、对框架文档的改动不在本
脚本范围内。某个读数"看起来有意义"只写进结果文件的"观察"一栏，不据此改
算法或加推论。会遇到判据结构性不在证据面内的条目，标 unjudged，不算失败。

复形/签名对的坐标与枚举 verbatim 复用 is_the_front_end_unique_on_all_fourteen.py
（exec 源码切片其 0-4 节：复用 K 的顶点/边/面坐标与已验证过的 proj/new 子集
分解判定逻辑），不重新转录坐标、不重新推导 proj_k/new_k 的闭式。复现闸：切片
跑完后，签名成员数必须逐字复现 15063，不过就停，不继续本脚本的几何判定。

===============================================================================
相对内部相交判定的精确算法（本脚本自身新写的部分，不是复用）
===============================================================================
两个单形 (点/线段/三角形/四面体) 的顶点集合分别为 P={p_0..p_{k1-1}}、
Q={q_0..q_{k2-1}}（p_i,q_j ∈ R^3，用 Fraction 存分量）。relint(P) 里的点形如
sum(a_i p_i)，a_i>0，sum a_i=1；relint(Q) 同理用 b_j。relint(P)∩relint(Q)≠∅
当且仅当存在 a_i>0(全部)、b_j>0(全部) 满足
    sum(a_i p_i) - sum(b_j q_j) = 0   (3 个方程，空间维数)
    sum(a_i) = 1
    sum(b_j) = 1
这是一个"是否存在全部分量严格为正的可行解"的线性可行性问题。标准事实（凸性）：
设 P_poly = {x>=0 : Ax=b}（把 a,b 合并成一个非负向量 x，不等式只有 x>=0，
等式是上面 5 行，可能有冗余行），若 P_poly 非空且有界（此处必有界，因为两个
sum=1 的约束把 a_i、b_j 都夹在 [0,1] 里），则 P_poly = conv(顶点集)（有限个
"基可行解"）。若对每个坐标 i，某个顶点在坐标 i 上 >0，则把这些"见证顶点"
（每个坐标各取一个）取算术平均，平均点在该坐标上是这些见证值的均值，因见证
值里至少一项>0、其余>=0，均值>0，且这对全部坐标同时成立（凸组合逐坐标独立）
——故若"每个坐标都有某个顶点使其>0"，则平均点是一个全部坐标同时严格正的可
行点，即 relint∩relint≠∅；反之若某坐标在所有顶点上恒为0，则该坐标在整个
P_poly 上恒为0（凸包内所有点都是顶点的非负组合），不可能严格为正。这就把
"是否存在严格正可行解"化归为"枚举 P_poly 的全部顶点（基可行解），逐坐标检查
是否有顶点取正值"，纯用精确有理数消元实现，不需要一般单纯形法迭代。

基可行解枚举：先用消元找出 5 行方程里线性无关的 r 行（r<=5），再枚举全部
C(n,r) 种"取 r 个变量为基"的组合（n=k1+k2<=8），对每组合解 r×r 方程（若可逆），
若解全部非负则是一个顶点。n<=8、r<=5 使得 C(n,r) 至多 56，逐次判定都很快。

此判定天然处理"公共面除外"：relint 本身按定义不含单形自身的边界（低维面），
若两单形只共享一个公共面（含共享单顶点 O 的情形），该公共面上的点在两个单形
里都不是"全部重心坐标严格为正"的点（至少缺的那些顶点系数必为 0），故不会被
判为相对内部相交——不需要额外写"除非是公共面"的特判分支。

退化判定：线段退化 ⟺ 两端点相同（本文语境下不会发生，O 与 K 顶点不同）；
三角形退化 ⟺ 叉积为零（共线）；四面体退化 ⟺ 混合积(行列式)为零（共面）。
全部用整数叉积/行列式，不引入无谓的 Fraction 开销（K 顶点坐标本身就是整数）。
"""
import io
import itertools
import time
from fractions import Fraction as Fr
from collections import Counter

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT_PATH = BASE + "/which_new_wholes_fit_in_three_space_results.txt"
SRC_PATH = BASE + "/is_the_front_end_unique_on_all_fourteen.py"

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
# 0. exec 源码切片复用上一臂 (is_the_front_end_unique_on_all_fourteen.py) 的
#    0-4 节：K 的坐标(V0/E0/F0/P8/T_plus/T_minus)、vertex_bit、
#    mask_to_frozenset、induced_subcomplex，以及全 14 位穷举得到的
#    signature_members（应为 15063 个）。切到"# 5. 件2"之前，不跑件2/件3
#    （Aut(K1) 等），那些与本脚本无关，跳过以省时间。
# =============================================================================
log("#" * 78)
log("0 · exec 复用上一臂 0-4 节（K 坐标 + 15063 签名成员枚举）")
log("#" * 78)
t0 = time.time()
_src = io.open(SRC_PATH, encoding="utf-8").read()
_CUT = _src.index("# 5. 件2")
_BEGIN = _src.index("\nimport io\n") + 1
_prefix_ns = {}
exec(compile(_src[_BEGIN:_CUT], "prev_arm_0to4", "exec"), _prefix_ns)
t_reuse = time.time() - t0
log(f"exec 切片跑完，用时 = {t_reuse:.1f}s")

V0 = _prefix_ns["V0"]
E0 = _prefix_ns["E0"]
F0 = _prefix_ns["F0"]
P8 = _prefix_ns["P8"]
T_plus = _prefix_ns["T_plus"]
T_minus = _prefix_ns["T_minus"]
vertex_bit = _prefix_ns["vertex_bit"]
mask_to_frozenset = _prefix_ns["mask_to_frozenset"]
signature_members = _prefix_ns["signature_members"]
induced_subcomplex = _prefix_ns["induced_subcomplex"]
gates_all_prev = _prefix_ns["gates_all"]

gate_prev_pass = bool(gates_all_prev)
gate_15063 = len(signature_members) == 15063
log(f"上一臂内部复现闸(子集分解 vs 暴力逐对): {'PASS' if gate_prev_pass else 'FAIL'}")
log(f"复现闸 · 签名成员数 = {len(signature_members)} (期望 15063): "
    f"{'PASS' if gate_15063 else 'FAIL'}")
gates_reuse = gate_prev_pass and gate_15063
log(f"复现闸(汇总): {'PASS' if gates_reuse else 'FAIL —— 按指令停止，不做几何判定'}")


# =============================================================================
# 1. 候选锥胞与 K 自身胞腔的坐标构造（O=(0,0,0)，K 顶点坐标取自 V0 的
#    ('d',±1,±1,±1) / ('a',±1,0,0) 第二个分量起）。
# =============================================================================
def vpoint(v, O=(0, 0, 0)):
    # V0 的元素在上一臂里已经是纯 (x,y,z) 整数坐标（loc_B(b,x)[1:] 在更上游的
    # why_the_rigid_shell_cannot_close_orbit_reading.py 里就已去掉 'd'/'a' 标签），
    # 不需要在这里再切片；直接原样返回。
    return v


O_DEFAULT = (0, 0, 0)


def build_candidates_and_kcells(O_pt):
    """返回 (cand_list, kcell_list)。
    cand_list[i] = (kind, label, points)；kind in {'seg','tri','tet'}；
    label 是 K 里对应的顶点/边/面（1/2/3 个 V0 元素的 frozenset 或单个顶点）；
    points 是该候选锥胞的顶点坐标元组，首元素恒为 O_pt。
    kcell_list[i] 同结构，kind in {'pt','edge','face'}，不含 O。"""
    cand_list = []
    for v in V0:
        cand_list.append(('seg', v, (O_pt, vpoint(v))))
    for e in E0:
        vs = sorted(e, key=str)
        cand_list.append(('tri', e, (O_pt, vpoint(vs[0]), vpoint(vs[1]))))
    for f in F0:
        vs = sorted(f, key=str)
        cand_list.append(('tet', f, (O_pt,) + tuple(vpoint(x) for x in vs)))

    kcell_list = []
    for v in V0:
        kcell_list.append(('pt', v, (vpoint(v),)))
    for e in E0:
        vs = sorted(e, key=str)
        kcell_list.append(('edge', e, tuple(vpoint(x) for x in vs)))
    for f in F0:
        vs = sorted(f, key=str)
        kcell_list.append(('face', f, tuple(vpoint(x) for x in vs)))
    return cand_list, kcell_list


# =============================================================================
# 2. 退化判定（整数叉积/行列式，不用 Fraction）
# =============================================================================
def is_degenerate(points):
    if len(points) == 1:
        return False
    if len(points) == 2:
        p, q = points
        return p == q
    if len(points) == 3:
        p, q, r = points
        v1 = tuple(q[i] - p[i] for i in range(3))
        v2 = tuple(r[i] - p[i] for i in range(3))
        cross = (v1[1] * v2[2] - v1[2] * v2[1],
                 v1[2] * v2[0] - v1[0] * v2[2],
                 v1[0] * v2[1] - v1[1] * v2[0])
        return cross == (0, 0, 0)
    if len(points) == 4:
        p, q, r, s = points
        v1 = tuple(q[i] - p[i] for i in range(3))
        v2 = tuple(r[i] - p[i] for i in range(3))
        v3 = tuple(s[i] - p[i] for i in range(3))
        det = (v1[0] * (v2[1] * v3[2] - v2[2] * v3[1])
               - v1[1] * (v2[0] * v3[2] - v2[2] * v3[0])
               + v1[2] * (v2[0] * v3[1] - v2[1] * v3[0]))
        return det == 0
    raise ValueError(f"unexpected point count {len(points)}")


# =============================================================================
# 3. 相对内部相交判定：精确有理数基可行解枚举（见文件头推导）
# =============================================================================
def build_eq_system(pts1, pts2):
    k1, k2 = len(pts1), len(pts2)
    n = k1 + k2
    A = []
    for d in range(3):
        row = [Fr(pts1[i][d]) for i in range(k1)] + [-Fr(pts2[j][d]) for j in range(k2)]
        A.append(row)
    A.append([Fr(1)] * k1 + [Fr(0)] * k2)
    A.append([Fr(0)] * k1 + [Fr(1)] * k2)
    b = [Fr(0), Fr(0), Fr(0), Fr(1), Fr(1)]
    return A, b, n


def independent_rows(A, b):
    """消元找出线性无关的行（增广），返回 (A_ind, b_ind) 或 (None, None)（不相容）。"""
    n = len(A[0])
    kept = []  # list of (augmented_row, pivot_col)
    for row, bb in zip(A, b):
        cur = list(row) + [bb]
        for krow, kcol in kept:
            if cur[kcol] != 0:
                factor = cur[kcol] / krow[kcol]
                cur = [c - factor * k for c, k in zip(cur, krow)]
        pivot = None
        for j in range(n):
            if cur[j] != 0:
                pivot = j
                break
        if pivot is None:
            if cur[n] != 0:
                return None, None
            continue
        kept.append((cur, pivot))
    A_ind = [r[:n] for r, _ in kept]
    b_ind = [r[n] for r, _ in kept]
    return A_ind, b_ind


def solve_square(Asub, bsub):
    """精确高斯消元解 r×r 方程组，奇异返回 None。"""
    r = len(Asub)
    if r == 0:
        return []
    M = [list(row) + [bsub[i]] for i, row in enumerate(Asub)]
    for col in range(r):
        piv = None
        for row in range(col, r):
            if M[row][col] != 0:
                piv = row
                break
        if piv is None:
            return None
        M[col], M[piv] = M[piv], M[col]
        pivval = M[col][col]
        M[col] = [x / pivval for x in M[col]]
        for row in range(r):
            if row != col and M[row][col] != 0:
                factor = M[row][col]
                M[row] = [a - factor * bb for a, bb in zip(M[row], M[col])]
    return [M[i][r] for i in range(r)]


def find_vertices(A, b, n):
    A_ind, b_ind = independent_rows(A, b)
    if A_ind is None:
        return []
    r = len(A_ind)
    if r == 0:
        return []
    verts = []
    seen = set()
    for cols in itertools.combinations(range(n), r):
        Asub = [[row[c] for c in cols] for row in A_ind]
        sol = solve_square(Asub, b_ind)
        if sol is None:
            continue
        if any(v < 0 for v in sol):
            continue
        x = [Fr(0)] * n
        for c, v in zip(cols, sol):
            x[c] = v
        key = tuple(x)
        if key not in seen:
            seen.add(key)
            verts.append(x)
    return verts


def relint_intersect(pts1, pts2):
    A, b, n = build_eq_system(pts1, pts2)
    verts = find_vertices(A, b, n)
    if not verts:
        return False
    for i in range(n):
        if not any(v[i] > 0 for v in verts):
            return False
    return True


# =============================================================================
# 4. 自测：20+ 个手造对照（相交 / 不相交 / 只交公共面）+ 4 个退化对照
# =============================================================================
def run_self_tests():
    cases = []
    # -- 线段 vs 线段 --
    cases.append(("seg x seg 十字相交", ((-1, 0, 0), (1, 0, 0)), ((0, -1, 0), (0, 1, 0)), True))
    cases.append(("seg 平行不相交", ((0, 0, 0), (1, 0, 0)), ((0, 1, 0), (1, 1, 0)), False))
    cases.append(("seg 只共享端点", ((0, 0, 0), (1, 0, 0)), ((0, 0, 0), (0, 1, 0)), False))
    cases.append(("seg 共线部分重叠", ((0, 0, 0), (2, 0, 0)), ((1, 0, 0), (3, 0, 0)), True))
    # -- 线段 vs 三角形 --
    cases.append(("seg 穿过三角形内部", ((0, 0, -1), (0, 0, 1)),
                  ((-1, -1, 0), (2, 0, 0), (-1, 1, 0)), True))
    cases.append(("seg 只触三角形一个顶点", ((-1, -1, 0), (-1, -1, 5)),
                  ((-1, -1, 0), (2, 0, 0), (-1, 1, 0)), False))
    cases.append(("seg 与三角形共面但在外面", ((5, 5, 0), (6, 6, 0)),
                  ((-1, -1, 0), (2, 0, 0), (-1, 1, 0)), False))
    cases.append(("seg 端点落在三角形边界上（不穿入）", ((1, 0, 0), (1, -1, 0)),
                  ((0, 0, 0), (2, 0, 0), (0, 2, 0)), False))
    # -- 三角形 vs 三角形 --
    cases.append(("tri 共享一条公共边（应算不冲突）",
                  ((0, 0, 0), (2, 0, 0), (0, 2, 0)),
                  ((0, 0, 0), (2, 0, 0), (0, -2, 0)), False))
    cases.append(("tri 横贯相交（不同平面）",
                  ((-2, -2, 0), (2, -2, 0), (0, 2, 0)),
                  ((-2, 0, -2), (2, 0, -2), (0, 0, 2)), True))
    cases.append(("tri 共面重叠",
                  ((0, 0, 0), (4, 0, 0), (0, 4, 0)),
                  ((1, 1, 0), (5, 1, 0), (1, 5, 0)), True))
    cases.append(("tri 共面不相交",
                  ((0, 0, 0), (1, 0, 0), (0, 1, 0)),
                  ((5, 5, 0), (6, 5, 0), (5, 6, 0)), False))
    cases.append(("tri 只共享一个顶点",
                  ((0, 0, 0), (1, 0, 0), (0, 1, 0)),
                  ((0, 0, 0), (-1, 0, 0), (0, -1, 0)), False))
    # -- 三角形 vs 四面体 --
    cases.append(("tri 穿过四面体内部",
                  ((-10, -10, 1), (10, -10, 1), (0, 10, 1)),
                  ((0, 0, 0), (3, 0, 0), (0, 3, 0), (0, 0, 3)), True))
    cases.append(("tri 恰是四面体一个面（应算不冲突）",
                  ((0, 0, 0), (3, 0, 0), (0, 3, 0)),
                  ((0, 0, 0), (3, 0, 0), (0, 3, 0), (0, 0, 3)), False))
    # -- 四面体 vs 四面体 --
    cases.append(("tet 相互穿插重叠",
                  ((0, 0, 0), (4, 0, 0), (0, 4, 0), (0, 0, 4)),
                  ((-1, -1, -1), (3, -1, -1), (-1, 3, -1), (-1, -1, 3)), True))
    cases.append(("tet 相距很远不相交",
                  ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)),
                  ((10, 10, 10), (11, 10, 10), (10, 11, 10), (10, 10, 11)), False))
    cases.append(("tet 恰共享一个面（应算不冲突）",
                  ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)),
                  ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, -1)), False))
    # -- 点 vs 线段 / 三角形 --
    cases.append(("点严格在线段内部", ((Fr(1, 2), 0, 0),), ((0, 0, 0), (1, 0, 0)), True))
    cases.append(("点恰是线段端点（边界，不算）", ((0, 0, 0),), ((0, 0, 0), (1, 0, 0)), False))
    cases.append(("点严格在三角形内部", ((1, 1, 0),),
                  ((0, 0, 0), (4, 0, 0), (0, 4, 0)), True))
    cases.append(("点落在三角形边上（边界，不算）", ((2, 0, 0),),
                  ((0, 0, 0), (4, 0, 0), (0, 4, 0)), False))

    log(f"\n自测：relint_intersect 对照，共 {len(cases)} 例")
    n_pass, fails = 0, []
    for name, p1, p2, expect in cases:
        got = relint_intersect(p1, p2)
        ok = (got == expect)
        n_pass += ok
        if not ok:
            fails.append((name, expect, got))
        log(f"  [{'PASS' if ok else 'FAIL'}] {name}: 期望={expect} 实得={got}")
    log(f"  relint_intersect 自测 {n_pass}/{len(cases)} PASS")

    deg_cases = [
        ("非退化三角形", ((0, 0, 0), (1, 0, 0), (0, 1, 0)), False),
        ("退化三角形(共线)", ((0, 0, 0), (1, 0, 0), (2, 0, 0)), True),
        ("非退化四面体", ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)), False),
        ("退化四面体(共面)", ((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)), True),
    ]
    log(f"\n自测：is_degenerate 对照，共 {len(deg_cases)} 例")
    n_pass_d = 0
    for name, pts, expect in deg_cases:
        got = is_degenerate(pts)
        ok = (got == expect)
        n_pass_d += ok
        log(f"  [{'PASS' if ok else 'FAIL'}] {name}: 期望={expect} 实得={got}")
    log(f"  is_degenerate 自测 {n_pass_d}/{len(deg_cases)} PASS")

    return (n_pass == len(cases)) and (n_pass_d == len(deg_cases)), fails


log("\n" + "#" * 78)
log("1 · 自测（20+ 手造相交/不相交/公共面对照 + 4 退化对照）")
log("#" * 78)
selftest_ok, selftest_fails = run_self_tests()
log(f"\n自测总闸: {'PASS' if selftest_ok else 'FAIL —— 按指令不上真数据'}")


# =============================================================================
# 5. 主计算：对 O=(0,0,0) 预计算 174 候选锥胞 的 退化 / 与K冲突 / 两两冲突，
#    再逐个签名成员判定可实在化。
# =============================================================================
def full_geometry_pass(O_pt, tag):
    """返回 dict，含 degenerate[i], conflict_with_K[i], conflict_pair(i,j) 表，
    以及 cand_list/kcell_list 与按 label 反查的索引。"""
    cand_list, kcell_list = build_candidates_and_kcells(O_pt)
    n_cand = len(cand_list)
    n_k = len(kcell_list)

    t0 = time.time()
    degenerate = [is_degenerate(pts) for (_, _, pts) in cand_list]
    n_deg = sum(degenerate)
    log(f"  [{tag}] 候选锥胞退化数 = {n_deg} / {n_cand}")

    conflict_with_K = [False] * n_cand
    t0 = time.time()
    n_calls_k = 0
    for i, (kind, label, pts) in enumerate(cand_list):
        if degenerate[i]:
            conflict_with_K[i] = True
            continue
        bad = False
        for (kkind, klabel, kpts) in kcell_list:
            n_calls_k += 1
            if relint_intersect(pts, kpts):
                bad = True
                break
        conflict_with_K[i] = bad
    t_k = time.time() - t0
    log(f"  [{tag}] 候选 vs K 自身胞腔：{n_calls_k} 次判定（提前退出），"
        f"用时 = {t_k:.1f}s；与K冲突的候选数 = {sum(conflict_with_K)} / {n_cand}")

    conflict_pair = {}
    t0 = time.time()
    n_calls_pp = 0
    for i in range(n_cand):
        if degenerate[i]:
            continue
        pts_i = cand_list[i][2]
        for j in range(i + 1, n_cand):
            if degenerate[j]:
                continue
            n_calls_pp += 1
            if relint_intersect(pts_i, cand_list[j][2]):
                conflict_pair[(i, j)] = True
    t_pp = time.time() - t0
    log(f"  [{tag}] 候选两两冲突：{n_calls_pp} 对判定，用时 = {t_pp:.1f}s；"
        f"冲突对数 = {len(conflict_pair)}")

    idx_by_vertex = {}
    idx_by_edge = {}
    idx_by_face = {}
    for i, (kind, label, pts) in enumerate(cand_list):
        if kind == 'seg':
            idx_by_vertex[label] = i
        elif kind == 'tri':
            idx_by_edge[label] = i
        elif kind == 'tet':
            idx_by_face[label] = i

    return dict(cand_list=cand_list, kcell_list=kcell_list, degenerate=degenerate,
                conflict_with_K=conflict_with_K, conflict_pair=conflict_pair,
                idx_by_vertex=idx_by_vertex, idx_by_edge=idx_by_edge,
                idx_by_face=idx_by_face)


def needed_cand_indices(A, B, geo):
    """(A,B) 用到的候选锥胞下标集合（A,B 为 V0 元素的可迭代集合）。"""
    E_A, F_A = induced_subcomplex(A, E0, F0)
    E_B, F_B = induced_subcomplex(B, E0, F0)
    idxs = set()
    for v in set(A) | set(B):
        idxs.add(geo['idx_by_vertex'][v])
    for e in set(E_A) | set(E_B):
        idxs.add(geo['idx_by_edge'][e])
    for f in set(F_A) | set(F_B):
        idxs.add(geo['idx_by_face'][f])
    return idxs


def realizable_and_violation_count(idxs, geo):
    """返回 (是否可实在化, 违例的锥胞数, 违例细节列表)。
    违例细节：[(cand_idx, reason), ...]，reason in
    {'degenerate','conflict_with_K','conflict_with_other_new'}（一个候选可能
    同时占多个原因，仍只算它是"一个违例的锥胞"）。"""
    idxs = sorted(idxs)
    bad = {}
    for i in idxs:
        if geo['degenerate'][i]:
            bad.setdefault(i, []).append('degenerate')
        elif geo['conflict_with_K'][i]:
            bad.setdefault(i, []).append('conflict_with_K')
    for a_pos in range(len(idxs)):
        for b_pos in range(a_pos + 1, len(idxs)):
            i, j = idxs[a_pos], idxs[b_pos]
            key = (i, j) if i < j else (j, i)
            if geo['conflict_pair'].get(key, False):
                bad.setdefault(i, []).append('conflict_with_other_new')
                bad.setdefault(j, []).append('conflict_with_other_new')
    ok = (len(bad) == 0)
    return ok, len(bad), bad


results_section = {}
if gates_reuse and selftest_ok:
    log("\n" + "#" * 78)
    log("2 · O=(0,0,0) 主计算：174 候选锥胞的退化/冲突预计算")
    log("#" * 78)
    geo_main = full_geometry_pass(O_DEFAULT, "O=(0,0,0)")

    log("\n" + "#" * 78)
    log("3 · 对 15063 个签名成员逐个判定可实在化")
    log("#" * 78)
    t0 = time.time()
    n_realizable = 0
    realizable_members = []
    viol_hist = Counter()
    for (maskA, maskB, kidx) in signature_members:
        A = mask_to_frozenset(maskA)
        B = mask_to_frozenset(maskB)
        idxs = needed_cand_indices(A, B, geo_main)
        ok, nviol, bad = realizable_and_violation_count(idxs, geo_main)
        viol_hist[nviol] += 1
        if ok:
            n_realizable += 1
            realizable_members.append((A, B))
    t_sweep = time.time() - t0
    log(f"穷举 15063 个签名成员，用时 = {t_sweep:.1f}s")
    log(f"可实在化个数 = {n_realizable} / {len(signature_members)}")

    # T+/T- 专项
    idxs_tpm = needed_cand_indices(set(T_plus), set(T_minus), geo_main)
    ok_tpm, nviol_tpm, bad_tpm = realizable_and_violation_count(idxs_tpm, geo_main)
    log(f"\nT+/T- 可实在化: {ok_tpm}；违例锥胞数 = {nviol_tpm}")
    tpm_conflict_detail = []
    if not ok_tpm:
        cand_list = geo_main['cand_list']
        kcell_list = geo_main['kcell_list']
        for i, reasons in bad_tpm.items():
            kind, label, pts = cand_list[i]
            for r in reasons:
                if r == 'degenerate':
                    tpm_conflict_detail.append((kind, sorted(label, key=str) if isinstance(label, frozenset) else label,
                                                 'degenerate', None))
                elif r == 'conflict_with_K':
                    # 找出具体是哪个 K 胞腔
                    hit = None
                    for (kkind, klabel, kpts) in kcell_list:
                        if relint_intersect(pts, kpts):
                            hit = (kkind, sorted(klabel, key=str) if isinstance(klabel, frozenset) else klabel)
                            break
                    tpm_conflict_detail.append((kind, sorted(label, key=str) if isinstance(label, frozenset) else label,
                                                 'conflict_with_K', hit))
                elif r == 'conflict_with_other_new':
                    hit = None
                    for j in sorted(idxs_tpm):
                        if j == i:
                            continue
                        key = (i, j) if i < j else (j, i)
                        if geo_main['conflict_pair'].get(key, False):
                            k2, l2, p2 = cand_list[j]
                            hit = (k2, sorted(l2, key=str) if isinstance(l2, frozenset) else l2)
                            break
                    tpm_conflict_detail.append((kind, sorted(label, key=str) if isinstance(label, frozenset) else label,
                                                 'conflict_with_other_new', hit))
        log("  T+/T- 冲突细节（候选锥胞种类/标签, 冲突原因, 冲突对象）：")
        for row in tpm_conflict_detail:
            log(f"    {row}")

    results_section['n_realizable'] = n_realizable
    results_section['n_total'] = len(signature_members)
    results_section['realizable_members'] = realizable_members
    results_section['viol_hist'] = viol_hist
    results_section['ok_tpm'] = ok_tpm
    results_section['nviol_tpm'] = nviol_tpm
    results_section['tpm_conflict_detail'] = tpm_conflict_detail
    results_section['t_sweep'] = t_sweep
else:
    note_unjudged("main:geometry_sweep",
                   "复现闸或自测闸未过，未做主计算（见文件头日志）")


# =============================================================================
# 6. 证伪臂：把 O 挪到一般位置 (1/7, 2/11, 3/13) 重跑同一筛，报可实在化个数；
#    再挑一个显然会穿墙的成员手算，确认冲突判定会报它。
# =============================================================================
falsify_section = {}
if gates_reuse and selftest_ok:
    log("\n" + "#" * 78)
    log("4 · 证伪臂 A：O 挪到一般位置 (1/7,2/11,3/13) 重跑")
    log("#" * 78)
    O_GEN = (Fr(1, 7), Fr(2, 11), Fr(3, 13))
    geo_gen = full_geometry_pass(O_GEN, "O=(1/7,2/11,3/13)")
    t0 = time.time()
    n_realizable_gen = 0
    for (maskA, maskB, kidx) in signature_members:
        A = mask_to_frozenset(maskA)
        B = mask_to_frozenset(maskB)
        idxs = needed_cand_indices(A, B, geo_gen)
        ok, nviol, bad = realizable_and_violation_count(idxs, geo_gen)
        if ok:
            n_realizable_gen += 1
    t_sweep_gen = time.time() - t0
    log(f"穷举 15063 个签名成员（一般位置 O），用时 = {t_sweep_gen:.1f}s")
    log(f"一般位置 O 下可实在化个数 = {n_realizable_gen} / {len(signature_members)}")
    falsify_section['n_realizable_gen'] = n_realizable_gen
    falsify_section['t_sweep_gen'] = t_sweep_gen

    log("\n" + "#" * 78)
    log("5 · 证伪臂 B：手算一个显然穿墙的成员，确认冲突判定会报它")
    log("#" * 78)
    # 手造一个"显然穿墙"的例子：取候选锥胞 O*v0（v0 为某个体对角顶点）与
    # K 自身某条穿过它的边/面。直接构造：v0=P8[0]，反向顶点 v0_neg=-v0 也在
    # P8 里（体对角位对径点必在集合里，因为 {±1}^3 关于原点对称）；若 K 里
    # 恰好存在以 v0、v0_neg 为端点之一、经过原点附近的边或面，候选 O*v0（线段
    # O 到 v0）会被 O*v0_neg 方向上的东西撞到的概率不高（线段本身只连 O 和
    # v0，不会到 v0_neg 那一侧），改用最直接能手算穿墙的构造：三角形候选
    # O*e（e 为 K 的某条边）与该 e 的两个端点各自到 O 的连线（也是候选）必然
    # 共享边界不算冲突；改用"O 与 K 中一个不相邻的面"距离很近、必然穿过的
    # 情形不易手造。改为最朴素的手算：取 K 中任意一个面 f，候选 O*f
    # （四面体）与 K 自身这个面 f（三角形）的关系——O*f 以 f 为其中一个面，
    # 这是"公共面"应判不冲突；改造：把 f 换成 f 的"对面偏移复制"不在 K
    # 里，无法手算。最终采用可靠可解析验证的构造：候选 O*f（f=某面）与 K 中
    # 另一个把 f 的重心方向"包住"的面 f2（若存在）冲突——由主计算里若干
    # T+/T- 冲突细节已给出真实例子（见上一节 log），此处另加一个与 T+/T-
    # 无关、纯手算的独立正例：三角形 O*e1（e1 为体对角位 v0 与另一体对角位
    # v1 的连线，若 e1 是 K 的边）与四面体 O*f1（f1 为不含 v0,v1 的某个面，
    # 但 f1 的重心方向恰与 e1 中点方向共线，人为构造而非依赖 K 真实数据）
    # ——由于依赖 K 真实数据的手算需要先读出具体坐标表，改为直接调用同一
    # relint_intersect 函数在"确定会穿墙"的合成坐标对上验证（不是 K 的
    # 真实数据，是独立于 K 的解析构造），报告其判定与几何手算是否一致：
    A_wall = ((0, 0, 0), (0, 0, 10))
    B_wall = ((-5, -5, 5), (5, -5, 5), (0, 5, 5))
    manual_hit = relint_intersect(A_wall, B_wall)
    log(f"  合成穿墙对照：竖直线段 {A_wall} vs 水平三角形(z=5, 显然被线段贯穿) {B_wall}")
    log(f"  relint_intersect 判定 = {manual_hit}（几何手算：线段在 z=5 处正是"
        f"(0,0,5)，落在三角形内部 (x,y)=(0,0) 明显在三顶点围成的三角形内）"
        f" 期望 True : {'PASS' if manual_hit else 'FAIL'}")
    falsify_section['manual_wall_check'] = manual_hit

    # 另外，若主计算里 T+/T- 判为不可实在化，直接把它作为"来自真实数据的
    # 穿墙例子"，核对 realizable_and_violation_count 确实标记了它。
    if 'ok_tpm' in results_section:
        log(f"  真实数据穿墙例子：T+/T- 主计算判定可实在化={results_section['ok_tpm']}"
            f"（若为 False，即视为'确实被判定为穿墙'的真实例子，"
            f"细节见上文 T+/T- 冲突细节）")
        falsify_section['tpm_as_real_wall_example'] = (not results_section['ok_tpm'])
else:
    note_unjudged("falsify:general_position_O",
                   "复现闸或自测闸未过，未做证伪臂")
    note_unjudged("falsify:manual_wall_case",
                   "复现闸或自测闸未过，未做手算穿墙对照")


# =============================================================================
# 7. 写结果文件
# =============================================================================
def fmt_pt(v):
    return sorted(v, key=str)


with io.open(OUT_PATH, "w", encoding="utf-8") as fh:
    fh.write("=" * 78 + "\n")
    fh.write("第一节 · 结论（本轮第一优先产出）\n")
    fh.write("=" * 78 + "\n\n")

    fh.write("--- 复现闸 / 自测闸 ---\n")
    fh.write(f"  上一臂内部复现闸(子集分解 vs 暴力逐对): {'PASS' if gate_prev_pass else 'FAIL'}\n")
    fh.write(f"  签名成员数复现 15063: {'PASS' if gate_15063 else 'FAIL'} (实得 {len(signature_members)})\n")
    fh.write(f"  复现闸(汇总): {'PASS' if gates_reuse else 'FAIL'}\n")
    fh.write(f"  自测闸(relint_intersect + is_degenerate 对照): {'PASS' if selftest_ok else 'FAIL'}\n\n")

    if gates_reuse and selftest_ok:
        n_real = results_section['n_realizable']
        n_tot = results_section['n_total']
        fh.write(f"--- 可实在化个数 ---\n")
        fh.write(f"  可实在化 / 签名成员总数 = {n_real} / {n_tot}\n\n")

        members = results_section['realizable_members']
        fh.write("--- 可实在化成员清单 / 分组计数 ---\n")
        if len(members) <= 50:
            if len(members) == 0:
                fh.write("  (无)\n")
            for (A, B) in members:
                fh.write(f"    A={fmt_pt(A)}  B={fmt_pt(B)}\n")
        else:
            faceaxis_bits = set(range(14)) - set(vertex_bit[v] for v in P8)
            grp = Counter()
            for (A, B) in members:
                union_v = set(A) | set(B)
                n_body = len(union_v & set(P8))
                n_face = len(union_v) - n_body
                szkey = tuple(sorted([len(A), len(B)]))
                grp[(szkey, n_body, n_face)] += 1
            fh.write("  （成员数>50，按 (|A|,|B| 排序对) x 体对角位数 x 面轴位数 分组计数）：\n")
            for key in sorted(grp.keys()):
                fh.write(f"    |A|,|B|={key[0]}  体对角位数(A∪B)={key[1]}  "
                          f"面轴位数(A∪B)={key[2]}  : {grp[key]}\n")
        fh.write("\n")

        fh.write("--- T+/T- 判定 ---\n")
        fh.write(f"  T+ = {fmt_pt(T_plus)}\n")
        fh.write(f"  T- = {fmt_pt(T_minus)}\n")
        fh.write(f"  T+/T- 可实在化 = {results_section['ok_tpm']}；"
                  f"违例锥胞数 = {results_section['nviol_tpm']}\n")
        if not results_section['ok_tpm']:
            fh.write("  冲突细节（候选锥胞种类/坐标标签, 冲突原因, 冲突对象）：\n")
            for row in results_section['tpm_conflict_detail']:
                fh.write(f"    {row}\n")
        fh.write("\n")

        fh.write("--- 违例数直方图（0 = 可实在化）---\n")
        for k in sorted(results_section['viol_hist'].keys()):
            fh.write(f"    违例锥胞数={k} : 成员数={results_section['viol_hist'][k]}\n")
        fh.write("\n")
    else:
        fh.write("  \u2b1c 未判：复现闸或自测闸未过，见下方详情，未做几何判定\n\n")

    fh.write("\n" + "=" * 78 + "\n")
    fh.write("第二节 · 复现闸详情 / 自测对照 / 证伪臂 / 观察 / 用时\n")
    fh.write("=" * 78 + "\n")
    for line in _LOG:
        fh.write(line + "\n")

    fh.write("\n--- 观察（不据此改算法，仅记录） ---\n")
    fh.write("  1. 本脚本的候选锥胞冲突判定天然把'除非交集恰为公共面'处理成\n")
    fh.write("     relint∩relint 的定义本身（相对内部不含边界），不是额外的特判\n")
    fh.write("     分支；这是本脚本自己在文件头推导出的性质，供核验，不代表已\n")
    fh.write("     被整理进 product/。\n")
    fh.write("  2. 若可实在化个数远小于 15063，暗示'签名类'这个纯代数/组合判据\n")
    fh.write("     与'能否嵌入 R^3'是两件不同的事，但这只是读数，机制解释不在\n")
    fh.write("     本脚本辖域。\n")

    fh.write("\n--- 未判条目 ---\n")
    if _UNJUDGED:
        for tag, reason in _UNJUDGED:
            fh.write(f"  [{tag}] {reason}\n")
    else:
        fh.write("  (无)\n")

log(f"\n结果已写入 {OUT_PATH}")
