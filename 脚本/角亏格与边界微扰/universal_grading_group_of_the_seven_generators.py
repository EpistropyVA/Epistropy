# -*- coding: utf-8 -*-
"""
七个生成元的**万有分级群**：代数到底看得见位移的哪一部分。

背景：七个生成元各带一个 Z^3 位移
      T_x..T_Z -> ±e_x,±e_y,±e_z   ·   T_0 -> 0
树里已有（`Fano-SC协边流形与边界层析.md`）：
  `:147` 逐字「六个轴字母对该劈分块反对角、T_0 块对角 ==> A 是 Z/2-分次: 轴字母奇、T_0 偶」
  `:151` 逐字「标号陷阱: 四面体标号不是平移不变的——平移一格坐标和宇称翻转、两组互换」
==> 已知存在一个 Z/2 分级（= Z^3 --求和--> Z --mod 2--> Z/2）。
**未判的是：还有没有更细的分级。**

定义（本脚本算的那个对象）：
  一个「分级」= 给每张面一个度数 s_i 属于交换群 A、给每个生成元一个度数 d_a 属于 A，
  使得 (T_a)_{ji} != 0 ==> s_j - s_i = d_a。
  万有分级群 A_univ := Z^7 / C，C = 由全部回路关系生成的子格。
  任何分级都是 A_univ 的商 ==> 算出 A_univ 就一次性回答「有哪些分级」。

先验（纯推理，非本脚本产出）：
  **不存在非平凡 Z-分级。** 若某 d_a != 0，把该字母间隔插入构造任意长的无相邻重复词
  （这类词恒非零，(Z) 判据 `:135`），度数无界；而 s 只取 20 个值。矛盾。
  ==> A_univ 必为有限群（纯挠）。本脚本顺带核这一条。

------------------------------------------------------------------------------
预注册（先写后跑，FAIL 照报不改）
------------------------------------------------------------------------------
K1  A_univ 是**有限**群（Smith 标准形无 0 不变因子）——上面那条推理的推论。
K2  A_univ = Z/2，且六个轴字母全部映到非零元、T_0 映到 0。
    ==> 「代数只看得见位移的 mod-2 像」为定理而非观察。
K3  **预期可能 FAIL 的那一格**：若 A_univ 比 Z/2 大（例如 (Z/2)^2 或 Z/4），
    则存在树里没登记的更细分级，须**显式报出它的度数向量**，并检查它是不是
    Z^3 的某个更细的商（候选：按坐标分别取 mod 2，给 (Z/2)^3）。
K4  证伪臂：把 T_0 从生成元集里去掉，只用六轴字母重算 A_univ。
    若两者相同，则 T_0 对分级结构无贡献；若不同，报差别。
    （这一臂测的是「T_0 是不是分级的承重件」，不是重复 K2。）

辖域：
  * 面的标号取自 `ref.REF_FACES`，不自建。
  * 本脚本只算分级群，不判分级的几何意义。
  * 回路关系由生成树的非树边给出；生成树在面图（20 点）上取，
    若该图不连通则各连通分支分别处理，并照报分支数。
"""

import importlib.util
import io
import sys

import numpy as np
import sympy as sp
from sympy.matrices.normalforms import smith_normal_form

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE_DIR = ("D:/AI thoery/.agent/scripts/"
            "有趣的拓扑和几何的互洽/角亏格与边界微扰")
PREV_PATH = BASE_DIR + "/bcc_diagonal_channel_composition.py"
OUT_PATH = BASE_DIR + "/universal_grading_group_of_the_seven_generators_results.txt"
_LOG = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


_spec = importlib.util.spec_from_file_location("bcc_diagonal_channel_composition", PREV_PATH)
prevmod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prevmod)
ref = prevmod.ref
_Td = ref.build_T_matrices()
_tei = prevmod.to_exact_int
T = {
    'x': _tei(_Td[(1, 0, 0)]), 'X': _tei(_Td[(-1, 0, 0)]),
    'y': _tei(_Td[(0, 1, 0)]), 'Y': _tei(_Td[(0, -1, 0)]),
    'z': _tei(_Td[(0, 0, 1)]), 'Z': _tei(_Td[(0, 0, -1)]),
    '0': _tei(_Td[(0, 0, 0)]),
}
N = 20


def grading_group(letters, tag):
    """A_univ = Z^{|letters|} / C，C 由回路关系生成。"""
    nl = len(letters)
    # 边：(i, j, a_index) 当 (T_a)_{ji} != 0，约束 s_j - s_i = d_a
    edges = []
    for ai, a in enumerate(letters):
        M = np.asarray(T[a], dtype=object)
        for i in range(N):
            for j in range(N):
                if M[j, i] != 0:
                    edges.append((i, j, ai))
    log(f"  [{tag}] 约束条数（非零条目数）= {len(edges)}")

    # 生成树 + 非树边给回路关系；potential[i] 记录 s_i 相对根的表达（Z^nl 上的向量）
    parent_vec = {}
    comps = 0
    rel = []
    seen = set()
    adj = {}
    for (i, j, ai) in edges:
        adj.setdefault(i, []).append((j, ai, +1))
        adj.setdefault(j, []).append((i, ai, -1))
    for start in range(N):
        if start in seen:
            continue
        comps += 1
        parent_vec[start] = [0] * nl
        seen.add(start)
        stack = [start]
        while stack:
            u = stack.pop()
            for (v, ai, sgn) in adj.get(u, []):
                inc = [0] * nl
                inc[ai] = sgn
                cand = [parent_vec[u][k] + inc[k] for k in range(nl)]
                if v not in seen:
                    parent_vec[v] = cand
                    seen.add(v)
                    stack.append(v)
                else:
                    r = [cand[k] - parent_vec[v][k] for k in range(nl)]
                    if any(r):
                        rel.append(r)
    log(f"  [{tag}] 面图连通分支数 = {comps} · 回路关系条数 = {len(rel)}")
    if not rel:
        log(f"  [{tag}] 无回路关系 ==> A_univ = Z^{nl}（自由）")
        return None, comps
    R = sp.Matrix(rel)
    S = smith_normal_form(R)
    divs = [S[i, i] for i in range(min(S.shape))]
    divs = [int(d) for d in divs]
    rank = sum(1 for d in divs if d != 0)
    free = nl - rank
    tors = [d for d in divs if d not in (0, 1, -1)]
    log(f"  [{tag}] Smith 不变因子 = {divs}")
    log(f"  [{tag}] A_univ ≅ " +
        (" ⊕ ".join([f"Z/{abs(d)}" for d in tors] + ([f"Z^{free}"] if free else [])) or "0"))
    return (tors, free), comps


log("=" * 78)
log("universal_grading_group_of_the_seven_generators")
log("=" * 78)
log()
SEVEN = ['x', 'X', 'y', 'Y', 'z', 'Z', '0']
SIX = ['x', 'X', 'y', 'Y', 'z', 'Z']

log("K1/K2 · 七个生成元")
res7, comp7 = grading_group(SEVEN, "7")
log()
log("K4 · 证伪臂：去掉 T_0，只用六轴字母")
res6, comp6 = grading_group(SIX, "6")

log()
log("=" * 78)
log("判定")
log("=" * 78)
if res7 is None:
    log("K1 FAIL：无回路关系，A_univ 自由 ==> 上面那条「无 Z-分级」的推理与此冲突，照报")
else:
    tors, free = res7
    log(f"K1 · A_univ 有限（自由秩 = {free}，应为 0）: {'PASS' if free == 0 else 'FAIL'}")
    log(f"K2 · A_univ = Z/2: {'PASS' if (tors == [2] and free == 0) else 'FAIL'}"
        f"   实际挠部 = {tors}")
    if tors != [2] or free != 0:
        log("K3 · A_univ 比 Z/2 大或小 ==> 存在树里未登记的分级结构，"
            "下面报各生成元的度数以便指认")
    # 报各生成元在 A_univ 里的像：用 Z/2（若成立）
    if tors == [2] and free == 0:
        log()
        log("  各生成元在 A_univ = Z/2 中的度数（由分级的定义直接读）:")
        # 度数 = s_j - s_i mod 2，取任一非零条目
        # 用四面体标号验证：indices 0..9 = tet0, 10..19 = tet1
        for a in SEVEN:
            M = np.asarray(T[a], dtype=object)
            degs = set()
            for i in range(N):
                for j in range(N):
                    if M[j, i] != 0:
                        degs.add(((j // 10) - (i // 10)) % 2)
            log(f"    T_{a}: 度数集合 = {sorted(degs)}"
                f"  {'(奇)' if degs == {1} else '(偶)' if degs == {0} else '(不齐次!)'}")
if res6 is not None and res7 is not None:
    log()
    log(f"K4 · 去掉 T_0 后 A_univ 挠部 = {res6[0]}，自由秩 = {res6[1]}")
    log(f"K4 · 与七生成元相同? {res6 == res7}"
        "   —— 相同 ⟹ T_0 对分级结构无贡献")

with open(OUT_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(_LOG) + "\n")
log(f"\n结果已写入 {OUT_PATH}")
