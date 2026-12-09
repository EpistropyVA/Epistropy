# -*- coding: utf-8 -*-
r"""
how_many_regions_cover_the_W2_168_obstruction.py

算什么：W^2 单份 K1（7 顶点 K7 环面，42 胞 = V7 + E21 + F14）在 R^3 真嵌入下，成员 (A,B) 的
每一项检验 t（弱口径，全 2667 项：42 d + 42×42 k + 861 c，编号同
how_the_W2_168_fail_to_cross_into_three_space.test_index）看成 O 空间的违例区
    U_t = { O 所在排列面 : t 在 O 处违例 }，
成员只用它的掩码 M(A,B) 内的检验。「存在 O」为假 ⟺ ∪_{t∈M} U_t = 全部排列面。本脚本求
    k(A,B; 坐标) = min{ |S| : S ⊆ M(A,B), ∪_{t∈S} U_t = 全部排列面 }   （最小集合覆盖）
以及取到 k 的覆盖族的检验类型组成。签名 168 成员 vs 对照组（非签名、该坐标下放不进去）。

辖域：只 W^2 单份 K1；坐标 = does_W2_168_stay_out_under_every_torus_embedding_results.txt
第 2 节 72 类的主代表（第二代表界外）；O 取遍 R^3 排列面（含各维面，每面一个代表点，
同 realization_B.enumerate_faces）；弱口径。k 对全体嵌入是否不变，从 72 组坐标推不出。

公式与方法：
  (0) 逐面全违例位集 T(O)：直接调用 how_the_W2_168…eval_all（同一缓存键规则）。上一臂
      的 _how_W2_168_cache.pkl 只存 G = ∧_O T(O)、m、argmin 族，不存逐面 T(O) ⟹ 重算。
  (1) 覆盖矩阵 A[r,c] = [面类 r ∈ U_c]，行 = 限到 M 后去重的面类，列 = M 内检验。
  (2) 求解 = 支配剪枝 + ILP：交替做 (i) 列支配 U_c ⊆ U_d ⟹ 删 c（相等列按偏好序留一个）
      (ii) 行去重 + 行支配 cov(s) ⊆ cov(r) ⟹ 删 r（盖住 s 必盖住 r），至不动点；
      剩余小矩阵交 scipy.optimize.milp（HiGHS）求 min Σx s.t. A x ≥ 1, x∈{0,1}。
      选此法的理由：剪枝把 ~10^4 面 × ~10^3 列压到 ≤ 百余行 × 数十列，剪枝两步都保最优值，
      HiGHS 在剩余规模上即时；穷举 C(10^3, k) 不可行。
  (3) 覆盖族类型组成：偏好序正向（d < k < c，编号小者先留）与反向各解一次，
      报两者的类型多重集；最优覆盖不唯一，组成只在「这两个代表」上读。
  (4) 最优性独立臂：只做行去重（不用支配剪枝、不用 HiGHS），对去重列做分支定界
      「是否存在 ≤ k−1 列盖满」（每步取覆盖列最少的未盖行分支）；节点上限 NODECAP，超限记 ⬜。
  (5) 覆盖有效性：两个解都回到未剪枝的全部面上验 ∪ U_t = 全部面。
"""
import itertools
import json
import os
import pickle
import random
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

import how_the_W2_168_fail_to_cross_into_three_space as HW
import which_W2_new_wholes_fit_in_realization_B as RB

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT_PATH = BASE + "/how_many_regions_cover_the_W2_168_obstruction_results.txt"
CACHE = BASE + "/_how_many_regions_cover_cache.json"
PKL = BASE + "/_how_W2_168_cache.pkl"
NPROC = 12
BBSEC = 150       # 独立 B&B 每例时限（秒）
NPOS = 3          # 每坐标阳性臂抽样数
NBB = 2           # 每坐标最优性臂抽样数（Csz 另加）


# =============================================================================
# 集合覆盖核心
# =============================================================================
def uniq_rows(A):
    P = np.packbits(A, axis=1)
    _, idx = np.unique(P, axis=0, return_index=True)
    return A[np.sort(idx)]


def row_reduce(A):
    """行去重 + 行支配（cov(s) ⊆ cov(r) ⟹ 删 r）。不动列 ⟹ 保持「哪些列集盖满」不变。"""
    A = uniq_rows(A)
    Af = A.astype(np.float32)
    inter = Af @ Af.T
    sz = A.sum(axis=1).astype(np.float32)
    sub = inter == sz[None, :]                          # sub[r,s]: cov(s) ⊆ cov(r)
    np.fill_diagonal(sub, False)
    return A[~sub.any(axis=1)]


def col_sub(A):
    """subc[c,d] = [U_c ⊆ U_d]（对角置 False）。与权无关，可在多次加权求解间共用。"""
    Af = A.astype(np.float32)
    inter = Af.T @ Af
    sz = A.sum(axis=0).astype(np.float32)
    subc = inter == sz[:, None]
    np.fill_diagonal(subc, False)
    return subc


def reduce_cover(A, w, pref, subc0=None):
    """加权支配剪枝至不动点（目标 Σ(1+ε w_c) x_c）。列 c 删 ⟸ ∃d: U_c ⊆ U_d 且 w_d ≤ w_c
    （相等列且等权时按 pref 小者留）。保最优目标值。返回 (剩余矩阵, 剩余列下标)。"""
    cols = np.arange(A.shape[1])
    keep = A.any(axis=0)
    A = A[:, keep]
    cols = cols[keep]
    w = np.asarray(w, dtype=float)[keep]
    pref = np.asarray(pref)[keep]
    first = subc0 is not None
    if first:
        subc0 = subc0[np.ix_(keep, keep)]
    while True:
        n0 = A.shape
        subc = subc0 if first else col_sub(A)           # subc[c,d]: U_c ⊆ U_d
        first = False
        eq = subc & subc.T
        wl = w[None, :] < w[:, None]                    # w_d < w_c
        we = w[None, :] == w[:, None]
        pb = pref[None, :] < pref[:, None]
        red = (subc & (wl | (we & (~eq | pb)))).any(axis=1)
        A = A[:, ~red]
        cols = cols[~red]
        w = w[~red]
        pref = pref[~red]
        A = row_reduce(A)
        if A.shape == n0:
            return A, cols


def solve_ilp(A, cost=None):
    nr, nc = A.shape
    if nr == 0:
        return 0, []
    if not A.any(axis=1).all():
        return None, None                               # 有面不被任何 U_t 盖 ⟹ 无覆盖
    c = np.ones(nc) if cost is None else np.asarray(cost, dtype=float)
    res = milp(c=c, constraints=LinearConstraint(A.astype(float), lb=np.ones(nr), ub=np.inf),
               integrality=np.ones(nc), bounds=Bounds(0, 1))
    assert res.status == 0, res.message
    x = np.round(res.x).astype(int)
    return int(x.sum()), [int(i) for i in np.nonzero(x)[0]]


EPS = 1e-3


def min_cover(A, w=None, pref=None, pre=False, subc0=None):
    """min Σ(1+EPS·w) x。EPS·max|w|·k < 1 ⟹ 先保 |S| 最小，再在最优覆盖中取 Σw 最小。"""
    n = A.shape[1]
    w = np.zeros(n) if w is None else np.asarray(w, dtype=float)
    pref = np.arange(n) if pref is None else pref
    if not pre:
        A = row_reduce(A)
    Ar, cols = reduce_cover(A, w, pref, subc0)
    k, sol = solve_ilp(Ar, 1 + EPS * w[cols])
    if k is None:
        return None, None, Ar.shape
    return k, [int(cols[i]) for i in sol], Ar.shape


def can_cover_bb(A, d, cap=None):
    """独立臂：只行去重 + 行支配 + 列去重（不用列支配、不用 ILP），分支定界判「≤ d 列盖满」。
    返回 True/False/None(超时)。"""
    A = A[:, A.any(axis=0)]
    A = uniq_rows(A.T).T
    A = row_reduce(A)
    nr = A.shape[0]
    rows_cov = [np.nonzero(A[r])[0] for r in range(nr)]
    colbits = []
    for c in range(A.shape[1]):
        b = 0
        for r in np.nonzero(A[:, c])[0]:
            b |= 1 << int(r)
        colbits.append(b)
    full = (1 << nr) - 1
    cnt = [0]

    class Cap(Exception):
        pass

    def rec(cov, d):
        cnt[0] += 1
        if cap is not None and (cnt[0] & 1023) == 0 and time.time() > cap:
            raise Cap
        if cov == full:
            return True
        if d == 0:
            return False
        unc = full & ~cov
        best = None
        b = unc
        while b:
            r = (b & -b).bit_length() - 1
            b &= b - 1
            if best is None or len(rows_cov[r]) < len(rows_cov[best]):
                best = r
                if len(rows_cov[r]) <= 1:
                    break
        for c in rows_cov[best]:
            if rec(cov | colbits[c], d - 1):
                return True
        return False
    try:
        return rec(0, d), cnt[0]
    except Cap:
        return None, cnt[0]


# =============================================================================
# 检验类型
# =============================================================================
CONE = {0: "锥棱", 1: "锥三角形", 2: "锥四面体"}
KC = {0: "K₁点", 1: "K₁棱", 2: "K₁面"}


def test_type(t, cells):
    if t[0] == "d":
        return f"退化·{CONE[len(cells[t[1]]) - 1]}"
    if t[0] == "k":
        return f"{CONE[len(cells[t[1]]) - 1]}×{KC[len(cells[t[2]]) - 1]}"
    a, b = sorted([len(cells[t[1]]) - 1, len(cells[t[2]]) - 1])
    return f"{CONE[a]}×{CONE[b]}"


def comp_str(types):
    c = Counter(types)
    return " + ".join(f"{t}×{n}" if n > 1 else t for t, n in sorted(c.items()))


def lab(t, cells):
    return HW.lab_test(t, cells)


# =============================================================================
# 成员掩码
# =============================================================================
def build(V, E, F, pairs):
    cells = [(v,) for v in V] + [tuple(sorted(e)) for e in E] + [tuple(sorted(f)) for f in F]
    TI = HW.test_index(len(cells))
    masks = []
    for (A, B) in pairs:
        nd = [i for i, c in enumerate(cells) if set(c) <= A or set(c) <= B]
        m = [TI[("d", i)] for i in nd] + [TI[("k", i, j)] for i in nd for j in range(len(cells))] + \
            [TI[("c", i, j)] for i, j in itertools.combinations(sorted(nd), 2)]
        masks.append(np.array(sorted(m)))
    return cells, TI, masks


# =============================================================================
# worker
# =============================================================================
_G = {}


def _init(V, E, F, pairs, is_sig):
    HW._init(V, E, F)
    cells, TI, masks = build(V, E, F, pairs)
    _G.update(V=V, E=E, F=F, pairs=pairs, is_sig=is_sig, cells=cells, TI=TI, masks=masks)


FAM = ("d", "k", "c")


def type_tables(cells, TI):
    """全 2667 项的细类型编号（固定序 TYPES）与族（d/k/c）。"""
    INV = {v: k for k, v in TI.items()}
    TYPES = []
    for fam in FAM:
        for t in sorted(TI, key=lambda x: TI[x]):
            if t[0] != fam:
                continue
            nm = test_type(t, cells)
            if nm not in TYPES:
                TYPES.append(nm)
    tid = np.array([TYPES.index(test_type(INV[i], cells)) for i in range(len(TI))])
    fid = np.array([FAM.index(INV[i][0]) for i in range(len(TI))])
    return TYPES, tid, fid


def solve_member(Tm, mask, tid, fid, ranges=True):
    """返回 [k, 典范覆盖, 剪枝后形状, 三族计数区间 [[min,max]]×3, 覆盖有效位]。
    典范覆盖 = 最优覆盖中 Σ 细类型编号 最小者（EPS 加权），相等再按编号。
    族区间 = 在全部最优覆盖上 #族 的最小/最大（EPS·(±指示) 加权）。"""
    A = row_reduce(Tm[:, mask])
    if not ranges:                                      # 对照组：只求 k，代表 = 无权剪枝所得（非典范）
        k, sol, shp = min_cover(A, pre=True)
        if k is None:
            return None
        tests = [int(mask[c]) for c in sol]
        return [k, tests, list(shp), None, bool(Tm[:, tests].any(axis=1).all())]
    S0 = col_sub(A)
    k, sol, shp = min_cover(A, w=tid[mask], pre=True, subc0=S0)
    if k is None:
        return None
    tests = [int(mask[c]) for c in sol]
    ok = bool(Tm[:, tests].any(axis=1).all())
    rng = []
    for f in range(3):
        ind = (fid[mask] == f).astype(float)
        lo = hi = None
        for sgn_ in (1, -1):
            k2, sol2, _ = min_cover(A, w=sgn_ * ind, pre=True, subc0=S0)
            t2 = [int(mask[c]) for c in sol2]
            ok &= k2 == k and bool(Tm[:, t2].any(axis=1).all())
            cnt = int(sum(fid[t] == f for t in t2))
            if sgn_ == 1:
                lo = cnt
            else:
                hi = cnt
        rng.append([lo, hi])
    return [k, tests, list(shp), rng, ok]


def work(job):
    key, P, nbb_extra = job
    t0 = time.time()
    V, E, F = _G["V"], _G["E"], _G["F"]
    pairs, is_sig, TI, masks, cells = _G["pairs"], _G["is_sig"], _G["TI"], _G["masks"], _G["cells"]
    TYPES, tid, fid = type_tables(cells, TI)
    NT = len(TI)
    cfg = RB.make_cfg(P, V, E, F, [])
    faces, _, _ = RB.enumerate_faces(cfg["pls"])
    cache = {}
    Tl = [HW.eval_all(O, cfg, TI, sv=sv, cache=cache) for sv, O in faces.items()]
    Tm = uniq_rows(np.stack([HW.to_bool(b, NT) for b in Tl]).astype(bool))
    t1 = time.time()
    NP = len(pairs)
    m = [int(Tm[:, masks[p]].sum(axis=1).min()) for p in range(NP)]
    rows = {}
    bad_cover = 0
    for p in range(NP):
        if m[p] == 0:
            continue
        r = solve_member(Tm, masks[p], tid, fid, ranges=is_sig[p])
        bad_cover += (r is None) or (not r[4])
        rows[p] = r
    # 阳性臂：能放进去的非签名，求解器应报无覆盖
    rng = random.Random(hash(key) & 0xffff)
    posp = [p for p in range(NP) if m[p] == 0 and not is_sig[p]]
    pos = []
    for p in rng.sample(posp, min(NPOS, len(posp))):
        k, _, _ = min_cover(Tm[:, masks[p]])
        pos.append((p, k))
    # 最优性臂：k−1 盖不满（独立 B&B，只签名）
    sigp = [p for p in rows if is_sig[p]]
    bb = []
    for p in rng.sample(sigp, min(NBB + nbb_extra, len(sigp))):
        k = rows[p][0]
        tb = time.time()
        r, nodes = can_cover_bb(Tm[:, masks[p]], k - 1, cap=tb + BBSEC)
        bb.append((p, k, r, nodes, round(time.time() - tb, 1)))
    return dict(key=list(key), nfaces=len(Tl), nuniq=int(Tm.shape[0]), NT=NT, m=m,
                rows={str(p): v for p, v in rows.items()}, bad_cover=bad_cover, pos=pos, bb=bb,
                t_eval=round(t1 - t0, 1), time=round(time.time() - t0, 1))


# =============================================================================
# 手算例
# =============================================================================
def toy():
    # 行 = 面 1,2,3；列 = a,b,c
    ex = {}
    U1 = {"a": {1, 2}, "b": {2, 3}, "c": {3}}
    U2 = {"a": {1}, "b": {2, 3}, "c": {3}}      # 指令原文，预期写 3；按集合实际应为 2（{a,b}）
    U3 = {"a": {1}, "b": {2}, "c": {3}}         # 改 U_b={2} 后 k=3
    for nm, U in (("U_a={1,2},U_b={2,3},U_c={3}", U1), ("U_a={1},U_b={2,3},U_c={3}", U2),
                  ("U_a={1},U_b={2},U_c={3}", U3)):
        A = np.array([[f in U[c] for c in "abc"] for f in (1, 2, 3)], bool)
        k, sol, _ = min_cover(A)
        bbk = next(d for d in range(4) if can_cover_bb(A, d)[0])
        ex[nm] = (k, "".join("abc"[i] for i in sol), bbk)
    return ex


# =============================================================================
# main
# =============================================================================
def main():
    V, E, F, pairs, is_sig, pk = HW.load()
    coords = [(k, w, P) for (k, w, P) in HW.parse_coords() if w == 0]
    C = {}
    if os.path.exists(CACHE):
        C = {tuple(r["key"]): r for r in json.load(open(CACHE, encoding="utf-8"))}
    only = sys.argv[1] if len(sys.argv) > 1 else "all"
    todo = [((k, w), P, 4 if k == 1 else 0) for (k, w, P) in coords if (k, w) not in C]
    if only == "csz":
        todo = [j for j in todo if j[0] == (1, 0)]
    print(f"coords {len(coords)} · todo {len(todo)}", flush=True)
    lim = int(sys.argv[2]) if len(sys.argv) > 2 else len(todo)
    todo = todo[:lim]
    if todo:
        with Pool(min(NPROC, len(todo)), initializer=_init, initargs=(V, E, F, pairs, is_sig)) as pool:
            for r in pool.imap_unordered(work, todo):
                C[tuple(r["key"])] = r
                with open(CACHE + ".tmp", "w", encoding="utf-8") as fh:
                    json.dump(list(C.values()), fh)
                os.replace(CACHE + ".tmp", CACHE)
                print(f"  {r['key']} faces {r['nfaces']} uniq {r['nuniq']} bad {r['bad_cover']} bb {r['bb']} "
                      f"eval {r['t_eval']}s total {r['time']}s", flush=True)
    report(C, coords, V, E, F, pairs, is_sig, pk)


def report(C, coords, V, E, F, pairs, is_sig, pk):
    cells, TI, masks = build(V, E, F, pairs)
    INV = {v: k for k, v in TI.items()}
    NP = len(pairs)
    size = [(min(len(A), len(B)), max(len(A), len(B))) for (A, B) in pairs]
    keys = [(k, w) for (k, w, P) in coords]
    have = [x for x in keys if x in C]
    CSZ = (1, 0)
    ncsz = [k for k in have if k == CSZ]
    L = []
    log = L.append

    def ty(t):
        return test_type(INV[t], cells)

    def nm_pair(p):
        A, B = pairs[p]
        return f"({''.join(map(str, sorted(A)))},{''.join(map(str, sorted(B)))})"

    def recs(ks, g):
        out = []
        for key in ks:
            for ps, v in C[key]["rows"].items():
                p = int(ps)
                if is_sig[p] == (g == "S"):
                    out.append((key, p, v))
        return out

    def comp(v):
        return comp_str([ty(t) for t in v[1]])

    def famr(v):
        if v[3] is None:                                   # 对照组 solve_member(ranges=False) 不算族区间
            return "(对照组未算区间)"
        return "(" + " ".join(f"{f}{lo}" if lo == hi else f"{f}{lo}–{hi}" for f, (lo, hi) in zip(FAM, v[3])) + ")"

    # pkl 回归（上一臂的 m）
    pk_ok = pk_n = None
    if os.path.exists(PKL):
        PC = pickle.load(open(PKL, "rb"))
        pk_n = pk_ok = 0
        for key in have:
            if key in PC:
                pk_n += 1
                pk_ok += list(map(int, PC[key]["m"])) == C[key]["m"]

    def kdist(ks, g):
        return dict(sorted(Counter(v[0] for _, _, v in recs(ks, g)).items()))

    def kdist_size(ks, g):
        d = defaultdict(Counter)
        for _, p, v in recs(ks, g):
            d[size[p]][v[0]] += 1
        return d

    def st(ks, g):
        xs = [v[0] for _, _, v in recs(ks, g)]
        if not xs:
            return "—"
        a = np.array(xs)
        return f"n {len(a)} · 均 {a.mean():.2f} · 中位 {np.median(a):.0f} · 最小 {a.min()} · 最大 {a.max()}"

    Sall = recs(have, "S")
    Nall = recs(have, "N")

    # ---------------- 闸
    tx = toy()
    tv = list(tx.values())
    toy_ok = all(v[0] == v[2] for v in tv) and [v[0] for v in tv] == [2, 2, 3]
    k_sig = [v[0] for _, _, v in Sall]
    helly_bad = sum(1 for k in k_sig if k >= 5)
    cons_bad = sum(1 for k in k_sig if k is None or k <= 1)
    badcov = sum(C[k]["bad_cover"] for k in have)
    pos = [(k, x) for k in have for x in C[k]["pos"]]
    pos_bad = sum(1 for _, (p, kk) in pos if kk is not None)
    bb = [(k, x) for k in have for x in C[k]["bb"]]
    bb_done = [x for _, x in bb if x[2] is not None]
    bb_bad = sum(1 for x in bb_done if x[2] is True)
    bb_cap = sum(1 for _, x in bb if x[2] is None)
    csz_reg = None
    if ncsz:
        mm = C[CSZ]["m"]
        csz_reg = (sum(1 for p in range(NP) if is_sig[p] and mm[p] == 0),
                   sum(1 for p in range(NP) if not is_sig[p] and mm[p] == 0))
    NTs = set(C[k]["NT"] for k in have)

    # ---------------- 结论表
    log("=" * 78)
    log("结论表 · how_many_regions_cover_the_W2_168_obstruction.py")
    log("=" * 78)
    log(f"坐标：已算 {len(have)}/{len(keys)} 组主代表（第二代表界外）· 检验总数 NT = {sorted(NTs)}")
    log("k = 盖满全部排列面的最少检验项数（成员掩码内，弱口径）")
    log("| 坐标 | 签名组 k | 对照组 k（非签名·该坐标放不进） |")
    log("|---|---|---|")
    if ncsz:
        log(f"| Császár（类1 主代表） | {st(ncsz, 'S')} · 分布 {kdist(ncsz, 'S')} | {st(ncsz, 'N')} · 分布 {kdist(ncsz, 'N')} |")
    log(f"| {len(have)} 组合并 | {st(have, 'S')} · 分布 {kdist(have, 'S')} | {st(have, 'N')} · 分布 {kdist(have, 'N')} |")
    log("")
    log("按 (|小|,|大|) 分类的 k 分布（成员·坐标计数）")
    log("| (|小|,|大|) | Csz 签名 | Csz 对照 | 合并 签名 | 合并 对照 |")
    log("|---|---|---|---|---|")
    ds = [kdist_size(ncsz, "S"), kdist_size(ncsz, "N"), kdist_size(have, "S"), kdist_size(have, "N")]
    for sz in sorted(set().union(*[set(d) for d in ds])):
        log(f"| {sz} | " + " | ".join(str(dict(sorted(d[sz].items()))) if sz in d else "—" for d in ds) + " |")
    log("")

    log("覆盖族 · 三族计数区间（全部最优覆盖上 #d/#k/#c 的 min–max；单值 = 该族个数被最优性锁死）· 最常见 8 种")
    for nm, rs in (("Csz 签名", recs(ncsz, "S")), ("Csz 对照", recs(ncsz, "N")),
                   (f"{len(have)} 组合并 签名", Sall), (f"{len(have)} 组合并 对照", Nall)):
        cc = Counter(f"k={v[0]} {famr(v)}" for _, _, v in rs)
        locked = sum(1 for _, _, v in rs if v[3] is not None and all(lo == hi for lo, hi in v[3]))
        log(f"  {nm}：不同 (k,区间) {len(cc)} 种 · 三族全锁死 {locked}/{len(rs)}")
        for s_, n in cc.most_common(8):
            log(f"    {n} × {s_}")
    log("")
    log("覆盖族 · 细类型组成（典范代表 = 最优覆盖中 Σ细类型编号最小者；编号序见附录 0）· 最常见 8 种")
    for nm, rs in (("Csz 签名", recs(ncsz, "S")), ("Csz 对照", recs(ncsz, "N")),
                   (f"{len(have)} 组合并 签名", Sall), (f"{len(have)} 组合并 对照", Nall)):
        cc = Counter(comp(v) for _, _, v in rs)
        log(f"  {nm}：不同组成 {len(cc)} 种 / {len(rs)}")
        for s_, n in cc.most_common(8):
            log(f"    {n} × {s_}")
        log(f"    槽位类型总计：{dict(Counter(ty(t) for _, _, v in rs for t in v[1]).most_common())}")
    log("")

    per = defaultdict(dict)
    for key, p, v in Sall:
        per[p][key] = (v[0], tuple(map(tuple, v[3])), comp(v), frozenset(v[1]))
    full = [p for p in per if len(per[p]) == len(have)]

    def inv(i):
        return sum(1 for p in full if len(set(x[i] for x in per[p].values())) == 1)
    nd_ = len(set(tuple(sorted(Counter(comp(v) for _, _, v in recs([k], "S")).items())) for k in have))
    nd2 = len(set(tuple(sorted(Counter(f"{v[0]}{famr(v)}" for _, _, v in recs([k], "S")).items())) for k in have))
    log(f"不变性（签名成员，跨 {len(have)} 组坐标）")
    log("| 读数 | 值 |")
    log("|---|---|")
    log(f"| 每组坐标都在签名组的成员 | {len(full)}/168 |")
    log(f"| 其中 k 处处相同 | {inv(0)}/{len(full)} |")
    log(f"| 其中三族计数区间处处相同 | {inv(1)}/{len(full)} |")
    log(f"| 其中细类型组成（典范代表）处处相同 | {inv(2)}/{len(full)} |")
    log(f"| 其中具体检验集（典范代表）处处相同 | {inv(3)}/{len(full)} |")
    log(f"| 每坐标签名组「细组成计数分布」的不同种数 | {nd_} |")
    log(f"| 每坐标签名组「(k,区间) 计数分布」的不同种数 | {nd2} |")
    kms = Counter(tuple(sorted(Counter(v[0] for _, _, v in recs([k], "S")).items())) for k in have)
    log(f"| 每坐标签名组 k 多重集的不同种数（与 K1 标号/自同构无关的读数） | {len(kms)} |")
    mins = Counter(min(v[0] for _, _, v in recs([k], "S")) for k in have)
    maxs = Counter(max(v[0] for _, _, v in recs([k], "S")) for k in have)
    log(f"| 每坐标签名组 min k / max k 的坐标计数 | min {dict(sorted(mins.items()))} · max {dict(sorted(maxs.items()))} |")
    bysz = defaultdict(set)
    for _, p, v in Sall:
        bysz[size[p]].add(v[0])
    log(f"| 按 (|小|,|大|) 签名 k 取值集（全部坐标） | " + " · ".join(f"{sz}:{sorted(s_)}" for sz, s_ in sorted(bysz.items())) + " |")
    vary = [p for p in full if len(set(x[0] for x in per[p].values())) > 1]
    if vary:
        log(f"| k 随坐标变的成员（列 ≤10） | " + " · ".join(
            f"{nm_pair(p)}:{dict(sorted(Counter(x[0] for x in per[p].values()).items()))}" for p in vary[:10]) + " |")
    log("")

    log("闸表")
    log("| 臂 | FAIL 格 | 读数 | 判 |")
    log("|---|---|---|---|")
    log(f"| 手算例（求解器 vs 独立 B&B） | 三例 k ≠ 2 / 2 / 3 或两法不符 | "
        + " · ".join(f"{nm}: k={v[0]} {{{v[1]}}} bb={v[2]}" for nm, v in tx.items())
        + f" | {'PASS' if toy_ok else 'FAIL'} |")
    if csz_reg is not None:
        log(f"| 回归 Császár 存在计数 | ≠ 0/168 · 614/798 | {csz_reg[0]}/168 · {csz_reg[1]}/798 | {'PASS' if csz_reg == (0, 614) else 'FAIL'} |")
    log(f"| 回归 m 向量 vs 上一臂 pkl | ≥1 组不符 | {pk_ok}/{pk_n} 组全同 | {'PASS' if pk_n and pk_ok == pk_n else ('⬜ pkl 缺' if pk_n is None else 'FAIL')} |")
    log(f"| 检验总数 | ≠ 2667 | {sorted(NTs)} | {'PASS' if NTs == {2667} else 'FAIL'} |")
    log(f"| Helly 类比（签名 k ≥ 5） | 任一（成员·坐标）k ≥ 5 | {helly_bad}/{len(k_sig)} 个 k≥5 · 最大 {max(k_sig) if k_sig else '—'} | {'PASS' if helly_bad == 0 else 'FAIL（合法读数：可行区非凸）'} |")
    log(f"| 一致（签名 k=0/1） | ≥1 个 | {cons_bad}/{len(k_sig)} | {'PASS' if cons_bad == 0 else 'FAIL'} |")
    log(f"| 阳性（非签名能放进去 ⟹ 无覆盖） | 任一报出覆盖 · 抽样 < 200 | 抽 {len(pos)} · 报出覆盖 {pos_bad} | {'PASS' if pos_bad == 0 and len(pos) >= 200 else ('FAIL' if pos_bad else '⬜ 抽样不足')} |")
    log(f"| 最优性（独立 B&B：k−1 盖不满，签名） | 任一 k−1 盖满 · 完成数 < 50 | 抽 {len(bb)} · 完成 {len(bb_done)} · k−1 盖满 {bb_bad} · 超时 {bb_cap}（{BBSEC}s/例） | "
        f"{'FAIL' if bb_bad else ('PASS' if len(bb_done) >= 50 else '⬜ 完成数 < 50')} |")
    log(f"| 覆盖有效（典范 + 6 个族极值解回全部面验 ∪U_t=全部，且 6 解的 |S| = k） | ≥1 个不符 | {badcov} | {'PASS' if badcov == 0 else 'FAIL'} |")
    log("注：阳性臂与「存在 ⟺ m=0」同源（某面在掩码内零违例 ⟹ 该行无列可盖），测的是求解器对不可覆盖实例的报法。")
    log("注：最优性臂只计时限内完成者；超时的记 ⬜，不计入完成数。")
    log("")
    log("辖域：K1 = W^2 单份；坐标 = does_W2_168 结论第 2 节主代表；O 取遍 R^3 排列面；弱口径。")
    log("  最优覆盖不唯一：细类型组成只读典范代表；三族计数区间覆盖全部最优覆盖。")
    log("  k 对全体嵌入是否不变，从这些坐标推不出。")
    log("")

    TYPES, _, _ = type_tables(cells, TI)
    log("0 · 细类型编号序（典范代表取 Σ编号最小）：" + " < ".join(f"{i}:{t}" for i, t in enumerate(TYPES)))
    log("")
    log("1 · Császár 签名成员逐个（k · 三族区间 · 典范覆盖 · 剪枝后矩阵形状）")
    if ncsz:
        for key, p, v in sorted(recs(ncsz, "S"), key=lambda x: (x[2][0], size[x[1]], x[1])):
            log(f"  {nm_pair(p)} k={v[0]} {famr(v)} 形状{v[2]} : " + ", ".join(lab(INV[t], cells) for t in v[1]))
    log("")
    log("2 · 剪枝后矩阵为 k×k（剩余问题退化为单位阵）的比例（典范代表那次剪枝）")
    for nm, rs in (("签名", Sall), ("对照", Nall)):
        sq = sum(1 for _, _, v in rs if v[2][0] == v[2][1] == v[0])
        log(f"  {nm}：{sq}/{len(rs)}")
    log("")
    log("3 · 最优性臂明细（坐标 · 成员 · k · k−1 可盖? · 节点 · 秒）")
    for key, x in bb:
        log(f"  类{key[0]} {nm_pair(x[0])} k={x[1]} → {x[2]} · {x[3]} · {x[4]}")
    log("")
    log("4 · 每坐标元数据")
    log("| 坐标 | 面数 | 去重面 | 签名 k 均 | 对照数 | 用时 s（逐面 T / 总） |")
    log("|---|---|---|---|---|---|")
    for k in have:
        r = C[k]
        ks_ = [v[0] for ps, v in r["rows"].items() if is_sig[int(ps)]]
        nc = sum(1 for ps in r["rows"] if not is_sig[int(ps)])
        log(f"| 类{k[0]} | {r['nfaces']} | {r['nuniq']} | {np.mean(ks_):.2f} | {nc} | {r['t_eval']} / {r['time']} |")
    missing = [k for k in keys if k not in C]
    if missing:
        log(f"⬜ 未算坐标：{missing}")
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L[:70]))


if __name__ == "__main__":
    main()
