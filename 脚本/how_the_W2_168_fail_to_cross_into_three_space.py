# -*- coding: utf-8 -*-
r"""
how_the_W2_168_fail_to_cross_into_three_space.py

算什么：W^2 单份 K1（7 顶点 K7 环面，V7/E21/F14）在 R^3 的真嵌入下，168 个签名成员
(A,B) 的「存在 O」全为 0。本脚本对 does_W2_168_stay_out_under_every_torus_embedding
_results.txt 第 2 节的 143 组坐标（72 类主代表 + 71 个第二代表，K1 标号已对齐）量两件事：
  Q1 带过去多少：r(A,B) = max{|A'|+|B'| : ∅≠A'⊆A, ∅≠B'⊆B, (A',B')≠(A,B),
     (A',B') 在该坐标下「存在 O」为真}（无则 r=0），报 r/(|A|+|B|)。
  Q2 被迫交叉的胞对：V(O) = O 取在排列面上时该成员的违例检验集（弱口径）：
       d(σ)    锥胞 O*σ 退化，               σ ∈ need(A,B)
       k(σ,τ)  O*σ 与 K1 胞 τ 相对内部相交，σ ∈ need，τ 取遍 K1 的 42 胞
       c(σ,σ') O*σ 与 O*σ' 相对内部相交，    σ<σ' 都 ∈ need
     need(A,B) = K1[A] ∪ K1[B] 的点/棱/面。F = ∩_O V(O)，m = min_O |V(O)|。
  对照组 = 非签名、且在该坐标下「存在 O」为假的成员；Q1、Q2 同一算法并排。

辖域：只 W^2 单份 K1；只这 143 组坐标（每个嵌入类内部其他坐标不可见 ⟹「F 不变」只到
「在这 143 组上不变」）；O 取遍 R^3（排列面枚举，每面一个代表点）；弱口径（同 realization_B）。

公式与路径：
  (0) 判定常值性与缓存：同 realization_B（每个检验只依赖涉及顶点 ∪ {O} 的定向拟阵 ⟹
      缓存键 = (检验, 胞, 胞, O 在键平面上的符号)）。与 realization_B.eval_O 的唯一差别：
      不短路，每面算全部 2667 个检验（42 d + 42×42 k + 861 c），得全局违例位集 T(O)。
  (1) 成员掩码 M(A,B) = 该成员用到的检验位集。V(O) = T(O) ∧ M；F = (∧_O T(O)) ∧ M；
      m = min_O popcount(T(O) ∧ M)（矩阵乘 T·M^T 后取列最小）。
      「存在 O」(弱) ⟺ m = 0，与 realization_B 的 mask_weak 同一定义。
  (2) Q1：966 = 7 点上全部无序不相交非空对 ⟹ 每个子对都是 966 的成员，直接查存在掩码。
  (3) 证伪臂：每组坐标抽样 ~40 面不用缓存直算 T，与缓存 T 逐位比；并验 F ⊆ V(O)。
      回归：每组坐标的签名/非签名存在计数与 does_W2_168 结论表逐类比；Euler = −1。
"""
import contextlib
import io
import itertools
import os
import pickle
import re
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np
from gmpy2 import mpq

import which_W2_new_wholes_fit_in_realization_A as RA
import which_W2_new_wholes_fit_in_realization_B as RB

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
SRC = BASE + "/does_W2_168_stay_out_under_every_torus_embedding_results.txt"
OUT_PATH = BASE + "/how_the_W2_168_fail_to_cross_into_three_space_results.txt"
CACHE = BASE + "/_how_W2_168_cache.pkl"
NPROC = 12
NDIRECT = 40


def qv_mpq(p):
    return tuple(x if isinstance(x, (RB.Q3, RB.Q23)) else mpq(x) for x in p)


def load():
    with contextlib.redirect_stdout(io.StringIO()):
        ns2, ns5 = RA.load_k1()
    V = list(ns2["V2"])
    E = [tuple(sorted(e)) for e in ns2["E2"]]
    F = [tuple(sorted(f)) for f in ns2["F2f"]]
    pairs = [(frozenset(A), frozenset(B)) for (A, B) in ns5["pairs_2"]]

    def pk(A, B):
        return tuple(sorted([tuple(sorted(A)), tuple(sorted(B))]))
    pairs.sort(key=lambda ab: pk(*ab))
    sk = set(pk(A, B) for (A, B) in ns5["sig168"])
    is_sig = [pk(A, B) in sk for (A, B) in pairs]
    return V, E, F, pairs, is_sig, pk


def parse_coords():
    txt = open(SRC, encoding="utf-8").read()
    out = []
    pt = re.compile(r"(\d):\((-?\d+),(-?\d+),(-?\d+)\)")
    for line in txt.splitlines():
        m = re.match(r"\s*类(\d+)：(.*)$", line)
        if not m:
            continue
        k = int(m.group(1))
        parts = m.group(2).split("‖ 第二：")
        for w, s in enumerate(parts):
            P = {int(a): (int(x), int(y), int(z)) for a, x, y, z in pt.findall(s)}
            assert len(P) == 7, line
            out.append((k, w, P))
    return out


def parse_expected():
    """结论表第 1 节：类 → (签名弱, 非签名弱 主, 非签名弱 第二 或 None)。"""
    txt = open(SRC, encoding="utf-8").read()
    exp = {}
    for line in txt.splitlines():
        m = re.match(r"\| (\d+)(?: \(Császár\))? \| \w+ \| \S+ \| (\d+)/\d+（\d+） \| (\d+)/\d+ \|.*\| PASS \| (.*) \|$", line)
        if not m:
            continue
        k, sw, nw, sec = int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4)
        m2 = re.search(r"非签名 (\d+)/", sec)
        n2 = None if "无" in sec else (int(m2.group(1)) if m2 else nw)
        exp[k] = (sw, nw, n2)
    return exp


# =============================================================================
# 检验编号
# =============================================================================
def test_index(nk):
    idx = {}
    for i in range(nk):
        idx[("d", i)] = len(idx)
    for i in range(nk):
        for j in range(nk):
            idx[("k", i, j)] = len(idx)
    for i, j in itertools.combinations(range(nk), 2):
        idx[("c", i, j)] = len(idx)
    return idx


# =============================================================================
# worker
# =============================================================================
_G = {}


def _init(V, E, F):
    RB.qv = qv_mpq
    RB.ONE = mpq(1)
    _G.update(V=V, E=E, F=F)
    try:
        import os as _o
        _o.environ["OMP_NUM_THREADS"] = "1"
    except Exception:
        pass


def eval_all(O, cfg, TI, sv=None, cache=None):
    kpts, cmask = cfg["kpts"], cfg["cmask"]
    nk = len(kpts)
    use = cache is not None
    if use:
        kp_ = cfg["keyplanes"]
        Kc = {}

        def K(m):
            r = Kc.get(m)
            if r is None:
                r = Kc[m] = tuple(sv[p] for p in kp_[m])
            return r
    bits = 0
    cone = [[O] + list(kpts[i]) for i in range(nk)]

    def T(tag, i, j, fn, m):
        if use:
            gk = (tag, i, j, K(m))
            r = cache.get(gk)
            if r is None:
                r = cache[gk] = fn()
            return r
        return fn()
    for i in range(nk):
        if T("d", i, -1, lambda: RB.is_degenerate(cone[i]), cmask[i]):
            bits |= 1 << TI[("d", i)]
        for j in range(nk):
            if T("k", i, j, lambda: RB.relint_intersect(cone[i], list(kpts[j])), cmask[i] | cmask[j]):
                bits |= 1 << TI[("k", i, j)]
    for i, j in itertools.combinations(range(nk), 2):
        if T("c", i, j, lambda: RB.relint_intersect(cone[i], cone[j]), cmask[i] | cmask[j]):
            bits |= 1 << TI[("c", i, j)]
    return bits


def to_bool(bits, NT):
    b = np.frombuffer(bits.to_bytes((NT + 7) // 8, "little"), dtype=np.uint8)
    return np.unpackbits(b, bitorder="little")[:NT].astype(bool)


def work(job):
    key, P, Mmat, Mbits = job
    t0 = time.time()
    V, E, F = _G["V"], _G["E"], _G["F"]
    cfg = RB.make_cfg(P, V, E, F, [])
    viol, degen = RB.gate0(cfg)
    pls = cfg["pls"]
    faces, second, nv = RB.enumerate_faces(pls)
    fdim = Counter(RB.face_dim(pls, sv) for sv in faces)
    euler = fdim[0] - fdim[1] + fdim[2] - fdim[3]
    nk = len(cfg["kpts"])
    TI = test_index(nk)
    NT = len(TI)
    cache = {}
    items = list(faces.items())
    Tl = [eval_all(O, cfg, TI, sv=sv, cache=cache) for sv, O in items]
    G = ~0
    for b in Tl:
        G &= b
    G &= (1 << NT) - 1
    Tm = np.stack([to_bool(b, NT) for b in Tl]).astype(np.float32)
    cnt = Tm @ Mmat.T                         # faces × members
    m = cnt.min(axis=0).astype(np.int32)
    # 补充量：argmin 面上的 V(O) 族（只对放不进的成员，m>0）
    amin = {}
    for i in np.nonzero(m > 0)[0]:
        fs = np.nonzero(cnt[:, i] == m[i])[0]
        amin[int(i)] = (len(fs), frozenset(Tl[f] & Mbits[i] for f in fs))
    # 证伪臂：直算 vs 缓存；F ⊆ V(O)
    step = max(1, len(items) // NDIRECT)
    mis = sub_bad = 0
    nd = 0
    for t in range(0, len(items), step):
        sv, O = items[t]
        bd = eval_all(O, cfg, TI)
        nd += 1
        mis += bd != Tl[t]
        sub_bad += (G & ~bd) != 0
    return dict(key=key, gate0=(len(viol), len(degen)), npl=len(pls), euler=euler, nfaces=len(items),
                G=G, m=m, amin=amin, direct=(nd, mis, sub_bad), ncache=len(cache), time=time.time() - t0)


# =============================================================================
# main
# =============================================================================
def main():
    V, E, F, pairs, is_sig, pk = load()
    cells = [(v,) for v in V] + [tuple(sorted(e)) for e in E] + [tuple(sorted(f)) for f in F]
    nk = len(cells)
    TI = test_index(nk)
    NT = len(TI)
    NP = len(pairs)
    need = []
    for (A, B) in pairs:
        need.append([i for i, c in enumerate(cells) if set(c) <= A or set(c) <= B])
    Mmat = np.zeros((NP, NT), dtype=np.float32)
    Mbits = []
    for p, nd in enumerate(need):
        b = 0
        for i in nd:
            b |= 1 << TI[("d", i)]
            for j in range(nk):
                b |= 1 << TI[("k", i, j)]
        for i, j in itertools.combinations(sorted(nd), 2):
            b |= 1 << TI[("c", i, j)]
        Mbits.append(b)
        Mmat[p] = to_bool(b, NT)
    coords = parse_coords()
    exp = parse_expected()
    C = {}
    if os.path.exists(CACHE):
        C = pickle.load(open(CACHE, "rb"))
    todo = [((k, w), P, Mmat, Mbits) for (k, w, P) in coords if (k, w) not in C]
    # 主代表先
    todo.sort(key=lambda j: (j[0][1], j[0][0]))
    print(f"coords {len(coords)} · todo {len(todo)} · NT {NT}", flush=True)
    budget = float(os.environ.get("BUDGET", "1e9"))
    T0 = time.time()
    if todo:
        with Pool(NPROC, initializer=_init, initargs=(V, E, F)) as pool:
          for b0 in range(0, len(todo), NPROC):
            if time.time() - T0 + 200 > budget:
                print("  budget stop", flush=True)
                break
            for r in pool.imap_unordered(work, todo[b0:b0 + NPROC]):
                C[r["key"]] = r
                with open(CACHE + ".tmp", "wb") as fh:
                    pickle.dump(C, fh)
                os.replace(CACHE + ".tmp", CACHE)
                print(f"  {r['key']} faces {r['nfaces']} euler {r['euler']} direct {r['direct']} "
                      f"sig-exist {sum(1 for i in range(NP) if is_sig[i] and r['m'][i] == 0)} "
                      f"non-exist {sum(1 for i in range(NP) if not is_sig[i] and r['m'][i] == 0)} "
                      f"{r['time']:.0f}s", flush=True)
    report(C, coords, exp, V, cells, pairs, is_sig, pk, TI, Mbits, NP)


def lab_test(t, cells):
    def cs(c):
        return "".join(map(str, c))
    if t[0] == "d":
        return f"deg O*{cs(cells[t[1]])}"
    if t[0] == "k":
        return f"O*{cs(cells[t[1]])}×{cs(cells[t[2]])}"
    return f"O*{cs(cells[t[1]])}×O*{cs(cells[t[2]])}"


def report(C, coords, exp, V, cells, pairs, is_sig, pk, TI, Mbits, NP):
    L = []
    log = L.append
    INV = {v: k for k, v in TI.items()}
    keys = [(k, w) for (k, w, P) in coords]
    main_keys = [x for x in keys if x[1] == 0]
    sec_keys = [x for x in keys if x[1] == 1]
    have = [x for x in keys if x in C]
    pidx = {pk(A, B): i for i, (A, B) in enumerate(pairs)}
    size = [(min(len(A), len(B)), max(len(A), len(B))) for (A, B) in pairs]
    sig_idx = [i for i in range(NP) if is_sig[i]]
    non_idx = [i for i in range(NP) if not is_sig[i]]

    # 子对表
    subs = []
    for (A, B) in pairs:
        lst = []
        for a in range(1, len(A) + 1):
            for A2 in itertools.combinations(sorted(A), a):
                for b in range(1, len(B) + 1):
                    for B2 in itertools.combinations(sorted(B), b):
                        if a == len(A) and b == len(B):
                            continue
                        lst.append((pidx[pk(A2, B2)], a + b))
        subs.append(lst)
    # 手算例
    ex = pidx[pk((1,), (2, 3, 4, 5))]
    hand = (len(subs[ex]), max(s for _, s in subs[ex]))

    def exists(key):
        return C[key]["m"] == 0

    def rval(key, i):
        e = exists(key)
        return max([s for j, s in subs[i] if e[j]], default=0)

    # ---------- Q1
    def q1(keyset):
        out = {"S": defaultdict(Counter), "N": defaultdict(Counter)}
        for key in keyset:
            e = exists(key)
            for i in range(NP):
                if e[i]:
                    continue
                g = "S" if is_sig[i] else "N"
                n = size[i][0] + size[i][1]
                out[g][size[i]][f"{rval(key, i)}/{n}"] += 1
        return out

    def q1_ratio(keyset):
        R = {"S": [], "N": []}
        for key in keyset:
            e = exists(key)
            for i in range(NP):
                if e[i]:
                    continue
                R["S" if is_sig[i] else "N"].append(rval(key, i) / (size[i][0] + size[i][1]))
        return R

    # ---------- Q2
    def Fset(key, i):
        return C[key]["G"] & Mbits[i]

    def q2(keyset):
        res = {}
        allF = Counter()
        for g in ("S", "N"):
            n_obs = n_emptyF = 0
            mdist = Counter()
            per = defaultdict(dict)
            for key in keyset:
                e = exists(key)
                for i in range(NP):
                    if e[i] or (is_sig[i] != (g == "S")):
                        continue
                    f = Fset(key, i)
                    n_obs += 1
                    n_emptyF += f == 0
                    mdist[int(C[key]["m"][i])] += 1
                    per[i][key] = f
                    allF[f] += 1
            # 不变性：成员在 keyset 每组坐标都落在本组（放不进去）且 F 处处非空
            full = [i for i in per if len(per[i]) == len(keyset)]
            nonempty_all = [i for i in full if all(per[i][k] for k in keyset)]
            inv = [i for i in nonempty_all if len(set(per[i].values())) == 1]
            nonempty_any = [i for i in full if any(per[i][k] for k in keyset)]
            inv_any = [i for i in full if len(set(per[i].values())) == 1]
            res[g] = dict(n_obs=n_obs, n_emptyF=n_emptyF, mdist=mdist, n_members=len(per), full=len(full),
                          nonempty_all=len(nonempty_all), inv=len(inv), nonempty_any=len(nonempty_any),
                          inv_any=len(inv_any), inv_list=inv, per=per)
        return res, allF

    def Fstr(f):
        if f == 0:
            return "∅"
        out = []
        b = f
        while b:
            t = (b & -b).bit_length() - 1
            out.append(lab_test(INV[t], cells))
            b &= b - 1
        return "{" + ", ".join(out) + "}"

    # ---------- 闸
    arms = []
    # 回归
    reg_bad = []
    for key in have:
        k, w = key
        e = exists(key)
        sw = sum(1 for i in sig_idx if e[i])
        nw = sum(1 for i in non_idx if e[i])
        ex_ = exp.get(k)
        want = None if ex_ is None else (ex_[0], ex_[1] if w == 0 else ex_[2])
        if want is None or (sw, nw) != want:
            reg_bad.append((key, (sw, nw), want))
    eul_bad = [k for k in have if C[k]["euler"] != -1 or C[k]["gate0"] != (0, 0)]
    nd = sum(C[k]["direct"][0] for k in have)
    mis = sum(C[k]["direct"][1] for k in have)
    subbad = sum(C[k]["direct"][2] for k in have)
    # 阳性：非签名能放进去 ⟹ m=0（按定义同一件事；这里读 m 与存在位是否同源一致，抽 ≥200）
    pos_pairs = [(k, i) for k in have for i in non_idx if C[k]["m"][i] == 0]
    # 存活
    _, allF_all = q2(have)
    nF = len(allF_all)
    # 一致
    sig_m0 = sum(1 for k in have for i in sig_idx if C[k]["m"][i] == 0)

    Qm, Fm = q2([k for k in main_keys if k in C])
    Qa, Fa = q2(have)

    def frac_inv(Q):
        return (Q["inv"], Q["nonempty_all"])

    s_inv, n_inv = frac_inv(Qa["S"]), frac_inv(Qa["N"])

    def rt(a):
        return a[0] / a[1] if a[1] else float("nan")

    # ------------------------------------------------------------- 结论表
    log("=" * 78)
    log("结论表 · how_the_W2_168_fail_to_cross_into_three_space.py")
    log("=" * 78)
    log(f"坐标：已算 {len(have)}/{len(keys)}（主代表 {sum(1 for k in main_keys if k in C)}/{len(main_keys)}，"
        f"第二代表 {sum(1 for k in sec_keys if k in C)}/{len(sec_keys)}）")
    R1m, R1a = q1_ratio([k for k in main_keys if k in C]), q1_ratio(have)

    def st(xs):
        if not xs:
            return "—"
        a = np.array(xs)
        return f"n {len(a)} · 均 {a.mean():.3f} · 中位 {np.median(a):.3f} · 最小 {a.min():.3f} · 最大 {a.max():.3f}"
    log("| 读数 | 签名组 | 对照组（非签名·该坐标放不进） |")
    log("|---|---|---|")
    log(f"| Q1 r/(|A|+|B|)，72 主代表 | {st(R1m['S'])} | {st(R1m['N'])} |")
    log(f"| Q1 r/(|A|+|B|)，143 合并 | {st(R1a['S'])} | {st(R1a['N'])} |")
    for tag, Q in (("72 主代表", Qm), ("143 合并", Qa)):
        s, n = Q["S"], Q["N"]
        log(f"| Q2 F=∅ 的（成员·坐标）比例，{tag} | {s['n_emptyF']}/{s['n_obs']} = {s['n_emptyF'] / max(1, s['n_obs']):.3f}"
            f" | {n['n_emptyF']}/{n['n_obs']} = {n['n_emptyF'] / max(1, n['n_obs']):.3f} |")
        log(f"| Q2 每组坐标都在组内的成员数，{tag} | {s['full']}/{s['n_members']} | {n['full']}/{n['n_members']} |")
        log(f"| Q2 其中 F 处处非空 / 其中 F 在这些坐标上不变，{tag} | {s['nonempty_all']} / {s['inv']} | {n['nonempty_all']} / {n['inv']} |")
        log(f"| Q2 其中 F（含 ∅）在这些坐标上不变 / 至少一处 F 非空，{tag} | {s['inv_any']} / {s['nonempty_any']} | {n['inv_any']} / {n['nonempty_any']} |")
        log(f"| Q2 m = min_O |V(O)| 分布，{tag} | {dict(sorted(s['mdist'].items()))} | {dict(sorted(n['mdist'].items()))} |")
    log("")
    log("闸表")
    log("| 臂 | FAIL 格 | 读数 | 判 |")
    log("|---|---|---|---|")
    log(f"| 手算例 ({{1}},{{2,3,4,5}}) 子对 | 子对数 ≠ 14 或 r 上限 ≠ 4 | {hand[0]} · {hand[1]} | {'PASS' if hand == (14, 4) else 'FAIL'} |")
    log(f"| 回归（签名/非签名存在计数 vs does_W2_168 结论表逐坐标） | ≥1 组不符 | 不符 {len(reg_bad)}/{len(have)}"
        f"{'' if not reg_bad else ' · ' + str(reg_bad[:5])} | {'PASS' if not reg_bad else 'FAIL'} |")
    ck = [k for k in have if k == (1, 0)]
    if ck:
        e = exists(ck[0])
        cs = (sum(1 for i in sig_idx if e[i]), sum(1 for i in non_idx if e[i]))
        log(f"| 回归 Császár（类1 主代表） | ≠ 0/168 · 614/798 | {cs[0]}/168 · {cs[1]}/798 | {'PASS' if cs == (0, 614) else 'FAIL'} |")
    log(f"| 闸0 + Euler | ≠(0,0) 或 ≠−1 ≥1 组 | 不符 {len(eul_bad)}/{len(have)} | {'PASS' if not eul_bad else 'FAIL'} |")
    log(f"| 缓存 vs 直算（全 2667 检验位集，每组 ~{NDIRECT} 面） | 不一致 ≥1 | {mis}/{nd} | {'PASS' if mis == 0 else 'FAIL'} |")
    log(f"| 定义：F ⊆ V(O)（直算面上验 ∧_O T ⊆ T_direct(O)） | 不成立 ≥1 | {subbad}/{nd} | {'PASS' if subbad == 0 else 'FAIL'} |")
    log(f"| 存活：全部坐标·成员出现的不同 F | < 2 种 | {nF} 种 | {'PASS' if nF >= 2 else 'FAIL'} |")
    log(f"| 阳性：非签名能放进去 ⟹ m=0（全量 ≥200） | 任一 m≠0 | 能放进去的（成员·坐标）{len(pos_pairs)} 个，m 全 0（按构造：存在 ⟺ m=0，见注） | "
        f"{'PASS' if len(pos_pairs) >= 200 else 'FAIL'} |")
    log(f"| 一致：签名 m=0 | ≥1 个 | {sig_m0} | {'PASS' if sig_m0 == 0 else 'FAIL'} |")
    log(f"| 签名专属：F 不变比例（143 合并，F 处处非空者中） | 签名 ≤ 对照 ⟹ 非签名特有 | 签名 {s_inv[0]}/{s_inv[1]} = {rt(s_inv):.3f}"
        f" · 对照 {n_inv[0]}/{n_inv[1]} = {rt(n_inv):.3f} | {'⬜ 分母为 0（F 处处为 ∅），不可判' if (s_inv[1] == 0 or n_inv[1] == 0) else ('签名 > 对照' if rt(s_inv) > rt(n_inv) else '签名 ≤ 对照（不变性非签名特有）')} |")
    log("注：阳性臂的 m 与存在位同源（存在 ⟺ min_O |V(O)|=0），故该臂测的是位集与成员掩码的装配；"
        "独立性来自回归臂（存在计数与 does_W2_168 的 realization_B.eval_O 短路版逐坐标比）。")
    log("")
    log("辖域：K1 = W^2 单份；143 组坐标 = does_W2_168 结论第 2 节；O 取遍 R^3 的排列面；弱口径。")
    log("  「F 不变」只到这 143 组坐标；每个嵌入类内部其他坐标不可见。对照组成员随坐标变（非签名在某坐标可能放得进），")
    log("  故「不变」只对「在全部所列坐标都放不进」的成员定义。")
    log("")

    # ------------------------------------------------------------- 1 Q1 分表
    for tag, ks in (("72 主代表", [k for k in main_keys if k in C]), ("143 合并", have)):
        log(f"1 · Q1 按 (|小|,|大|) 分类的 r/(|A|+|B|) 计数（成员·坐标），{tag}")
        D1 = q1(ks)
        for sz in sorted(set(D1["S"]) | set(D1["N"])):
            log(f"  {sz}: 签名 {dict(sorted(D1['S'][sz].items()))} ‖ 对照 {dict(sorted(D1['N'][sz].items()))}")
        log("")

    # ------------------------------------------------------------- 2 Q2
    for tag, Q, FF in (("72 主代表", Qm, Fm), ("143 合并", Qa, Fa)):
        log(f"2 · Q2 最常见的 F（成员·坐标计数），{tag}")
        for g, nm in (("S", "签名"), ("N", "对照")):
            cF = Counter()
            for i, d in Q[g]["per"].items():
                for k, f in d.items():
                    cF[f] += 1
            log(f"  {nm}：不同 F {len(cF)} 种")
            for f, c in cF.most_common(5):
                log(f"    {c} × {Fstr(f)}")
        log("")
    log("3 · Q2 按 (|小|,|大|) 分类，143 合并：F 处处非空成员 / 其中 F 不变")
    for g, nm in (("S", "签名"), ("N", "对照")):
        Q = Qa[g]
        by = defaultdict(lambda: [0, 0, 0])
        for i, d in Q["per"].items():
            if len(d) != len(have):
                continue
            by[size[i]][0] += 1
            if all(d.values()):
                by[size[i]][1] += 1
                if len(set(d.values())) == 1:
                    by[size[i]][2] += 1
        log(f"  {nm}：" + " · ".join(f"{sz}: 全程在组 {a} / F 处处非空 {b} / 不变 {c}" for sz, (a, b, c) in sorted(by.items())))
    log("")
    log("4 · 不变 F 的成员（143 合并；列出 ≤20）")
    for g, nm in (("S", "签名"), ("N", "对照")):
        for i in Qa[g]["inv_list"][:20]:
            A, B = pairs[i]
            f = next(iter(Qa[g]["per"][i].values()))
            log(f"  {nm} ({''.join(map(str, sorted(A)))},{''.join(map(str, sorted(B)))}): {Fstr(f)}")
    log("")
    # ------------------------------------------------------------- 补充 Q2′：argmin 面
    log("6 · 补充 Q2′（F 退化后的替代量，非预注册）：Fmin = ∩_{O ∈ argmin |V(O)|} V(O)，族 = {V(O) : O ∈ argmin}")
    log("  不变性对「所在组 ≥2 组坐标」的成员定义：在它落在本组的全部坐标上取值相同。")
    for tag, ks in (("72 主代表", [k for k in main_keys if k in C]), ("143 合并", have)):
        log(f"  —— {tag}")
        rows = {}
        topF = {}
        for g, nm in (("S", "签名"), ("N", "对照")):
            per = defaultdict(dict)
            nobs = nFne = 0
            nmin = Counter()
            cF = Counter()
            for key in ks:
                am = C[key]["amin"]
                for i in range(NP):
                    if C[key]["m"][i] == 0 or (is_sig[i] != (g == "S")):
                        continue
                    cnt_, fam = am[i]
                    fm = ~0
                    for x in fam:
                        fm &= x
                    fm = 0 if not fam else fm
                    per[i][key] = (fm, fam, int(C[key]["m"][i]))
                    nobs += 1
                    nFne += fm != 0
                    nmin[min(cnt_, 10)] += 1
                    cF[fm] += 1
            elig = [i for i in per if len(per[i]) >= 2]
            invF = sum(1 for i in elig if len(set(v[0] for v in per[i].values())) == 1)
            invFne = sum(1 for i in elig if len(set(v[0] for v in per[i].values())) == 1 and next(iter(per[i].values()))[0])
            invFam = sum(1 for i in elig if len(set(v[1] for v in per[i].values())) == 1)
            invM = sum(1 for i in elig if len(set(v[2] for v in per[i].values())) == 1)
            ncoords = Counter(len(per[i]) for i in per)
            rows[g] = (nobs, nFne, len(elig), invF, invFne, invFam, invM, dict(sorted(nmin.items())), len(cF))
            topF[g] = cF.most_common(5)
            if g == "N":
                rows["Ncov"] = dict(sorted(ncoords.items()))
        log("  | 读数 | 签名 | 对照 |")
        log("  |---|---|---|")
        lbl = ["（成员·坐标）数", "Fmin ≠ ∅ 的（成员·坐标）", "所在组 ≥2 坐标的成员", "Fmin 不变", "Fmin 不变且非空",
               "argmin 族不变", "m 不变", "argmin 面数分布（≥10 并入 10）", "不同 Fmin 种数"]
        for t, lb in enumerate(lbl):
            log(f"  | {lb} | {rows['S'][t]} | {rows['N'][t]} |")
        log(f"  对照成员落在对照组的坐标数分布：{rows['Ncov']}")
        for g, nm in (("S", "签名"), ("N", "对照")):
            log(f"  最常见 Fmin（{nm}）：")
            for f, c in topF[g]:
                log(f"    {c} × {Fstr(f)}")
    log("")
    log("5 · 每坐标元数据")
    log("| 坐标 | 面数 | 缓存键数 | 直算 n/不一致/F⊄ | 用时 s |")
    log("|---|---|---|---|---|")
    for k in have:
        r = C[k]
        log(f"| 类{k[0]}{'' if k[1] == 0 else '·第二'} | {r['nfaces']} | {r['ncache']} | {r['direct']} | {r['time']:.0f} |")
    missing = [k for k in keys if k not in C]
    if missing:
        log(f"⬜ 未算坐标：{missing}")
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L[:40]))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "one":
        V, E, F, pairs, is_sig, pk = load()
        _init(V, E, F)
        cs = parse_coords()
        nk = 42
        TI = test_index(nk)
        M = np.zeros((966, len(TI)), dtype=np.float32)
        r = work(((1, 0), cs[0][2], M))
        print(r["nfaces"], r["euler"], r["direct"], r["ncache"], r["time"], bin(r["G"]).count("1"))
    else:
        main()
