# -*- coding: utf-8 -*-
r"""
does_the_winning_family_set_the_inner_kernel_everywhere.py

算什么：W^2 单份 K1（7 顶点环面 T，V7/E21/F14）在 72 组真嵌入主代表坐标下的两件事。
  Part A · 族与侧：三族四面体 F_1 F_2 F_3（每族 7 个，框架标号 A_i = {i,i+1,i+3}，
    B_i = {i,i+2,i+3}；F_d = 共享一条差值 d 棱的 (A_i, B_j) 之并，经标号同构 φ: K1 → Z/7
    拉回 K1 标号）各自两两相对内部相交的对数；两两不交的族（独赢族）是否唯一；其核是否等于
    该坐标的 ℓ_in；ℓ_out、第三条线各是哪一族的核。
  Part B · 核线上放不进去的成员：r=1、λ ∈ {ℓ_in, ℓ_out}、在该坐标下 λ 对应一侧没有见证的成员，
    在该侧的排列面上取 m_side = min |V(O)|，读 argmin 面上的违例类型；与同侧同线放得进去的成员
    对照 (|A|,|B|)、X 含族 7-圈 C_d 的棱数、从 O 的可见性。

辖域：只 W^2 单份 K1 的 r=1 成员（420 个，λ 三条线各 140）；坐标 = does_W2_168_stay_out_under_
every_torus_embedding_results.txt 第 2 节 72 类主代表；签名 168 与 r=0 界外。O 取排列面代表点
（精确有理），侧 = 射线奇偶（有界侧 W_in / 无界侧 W_out）。Part B 的一切结论只到这 72 组坐标。

公式：
  族：F_d = {A_i ∪ B_j : |A_i ∩ B_j| = 2，该共享棱差值 = d}，d ∈ {1,2,3}；K1 标号四面体 = φ^{-1}(F_d)，
    φ 取 K1 的 14 面 → A∪B 的第一个双射（42 个；换 φ 只轮换族的名字，族集合不变，本脚本验之）。
  内部相交对数 = #{t<t' ∈ F_d : relint(conv t) ∩ relint(conv t') ≠ ∅}（RB.relint_intersect，精确）。
  族核 = {c ∈ H_1(T;F2) : c 的代表 ∈ B_1(T ∪ F_d)}（与 do_the_heegaard_kernels_... 同一算法）。
  ℓ_in / ℓ_out：读 do_the_heegaard_kernels_decide_which_W2_pairs_fit_results.txt 第 1 节（见证·链环
    两读数一致者）。第三条线 = {a, b, a+b} \ {ℓ_in, ℓ_out}。
  Part B：V(O) = T(O) ∧ M(A,B)（how_the_W2_168_fail_to_cross_into_three_space.eval_all 的全 2667 位
    检验集，按成员掩码截取）；m_side = min_{O：side(O) = λ 的侧} |V(O)|；
    违例类型：d(σ) 锥胞退化 · k_X(σ,τ) 锥胞 × X 内的 K1 胞 · k_T(σ,τ) 锥胞 × X 外的 K1 胞 · c(σ,σ') 锥胞 × 锥胞；
    k_T 再分 k_AB（τ ⊂ A∪B 且跨 A、B）与 k_out（τ 含 A∪B 外顶点），只在 Fmin = ∩_argmin V(O) 上读；
    可见性 vis(O,X) ⟺ 无 d(σ)、无 k_X(σ,τ)（σ,τ ⊂ X），即 X 到以 O 为心的球面的径向投影单射
    （退化情形 O ∈ aff σ 记为不单射）。
  7-圈 C_d = (0, d, 2d, …, 6d) 的 7 条棱，经 φ 拉回；读 |E(C_d) ∩ E(X)|。

运行：`A` = 只做 Part A 并写结果文件；`batch i j` = Part B 第 i..j 类（写临时 JSON）；
  `report` = Part A + Part B 汇总写结果并删临时件；`hand` = 可见性手算例。
"""
import contextlib
import io
import itertools
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool

from gmpy2 import mpq

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
sys.path.insert(0, BASE)
with contextlib.redirect_stdout(io.StringIO()):
    import do_the_heegaard_kernels_decide_which_W2_pairs_fit as HK
import which_W2_new_wholes_fit_in_realization_B as RB

OUT = BASE + "/does_the_winning_family_set_the_inner_kernel_everywhere_results.txt"
TMP = BASE + "/_does_the_winning_family_tmp.json"
HK_RES = BASE + "/do_the_heegaard_kernels_decide_which_W2_pairs_fit_results.txt"
LINES = ("a", "b", "a+b")
KOF = {"a": 1, "b": 2, "a+b": 3}
_MAIN = HK._MAIN


# =============================================================================
# 族、φ、核
# =============================================================================
def dc(u, v, n=7):
    d = (u - v) % n
    return min(d, n - d)


def families_z7():
    n = 7
    A0 = [tuple(sorted((i % n, (i + 1) % n, (i + 3) % n))) for i in range(n)]
    B0 = [tuple(sorted((i % n, (i + 2) % n, (i + 3) % n))) for i in range(n)]
    fams = {}
    for d in (1, 2, 3):
        fam = []
        for i in range(n):
            hj = [j for j in range(n) if len(set(A0[i]) & set(B0[j])) == 2
                  and dc(*sorted(set(A0[i]) & set(B0[j]))) == d]
            assert len(hj) == 1
            fam.append(tuple(sorted(set(A0[i]) | set(B0[hj[0]]))))
        assert len(set(fam)) == 7
        fams[d] = fam
    return set(A0) | set(B0), fams


def isos(T0):
    out = []
    for p in itertools.permutations(range(7)):
        phi = dict(zip(HK.V, p))
        if {tuple(sorted(phi[x] for x in f)) for f in HK.F} == T0:
            out.append(phi)
    return out


def fam_kernel(tets):
    tri2 = set(HK.F)
    for t in tets:
        tri2 |= set(itertools.combinations(t, 3))
    Bs = HK.echelon([HK.emask([(f[0], f[1]), (f[0], f[2]), (f[1], f[2])]) for f in tri2])
    return [HK.LN[k] for k in (1, 2, 3) if HK.reduce_(HK.REP[k], Bs) == 0]


def setup_families():
    T0, fz = families_z7()
    ISO = isos(T0)
    phi = ISO[0]
    inv = {z: v for v, z in phi.items()}
    fam = {d: [tuple(sorted(inv[z] for z in t)) for t in fz[d]] for d in (1, 2, 3)}
    cyc = {d: [tuple(sorted((inv[(k * d) % 7], inv[((k + 1) * d) % 7]))) for k in range(7)] for d in (1, 2, 3)}
    ker = {d: fam_kernel(fam[d]) for d in (1, 2, 3)}
    # 换 φ：族集合是否不变（只换名）
    base = {frozenset(fam[d]) for d in (1, 2, 3)}
    same = 0
    for ph in ISO:
        iv = {z: v for v, z in ph.items()}
        s = {frozenset(tuple(sorted(iv[z] for z in t)) for t in fz[d]) for d in (1, 2, 3)}
        same += s == base
    return dict(phi=phi, n_iso=len(ISO), iso_same=same, fam=fam, cyc=cyc, ker=ker)


# =============================================================================
# 坐标与 ℓ
# =============================================================================
def load_coords():
    return HK.load_coords()


def load_ell():
    """HK 结果第 1 节：类 → (ℓ_in, ℓ_out, {线: (n, fit)}, {线: (内, 外)})。只收见证 = 链环的行。"""
    out = {}
    pat = re.compile(r"^\| (\d+) \| (\d+)/(\d+) \| (\d+)/(\d+) \| (\d+)/(\d+) \| \w+ \| "
                     r"(\d+)/(\d+)/(\d+)/(\d+) \| (\d+)/(\d+)/(\d+)/(\d+) \| (\d+)/(\d+)/(\d+)/(\d+) \| "
                     r"\['([ab+]+)'\]·\['([ab+]+)'\] \| \['([ab+]+)'\]·\['([ab+]+)'\] \|")
    for line in io.open(HK_RES, encoding="utf-8"):
        m = pat.match(line)
        if not m:
            continue
        g = m.groups()
        k = int(g[0])
        assert g[19] == g[20] and g[21] == g[22], line
        fit = {LINES[t]: (int(g[1 + 2 * t]), int(g[2 + 2 * t])) for t in range(3)}
        io_ = {LINES[t]: (int(g[7 + 4 * t]), int(g[8 + 4 * t])) for t in range(3)}
        out[k] = (g[19], g[21], fit, io_)
    return out


def partA(FS, coords, ELL):
    rows = []
    for clsno, P in coords:
        cq = {v: tuple(mpq(x) for x in P[v]) for v in P}
        ov = {}
        for d in (1, 2, 3):
            ov[d] = sum(1 for t1, t2 in itertools.combinations(FS["fam"][d], 2)
                        if RB.relint_intersect([cq[v] for v in t1], [cq[v] for v in t2]))
        win = [d for d in (1, 2, 3) if ov[d] == 0]
        lin, lout, _, _ = ELL[clsno]
        third = [x for x in LINES if x not in (lin, lout)][0]
        fam_of = {FS["ker"][d][0]: d for d in (1, 2, 3)}
        rows.append(dict(cls=clsno, ov=ov, win=win, lin=lin, lout=lout, third=third,
                         win_ker=[FS["ker"][d][0] for d in win],
                         dout=fam_of[lout], d3=fam_of[third]))
    return rows


def partA_lines(FS, rowsA):
    L = []
    log = L.append
    a1 = [r["cls"] for r in rowsA if len(r["win"]) != 1]
    a2 = [r["cls"] for r in rowsA if len(r["win"]) == 1 and r["win_ker"][0] != r["lin"]]
    kers_bij = sorted(FS["ker"][d][0] for d in (1, 2, 3)) == sorted(LINES) and all(len(FS["ker"][d]) == 1 for d in (1, 2, 3))
    a3 = [r["cls"] for r in rowsA if len(r["win"]) == 1 and not (r["dout"] != r["win"][0] and r["d3"] not in (r["win"][0], r["dout"]))]
    # ℓ_out 所属族在两个输家里的相交对数名次
    rank = Counter()
    for r in rowsA:
        if len(r["win"]) != 1:
            continue
        losers = [d for d in (1, 2, 3) if d != r["win"][0]]
        o_out, o_3 = r["ov"][r["dout"]], r["ov"][r["d3"]]
        rank["ℓ_out 族相交更少" if o_out < o_3 else ("相等" if o_out == o_3 else "ℓ_out 族相交更多")] += 1
    J = lambda b: "PASS" if b else "FAIL"
    log("=" * 78)
    log("Part A 结论表 · 族与侧（72 主代表）")
    log("=" * 78)
    log("| 臂 | FAIL 格 | 读数 | 判 |")
    log("|---|---|---|---|")
    log(f"| A1 一族独赢 | 任一坐标两两不交族数 ≠ 1 | 违例 {len(a1)}/72 {a1[:10]} · 独赢族数分布 {dict(Counter(len(r['win']) for r in rowsA))} | {J(not a1)} |")
    log(f"| A2 独赢族即内核 | 任一坐标独赢族核 ≠ ℓ_in | 违例 {len(a2)}/{sum(1 for r in rowsA if len(r['win']) == 1)} {a2[:10]} | {J(not a2)} |")
    log(f"| A3 第三线即剩族 | 第三线 ≠ 非独赢·非 ℓ_out 族的核 | 违例 {len(a3)}/72 {a3[:10]} · 族核是 族→线 双射：{kers_bij}（⟹ A2 成立时 A3 与「ℓ_out 属某输家族」按构造成立，本臂无牙） | {J(not a3)}（无牙） |")
    log(f"| 回归 Császár（类 1） | 相交对数 ≠ 18/0/8 · 核 ≠ a+b/b/a | {[rowsA[0]['ov'][d] for d in (1, 2, 3)]} · {[FS['ker'][d] for d in (1, 2, 3)]} | "
        f"{J([rowsA[0]['ov'][d] for d in (1, 2, 3)] == [18, 0, 8] and [FS['ker'][d] for d in (1, 2, 3)] == [['a+b'], ['b'], ['a']])} |")
    log(f"| 换 φ 族集合不变 | 42 个 φ 中任一给出不同族集合 | 相同 {FS['iso_same']}/{FS['n_iso']} | {J(FS['iso_same'] == FS['n_iso'])} |")
    log("")
    log(f"非预注册读数 · 两个输家族里 ℓ_out 所属族的相交对数名次：{dict(rank)}")
    log(f"独赢族 d 分布：{dict(Counter(r['win'][0] for r in rowsA if len(r['win']) == 1))} · "
        f"(ℓ_in, ℓ_out) 族对分布：{dict(Counter((r['win'][0] if r['win'] else None, r['dout']) for r in rowsA))}")
    log(f"φ（K1 → Z/7，42 取第一个）：{FS['phi']}")
    for d in (1, 2, 3):
        log(f"  F_{d}：{FS['fam'][d]} · 核 {FS['ker'][d]} · C_{d} 棱 {FS['cyc'][d]}")
    log("辖域：72 类主代表坐标；族与核是 K1 组合量（与坐标无关），只有相交对数随坐标变；ℓ_in/ℓ_out 读自 HK 结果第 1 节。")
    log("")
    log("A · 逐类")
    log("| 类 | F1 相交对 | F2 | F3 | 独赢族 | 其核 | ℓ_in | ℓ_out（族） | 第三线（族） | A1 | A2 | A3 |")
    log("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rowsA:
        w = r["win"]
        log(f"| {r['cls']} | {r['ov'][1]} | {r['ov'][2]} | {r['ov'][3]} | {w} | {r['win_ker']} | {r['lin']} | "
            f"{r['lout']}（F{r['dout']}） | {r['third']}（F{r['d3']}） | {J(len(w) == 1)} | "
            f"{J(len(w) == 1 and r['win_ker'][0] == r['lin'])} | {J(r['cls'] not in a3)} |")
    return L, dict(a1=a1, a2=a2, a3=a3)




# =============================================================================
# Part B · 几何 worker
# =============================================================================
with contextlib.redirect_stdout(io.StringIO()):
    import how_the_W2_168_fail_to_cross_into_three_space as HW
NPROC = 12
NDIRECT = 10
_G = {}


def _winit(V, E, F):
    HW._init(V, E, F)
    _G.update(V=V, E=E, F=F)


def work(job):
    """一组坐标：全部排列面的 T(O)（2667 位）与侧；对每个目标成员读 m_side 等。"""
    clsno, P, mem = job
    t0 = time.time()
    V, E, F = _G["V"], _G["E"], _G["F"]
    cfg = RB.make_cfg(P, V, E, F, [])
    coord = cfg["coord"]
    tris = [tuple(coord[v] for v in f) for f in F]
    faces, second, nv = RB.enumerate_faces(cfg["pls"])
    TI = HW.test_index(len(cfg["kpts"]))
    cache = {}
    items = list(faces.items())
    Tl, sd = [], []
    for sv, O in items:
        Tl.append(HW.eval_all(O, cfg, TI, sv=sv, cache=cache))
        sd.append(HK.side(O, tris))
    # 证伪臂：抽面直算（不用缓存）
    step = max(1, len(items) // NDIRECT)
    mis = nd = 0
    for t in range(0, len(items), step):
        nd += 1
        mis += HW.eval_all(items[t][1], cfg, TI) != Tl[t]
    out = {}
    for (i, s, M, Md, MkX, MkT, Mc) in mem:
        VM = Md | MkX
        best, arg = None, []
        mo = None
        nside = nvis = 0
        for f in range(len(Tl)):
            T = Tl[f]
            c = (T & M).bit_count()
            if sd[f] == s:
                nside += 1
                if T & VM == 0:
                    nvis += 1
                if best is None or c < best:
                    best, arg = c, [f]
                elif c == best:
                    arg.append(f)
            elif sd[f] != "T":
                if mo is None or c < mo:
                    mo = c
        rec = dict(m_side=best, m_other=mo, nside=nside, nvis=nvis, narg=len(arg))
        if best:
            fm = M
            sig = Counter()
            vsets = set()
            vis_arg = 0
            for f in arg:
                v = Tl[f] & M
                fm &= v
                vsets.add(v)
                sig[((v & Md).bit_count(), (v & MkX).bit_count(), (v & MkT).bit_count(), (v & Mc).bit_count())] += 1
                vis_arg += (v & VM) == 0
            rec.update(Fmin=hex(fm), V0=hex(Tl[arg[0]] & M), nV=len(vsets), vis_arg=vis_arg,
                       sig=[[list(k), c] for k, c in sig.most_common()])
        out[str(i)] = rec
    return dict(cls=clsno, nfaces=len(items), side_cnt=dict(Counter(str(x) for x in sd)),
                direct=[nd, mis], ncache=len(cache), res=out, time=time.time() - t0)


# =============================================================================
# Part B · 主进程装配
# =============================================================================
def setup_B():
    V, E, F, pairs_hw, is_sig_hw, pk = HW.load()
    cells = [(v,) for v in V] + [tuple(sorted(e)) for e in E] + [tuple(sorted(f)) for f in F]
    nk = len(cells)
    TI = HW.test_index(nk)
    hk_idx = {frozenset([frozenset(A), frozenset(B)]): i for i, (A, B) in enumerate(HK.pairs)}
    hw_of = {}
    for j, (A, B) in enumerate(pairs_hw):
        hw_of[hk_idx[frozenset([A, B])]] = j
    masks = {}
    for i, (A, B) in enumerate(HK.pairs):
        if HK.R_[i] != 1:
            continue
        need = [t for t, c in enumerate(cells) if set(c) <= A or set(c) <= B]
        ns = set(need)
        Md = MkX = MkT = Mc = 0
        for a in need:
            Md |= 1 << TI[("d", a)]
            for b in range(nk):
                if b in ns:
                    MkX |= 1 << TI[("k", a, b)]
                else:
                    MkT |= 1 << TI[("k", a, b)]
        for a, b in itertools.combinations(sorted(need), 2):
            Mc |= 1 << TI[("c", a, b)]
        masks[i] = (Md | MkX | MkT | Mc, Md, MkX, MkT, Mc)
    return dict(V=V, E=E, F=F, cells=cells, TI=TI, INV={v: k for k, v in TI.items()}, masks=masks, hw_of=hw_of)


def members_for(clsno, ELL):
    lin, lout = ELL[clsno][0], ELL[clsno][1]
    out = []
    for i in range(len(HK.pairs)):
        if HK.R_[i] != 1:
            continue
        lam = HK.LN[HK.LAM[i]]
        if lam in (lin, lout):
            out.append((i, 1 if lam == lin else 0))
    return out


def run_batch(i, j):
    C = json.load(io.open(TMP, encoding="utf-8")) if os.path.exists(TMP) else {}
    SB = setup_B()
    ELL = load_ell()
    jobs = []
    for clsno, P in load_coords():
        if i <= clsno <= j and str(clsno) not in C:
            mem = [(m, s) + SB["masks"][m] for m, s in members_for(clsno, ELL)]
            jobs.append((clsno, P, mem))
    print(f"jobs {len(jobs)}", flush=True)
    with Pool(NPROC, initializer=_winit, initargs=(SB["V"], SB["E"], SB["F"])) as pool:
        for r in pool.imap_unordered(work, jobs):
            C[str(r["cls"])] = r
            with io.open(TMP + ".tmp", "w", encoding="utf-8") as fh:
                json.dump(C, fh)
            os.replace(TMP + ".tmp", TMP)
            print(f"  类{r['cls']} 面 {r['nfaces']} 侧 {r['side_cnt']} 直算 {r['direct']} {r['time']:.0f}s", flush=True)


# =============================================================================
# 可见性手算例
# =============================================================================
def vis_injective(O, Xcells):
    """径向投影单射（本脚本口径）：无退化锥 O*σ，无 relint(O*σ) ∩ relint(τ)，σ,τ ∈ X。"""
    for s in Xcells:
        if RB.is_degenerate([O] + list(s)):
            return False
        for t in Xcells:
            if RB.relint_intersect([O] + list(s), list(t)):
                return False
    return True


def hand_vis():
    q = mpq
    P = lambda x, y, z: (q(x), q(y), q(z))
    quads = [[(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)],
             [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)], [(0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)],
             [(0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1)], [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)]]

    def cplx(qs):
        tr = []
        for qd in qs:
            a, b, c, d = [P(*x) for x in qd]
            tr += [(a, b, c), (a, c, d)]
        cs = set()
        for t in tr:
            for k in (1, 2, 3):
                for s in itertools.combinations(t, k):
                    cs.add(tuple(sorted(s)))
        return list(cs)
    face = cplx(quads[:1])
    surf = cplx(quads)
    c, far = P(q(1, 2), q(1, 2), q(1, 2)), P(q(1, 2), q(1, 2), 3)
    r = [vis_injective(c, face), vis_injective(far, face), vis_injective(far, surf), vis_injective(c, surf)]
    ok = r == [True, True, False, True]
    return ok, (f"手算例 可见性（单位立方体）：底面从中心 {r[0]}（期望 True）· 底面从 (1/2,1/2,3) {r[1]}（True）· "
                f"整表面从 (1/2,1/2,3) {r[2]}（False）· 整表面从中心 {r[3]}（True）: {'PASS' if ok else 'FAIL'}")


# =============================================================================
# 汇总
# =============================================================================
def report():
    import statistics as st
    FS = setup_families()
    coords = load_coords()
    ELL = load_ell()
    rowsA = partA(FS, coords, ELL)
    LA, _ = partA_lines(FS, rowsA)
    C = json.load(io.open(TMP, encoding="utf-8"))
    assert all(str(c) in C for c, _ in coords), "缺类"
    SB = setup_B()
    cells, INV = SB["cells"], SB["INV"]
    HWC = None
    hw_cache = BASE + "/_how_W2_168_cache.pkl"
    if os.path.exists(hw_cache):
        import pickle
        with open(hw_cache, "rb") as fh:
            HWC = pickle.load(fh)
    hand_ok, hand_line = hand_vis()
    fam_of_line = {FS["ker"][d][0]: d for d in (1, 2, 3)}
    cyc_sets = {d: set(FS["cyc"][d]) for d in (1, 2, 3)}

    def Xedges(i):
        A, B = HK.pairs[i]
        return {e for e in HK.E if (e[0] in A and e[1] in A) or (e[0] in B and e[1] in B)}

    def Fstr(h):
        f = int(h, 16)
        out = []
        while f:
            t = (f & -f).bit_length() - 1
            out.append(HW.lab_test(INV[t], cells))
            f &= f - 1
        return "{" + ", ".join(out) + "}" if out else "∅"

    obs = []
    reg_fit = []
    reg_hw = []
    reg_lt = []
    dmis = dn = 0
    per_cls = []
    for clsno, P in coords:
        r = C[str(clsno)]
        dn += r["direct"][0]
        dmis += r["direct"][1]
        lin, lout, fit, io_ = ELL[clsno]
        cnt = {1: [0, 0], 0: [0, 0]}
        mhist = {1: Counter(), 0: Counter()}
        for m, s in members_for(clsno, ELL):
            rec = r["res"][str(m)]
            lam = HK.LN[HK.LAM[m]]
            A, B = HK.pairs[m]
            xe = Xedges(m)
            o = dict(cls=clsno, i=m, side=s, lam=lam, fit=rec["m_side"] == 0, rec=rec,
                     size=(min(len(A), len(B)), max(len(A), len(B))),
                     cyc_lam=len(xe & cyc_sets[fam_of_line[lam]]),
                     cyc_max=max(len(xe & cyc_sets[d]) for d in (1, 2, 3)),
                     cyc_any7=any(cyc_sets[d] <= xe for d in (1, 2, 3)),
                     vis=rec["nvis"] > 0, visfrac=rec["nvis"] / max(1, rec["nside"]))
            obs.append(o)
            cnt[s][0 if o["fit"] else 1] += 1
            if not o["fit"]:
                mhist[s][rec["m_side"]] += 1
            if HWC is not None and (clsno, 0) in HWC:
                mg = int(HWC[(clsno, 0)]["m"][SB["hw_of"][m]])
                mm = min(x for x in (rec["m_side"], rec["m_other"]) if x is not None)
                if mg > mm:
                    reg_hw.append((clsno, m, mg, mm))
                elif mg < mm:
                    reg_lt.append((clsno, m, mg, mm))
        if cnt[1][0] != io_[lin][0] or cnt[0][0] != io_[lout][1]:
            reg_fit.append((clsno, cnt, io_[lin], io_[lout]))
        per_cls.append((clsno, lin, lout, cnt, mhist, r))
    U = [o for o in obs if not o["fit"]]
    Fi = [o for o in obs if o["fit"]]

    def only(x, y):
        return "只 U" if x and not y else ("只 Fit" if y and not x else ("两组皆 0" if not x and not y else "两组都有"))

    J = lambda b: "PASS" if b else "FAIL"
    L = []
    log = L.append
    log("=" * 78)
    log("Part B 结论表 · 核线上放不进去的成员被什么挡住（72 主代表）")
    log("=" * 78)
    nU = {s: sum(1 for o in U if o["side"] == s) for s in (1, 0)}
    nF = {s: sum(1 for o in Fi if o["side"] == s) for s in (1, 0)}
    log(f"（成员·坐标）观测：放不进去 U = {len(U)}（ℓ_in 侧 {nU[1]} · ℓ_out 侧 {nU[0]}）· 放得进去 Fit = {len(Fi)}（ℓ_in 侧 {nF[1]} · ℓ_out 侧 {nF[0]}）")
    log(f"U 的 m_side 分布：{dict(sorted(Counter(o['rec']['m_side'] for o in U).items()))}")
    log(f"U 的 m_other（另一侧最小）分布：{dict(sorted(Counter(o['rec']['m_other'] for o in U).items()))}")
    log("")
    log("B · 挡因候选表（每格：满足该特征的观测数 / 组内观测数）")
    log("| 特征 | 放不进去组 U | 放得进去组 Fit | 只在一组出现？ |")
    log("|---|---|---|---|")
    for sz in sorted(set(o["size"] for o in obs)):
        x, y = sum(1 for o in U if o["size"] == sz), sum(1 for o in Fi if o["size"] == sz)
        log(f"| (|小|,|大|) = {sz} | {x}/{len(U)} | {y}/{len(Fi)} | {only(x, y)} |")
    for k in sorted(set(o["cyc_lam"] for o in obs)):
        x, y = sum(1 for o in U if o["cyc_lam"] == k), sum(1 for o in Fi if o["cyc_lam"] == k)
        log(f"| |E(C_λ的族) ∩ E(X)| = {k} | {x}/{len(U)} | {y}/{len(Fi)} | {only(x, y)} |")
    for k in sorted(set(o["cyc_max"] for o in obs)):
        x, y = sum(1 for o in U if o["cyc_max"] == k), sum(1 for o in Fi if o["cyc_max"] == k)
        log(f"| max_d |E(C_d) ∩ E(X)| = {k} | {x}/{len(U)} | {y}/{len(Fi)} | {only(x, y)} |")
    x, y = sum(o["cyc_any7"] for o in U), sum(o["cyc_any7"] for o in Fi)
    log(f"| X 含某族整条 7-圈 | {x}/{len(U)} | {y}/{len(Fi)} | {only(x, y)}（A,B 不交 ⟹ X 无 A–B 棱，Hamilton 7-圈结构上装不进） |")
    x, y = sum(o["vis"] for o in U), sum(o["vis"] for o in Fi)
    log(f"| 本侧存在 O 使 X 可见（投影单射） | {x}/{len(U)} | {y}/{len(Fi)} | {only(x, y)}（Fit 组按定义恒真：见证 O 处 V(O)=∅ ⊇ 可见性检验） |")
    for s, nm in ((1, "ℓ_in 侧"), (0, "ℓ_out 侧")):
        Us = [o for o in U if o["side"] == s]
        Fs = [o for o in Fi if o["side"] == s]
        log(f"| {nm}：本侧存在 O 使 X 可见 | {sum(o['vis'] for o in Us)}/{len(Us)} | {sum(o['vis'] for o in Fs)}/{len(Fs)} | |")
    log(f"| 本侧可见面占比（中位 · 均值） | {st.median([o['visfrac'] for o in U]):.3f} · {st.mean([o['visfrac'] for o in U]):.3f} | "
        f"{st.median([o['visfrac'] for o in Fi]):.3f} · {st.mean([o['visfrac'] for o in Fi]):.3f} | 连续量 |")
    log("")
    log("B · 违例类型（U 组；argmin 面 = 本侧 |V(O)| 取到 m_side 的面）")
    log("  d 锥胞退化 · k_X 锥胞×X 内 K1 胞 · k_T 锥胞×X 外 K1 胞 · c 锥胞×锥胞")
    has = Counter()
    allarg = Counter()
    for o in U:
        sg = o["rec"]["sig"]
        for t, nm in enumerate(("d", "k_X", "k_T", "c")):
            if any(k[t] > 0 for k, c in sg):
                has[nm] += 1
            if all(k[t] > 0 for k, c in sg):
                allarg[nm] += 1
    log("| 类型 | 至少一个 argmin 面含此型 | 全部 argmin 面含此型 |")
    log("|---|---|---|")
    for nm in ("d", "k_X", "k_T", "c"):
        log(f"| {nm} | {has[nm]}/{len(U)} | {allarg[nm]}/{len(U)} |")
    log(f"argmin 面中至少一个上 X 可见（V(O) 无 d、无 k_X）的 U 观测：{sum(1 for o in U if o['rec']['vis_arg'] > 0)}/{len(U)}")
    sigc = Counter()
    for o in U:
        for k, c in o["rec"]["sig"]:
            sigc[tuple(k)] += 1
    log("argmin 面违例签名 (d, k_X, k_T, c) 最常见（（观测·签名）计）：" + " · ".join(f"{k}×{c}" for k, c in sigc.most_common(8)))
    fmc = Counter(o["rec"]["Fmin"] for o in U)
    log(f"Fmin = ∩_argmin V(O)：非空 {sum(1 for o in U if int(o['rec']['Fmin'], 16))}/{len(U)} · 不同 {len(fmc)} 种 · 最常见：")
    for h, c in fmc.most_common(6):
        log(f"    {c} × {Fstr(h)}")
    # Fmin 中违例检验的细分：k 的 τ 按「τ ⊂ X（k_X）· τ ⊂ A∪B 且跨 A,B（k_AB）· τ 含 A∪B 外顶点（k_out）」
    tk = Counter()
    obs_has = Counter()
    dimc = Counter()
    for o in U:
        A, B = HK.pairs[o["i"]]
        AB = A | B
        f = int(o["rec"]["Fmin"], 16)
        kinds = set()
        while f:
            t = (f & -f).bit_length() - 1
            f &= f - 1
            tt = INV[t]
            if tt[0] != "k":
                kinds.add(tt[0])
                tk[tt[0]] += 1
                continue
            s, tau = cells[tt[1]], cells[tt[2]]
            st_ = set(tau)
            kd = "k_X" if (st_ <= A or st_ <= B) else ("k_AB" if st_ <= AB else "k_out")
            kinds.add(kd)
            tk[kd] += 1
            dimc[(len(s) - 1, len(tau) - 1, kd)] += 1
        for kd in kinds:
            obs_has[kd] += 1
    log(f"Fmin 检验细分（检验计数）：{dict(tk)} · 含该型的 U 观测：{ {k: f'{v}/{len(U)}' for k, v in obs_has.items()} }")
    log("  k_AB = O*σ 穿过一个跨 A、B 的 K1 胞 τ（τ ⊂ A∪B，τ ⊄ A，τ ⊄ B）· k_out = τ 含 A∪B 外顶点")
    log("  (dim σ, dim τ, 型) 最常见：" + " · ".join(f"{k}×{c}" for k, c in dimc.most_common(8)))
    v0 = Counter(Fstr(o["rec"]["V0"]) for o in U if o["rec"]["m_side"] == 1)
    log("m_side = 1 的 U 观测，首个 argmin 面的唯一违例：" + " · ".join(f"{c}×{k}" for k, c in v0.most_common(8)))
    rec_mem = Counter(o["i"] for o in U)
    log(f"U 组涉及不同成员 {len(rec_mem)} 个；出现坐标数分布 {dict(sorted(Counter(rec_mem.values()).items()))}；最常出现："
        + " · ".join(f"({''.join(map(str, sorted(HK.pairs[i][0])))},{''.join(map(str, sorted(HK.pairs[i][1])))})×{c}"
                     for i, c in rec_mem.most_common(6)))
    log("")
    log("B 闸表")
    log("| 臂 | FAIL 格 | 读数 | 判 |")
    log("|---|---|---|---|")
    log(f"| 回归 本侧可放数 | 任一坐标 m_side=0 计数 ≠ HK 见证 仅内/仅外 | 不符 {len(reg_fit)}/72 {reg_fit[:3]} | {J(not reg_fit)} |")
    log(f"| 回归 全局 m | how_the_W2_168 缓存 m（主代表，O 取遍全部面）> min(m_side, m_other)（O 不在 T 上） | 违例 {len(reg_hw)} {reg_hw[:3]}{'' if HWC else ' ⬜ 缓存缺'} | {J(HWC is not None and not reg_hw)} |")
    log(f"|  └ 严格 < 的（成员·坐标） | — | {len(reg_lt)} 个，缓存 m 更小 ⟹ 全局 argmin 在 O ∈ T 的面上（本脚本不记 T 面上的 m，⬜ 未直接核） · 例 {reg_lt[:3]} | 读数 |")
    log(f"| 缓存 vs 直算 | 抽面直算 T ≠ 缓存 T | {dmis}/{dn} | {J(dmis == 0)} |")
    log(f"| 手算例 可见性 | 立方体四例任一不符 | {hand_line.split('：', 1)[1]} | {J(hand_ok)} |")
    log("")
    log("辖域：72 类主代表坐标；U/Fit 均只取 λ ∈ {ℓ_in, ℓ_out} 的 r=1 成员、只在 λ 对应一侧读；挡因只在这 72 组上成立。")
    log("")
    log("B · 逐类（U 数 / Fit 数，按侧；U 的 m_side 分布）")
    log("| 类 | ℓ_in | ℓ_out | ℓ_in 侧 U/Fit | ℓ_in 侧 U m_side | ℓ_out 侧 U/Fit | ℓ_out 侧 U m_side | 面 | 用时 s |")
    log("|---|---|---|---|---|---|---|---|---|")
    for clsno, lin, lout, cnt, mh, r in per_cls:
        log(f"| {clsno} | {lin} | {lout} | {cnt[1][1]}/{cnt[1][0]} | {dict(sorted(mh[1].items()))} | {cnt[0][1]}/{cnt[0][0]} | "
            f"{dict(sorted(mh[0].items()))} | {r['nfaces']} | {r['time']:.0f} |")
    with io.open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(LA + [""] + L) + "\n")
    print("\n".join(L[:70]))
    os.remove(TMP)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) >= 2 else ""
    if cmd == "A":
        FS = setup_families()
        coords = load_coords()
        assert len(coords) == 72
        ELL = load_ell()
        assert len(ELL) == 72, len(ELL)
        rowsA = partA(FS, coords, ELL)
        L, _ = partA_lines(FS, rowsA)
        with io.open(OUT, "w", encoding="utf-8") as fh:
            fh.write("\n".join(L) + "\n")
        print("\n".join(L[:25]))
    elif cmd == "batch":
        run_batch(int(sys.argv[2]), int(sys.argv[3]))
    elif cmd == "report":
        report()
    elif cmd == "hand":
        print(hand_vis()[1])
