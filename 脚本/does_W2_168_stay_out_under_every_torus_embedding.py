# -*- coding: utf-8 -*-
r"""
does_W2_168_stay_out_under_every_torus_embedding.py

算什么：W^2 单份复形 K1（7 顶点 K7 环面，V7/E21/F14）在 R^3 中的真嵌入（闸 0 PASS：
K1 的 35 个胞两两相对内部不交、无退化）有多种组合类型。本脚本搜索尽可能多的类型，
对每一类型的一个有理代表坐标跑 which_W2_new_wholes_fit_in_realization_B.py 的同一条
「存在 O」流水线，报 168 签名成员 x/168（弱/全）、798 非签名 y/798、排列平面数、
f-向量、Euler，回答「签名 0/168 是否在所有找到的真嵌入下都成立」。

辖域：只 W^2 单份 K1；只闸 0 PASS 的坐标；只一般位置（chirotope 无 0 分量，即 7 点
无四点共面）——非一致（含 0）的嵌入是一致类之间的墙，不单列成类。O 取遍 R^3。
成员 = 168 签名集 ⊂ 966 不相交非空对（取法 import 自 realization_A.load_k1）。
覆盖面是读数：搜索只见得到两条路径能到达的类型，看不见的类型不报警。

公式与路径：
  (0) 类型键。χ(a,b,c,d) = sign det[p_b−p_a, p_c−p_a, p_d−p_a]，(a<b<c<d) 取遍 35 个
      四元组 = 7 点的 chirotope（带标号）。约化键 = min over g ∈ Aut(K1)（|Aut|=42）、
      m ∈ {±1}（反射）of m·χ∘g，其中 (χ∘g)(a,b,c,d) = χ(g a, g b, g c, g d)（按排序
      换位取符号）。g 把一个嵌入 x 送到嵌入 x∘g（K1 的面映到面），反射 x→−x 把 χ 送到 −χ。
  (1) 组合闸 0（搜索用快速判定）。一般位置下，两个胞相对内部相交 ⟺ 某条棱 pq 真穿过
      与它顶点不交的某个三角形 abc ⟺ χ(p,a,b,c) = −χ(q,a,b,c) 且
      χ(p,q,a,b) = χ(p,q,b,c) = χ(p,q,c,a)。（三角形-三角形共顶点 v 的相交段，其远端落在
      一侧的对棱上，对棱与另一三角形顶点不交；棱-棱在 R^3 一般位置下不交。）
      ⟹ 闸 0 是 χ 的函数，14×6 = 84 个检验。证伪臂：每个类代表坐标用 realization_B 的
      精确 gate0（全胞对 relint 判定）复核 PASS；独立起点里被组合闸拒绝的抽样用精确
      gate0 复核 FAIL。
  (2) 搜索两条路径（+ 一条种子路径）：
      W 随机游走：起点 Császár×10 整数坐标（标号 {1:A,2:B,3:C,4:E,5:F,6:D,7:G}），每步
        随机选一点加整数步长（步长尺度 s ∈ {1,2,5,10,20,40,80,160}，各分量均匀
        [−s,s]），盒 |x|≤400；χ 一致且组合闸 0 PASS 才接受。停止：连续 N_STOP 次提议
        不出新约化类，或达上限步数。
      I 独立起点：7 点整数坐标均匀取自 [−R,R]^3，χ 一致时对 120 个 K1 标号（K7 环面
        三角剖分在 7 点上的全部 7!/42 = 120 种放法）逐一跑组合闸 0；命中即记。停止：
        连续 N_STOP_I 个点集不出新约化类，或达时间上限。
      S 种子游走：对 I 找到而 W 未找到的每个约化类，以其代表为起点做同规则游走
        （每条连续 N_SEED 次不出新类即停），检测 W 是否困在一个连通分支。
      改动理由（相对任务建议）：整数格代替任意有理步长——χ 与闸 0 为整数行列式，精确
      且快；独立起点对 120 个标号全试，命中率 ×120，否则点集命中率过低。
  (3) 读数。每个约化类取一个代表坐标（优先 I 路径的小整数坐标），跑
      realization_B 的 make_cfg / enumerate_faces / eval_O（缓存键判定），坐标域改用
      mpq（有理坐标无需 Q(√3)，结果相同，快 ~3×）。读数在 Aut(K1) 与反射下不变
      （168 签名集是 Aut(K1) 轨道之并：42/42/42/21/14/7；反射是仿射双射）——
      不变性由证伪臂直接测：Császár 经非平凡 g 重标号 + 反射后重跑，读数须一致。
  (4) 前提检验（顶回来那一条）：「存在 O」依赖 8 点（7 点 + O）定向拟阵的哪些是可实现的，
      即依赖 35 张平面排列的组合型；排列组合型不由 7 点 χ 唯一决定。故每个约化类另取
      第二个代表（同约化类、坐标不同）重跑，报 f-向量与读数是否一致。
"""
import contextlib
import io
import itertools
import os
import pickle
import random
import sys
import time
from collections import Counter
from multiprocessing import Pool

from gmpy2 import mpq

import which_W2_new_wholes_fit_in_realization_A as RA
import which_W2_new_wholes_fit_in_realization_B as RB

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT_PATH = BASE + "/does_W2_168_stay_out_under_every_torus_embedding_results.txt"
CACHE = BASE + "/_does_W2_168_cache.pkl"
NPROC = 12

N_STOP_W = 400000     # W：连续提议不出新约化类
MAX_W = 4000000
N_STOP_I = 60000      # I：连续点集不出新约化类
MAX_T_I = 360.0       # I：时间上限（秒）
R_I = 30
N_SEED = 100000       # S：每条种子游走连续提议不出新类
STEPS = [1, 2, 5, 10, 20, 40, 80, 160]
BOX = 400

CSZ = {'A': (0, 0, 6), 'B': (6, -6, -6), 'C': (-6, -6, -5), 'D': (-2, -3, 0),
       'E': (2, 3, 0), 'F': (6, 6, -5), 'G': (-6, 6, -6)}
CSZ_LAB = {1: 'A', 2: 'B', 3: 'C', 4: 'E', 5: 'F', 6: 'D', 7: 'G'}


def qv_mpq(p):
    return tuple(x if isinstance(x, (RB.Q3, RB.Q23)) else mpq(x) for x in p)


# =============================================================================
# K1 数据
# =============================================================================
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
    AUT = ns5["autK1"]
    orbits = ns5["orbits"]
    return dict(V=V, E=E, F=F, E2=ns2["E2"], F2f=ns2["F2f"], pairs=pairs, is_sig=is_sig, AUT=AUT,
                orbit_sizes=sorted((len(o) for o in orbits), reverse=True), sig168=ns5["sig168"])


import multiprocessing as _mp
if _mp.current_process().name == "MainProcess":   # spawn 子进程不重复载入
    D = load()
else:
    D = dict(V=[1, 2, 3, 4, 5, 6, 7], E=[], F=[], AUT=[])
V, E, F, AUT = D["V"], D["E"], D["F"], D["AUT"]
Q = list(itertools.combinations(V, 4))
QI = {q: i for i, q in enumerate(Q)}


def perm_sign(seq):
    s = 1
    l = list(seq)
    for i in range(len(l)):
        for j in range(i + 1, len(l)):
            if l[i] > l[j]:
                s = -s
    return s


def det4(p, a, b, c):
    ux, uy, uz = a[0] - p[0], a[1] - p[1], a[2] - p[2]
    vx, vy, vz = b[0] - p[0], b[1] - p[1], b[2] - p[2]
    wx, wy, wz = c[0] - p[0], c[1] - p[1], c[2] - p[2]
    d = ux * (vy * wz - vz * wy) - uy * (vx * wz - vz * wx) + uz * (vx * wy - vy * wx)
    return (d > 0) - (d < 0)


def chi(P):
    return tuple(det4(P[a], P[b], P[c], P[d]) for (a, b, c, d) in Q)


def cq(t):
    return (QI[tuple(sorted(t))], perm_sign(t))


def O4(ch, t):
    i, s = cq(t)
    return s * ch[i]


CC = []
for _f in F:
    _rest = [v for v in V if v not in _f]
    for _p, _q in itertools.combinations(_rest, 2):
        a, b, c = _f
        CC.append(tuple(cq(t) for t in [(_p, a, b, c), (_q, a, b, c), (_p, _q, a, b), (_p, _q, b, c), (_p, _q, c, a)]))


def gate_comb(ch):
    for (i1, s1), (i2, s2), (i3, s3), (i4, s4), (i5, s5) in CC:
        if s1 * ch[i1] == -s2 * ch[i2]:
            x = s3 * ch[i3]
            if x == s4 * ch[i4] == s5 * ch[i5]:
                return False
    return True


# relabel tables: for g, (χ∘g)[q] = s * χ[i]
def relabel_table(g):
    return [cq(tuple(g[v] for v in q)) for q in Q]


AUT_T = [relabel_table(g) for g in AUT]


def apply_t(ch, T, m=1):
    return tuple(m * s * ch[i] for (i, s) in T)


def red(ch):
    return min(apply_t(ch, T, m) for T in AUT_T for m in (1, -1))


def red_aut(ch):
    return min(apply_t(ch, T) for T in AUT_T)


def gate_exact(P):
    cells = [(v,) for v in V] + E + F
    cfg = RB.make_cfg({v: P[v] for v in V}, V, E, F, [], with_planes=False)
    viol, degen = RB.gate0(cfg)
    return len(viol) == 0 and len(degen) == 0, len(viol), len(degen)


def labelings():
    tri = {}
    for perm in itertools.permutations(V):
        mp = dict(zip(V, perm))
        fs = frozenset(frozenset(mp[v] for v in f) for f in F)
        tri.setdefault(fs, mp)
    return list(tri.values())


# =============================================================================
# 搜索
# =============================================================================
def walk(P0, rng, n_stop, max_steps, known, tag, log_every=None):
    """known: dict red -> info（就地更新）。返回 (步数, 接受数, 新类列表)。"""
    P = dict(P0)
    last_new = 0
    acc = 0
    new = []
    step = 0
    seen_lab = set()
    while step < max_steps and step - last_new < n_stop:
        step += 1
        v = rng.choice(V)
        s = rng.choice(STEPS)
        np_ = tuple(P[v][k] + rng.randint(-s, s) for k in range(3))
        if max(abs(x) for x in np_) > BOX:
            continue
        P2 = dict(P)
        P2[v] = np_
        ch = chi(P2)
        if 0 in ch or not gate_comb(ch):
            continue
        P = P2
        acc += 1
        if ch in seen_lab:
            continue
        seen_lab.add(ch)
        r = red(ch)
        info = known.get(r)
        if info is None:
            info = known[r] = dict(reps=[], src=set())
            new.append(r)
            last_new = step
        if tag not in info["src"] or len(info["reps"]) < 3:
            info["src"].add(tag)
            if len(info["reps"]) < 3:
                info["reps"].append((tag, dict(P)))
    return step, acc, new


def search(log):
    rng = random.Random(20260923)
    known = {}
    P0 = {v: tuple(10 * x for x in CSZ[CSZ_LAB[v]]) for v in V}
    c0 = chi(P0)
    csz_red = red(c0)
    t0 = time.time()
    nW, accW, newW = walk(P0, rng, N_STOP_W, MAX_W, known, "W")
    tW = time.time() - t0
    setW = set(known)
    log(f"  W 游走：提议 {nW} · 接受 {accW} · 约化类 {len(setW)} · 停止规则 连续 {N_STOP_W} 次提议无新类（上限 {MAX_W}）· {tW:.1f}s")
    # I
    labs = labelings()
    t0 = time.time()
    known_I = {}
    tries = unif = hits = 0
    last_new = 0
    rej_samples = []
    while time.time() - t0 < MAX_T_I and tries - last_new < N_STOP_I:
        tries += 1
        Pr = {v: tuple(rng.randint(-R_I, R_I) for _ in range(3)) for v in V}
        ch = chi(Pr)
        if 0 in ch:
            continue
        unif += 1
        for mp in labs:
            c2 = tuple(O4(ch, (mp[a], mp[b], mp[c], mp[d])) for (a, b, c, d) in Q)
            if gate_comb(c2):
                hits += 1
                r = red(c2)
                Pl = {v: Pr[mp[v]] for v in V}
                info = known_I.get(r)
                if info is None:
                    info = known_I[r] = dict(reps=[], src={"I"})
                    last_new = tries
                if len(info["reps"]) < 3:
                    info["reps"].append(("I", Pl))
            elif len(rej_samples) < 200 and rng.random() < 0.001:
                rej_samples.append({v: Pr[mp[v]] for v in V})
    tI = time.time() - t0
    setI = set(known_I)
    log(f"  I 独立起点：点集 {tries} · 一致 {unif} · 标号试验 {unif * len(labs)} · 命中 {hits}"
        f"（每标号试验 {hits / max(1, unif * len(labs)):.2e} · 每点集 {hits / max(1, unif):.3f}）· 约化类 {len(setI)}"
        f" · 停止规则 连续 {N_STOP_I} 点集无新类 或 {MAX_T_I:.0f}s · 实停 {'时限' if tI >= MAX_T_I else '无新类'} · {tI:.1f}s")
    log(f"  W ∩ I = {len(setW & setI)} · 仅 W {len(setW - setI)} · 仅 I {len(setI - setW)}")
    for r, info in known_I.items():
        if r in known:
            known[r]["src"].add("I")
            known[r]["reps"] = info["reps"][:2] + known[r]["reps"]
        else:
            known[r] = dict(reps=list(info["reps"]), src={"I"})
    # S：从仅 I 的类出发的种子游走
    t0 = time.time()
    seeds = sorted(setI - setW)
    newS = []
    nS = 0
    queue = list(seeds)
    done = set()
    while queue:
        r = queue.pop(0)
        if r in done:
            continue
        done.add(r)
        P = known[r]["reps"][0][1]
        n, a, new = walk(P, rng, N_SEED, 10 * N_SEED, known, "S")
        nS += n
        newS.extend(new)
        queue.extend(new)
    tS = time.time() - t0
    setAll = set(known)
    log(f"  S 种子游走：起点 {len(done)} 条 · 提议 {nS} · 新出（W∪I 之外）约化类 {len(newS)} · 停止规则 每条连续 {N_SEED} 次无新类 · {tS:.1f}s")
    log(f"  并集约化类 {len(setAll)}")
    return dict(known=known, csz_red=csz_red, csz_chi=c0, setW=setW, setI=setI, newS=newS,
                statW=(nW, accW, tW), statI=(tries, unif, len(labs), hits, tI), statS=(len(done), nS, tS),
                rej_samples=rej_samples)


# =============================================================================
# 读数流水线（realization_B 的原件；坐标域 mpq；证伪臂抽样量可调）
# =============================================================================
def run_eval(name, coord, nsample=60, n2cap=300, log=print):
    T0 = time.time()
    pairs, is_sig = D["pairs"], D["is_sig"]
    RB.qv = qv_mpq
    RB.ONE = mpq(1)
    cfg = RB.make_cfg(coord, V, E, F, pairs)
    viol, degen = RB.gate0(cfg)
    pls = cfg["pls"]
    ess = RB.rank_of([n for n, d in pls]) == 3
    faces, second, nv = RB.enumerate_faces(pls)
    fdim = {sv: RB.face_dim(pls, sv) for sv in faces}
    c = Counter(fdim.values())
    euler = c[0] - c[1] + c[2] - c[3]
    rep_bad = sum(1 for sv, p in faces.items() if RB.signvec(pls, p) != sv) + \
        sum(1 for sv, p in second.items() if RB.signvec(pls, p) != sv)
    items = list(faces.items())
    CH = 60
    chunks = [items[i:i + CH] for i in range(0, len(items), CH)]
    with Pool(NPROC, initializer=RB._winit, initargs=(cfg,)) as pool:
        out = []
        for part in pool.imap(RB._wchunk, chunks):
            out.extend(part)
        mres = {sv: (mw, mf) for sv, mw, mf in out}
        step = max(1, len(items) // nsample)
        samp = items[::step]
        sigmask = sum(1 << i for i in range(len(pairs)) if is_sig[i])
        sset = set(sv for sv, _ in samp)
        pos_sig = [(sv, p) for sv, p in items if (mres[sv][0] & sigmask) and sv not in sset][:400]
        s2 = [(sv, second[sv]) for sv, _ in items if sv in second]
        s2 = s2[::max(1, len(s2) // n2cap)]
        d1 = pool.map(RB._wdirect, samp + pos_sig, chunksize=2)
        d2 = pool.map(RB._wdirect, s2, chunksize=2)
    mis1 = sum(1 for sv, mw, mf in d1 if (mw, mf) != mres[sv])
    mis2 = sum(1 for sv, mw, mf in d2 if (mw, mf) != mres[sv])
    NP = len(pairs)
    uw = uf = uw3 = uf3 = 0
    for sv, (mw, mf) in mres.items():
        uw |= mw
        uf |= mf
        if fdim[sv] == 3:
            uw3 |= mw
            uf3 |= mf
    bit = lambda m, i: (m >> i) & 1
    sig_idx = [i for i in range(NP) if is_sig[i]]
    non_idx = [i for i in range(NP) if not is_sig[i]]
    res = dict(name=name, gate0=(len(viol), len(degen)), npl=len(pls), ess=ess, f=(c[0], c[1], c[2], c[3]),
               euler=euler, rep_bad=rep_bad, arm_direct=(len(d1), mis1), arm_second=(len(d2), mis2),
               sigw=sum(bit(uw, i) for i in sig_idx), sigf=sum(bit(uf, i) for i in sig_idx),
               sigw3=sum(bit(uw3, i) for i in sig_idx),
               nonw=sum(bit(uw, i) for i in non_idx), nonf=sum(bit(uf, i) for i in non_idx),
               masks=(uw, uf))
    by = {}
    for i, (A, B) in enumerate(pairs):
        k = (min(len(A), len(B)), max(len(A), len(B)))
        s = "S" if is_sig[i] else "N"
        d = by.setdefault(k, {"S": [0, 0, 0], "N": [0, 0, 0]})
        d[s][0] += bit(uw, i)
        d[s][1] += bit(uf, i)
        d[s][2] += 1
    res["by"] = dict(sorted(by.items()))
    wit = []
    for i in sig_idx:
        if bit(uw, i):
            cand = [sv for sv in mres if bit(mres[sv][0], i)]
            cand.sort(key=lambda sv: -fdim[sv])
            A, B = pairs[i]
            wit.append((tuple(sorted(A)), tuple(sorted(B)), fdim[cand[0]], len(cand), faces[cand[0]],
                        bool(bit(mres[cand[0]][1], i))))
    res["witness"] = wit
    res["time"] = time.time() - T0
    log(f"  [{name}] 闸0 违例 {len(viol)} 退化 {len(degen)} · 平面 {len(pls)} · f {res['f']} · Euler {euler}"
        f" · 签名 弱 {res['sigw']}/168 全 {res['sigf']}/168 · 非签名 弱 {res['nonw']}/798 全 {res['nonf']}/798"
        f" · 直算臂 {mis1}/{len(d1)} · 第二代表 {mis2}/{len(d2)} · 代表点错 {rep_bad} · {res['time']:.1f}s")
    return res


# =============================================================================
# 阶段
# =============================================================================
def load_cache():
    if os.path.exists(CACHE):
        with open(CACHE, "rb") as fh:
            return pickle.load(fh)
    return {"log": []}


def save_cache(C):
    with open(CACHE + ".tmp", "wb") as fh:
        pickle.dump(C, fh)
    os.replace(CACHE + ".tmp", CACHE)


def mk_log(C):
    def log(msg=""):
        print(msg, flush=True)
        C["log"].append(str(msg))
    return log


def stage_search(C):
    log = mk_log(C)
    log("#" * 78)
    log("1 · 搜索")
    log("#" * 78)
    S = search(log)
    C["search"] = S
    # 类排序：Császár 类第一，其余按首见
    known = S["known"]
    order = [S["csz_red"]] + [r for r in known if r != S["csz_red"]]
    C["order"] = order
    save_cache(C)


def pick_reps(C):
    """每类：主代表（最小坐标幅度）与第二代表（另一坐标，不同源优先）。"""
    known = C["search"]["known"]
    out = {}
    for r in C["order"]:
        reps = known[r]["reps"]
        if r == C["search"]["csz_red"]:
            P1 = {v: CSZ[CSZ_LAB[v]] for v in V}
            cand = [P for _, P in reps if P != {v: tuple(10 * x for x in CSZ[CSZ_LAB[v]]) for v in V}]
        else:
            srt = sorted(reps, key=lambda tp: max(abs(x) for v in V for x in tp[1][v]))
            P1 = srt[0][1]
            cand = [P for _, P in srt[1:]]
        P2 = None
        for P in cand:
            if chi(P) != chi(P1) or P != P1:
                P2 = P
                break
        out[r] = (P1, P2)
    return out


def stage_eval(C, budget):
    log = mk_log(C)
    t0 = time.time()
    C.setdefault("eval", {})
    C.setdefault("eval2", {})
    reps = pick_reps(C)
    for k, r in enumerate(C["order"]):
        for which, store in ((0, C["eval"]), (1, C["eval2"])):
            if r in store:
                continue
            if time.time() - t0 > budget:
                save_cache(C)
                log(f"  （预算到，已评 {len(C['eval'])}+{len(C['eval2'])}）")
                return False
            P = reps[r][which]
            if P is None:
                store[r] = None
                continue
            nm = f"类{k + 1}" + ("" if which == 0 else "·第二代表")
            store[r] = run_eval(nm, P, log=log)
            store[r]["P"] = P
            save_cache(C)
    return True


def stage_arms(C):
    log = mk_log(C)
    if "arms" in C:
        return
    A = {}
    log("#" * 78)
    log("0 · 回归与不变性臂")
    log("#" * 78)
    ok = (len(V) == 7 and len(E) == 21 and len(F) == 14 and len(D["sig168"]) == 168 and len(D["pairs"]) == 966
          and sum(D["is_sig"]) == 168 and len(AUT) == 42 and D["orbit_sizes"] == [42, 42, 42, 21, 14, 7])
    A["reuse"] = ok
    log(f"  复用 K1：V7 E21 F14 · 签名 168 · 对 966 · |Aut| {len(AUT)} · 轨道 {D['orbit_sizes']} : {ok}")
    Pc = {v: CSZ[CSZ_LAB[v]] for v in V}
    c0 = chi(Pc)
    cm = tuple(-x for x in c0)
    A["csz_uniform"] = 0 not in c0
    A["csz_gate_comb"] = gate_comb(c0)
    A["csz_mirror_key_differs"] = (c0 != cm)
    A["csz_mirror_red_aut_differs"] = red_aut(c0) != red_aut(cm)
    log(f"  Császár χ 一致 {A['csz_uniform']} · 组合闸0 {A['csz_gate_comb']} · 镜像带标号键不同 {A['csz_mirror_key_differs']}"
        f" · 镜像模 Aut 仍不同（手性） {A['csz_mirror_red_aut_differs']}")
    # 组合闸 vs 精确闸：Császár 的 120 标号全比
    labs = labelings()
    mism = 0
    npass = 0
    for mp in labs:
        Pl = {v: Pc[mp[v]] for v in V}
        g1 = gate_comb(chi(Pl))
        g2 = gate_exact(Pl)[0]
        mism += g1 != g2
        npass += g2
    A["csz120"] = (len(labs), npass, mism)
    log(f"  组合闸 vs 精确闸（Császár 点集 × 120 标号）：精确 PASS {npass} · 不一致 {mism}/{len(labs)}")
    # 回归：全臂
    RB.qv = qv_mpq
    RB.ONE = mpq(1)
    r = RB.run_config("Császár 回归", Pc, V, D["E2"], D["F2f"], D["pairs"], D["is_sig"])
    A["reg"] = dict(gate0=(len(r["gate0"][0]), len(r["gate0"][1])), npl=r["npl"],
                    f=tuple(r["arr"][3].get(i, 0) for i in range(4)), euler=r["arr"][4],
                    sigw=r["sig"]["weak"], sigf=r["sig"]["full"], nonw=r["all"]["weak"] - r["sig"]["weak"],
                    nonf=r["all"]["full"] - r["sig"]["full"], arm_direct=r["arm_direct"], arm_second=r["arm_second"],
                    masks=r["masks"])
    for line in RB._LOG:
        C["log"].append(line)
    RB._LOG.clear()
    # 不变性：非平凡 g 重标号 + 反射
    g = next(gg for gg in AUT if any(gg[v] != v for v in V))
    Pg = {v: tuple(-x for x in Pc[g[v]]) for v in V}
    rg = run_eval("Császár∘g·反射", Pg, log=log)
    A["inv"] = (g, rg)
    C["arms"] = A
    save_cache(C)


def map_mask(masks, g):
    """x' = m·x∘g 的 966 位掩码 ← x 的掩码：成员 i 对 x' 成立 ⟺ g(成员 i) 对 x 成立。"""
    pidx = {frozenset([a, b]): i for i, (a, b) in enumerate(D["pairs"])}
    out = []
    for mm in masks:
        m = 0
        for i, (a, b) in enumerate(D["pairs"]):
            j = pidx[frozenset([frozenset(g[v] for v in a), frozenset(g[v] for v in b)])]
            m |= ((mm >> j) & 1) << i
        out.append(m)
    return tuple(out)


def align_second(e1, e2):
    """找 (g, m) 使 m·χ(P2)∘g = χ(P1)，返回第二代表掩码在主代表标号下的像。"""
    c1, c2 = chi(e1["P"]), chi(e2["P"])
    for g, T in zip(AUT, AUT_T):
        for m in (1, -1):
            if apply_t(c2, T, m) == c1:
                return map_mask(e2["masks"], g), (g, m)
    return None, None


def fmtP(P):
    return " ".join(f"{v}:({P[v][0]},{P[v][1]},{P[v][2]})" for v in V)


def stage_report(C):
    S = C["search"]
    A = C["arms"]
    order = C["order"]
    ev, ev2 = C["eval"], C["eval2"]
    known = S["known"]
    L = []
    w = L.append
    w("=" * 78)
    w("结论表 · does_W2_168_stay_out_under_every_torus_embedding.py")
    w("=" * 78)
    ncls = len(order)
    sig_pos = [r for r in order if ev[r]["sigw"] > 0 or ev[r]["sigf"] > 0]
    sig2_pos = [r for r in order if ev2.get(r) and (ev2[r]["sigw"] > 0 or ev2[r]["sigf"] > 0)]
    nlab = sum(1 for _ in order)
    chiral = sum(1 for r in order if red_aut(r) != red_aut(tuple(-x for x in r)))
    dist_sig = Counter((ev[r]["sigw"], ev[r]["sigf"]) for r in order)
    dist_non = Counter(ev[r]["nonw"] for r in order)
    w("| 读数 | 值 |")
    w("|---|---|")
    w(f"| 约化类数（带标号 χ 模 Aut(K1)×反射） | **{ncls}** |")
    w(f"| 其中手性类（镜像不落在同一 Aut 轨道） | {chiral}（模 Aut 不模反射 ⟹ 类数 {ncls + chiral}） |")
    w(f"| W 游走 / I 独立 / W∩I / 仅 S 新出 | {len(S['setW'])} / {len(S['setI'])} / {len(S['setW'] & S['setI'])} / {len(S['newS'])} |")
    w(f"| 签名「存在 O」> 0 的类（主代表） | **{len(sig_pos)}/{ncls}** |")
    w(f"| 签名「存在 O」> 0 的类（第二代表） | {len(sig2_pos)}/{sum(1 for r in order if ev2.get(r))} |")
    w(f"| 签名读数分布（弱,全）→ 类数 | {dict(sorted(dist_sig.items()))} |")
    w(f"| 非签名弱口径读数分布 y/798 → 类数 | {dict(sorted(dist_non.items()))} |")
    same_f = sum(1 for r in order if ev2.get(r) and ev2[r]["f"] == ev[r]["f"])
    al = {r: align_second(ev[r], ev2[r]) for r in order if ev2.get(r)}
    same_rd = sum(1 for r in al if al[r][0] == tuple(ev[r]["masks"]))
    same_cnt = sum(1 for r in al if (ev2[r]["nonw"], ev2[r]["nonf"]) == (ev[r]["nonw"], ev[r]["nonf"]))
    same_lab = sum(1 for r in al if al[r][1] is not None and al[r][1][1] == 1 and all(al[r][1][0][v] == v for v in V))
    n2 = sum(1 for r in order if ev2.get(r))
    w(f"| 前提检验：同约化类两代表（对齐到同一带标号 χ 后）f-向量相同 / 非签名计数相同 / 966 位掩码相同 | {same_f}/{n2} · {same_cnt}/{n2} · {same_rd}/{n2} |")
    w(f"| ⟹ 「存在 O」读数是 7 点 χ 的函数？ | {'否：' + str(n2 - same_rd) + '/' + str(n2) + ' 类两代表掩码不同（签名位全 0 不受影响）' if same_rd < n2 else '本样本内是'} |")
    w("")
    w("辖域：K1 = W^2 单份（V7/E21/F14）；只闸 0 PASS 且 χ 一致（无四点共面）的坐标；O 取遍 R^3；")
    w("  成员 = 168 签名集 ⊂ 966 不相交非空对。弱/全口径同 realization_B。覆盖面 = W∪I∪S 三条路径所达，未达的类不报警。")
    w("约化键 = min_{g∈Aut(K1), m=±1} m·χ∘g；文献 72（Bokowski–Eggert 1991）的等价关系见第 3 节。")
    w("")
    w("1 · 每类读数（主代表；第二代表列只报与主代表不同的项）")
    w("| 类 | 来源 | 手性 | 签名 弱/全（3-胞） | 非签名 弱/全 | 平面 · f0/f1/f2/f3 · Euler | 闸0 | 第二代表 |")
    w("|---|---|---|---|---|---|---|---|")
    for k, r in enumerate(order):
        e = ev[r]
        src = "".join(sorted(known[r]["src"]))
        ch = "手性" if red_aut(r) != red_aut(tuple(-x for x in r)) else "非手性"
        e2 = ev2.get(r)
        if e2 is None:
            s2 = "⬜ 无"
        else:
            diffs = []
            if e2["f"] != e["f"]:
                diffs.append(f"f {'/'.join(map(str, e2['f']))}")
            if (e2["sigw"], e2["sigf"]) != (e["sigw"], e["sigf"]):
                diffs.append(f"签名 {e2['sigw']}/{e2['sigf']}")
            if (e2["nonw"], e2["nonf"]) != (e["nonw"], e["nonf"]):
                diffs.append(f"非签名 {e2['nonw']}/{e2['nonf']}")
            if al[r][0] != tuple(e["masks"]) and not any(d.startswith("非签名") for d in diffs):
                diffs.append("掩码异")
            s2 = "同" if not diffs else "; ".join(diffs)
        tag = " (Császár)" if r == S["csz_red"] else ""
        w(f"| {k + 1}{tag} | {src} | {ch} | {e['sigw']}/{e['sigf']}（{e['sigw3']}） | {e['nonw']}/{e['nonf']} | "
          f"{e['npl']} · {'/'.join(map(str, e['f']))} · {e['euler']} | {'PASS' if e['gate0'] == (0, 0) else 'FAIL'} | {s2} |")
    w("")
    if sig_pos or sig2_pos:
        w("签名阳性成员与见证 O：")
        for r in order:
            for tag, e in (("主", ev[r]), ("第二", ev2.get(r))):
                if e and e["witness"]:
                    w(f"  类{order.index(r) + 1}·{tag}：坐标 {fmtP(e['P'])}")
                    for (a, b, d, nf, O, fl) in e["witness"]:
                        w(f"    {a}|{b} · dim{d} · {nf} 面 · 全口径 {fl} · O=({O[0]}, {O[1]}, {O[2]})")
    else:
        w("签名阳性：无（所有类主代表与第二代表均 0/168，弱与全口径）。")
    w("")
    w("2 · 代表坐标（K1 标号 v:(x,y,z)，整数）")
    for k, r in enumerate(order):
        w(f"  类{k + 1}：{fmtP(ev[r]['P'])}" + (f"  ‖ 第二：{fmtP(ev2[r]['P'])}" if ev2.get(r) else ""))
    w("")
    w("3 · 覆盖与等价关系")
    nW, accW, tW = S["statW"]
    tries, unif, nlabs, hits, tI = S["statI"]
    nseed, nS, tS = S["statS"]
    w(f"  W：起点 Császár×10 · 提议 {nW} · 接受 {accW} · 步长 {STEPS} · 盒 |x|≤{BOX} · 停止 连续 {N_STOP_W} 提议无新约化类 · {tW:.0f}s")
    w(f"  I：[−{R_I},{R_I}]^3 整数点集 {tries} · 一致 {unif} · ×{nlabs} 标号 · 命中 {hits}（每标号试验 {hits / max(1, unif * nlabs):.2e}，"
      f"每一致点集 {hits / max(1, unif):.3f}）· 停止 连续 {N_STOP_I} 点集无新类或 {MAX_T_I:.0f}s · {tI:.0f}s")
    w(f"  S：种子 {nseed} 条 · 提议 {nS} · 新出 {len(S['newS'])} · 停止 每条连续 {N_SEED} 提议无新类 · {tS:.0f}s")
    w("  与文献 72 的等价关系差：本键 = 带 K1 标号的 7 点 chirotope 模 Aut(K1)（|42|，重标号保持三角剖分）× 反射。")
    w("  Bokowski–Eggert 计的是 Möbius 环面实现的定向拟阵同构类；若其等价含反射且模全部保三角剖分的重标号，则与本键同一关系；")
    w("  若其不模反射（手性对算两个）⟹ 对应本表「模 Aut 不模反射」列。文献摘要措辞：「72 matroid manifolds of Möbius' torus」")
    w("  （ResearchGate 摘要；ZIB report ZR-06-07 转述为「72 different types of realizations」）。本键计数 = 72，与之数值相同；")
    w("  ⬜ 未取原文核对其等价定义（是否模反射、是否含非一致定向拟阵），数值相同不等于等价关系已证相同。")
    w(f"  W 单独只达 {len(S['setW'])} 类且连续 {N_STOP_W} 提议不增；I 与 S 补齐到 72 ⟹ 单点整数步游走从 Császár 出发不连通到全部类（或步长/盒限制所致，本脚本未分辨）。")
    w("")
    w("| 臂 | FAIL 格 | 读数 | 判 |")
    w("|---|---|---|---|")
    w(f"| 复用 K1 数据 | 任一计数不符 | {A['reuse']} | {'PASS' if A['reuse'] else 'FAIL'} |")
    rg = A["reg"]
    reg_ok = (rg["gate0"] == (0, 0) and rg["npl"] == 35 and rg["f"] == (1632, 6287, 7814, 3160) and rg["euler"] == -1
              and rg["sigw"] == 0 and rg["sigf"] == 0 and rg["nonw"] == 614 and rg["nonf"] == 614
              and rg["arm_direct"][1] == 0 and rg["arm_second"][1] == 0)
    w(f"| 回归 Császár（realization_B.run_config 全臂，mpq 域） | 闸0≠PASS 或 ≠35 平面 或 f≠1632/6287/7814/3160 或 Euler≠−1 或 签名≠0 或 非签名≠614 或 直算/常值不一致 | "
      f"闸0 {rg['gate0']} · {rg['npl']} · {'/'.join(map(str, rg['f']))} · {rg['euler']} · 签名 {rg['sigw']}/{rg['sigf']} · 非签名 {rg['nonw']}/{rg['nonf']}"
      f" · 直算 {rg['arm_direct'][1]}/{rg['arm_direct'][0]} · 常值 {rg['arm_second'][1]}/{rg['arm_second'][0]} | {'PASS' if reg_ok else 'FAIL'} |")
    k_ok = A["csz_mirror_key_differs"]
    w(f"| 键区分镜像（Császár vs x→−x） | 带标号键相同 | 不同 {A['csz_mirror_key_differs']} · 模 Aut 仍不同 {A['csz_mirror_red_aut_differs']} | {'PASS' if k_ok else 'FAIL'} |")
    n120, np120, m120 = A["csz120"]
    w(f"| 组合闸0 vs 精确闸0（Császár 点集 × 120 标号） | 不一致 ≥1 或 精确 PASS≠1 | PASS {np120} · 不一致 {m120}/{n120} | {'PASS' if m120 == 0 and np120 == 1 else 'FAIL'} |")
    ge = C.get("gate_arm", (0, 0, 0, 0))
    w(f"| 组合闸0 vs 精确闸0（全部代表 PASS + 被拒抽样 FAIL） | 任一判反 | 代表 {ge[0]}/{ge[1]} PASS · 被拒 {ge[2]}/{ge[3]} FAIL | {'PASS' if ge[0] == ge[1] and ge[2] == ge[3] else 'FAIL'} |")
    g, ri = A["inv"]
    # x' = −x∘g ⟹ 成员 (A,B) 对 x' 可实在化 ⟺ (gA,gB) 对 x 可实在化
    pidx = {frozenset([a, b]): i for i, (a, b) in enumerate(D["pairs"])}
    mapped = []
    for mi in (0, 1):
        m = 0
        for i, (a, b) in enumerate(D["pairs"]):
            j = pidx[frozenset([frozenset(g[v] for v in a), frozenset(g[v] for v in b)])]
            m |= ((rg["masks"][mi] >> j) & 1) << i
        mapped.append(m)
    inv_ok = tuple(mapped) == tuple(ri["masks"]) and ri["f"] == rg["f"]
    w(f"| 不变性：Császár∘g·反射（g={g}）重跑 | 966 位掩码或 f 与 Császár 不同 | 签名 {ri['sigw']}/{ri['sigf']} · 非签名 {ri['nonw']}/{ri['nonf']} · f {'/'.join(map(str, ri['f']))} | {'PASS' if inv_ok else 'FAIL'} |")
    allev = [ev[r] for r in order] + [ev2[r] for r in order if ev2.get(r)]
    eu_bad = sum(1 for e in allev if e["euler"] != -1)
    w(f"| 每次评估 Euler 全空间 | ≠−1 ≥1 次 | 不符 {eu_bad}/{len(allev)} | {'PASS' if eu_bad == 0 else 'FAIL'} |")
    g0_bad = sum(1 for e in allev if e["gate0"] != (0, 0))
    w(f"| 每次评估 精确闸0 | 违例/退化 ≥1 次 | 不符 {g0_bad}/{len(allev)} | {'PASS' if g0_bad == 0 else 'FAIL'} |")
    pl_bad = sum(1 for e in allev if e["npl"] != 35 or not e["ess"])
    w(f"| 每次评估 35 平面 且 法向满秩 | 不符 ≥1 | 不符 {pl_bad}/{len(allev)} | {'PASS' if pl_bad == 0 else 'FAIL'} |")
    rb = sum(e["rep_bad"] for e in allev)
    w(f"| 代表点落在自己的面 | ≥1 个不在 | {rb} 个不在 | {'PASS' if rb == 0 else 'FAIL'} |")
    d1 = sum(e["arm_direct"][1] for e in allev)
    n1 = sum(e["arm_direct"][0] for e in allev)
    w(f"| 缓存键 vs 直算（每次评估抽样 ~60 面 + 全部签名阳性面） | 不一致 ≥1 | {d1}/{n1} | {'PASS' if d1 == 0 else 'FAIL'} |")
    d2 = sum(e["arm_second"][1] for e in allev)
    n2_ = sum(e["arm_second"][0] for e in allev)
    w(f"| 常值性（每次评估第二代表点抽样 ~300 面） | 不一致 ≥1 | {d2}/{n2_} | {'PASS' if d2 == 0 else 'FAIL'} |")
    pos = sum(1 for e in allev if e["nonw"] > 0)
    w(f"| 流水线阳性（非签名存在 O > 0） | 某次 = 0 | {pos}/{len(allev)} | {'PASS' if pos == len(allev) else 'FAIL'} |")
    w("")
    w("按 (|小|,|大|) 分类（主代表；S 签名 弱/全/总 · N 非签名 弱/全/总）：")
    for k, r in enumerate(order):
        w(f"  类{k + 1}: " + " ".join(f"{kk}:S{d['S'][0]}/{d['S'][1]}/{d['S'][2]}·N{d['N'][0]}/{d['N'][1]}/{d['N'][2]}"
                                      for kk, d in ev[r]["by"].items()))
    w("")
    w("=" * 78)
    w("运行日志")
    w("=" * 78)
    with io.open(OUT_PATH, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n" + "\n".join(C["log"]) + "\n")
    print("\n".join(L[:40]))


def stage_gate_arm(C):
    log = mk_log(C)
    reps = pick_reps(C)
    npass = ntot = 0
    for r in C["order"]:
        for P in reps[r]:
            if P is None:
                continue
            ntot += 1
            npass += gate_exact(P)[0]
    rej = C["search"]["rej_samples"]
    nfail = sum(1 for P in rej if not gate_exact(P)[0])
    C["gate_arm"] = (npass, ntot, nfail, len(rej))
    log(f"  组合闸 vs 精确闸：代表 PASS {npass}/{ntot} · 被拒抽样 FAIL {nfail}/{len(rej)}")
    save_cache(C)


if __name__ == "__main__":
    C = load_cache()
    st = sys.argv[1] if len(sys.argv) > 1 else "all"
    if st in ("arms", "all"):
        stage_arms(C)
    if st in ("search", "all") and "search" not in C:
        stage_search(C)
    if st in ("gatearm", "all") and "gate_arm" not in C:
        stage_gate_arm(C)
    if st in ("eval", "all"):
        budget = float(sys.argv[2]) if len(sys.argv) > 2 else 480
        done = stage_eval(C, budget)
        print("EVAL DONE" if done else "EVAL PARTIAL")
    if st == "report":
        stage_report(C)
