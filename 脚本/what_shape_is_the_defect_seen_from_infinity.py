# -*- coding: utf-8 -*-
"""
从无穷远看，缺陷是什么形状。

问句的来历（「用一个无穷远胞观察 8 个胞组合」）：
  树里 `Fano-SC协边流形与边界层析.md:406` 维度差读数论逐字：
      「有维度差(0D/∞点看寄存器)只剩拓扑(裸值=整数拓扑计数)，
        零维度差(对等 Fano 互看)几何全保真(穿衣值)」
  ==> 从无穷远观察 ==> 只剩拓扑 ==> 该问的不是缺陷**多大**，是缺陷**什么形状**。

树自己的预言（两处）：
  `边界层析:411` **χ=2 协边壳**逐字：「4-cube 边界(χ=0=S³)挖双极 ±𝟙 星形 → χ=2=S²×I
      —— **缺陷不灭，推至边界成两球面**」
  `W³ §1.6` 逐字：「**8 个独属面 ＝ 正八面体的 8 个面**」—— 正八面体表面即 S²。

本目录今日已得：
  `do_neighbours_absorb_the_lone_faces_results.txt`：奇面 = 8L³（纯体积，零面效应）、
      奇棱 = 42L³ + 6L²，四点精确。邻居吃不掉面。

------------------------------------------------------------------------------
预注册（先写后跑，FAIL 照报不改）
------------------------------------------------------------------------------
X0  L=1：8 张奇面构成正八面体表面 —— V=6, E=12, F=8, χ=2，
    **每条棱恰属 2 张面**（闭曲面判据），连通分支 1。
X1  L=2（八个胞）：64 张奇面分成 **8 个分支**，每个 χ=2、每棱 2 面。
    ==> 「八个胞的缺陷 = 八个球面」，而不是合并成一个大缺陷。
X2  一般 L=1,2,3：分支数 = L³，每分支 χ=2。
    ==> **缺陷密度 = 每个体心一个 S²**，与 `边界层析:411`「推至边界成球面」同形。
    ⚠ 预注册的失败面：分支可能**跨胞合并**（相邻胞的八面体共用面心位）。
      若合并，分支数 < L³，χ 也不再是 2，照报——那会推翻「每胞一个球」这一读法。
X3  奇棱集当 1-复形：每个顶点的度数分布、分支数。
    ==> 若每点度数皆偶，则奇棱集是**闭链**（1-cycle），与面侧的球面是同一缺陷的两面。
X4  证伪臂：随机取同样多的面（从全部面集里抽 8L³ 张）做同样统计，
    χ 与「每棱 2 面」应当**不成立**。

辖域：
  * 「缺陷」取树的可数形式：跨胞重数为奇的互异面（分别用 FANO 面集）。
  * χ 按 2-复形算：χ = V − E + F，V/E 取该面集自身诱导的顶点与棱。
  * 本脚本只做拓扑读数，**不判**「填一个 3-球是否合法」——那是跨维那一支的下一格。
"""

import io
import itertools
import sys
from collections import Counter, defaultdict

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
SRC = BASE + "/why_the_rigid_shell_cannot_close_orbit_reading.py"
OUT_PATH = BASE + "/what_shape_is_the_defect_seen_from_infinity_results.txt"
_LOG = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


src = io.open(SRC, encoding="utf-8").read()
ns = {"itertools": itertools, "Counter": Counter}
exec(compile(src[src.index("def f8mul("):src.index("print(\"\\n[G1]")], SRC, "exec"), ns)
loc_B, FANO_S = ns["loc_B"], ns["FANO_S"]
LOC = [[loc_B(b, x) for x in range(8)] for b in range(8)]
FANO_L = [sorted(L) for L in FANO_S]


def build_odd(Lsize):
    fc = Counter()
    for i in range(Lsize):
        for j in range(Lsize):
            for k in range(Lsize):
                ctr = (2 * i, 2 * j, 2 * k)
                for b in range(8):
                    lb = LOC[b]
                    for ln in FANO_L:
                        f = frozenset(tuple(c + t for c, t in zip(ctr, lb[x][1:]))
                                      for x in ln)
                        fc[f] += 1
    return [f for f, v in fc.items() if v & 1], fc


def analyse(faces):
    verts = set()
    edges = Counter()
    for f in faces:
        vs = sorted(f)
        verts |= set(vs)
        for p in itertools.combinations(vs, 2):
            edges[p] += 1
    # 连通分支（按面-共棱连通）
    adj = defaultdict(set)
    fid = {f: i for i, f in enumerate(faces)}
    byedge = defaultdict(list)
    for f in faces:
        for p in itertools.combinations(sorted(f), 2):
            byedge[p].append(fid[f])
    for p, fs in byedge.items():
        for a, b in itertools.combinations(fs, 2):
            adj[a].add(b)
            adj[b].add(a)
    seen, comps = set(), []
    for i in range(len(faces)):
        if i in seen:
            continue
        stack, comp = [i], []
        seen.add(i)
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        comps.append(comp)
    return verts, edges, comps, fid


log("=" * 78)
log("what_shape_is_the_defect_seen_from_infinity")
log("=" * 78)

for Lsize in (1, 2, 3):
    faces, fc = build_odd(Lsize)
    verts, edges, comps, fid = analyse(faces)
    nc = Lsize ** 3
    log()
    log(f"── L = {Lsize}（{nc} 个体心）· 奇面 {len(faces)} 张 ──")
    log(f"  整体: V={len(verts)} E={len(edges)} F={len(faces)} "
        f"χ={len(verts)-len(edges)+len(faces)}")
    deg = Counter(edges.values())
    log(f"  棱的面重数分布 = {dict(sorted(deg.items()))}  (闭曲面要求全为 2)")
    log(f"  连通分支数 = {len(comps)}  (预注册 = L³ = {nc})")
    chis = []
    rev = {i: f for f, i in fid.items()}
    for comp in comps:
        cf = [rev[i] for i in comp]
        cv = set()
        ce = Counter()
        for f in cf:
            vs = sorted(f)
            cv |= set(vs)
            for p in itertools.combinations(vs, 2):
                ce[p] += 1
        chis.append(len(cv) - len(ce) + len(cf))
    cc = Counter(chis)
    log(f"  各分支 χ 的分布 = {dict(sorted(cc.items()))}  (预注册 全为 2)")
    sizes = Counter(len(c) for c in comps)
    log(f"  各分支面数分布 = {dict(sorted(sizes.items()))}  (正八面体 = 8)")
    ok = (len(comps) == nc and set(chis) == {2} and set(deg) == {2})
    log(f"  判定: {'PASS —— 每个体心一个闭曲面，χ=2，即 S²' if ok else 'FAIL（照报）'}")

log()
log("=" * 78)
log("X3 · 奇棱集当 1-复形")
log("=" * 78)
for Lsize in (1, 2):
    _faces, fc = build_odd(Lsize)
    ec = Counter()
    for f in fc:
        a, b_, c = sorted(f)
        ec[(a, b_)] += 1
        ec[(a, c)] += 1
        ec[(b_, c)] += 1
    odd_e = [e for e, v in ec.items() if v & 1]
    vdeg = Counter()
    for a, b_ in odd_e:
        vdeg[a] += 1
        vdeg[b_] += 1
    par = Counter(d % 2 for d in vdeg.values())
    log(f"  L={Lsize}: 奇棱 {len(odd_e)} 条 · 顶点 {len(vdeg)} 个 · "
        f"度数奇偶分布 = {dict(par)}  (全偶 ⟹ 闭链)")
    log(f"     度数分布 = {dict(sorted(Counter(vdeg.values()).items()))}")

log()
log("=" * 78)
log("X4 · 证伪臂：同样多的面随机抽")
log("=" * 78)
import random
random.seed(11)
_f1, fc1 = build_odd(1)
allf = list(fc1)
for t in range(3):
    rf = random.sample(allf, 8)
    v, e, c, _ = analyse(rf)
    dd = Counter(e.values())
    log(f"  随机 8 张: V={len(v)} E={len(e)} χ={len(v)-len(e)+8} · "
        f"棱重数分布={dict(sorted(dd.items()))} · 分支 {len(c)}")
log("  （χ≠2 或棱重数非全 2 ⟹ 上面的球面不是随便 8 张面都有的性质）")

with io.open(OUT_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(_LOG) + "\n")
log(f"\n结果已写入 {OUT_PATH}")
