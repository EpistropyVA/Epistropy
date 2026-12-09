# -*- coding: utf-8 -*-
r"""
which_W3_new_wholes_fit_anywhere_in_three_space.py

算什么：W^3_8 复形 K（V=14：8 个 {±1}^3 体对角位 + 6 个 ±e_i 面轴位；E=72；F=88）
的 15063 个签名成员 (A,B)，问「存在 O ∈ R^3 使 L = K ∪ O*K[A] ∪ O*K[B] 实在化」
的成员有几个——对全体 O 精确回答。

实在化（两种口径）：
  弱口径（= which_new_wholes_fit_in_three_space.py 的 ⑧ 口径）：用到的候选锥胞
    O*σ（σ ∈ K[A]∪K[B] 的点/棱/面）不退化；相对内部不与 K 任一胞相交；
    用到的候选锥胞两两相对内部不相交。
  全口径 = 弱口径 且 O 这个 0-胞不落在 K 任一胞的相对内部。
  两口径都不计 K 自身胞对的违例（K 自身另报闸 0）。

辖域：只算、只报读数；不解释，不改框架文档。

路径：
  (1) chirotope 常值性：两单形相对内部相交 / 单形退化 只依赖点构形 V(K) ∪ {O}
      的定向拟阵；含 O 的项 = O 相对「过 K 三顶点的平面」的侧/在其上。
      ⟹ 判定在这些平面（本坐标下 71 张）所成排列的每个面上为常值。
  (2) 对称约化：G = {坐标轮换} × {三轴各自变号}（|G| = 24）保 K 的棱集与面集；
      脚本实测 G 保 15063 成员集合。基本域 D = {y>=0, z>=0, x>=y, x>=z}，
      其四张边界面都是排列平面 ⟹ 每个排列面整体落在闭 D 内或 D 外；G·D = R^3。
      ⟹ 只枚举闭 D 内的面，判定后把成员掩码沿 G 取并。
  (3) 每个面取一个代表点，判定全部成员；用 G 把 D 内的面铺回全空间，
      作 Euler 完整性闸（全空间 f0-f1+f2-f3 = -1；闭 D 内 = 0）。
  精确：Fraction/整数，相交判定 = 基可行解枚举（引擎 import 自同目录
  which_W2_new_wholes_fit_in_realization_A.py，该脚本已过 19 例手造自测、
  Császár 阳性对照与扰动证伪臂）。

复用：K 的 V0/E0/F0、T_plus/T_minus、15063 成员 —— exec 切片
is_the_front_end_unique_on_all_fourteen.py 的 0-4 节（"\nimport io\n" 至 "# 5. 件2"），
与 which_new_wholes_fit_in_three_space.py 同一路径。
"""
import io
import itertools
import time
from collections import Counter
from fractions import Fraction as Fr
from multiprocessing import Pool

import which_W2_new_wholes_fit_in_realization_A as RA

relint_intersect = RA.relint_intersect
is_degenerate = RA.is_degenerate
dot, cross, sub = RA.dot, RA.cross, RA.sub

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT_PATH = BASE + "/which_W3_new_wholes_fit_anywhere_in_three_space_results.txt"
SRC_FRONT_END = BASE + "/is_the_front_end_unique_on_all_fourteen.py"
NPROC = 12

_LOG = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


def fmt(p):
    return "(" + ",".join(str(x) for x in p) + ")"


# =============================================================================
# 逐 O 判定器（worker）
# =============================================================================
_W = {}


def _winit(kpts, mdata):
    _W["kpts"] = kpts
    _W["mdata"] = mdata


def eval_O(O, kpts, mdata):
    """返回 (mask_weak, mask_full)。mdata[i] = (vmask, need_v, need_e, need_f)，
    need_* 为 K 胞下标（kpts 下标）。"""
    nk = len(kpts)
    badc = {}

    def bad(i):
        r = badc.get(i)
        if r is None:
            pts = [O] + list(kpts[i])
            if is_degenerate(pts):
                r = True
            else:
                r = False
                for j in range(nk):
                    if relint_intersect(pts, kpts[j]):
                        r = True
                        break
            badc[i] = r
        return r

    ccc = {}

    def cc(i, j):
        key = (i, j) if i < j else (j, i)
        r = ccc.get(key)
        if r is None:
            r = relint_intersect([O] + list(kpts[i]), [O] + list(kpts[j]))
            ccc[key] = r
        return r

    opt_bad = any(relint_intersect([O], kpts[j]) for j in range(nk))
    vbad = 0
    for v in range(14):
        if bad(v):
            vbad |= 1 << v
    mw = 0
    for idx, (vmask, nv, ne, nf) in enumerate(mdata):
        if vmask & vbad:
            continue
        if any(bad(i) for i in ne) or any(bad(i) for i in nf):
            continue
        need = nv + ne + nf
        okk = True
        for a in range(len(need)):
            for b in range(a + 1, len(need)):
                if cc(need[a], need[b]):
                    okk = False
                    break
            if not okk:
                break
        if okk:
            mw |= 1 << idx
    return mw, (0 if opt_bad else mw)


def _weval(O):
    mw, mf = eval_O(O, _W["kpts"], _W["mdata"])
    return O, mw, mf


# =============================================================================
# 排列：闭 D 内全部面的代表点
# =============================================================================
def signvec(pls, p):
    """同 RA.signvec，改用公分母整数算（精确，更快）。"""
    L = 1
    for c in p:
        c = Fr(c)
        L = L * c.denominator // RA.gcd(L, c.denominator)
    P = [int(Fr(c) * L) for c in p]
    out = []
    for (n, d) in pls:
        s = n[0] * P[0] + n[1] * P[1] + n[2] * P[2] - d * L
        out.append((s > 0) - (s < 0))
    return tuple(out)


def in_D(p):
    x, y, z = p
    return y >= 0 and z >= 0 and x >= y and x >= z


def reps_3d_D(pls, perm=None):
    """3-胞代表，只留闭 D 内者。perm: 切片坐标置换（None = 切 z）。"""
    if perm is None:
        P = pls
    else:
        P = RA.permute_planes(pls, perm)
    crit = set()
    for (n, d) in P:
        if n[0] == 0 and n[1] == 0:
            crit.add(Fr(d) / Fr(n[2]))
    for (p, q) in itertools.combinations(P, 2):
        dv = cross(p[0], q[0])
        if dv != (0, 0, 0) and dv[2] == 0:
            crit.add(RA.solve3([p[0], q[0], dv], [p[1], q[1], 0])[2])
    for (p, q, r) in itertools.combinations(P, 3):
        pt = RA.solve3([p[0], q[0], r[0]], [p[1], q[1], r[1]])
        if pt is not None:
            crit.add(pt[2])
    out = []
    for z0 in RA.reps_1d([(1, c) for c in crit]):
        ls = [(n[0], n[1], d - n[2] * z0) for (n, d) in P if not (n[0] == 0 and n[1] == 0)]
        for (x, y) in RA.reps_2d(ls):
            p = (x, y, z0)
            if perm is not None:
                inv = {perm[i]: i for i in range(3)}
                p = tuple(p[inv[j]] for j in range(3))
            if in_D(p):
                out.append(p)
    return out


def lower_reps_D(pls):
    reps = []
    for (n, d) in pls:
        nn = dot(n, n)
        p0 = tuple(Fr(d) * x / nn for x in n)
        basis = []
        for e in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]:
            u = cross(n, e)
            if u != (0, 0, 0) and (not basis or cross(basis[0], u) != (0, 0, 0)):
                basis.append(u)
            if len(basis) == 2:
                break
        u, v = basis
        ls = []
        for (m, e) in pls:
            if (m, e) == (n, d):
                continue
            a1, a2 = dot(m, u), dot(m, v)
            if a1 == 0 and a2 == 0:
                continue
            ls.append((a1, a2, e - dot(m, p0)))
        for (s, t) in RA.reps_2d(ls):
            p = tuple(p0[i] + s * u[i] + t * v[i] for i in range(3))
            if in_D(p):
                reps.append(p)
    lines = {}
    for (p, q) in itertools.combinations(pls, 2):
        dv = cross(p[0], q[0])
        if dv == (0, 0, 0):
            continue
        pt = RA.solve3([p[0], q[0], dv], [p[1], q[1], 0])
        key = frozenset(i for i, (m, e) in enumerate(pls) if dot(m, pt) == e and dot(m, dv) == 0)
        lines.setdefault(key, (pt, dv))
    for key, (pt, dv) in lines.items():
        hs = []
        for i, (m, e) in enumerate(pls):
            if i in key:
                continue
            a = dot(m, dv)
            if a != 0:
                hs.append((a, e - dot(m, pt)))
        for t in RA.reps_1d(hs):
            p = tuple(pt[i] + t * dv[i] for i in range(3))
            if in_D(p):
                reps.append(p)
    for (p, q, r) in itertools.combinations(pls, 3):
        pt = RA.solve3([p[0], q[0], r[0]], [p[1], q[1], r[1]])
        if pt is not None and in_D(pt):
            reps.append(tuple(pt))
    return reps


# =============================================================================
# 主程序
# =============================================================================
def main():
    T0 = time.time()
    R = {}
    log("#" * 78)
    log("0 · exec 复用 K (V0/E0/F0) + 15063 签名成员")
    log("#" * 78)
    src = io.open(SRC_FRONT_END, encoding="utf-8").read()
    ns = {}
    exec(compile(src[src.index("\nimport io\n") + 1:src.index("# 5. 件2")], "front_end_0to4", "exec"), ns)
    V0 = [tuple(v) for v in ns["V0"]]
    E0 = [frozenset(tuple(x) for x in e) for e in ns["E0"]]
    F0 = [frozenset(tuple(x) for x in f) for f in ns["F0"]]
    m2f = ns["mask_to_frozenset"]
    members = [(frozenset(tuple(x) for x in m2f(a)), frozenset(tuple(x) for x in m2f(b))) for (a, b, k) in ns["signature_members"]]
    Tp = frozenset(tuple(x) for x in ns["T_plus"])
    Tm = frozenset(tuple(x) for x in ns["T_minus"])
    gate_reuse = bool(ns["gates_all"]) and len(members) == 15063 and len(V0) == 14 and len(E0) == 72 and len(F0) == 88
    log(f"  V={len(V0)} E={len(E0)} F={len(F0)} 成员={len(members)} 上游闸={bool(ns['gates_all'])} : {'PASS' if gate_reuse else 'FAIL'}"
        f" · 用时 {time.time() - T0:.1f}s")
    if not gate_reuse:
        return
    V0 = sorted(V0)
    vid = {v: i for i, v in enumerate(V0)}
    kcells = [frozenset([v]) for v in V0] + sorted(E0, key=sorted) + sorted(F0, key=sorted)
    kidx = {c: i for i, c in enumerate(kcells)}
    kpts = [tuple(sorted(c)) for c in kcells]
    nk = len(kcells)
    assert nk == 174

    def pkey(A, B):
        return tuple(sorted([tuple(sorted(A)), tuple(sorted(B))]))

    def mdata_of(A, B):
        vm = 0
        for v in A | B:
            vm |= 1 << vid[v]
        nv = [kidx[frozenset([v])] for v in sorted(A | B)]
        ne = [kidx[e] for e in sorted(E0, key=sorted) if e <= A or e <= B]
        nf = [kidx[f] for f in sorted(F0, key=sorted) if f <= A or f <= B]
        return (vm, nv, ne, nf)

    members = sorted(members, key=lambda ab: pkey(*ab))
    mkeys = [pkey(A, B) for A, B in members]
    mindex = {k: i for i, k in enumerate(mkeys)}
    NM = len(members)
    # 流水线阳性对照用的小对：(|A|,|B|) ∈ {(1,1),(1,2),(2,2)} 的全部不相交对
    small = set()
    for a in range(1, 3):
        for b in range(a, 3):
            for A in itertools.combinations(V0, a):
                for B in itertools.combinations([v for v in V0 if v not in A], b):
                    small.add(pkey(A, B))
    small = sorted(small)
    smallpairs = [(frozenset(A), frozenset(B)) for A, B in small]
    allpairs = members + smallpairs
    mdata = [mdata_of(A, B) for A, B in allpairs]
    log(f"  小对（阳性对照）{len(smallpairs)} 个 · 判定对象合计 {len(allpairs)}")

    # ------------------------------------------------------------------
    log("\n" + "#" * 78)
    log("1 · 对称群 G 与成员集合不变性")
    log("#" * 78)
    G = []
    Fset, Eset = set(F0), set(E0)
    for perm in [(0, 1, 2), (1, 2, 0), (2, 0, 1)]:
        for sg in itertools.product([1, -1], repeat=3):
            G.append((perm, sg))

    def gact(g, v):
        perm, sg = g
        return tuple(sg[i] * v[perm[i]] for i in range(3))

    G_ok_K = all(set(frozenset(gact(g, v) for v in f) for f in Fset) == Fset and
                 set(frozenset(gact(g, v) for v in e) for e in Eset) == Eset for g in G)
    # 成员置换表
    gperm_all = []
    G_ok_M = True
    akey = {pkey(A, B): i for i, (A, B) in enumerate(allpairs)}
    for g in G:
        pm = []
        for (A, B) in allpairs:
            k = pkey([gact(g, v) for v in A], [gact(g, v) for v in B])
            j = akey.get(k)
            if j is None:
                G_ok_M = False
                pm.append(None)
            else:
                pm.append(j)
        for i in range(NM):
            if pm[i] is None or pm[i] >= NM:
                G_ok_M = False
        gperm_all.append(pm)
    R["G"] = (len(G), G_ok_K, G_ok_M)
    log(f"  |G| = {len(G)} · G 保 K 棱集与面集: {G_ok_K} · G 保 15063 成员集: {G_ok_M}")
    if not (G_ok_K and G_ok_M):
        log("  对称约化前提不成立，停止。")
        return

    # ------------------------------------------------------------------
    log("\n" + "#" * 78)
    log("2 · 闸 0：K 在这套坐标下自身是否嵌入（174 胞两两）")
    log("#" * 78)
    t0 = time.time()
    degK = [kpts[i] for i in range(nk) if is_degenerate(list(kpts[i]))]
    violK = []
    for i, j in itertools.combinations(range(nk), 2):
        if relint_intersect(kpts[i], kpts[j]):
            violK.append((i, j))
    kinds = Counter((len(kpts[i]) - 1, len(kpts[j]) - 1) for i, j in violK)
    R["gate0"] = (len(violK), len(degK), dict(sorted(kinds.items())), violK[:12])
    log(f"  退化胞 {len(degK)} · 违例对 {len(violK)} · 按(维,维) {dict(sorted(kinds.items()))} · 用时 {time.time() - t0:.1f}s")
    for i, j in violK[:12]:
        log(f"    {kpts[i]} × {kpts[j]}")

    # ------------------------------------------------------------------
    log("\n" + "#" * 78)
    log("3 · 复现闸：⑧ 的两处 O 与 T+/T- 在原点的违例锥胞数")
    log("#" * 78)
    rep_pos = [("O=(0,0,0)", (0, 0, 0)), ("O=(1/7,2/11,3/13)", (Fr(1, 7), Fr(2, 11), Fr(3, 13)))]
    R["repro"] = []
    for name, O in rep_pos:
        t0 = time.time()
        mw, mf = eval_O(O, kpts, mdata[:NM])
        nw, nf_ = bin(mw).count("1"), bin(mf).count("1")
        R["repro"].append((name, nw, nf_))
        log(f"  {name}: 弱 {nw}/15063 · 全 {nf_}/15063 (期望 0) : {'PASS' if nw == 0 else 'FAIL'} · 用时 {time.time() - t0:.1f}s")
    # T+/T- 在原点：W3 口径的违例锥胞数（退化 或 与 K 冲突 或 与另一用到的锥胞冲突）
    O = (0, 0, 0)
    vm, nv, ne, nf = mdata_of(Tp, Tm)
    need = nv + ne + nf
    badset = set()
    for i in need:
        pts = [O] + list(kpts[i])
        if is_degenerate(pts) or any(relint_intersect(pts, kpts[j]) for j in range(nk)):
            badset.add(i)
    for a, b in itertools.combinations(need, 2):
        if relint_intersect([O] + list(kpts[a]), [O] + list(kpts[b])):
            badset.add(a)
            badset.add(b)
    R["tpm28"] = (len(badset), len(need))
    log(f"  T+/T- 原点违例锥胞数 = {len(badset)} / 用到 {len(need)} (期望 28) : {'PASS' if len(badset) == 28 else 'FAIL'}")

    # ------------------------------------------------------------------
    log("\n" + "#" * 78)
    log("4 · 平面排列与闭 D 内全部面")
    log("#" * 78)
    pls = RA.planes_of(V0)
    npl = len(pls)
    bset = {RA.prim_plane(n, d) for n, d in [((0, 1, 0), 0), ((0, 0, 1), 0), ((1, -1, 0), 0), ((1, 0, -1), 0)]}
    D_ok = bset <= set(pls)
    log(f"  平面数 {npl} · 含点数分布 {dict(Counter(sum(1 for v in V0 if dot(n, v) == d) for n, d in pls))}"
        f" · D 的 4 张边界面都在排列中: {D_ok}")
    if not D_ok:
        log("  基本域边界不在排列中，停止。")
        return
    t0 = time.time()
    r3 = reps_3d_D(pls)
    rl = lower_reps_D(pls)
    faces = {}
    for p in r3 + rl:
        faces.setdefault(signvec(pls, p), p)
    sv_bad = sum(1 for p in list(faces.values())[::10] if signvec(pls, p) != RA.signvec(pls, p))
    log(f"  整数 signvec vs Fraction signvec（每 10 个面抽 1）不一致 {sv_bad}")
    R["sv_bad"] = sv_bad
    fdim = {sv: RA.face_dim(pls, sv) for sv in faces}
    cD = Counter(fdim.values())
    eulerD = cD[0] - cD[1] + cD[2] - cD[3]
    log(f"  闭 D 内面数 f0/f1/f2/f3 = {cD[0]}/{cD[1]}/{cD[2]}/{cD[3]} · Euler = {eulerD} (期望 0) · 用时 {time.time() - t0:.1f}s")
    # 用 G 铺回全空间
    allsv = set()
    for sv, p in faces.items():
        for g in G:
            allsv.add(signvec(pls, gact(g, p)))
    cAll = Counter(RA.face_dim(pls, sv) for sv in allsv)
    eulerAll = cAll[0] - cAll[1] + cAll[2] - cAll[3]
    log(f"  G·D 铺回全空间 f0/f1/f2/f3 = {cAll[0]}/{cAll[1]}/{cAll[2]}/{cAll[3]} · Euler = {eulerAll} (期望 -1)")
    R["arr"] = (npl, dict(cD), eulerD, dict(cAll), eulerAll)
    # 第二套 3-胞代表（切 x）
    r3b = reps_3d_D(pls, perm=(1, 2, 0))
    faces3b = {}
    for p in r3b:
        sv = signvec(pls, p)
        faces3b.setdefault(sv, p)
    set3a = {sv for sv in faces if fdim[sv] == 3}
    same3 = set(faces3b) == set3a
    R["arr_b"] = (len(faces3b), same3)
    log(f"  第二套 3-胞代表（切 x）{len(faces3b)} 个，与第一套集合相同: {same3}")

    # ------------------------------------------------------------------
    log("\n" + "#" * 78)
    log("5 · 逐面判定（并行）")
    log("#" * 78)
    jobs = list(faces.values())
    alt = [faces3b[sv] for sv in faces3b if sv in faces and faces3b[sv] != faces[sv]]
    t0 = time.time()
    with Pool(NPROC, initializer=_winit, initargs=(kpts, mdata)) as pool:
        res = pool.map(_weval, jobs + alt, chunksize=2)
    mres = {O: (mw, mf) for O, mw, mf in res}
    log(f"  判定 {len(jobs)} + {len(alt)} 个代表点 · 用时 {time.time() - t0:.1f}s")
    mism = sum(1 for sv, p in faces3b.items() if sv in faces and p != faces[sv] and mres[p] != mres[faces[sv]])
    ncmp = sum(1 for sv, p in faces3b.items() if sv in faces and p != faces[sv])
    R["const"] = (ncmp, mism)
    log(f"  常值性臂：{ncmp} 对，不一致 {mism}")

    fullmask = (1 << len(allpairs)) - 1
    memmask = (1 << NM) - 1

    def gclose(mask):
        out = 0
        for pm in gperm_all:
            m = mask
            i = 0
            while m:
                if m & 1:
                    out |= 1 << pm[i]
                m >>= 1
                i += 1
        return out

    uw_D, uf_D, uw3_D = 0, 0, 0
    per_face = []
    for sv, p in faces.items():
        mw, mf = mres[p]
        uw_D |= mw
        uf_D |= mf
        if fdim[sv] == 3:
            uw3_D |= mw
        per_face.append((bin(mw & memmask).count("1"), bin(mw >> NM).count("1"), fdim[sv], p))
    uw, uf, uw3 = gclose(uw_D), gclose(uf_D), gclose(uw3_D)
    nw = bin(uw & memmask).count("1")
    nf_ = bin(uf & memmask).count("1")
    nw3 = bin(uw3 & memmask).count("1")
    sw = bin(uw >> NM).count("1")
    sw3 = bin(uw3 >> NM).count("1")
    R["exist"] = (nw, nf_, nw3, sw, sw3, len(smallpairs))
    log(f"  「存在 O」弱口径 {nw}/15063 · 全口径 {nf_}/15063 · 开 3-胞成立 {nw3}")
    log(f"  小对（阳性对照）「存在 O」{sw}/{len(smallpairs)}（开 3-胞 {sw3}）")
    per_face.sort(key=lambda x: (-x[0], -x[1]))
    R["best"] = per_face[:5]
    for c, s, dd, p in per_face[:5]:
        log(f"    成员 {c} · 小对 {s} · dim{dd} · {fmt(p)}")
    if nw:
        R["mlist"] = [mkeys[i] for i in range(NM) if uw >> i & 1][:60]
        for k in R["mlist"]:
            log(f"    可实在化成员 {k}")
    # 按 (|A|,|B|) 的小对读数
    bys, byt = Counter(), Counter()
    for i, (A, B) in enumerate(smallpairs):
        kk = (min(len(A), len(B)), max(len(A), len(B)))
        byt[kk] += 1
        if uw >> (NM + i) & 1:
            bys[kk] += 1
    R["small_by"] = {k: (bys[k], byt[k]) for k in sorted(byt)}
    log(f"  小对按 (|小|,|大|): {R['small_by']}")
    usz = Counter(len(A | B) for A, B in members)
    R["usz"] = dict(sorted(usz.items()))
    log(f"  15063 成员 |A∪B| 分布: {R['usz']}")
    # 指定位置（复现两处）与所在面读数一致
    cons = 0
    for name, O in rep_pos:
        # 映到 D：找 g 使 g·O ∈ D
        for g in G:
            gO = gact(g, O)
            if in_D(gO):
                break
        sv = signvec(pls, gO)
        mw, _ = mres[faces[sv]]
        if bin(mw & memmask).count("1") != dict((n, w) for n, w, _ in R["repro"])[name]:
            cons += 1
    R["pos_cons"] = cons
    log(f"  复现两处所在面（经 G 映入 D）读数与直算一致: 不一致 {cons}")
    log(f"\n总用时 {time.time() - T0:.1f}s")
    write_results(R)


def write_results(R):
    L = []
    w = L.append
    w("=" * 78)
    w("结论表 · which_W3_new_wholes_fit_anywhere_in_three_space.py")
    w("=" * 78)
    npl, cD, eulerD, cAll, eulerAll = R["arr"]
    nw, nf_, nw3, sw, sw3, nsmall = R["exist"]
    nv, nd, kinds, _ = R["gate0"]
    w("| 读数 | 值 |")
    w("|---|---|")
    w(f"| 「存在 O ∈ R^3 使 L 实在化」弱口径（⑧ 口径） | **{nw}/15063** |")
    w(f"| 同上，全口径（另要求 O 不落 K 胞相对内部） | {nf_}/15063 |")
    w(f"| 其中在开 3-胞成立 | {nw3} |")
    w(f"| 闸 0：K 自身（174 胞两两） | {'PASS' if nv == 0 and nd == 0 else 'FAIL'} · 违例对 {nv} · 退化 {nd} · 按(维,维) {kinds} |")
    w(f"| 排列 | {npl} 张平面 · 全空间 f0/f1/f2/f3 = {cAll.get(0,0)}/{cAll.get(1,0)}/{cAll.get(2,0)}/{cAll.get(3,0)} · 闭 D 内 {cD.get(0,0)}/{cD.get(1,0)}/{cD.get(2,0)}/{cD.get(3,0)} |")
    w(f"| 15063 成员 \\|A∪B\\| 分布 | {R['usz']} |")
    w(f"| 小对 (\\|A\\|,\\|B\\|≤2) 「存在 O」 | {sw}/{nsmall}（开 3-胞 {sw3}）· {R['small_by']} |")
    w("")
    w("辖域：K = W^3_8 本脚本坐标（V0：{±1}^3 ∪ {±e_i}）固定；O 取遍 R^3；成员 = 15063 签名集；")
    w("两口径均不计 K 自身胞对违例。判定 = 相对内部相交/退化，精确 Fraction。")
    w("公式：判定常值于 71 平面排列的每个面（chirotope）；G(|G|=24) 约化到闭 D = {y≥0,z≥0,x≥y,x≥z}；")
    w("  存在集 = ∪_{g∈G} g·( ∪_{面 F⊂D} 可实在化(F) )。")
    w("")
    w("| 臂 | FAIL 格 | 读数 | 判 |")
    w("|---|---|---|---|")
    for name, a, b in R["repro"]:
        w(f"| 复现 ⑧ {name} | ≠0/15063 | 弱 {a} · 全 {b} | {'PASS' if a == 0 else 'FAIL'} |")
    t, n = R["tpm28"]
    w(f"| 复现 T+/T- 原点违例锥胞数 | ≠28 | {t}（用到 {n}） | {'PASS' if t == 28 else 'FAIL'} |")
    g, gk, gm = R["G"]
    w(f"| G 保 K 与成员集 | 任一 False | |G|={g} · K {gk} · 成员 {gm} | {'PASS' if gk and gm else 'FAIL'} |")
    w(f"| Euler 闭 D | ≠0 | {eulerD} | {'PASS' if eulerD == 0 else 'FAIL'} |")
    w(f"| Euler 全空间（G 铺回） | ≠-1 | {eulerAll} | {'PASS' if eulerAll == -1 else 'FAIL'} |")
    nb, same = R["arr_b"]
    w(f"| 3-胞第二套代表（切 x） | 集合不同 | {nb} 个 · 相同 {same} | {'PASS' if same else 'FAIL'} |")
    ncmp, mism = R["const"]
    w(f"| 常值性（同胞两代表读数） | 不一致 ≥1 | {ncmp} 对 · 不一致 {mism} | {'PASS' if mism == 0 else 'FAIL'} |")
    w(f"| 流水线阳性对照（小对） | 0 个存在 O | {sw} | {'PASS' if sw >= 1 else 'FAIL'} |")
    w(f"| 整数 signvec vs Fraction（抽样） | 不一致 ≥1 | {R['sv_bad']} | {'PASS' if R['sv_bad'] == 0 else 'FAIL'} |")
    w(f"| 复现两处 vs 所在面读数 | 同面异读 | 不一致 {R['pos_cons']} | {'PASS' if R['pos_cons'] == 0 else 'FAIL'} |")
    w("")
    w("=" * 78)
    w("运行日志")
    w("=" * 78)
    with io.open(OUT_PATH, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n" + "\n".join(_LOG) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
