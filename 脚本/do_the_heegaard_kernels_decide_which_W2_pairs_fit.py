# -*- coding: utf-8 -*-
r"""
do_the_heegaard_kernels_decide_which_W2_pairs_fit.py

算什么：W^2 单份 K1（7 顶点环面 T，V7/E21/F14）的 966 个不相交非空对 (A,B) 中
r(A,B) = 1 的 420 个成员（r 定义同 does_torus_homology_rank_forbid_the_W2_168.py），
每个成员的像线 λ(A,B) = im(H_1(X;F2) -> H_1(T;F2))（X = K1[A] ∪ K1[B]）是 F2^2 的
3 条线之一。在 72 组真嵌入主代表坐标下检验：
  T ⊂ S^3 分出 W_in（有界）/ W_out（无界），ℓ_in = ker(H_1(T)->H_1(W_in))，ℓ_out 同理；
  若 O 使 L = K1 ∪ O*K1[A] ∪ O*K1[B] 实在化（弱口径），则 λ(A,B) = ℓ_side(O)。

辖域：只 W^2 单份 K1 的 r=1 成员；坐标 = does_W2_168_stay_out_under_every_torus_embedding_results.txt
第 2 节 72 类主代表（类 1 = Császár）；弱口径「存在 O」；O 取排列面代表点（精确有理 mpq）。
P3 只在 Császár 上做。签名 168（r=2）与 r=0 成员界外。其余嵌入上的成立与否看不到。

公式：
  H_1(T;F2) = Z1(T)/B1(T)。类的规范形 = 模 B1 的完全约化（B1 按主元回代）。
    基 a, b 取两个非面 3-圈（类不同）；λ ∈ {a, b, a+b}。
  λ(A,B)：X 的圈基（生成树基本圈）各取类，r=1 时非零类唯一。
  见证：排列面 sv 的「存在 O」逐面掩码 mres[sv]（realization_B 的 eval_O，缓存键判定，
    同 does_W2_168_stay_out_under_every_torus_embedding.run_eval），代表点 faces[sv]。
  侧：射线奇偶 —— 从代表点沿一条有理方向发射线，数与 T 的 14 个三角形的横截交点（精确
    Möller–Trumbore，mpq）；射线擦到三角形边界 ⟹ 换方向；代表点落在 T 上 ⟹ 记 T。
  链环臂（与见证无关地读 ℓ_in / ℓ_out）：
    ℓ_in = {c ∈ H_1(T) : lk(c, z) ≡ 0 (mod 2) ∀ 闭折线 z ⊂ W_out}（Alexander 对偶，F2 上完美）。
    W_out 的闭折线取排列的对偶图：结点 = W_out 中的 3-胞，边 = 不在 T 上的 2-面，
    边折线 = 胞代表点 → 2-面代表点 → 胞代表点。此图的圈满射到 H_1(W_out;F2)。
    lk(c, z) mod 2 = #(z ∩ 锥 P*c) mod 2（P 为一般位置有理点，∂(P*c) = c）。
    ⟹ 每条对偶边带一位 w_c；c ∈ ℓ_in ⟺ w_c 在 W_out 对偶图上是上边缘（BFS 势函数无矛盾）。
    ℓ_out 同理用 W_in 的对偶图。与见证臂共用：射线奇偶的侧判定、排列面枚举。
  P3：框架标号 i ∈ Z/7，A_i = {i,i+1,i+3}，B_i = {i,i+2,i+3}；族 F_d = 共享一条差值 d 棱的
    (A_i, B_j) 之并（7 个四面体，同 which_side_does_the_csaszar_polyhedron_choose.build_family）。
    φ：K1 → Z/7 为把 K1 的 14 面送到 A∪B 的双射（取第一个）。在 Császár 坐标上，族 F_d 两两
    内部不交（RB.relint_intersect，精确）⟹ 该族填有界侧；其核 = {c : c 的代表 ∈ B1(T ∪ F_d)}。

预注册 · 哪一格会 FAIL：
  P1  任一坐标下三条线都有「放得进去」的 r=1 成员
  P2  同一坐标、同一 λ 的见证既有 W_in 的又有 W_out 的
  P2′ 见证读出的 ℓ_in = ℓ_out，或任一侧读出的线数 ≠ 1
  链环臂 链环读出的 ℓ_in（ℓ_out）不是恰一条线，或与见证读出的不同
  P3  Császár 下 ℓ_in ≠ 填满有界侧那一族的核
  有牙 λ 随机重排 1000 次，P1 FAIL 比例 < 90%
  存活 某坐标 r=1 放得进去数 = 0；回归：Császár r=1 放得进去 ≠ 236
  手算例 单位立方体表面：(1/2,1/2,1/2) 在内，(2,1/3,1/5) 在外；Hopf 两方框 lk=1、分离两方框 lk=0

运行：无参数 = 全部；`batch i j` = 只算第 i..j 类（写临时 JSON）；`report` = 汇总写结果并删临时件。
"""
import contextlib
import io
import itertools
import json
import os
import random
import re
import sys
import time
from collections import Counter, deque
from multiprocessing import Pool

from gmpy2 import mpq

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
sys.path.insert(0, BASE)
with contextlib.redirect_stdout(io.StringIO()):
    import does_W2_168_stay_out_under_every_torus_embedding as SW
    import does_torus_homology_rank_forbid_the_W2_168 as RK
import which_W2_new_wholes_fit_in_realization_B as RB

OUT = BASE + "/do_the_heegaard_kernels_decide_which_W2_pairs_fit_results.txt"
TMP = BASE + "/_do_the_heegaard_kernels_tmp.json"
SWEEP_RES = BASE + "/does_W2_168_stay_out_under_every_torus_embedding_results.txt"
NPROC = 12
LN = {1: "a", 2: "b", 3: "a+b"}


# =============================================================================
# 精确几何小件
# =============================================================================
def sub(u, v):
    return (u[0] - v[0], u[1] - v[1], u[2] - v[2])


def cross(u, v):
    return (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])


def dot(u, v):
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]


def hit(o, d, tri, seg):
    """射线 o+t d（seg=False: t>0；seg=True: 0<t<1）与闭三角形 tri。
    返回 0 不交 / 1 横截穿内部 / 'deg' 擦边界、端点在三角形上或共面 / 'on' 起点在三角形上。"""
    p0, p1, p2 = tri
    e1, e2 = sub(p1, p0), sub(p2, p0)
    h = cross(d, e2)
    det = dot(e1, h)
    s = sub(o, p0)
    if det == 0:
        nrm = cross(e1, e2)
        if dot(nrm, s) == 0:
            # 共面：起点在三角形内？
            if inside_tri_coplanar(o, tri):
                return "on"
            return "deg"
        return 0
    u = dot(s, h) / det
    q = cross(s, e1)
    v = dot(d, q) / det
    t = dot(e2, q) / det
    if u < 0 or v < 0 or u + v > 1:
        return 0
    if t == 0:
        return "on"
    if t < 0:
        return 0
    if seg and t > 1:
        return 0
    if seg and t == 1:
        return "deg"
    if u == 0 or v == 0 or u + v == 1:
        return "deg"
    return 1


def inside_tri_coplanar(p, tri):
    a, b, c = tri
    n = cross(sub(b, a), sub(c, a))
    s1 = dot(cross(sub(b, a), sub(p, a)), n)
    s2 = dot(cross(sub(c, b), sub(p, b)), n)
    s3 = dot(cross(sub(a, c), sub(p, c)), n)
    return s1 >= 0 and s2 >= 0 and s3 >= 0


DIRS = [(mpq(1), mpq(3, 7), mpq(5, 11)), (mpq(-2, 3), mpq(1), mpq(7, 13)), (mpq(3, 17), mpq(-5, 19), mpq(1)),
        (mpq(1), mpq(-11, 23), mpq(-13, 29)), (mpq(-31, 37), mpq(-1), mpq(17, 41))]


def side(o, tris):
    """射线奇偶：1 = 有界侧，0 = 无界侧，'T' = 点在 T 上。"""
    for d in DIRS + [(mpq(random.randint(-999, 999), 997), mpq(random.randint(-999, 999), 991), mpq(1))
                     for _ in range(50)]:
        cnt = 0
        bad = False
        for tri in tris:
            r = hit(o, d, tri, False)
            if r == "on":
                return "T"
            if r == "deg":
                bad = True
                break
            cnt += r
        if not bad:
            return cnt & 1
    raise RuntimeError("射线方向全退化")


def cone_parity(p, q, cone):
    """线段 pq 与锥三角形表的交点数奇偶；擦边界 ⟹ None。"""
    d = sub(q, p)
    c = 0
    for tri in cone:
        r = hit(p, d, tri, True)
        if r == "deg" or r == "on":
            return None
        c += r
    return c & 1


# =============================================================================
# 进程池 worker
# =============================================================================
_G = {}


def _init(cfg, tris):
    RB._winit(cfg)
    _G["tris"] = tris


def _side_chunk(chunk):
    return [(sv, side(p, _G["tris"])) for sv, p in chunk]


def _cone_chunk(args):
    chunk, cones = args
    out = []
    for key, segs in chunk:
        bits = []
        for cone in cones:
            b = 0
            for (p, q) in segs:
                x = cone_parity(p, q, cone)
                if x is None:
                    return None
                b ^= x
            bits.append(b)
        out.append((key, bits))
    return out


# =============================================================================
# 同调
# =============================================================================
D = SW.D
_MAIN = "pairs" in D          # spawn 子进程里 SW 不载入 K1，只做几何 worker
if _MAIN:
    V, E, F, pairs, is_sig = D["V"], D["E"], D["F"], D["pairs"], D["is_sig"]
    EIDX = {e: i for i, e in enumerate(E)}


def emask(es):
    m = 0
    for (x, y) in es:
        m ^= 1 << EIDX[tuple(sorted((x, y)))]
    return m


def cyc_mask(vs):
    return emask([(vs[i], vs[(i + 1) % len(vs)]) for i in range(len(vs))])


def echelon(vecs):
    basis = {}
    for v in vecs:
        for h in sorted(basis, reverse=True):
            if (v >> h) & 1:
                v ^= basis[h]
        if v:
            h = v.bit_length() - 1
            # 回代保持完全约化
            for k in list(basis):
                if (basis[k] >> h) & 1:
                    basis[k] ^= v
            basis[h] = v
    return basis


def reduce_(v, basis):
    for h in sorted(basis, reverse=True):
        if (v >> h) & 1:
            v ^= basis[h]
    return v


if _MAIN:
    B1 = [emask([(f[0], f[1]), (f[0], f[2]), (f[1], f[2])]) for f in F]
    B1E = echelon(B1)
    FSET = set(F)
    nonface = [t for t in itertools.combinations(V, 3) if t not in FSET]
    _nz = [(t, reduce_(cyc_mask(list(t)), B1E)) for t in nonface]
    _nz = [x for x in _nz if x[1]]
    BA = _nz[0]
    BB = next(x for x in _nz if x[1] != BA[1])
    RED = {1: BA[1], 2: BB[1], 3: BA[1] ^ BB[1]}
    REP = {1: cyc_mask(list(BA[0])), 2: cyc_mask(list(BB[0]))}
    REP[3] = REP[1] ^ REP[2]
    CYCV = {1: list(BA[0]), 2: list(BB[0])}


def cls(z):
    rz = reduce_(z, B1E)
    if rz == 0:
        return 0
    for k, m in RED.items():
        if m == rz:
            return k
    raise RuntimeError("类不在 {a,b,a+b}")


def pair_lambda(A, B):
    cs = set()
    for S in (A, B):
        vs = sorted(S)
        es = [e for e in E if e[0] in S and e[1] in S]
        for z in RK.cycle_basis_bits(vs, es, EIDX):
            c = cls(z)
            if c:
                cs.add(c)
    if not cs:
        return 0, None
    if len(cs) == 1:
        return 1, next(iter(cs))
    return 2, None


# =============================================================================
# 一组坐标
# =============================================================================
def eval_coord(clsno, P, log):
    T0 = time.time()
    RB.qv = SW.qv_mpq
    RB.ONE = mpq(1)
    cfg = RB.make_cfg(P, V, E, F, pairs)
    viol, degen = RB.gate0(cfg)
    coord = cfg["coord"]
    tris = [tuple(coord[v] for v in f) for f in F]
    pls = cfg["pls"]
    faces, second, nv = RB.enumerate_faces(pls)
    fdim = {sv: RB.face_dim(pls, sv) for sv in faces}
    items = list(faces.items())
    CH = 60
    chunks = [items[i:i + CH] for i in range(0, len(items), CH)]
    with Pool(NPROC, initializer=_init, initargs=(cfg, tris)) as pool:
        mres = {}
        for part in pool.imap(RB._wchunk, chunks):
            for sv, mw, mf in part:
                mres[sv] = mw
        sd = {}
        for part in pool.imap(_side_chunk, chunks):
            for sv, s in part:
                sd[sv] = s
        # ---- 链环臂：对偶图
        cells3 = [sv for sv in faces if fdim[sv] == 3]
        edges2 = []
        for sv in faces:
            if fdim[sv] != 2 or sd[sv] == "T":
                continue
            k = sv.index(0)
            c1 = sv[:k] + (1,) + sv[k + 1:]
            c2 = sv[:k] + (-1,) + sv[k + 1:]
            assert c1 in faces and c2 in faces and fdim[c1] == 3 and fdim[c2] == 3
            edges2.append((sv, c1, c2))
        side_mis = sum(1 for sv, c1, c2 in edges2 if not (sd[c1] == sd[c2] == sd[sv]))
        tries = 0
        wbits = None
        while wbits is None:
            tries += 1
            rng = random.Random(1000 + tries)
            ap = tuple(mpq(rng.randint(-10 ** 6, 10 ** 6), 999983) for _ in range(3))
            cones = []
            for k in (1, 2):
                cv = CYCV[k]
                cones.append([(ap, coord[cv[i]], coord[cv[(i + 1) % len(cv)]]) for i in range(len(cv))])
            tasks = [(sv, [(faces[c1], faces[sv]), (faces[sv], faces[c2])]) for sv, c1, c2 in edges2]
            tch = [(tasks[i:i + 200], cones) for i in range(0, len(tasks), 200)]
            res = pool.map(_cone_chunk, tch)
            if any(r is None for r in res):
                if tries > 10:
                    raise RuntimeError("锥点退化")
                continue
            wbits = {}
            for r in res:
                for key, bits in r:
                    wbits[key] = bits
    ell_link = {}
    for s in (0, 1):
        adj = {c: [] for c in cells3 if sd[c] == s}
        for sv, c1, c2 in edges2:
            if sd[sv] == s:
                wa, wb = wbits[sv]
                adj[c1].append((c2, wa, wb))
                adj[c2].append((c1, wa, wb))
        ok = {}
        for k in (1, 2, 3):
            pot = {}
            good = True
            for r0 in adj:
                if r0 in pot:
                    continue
                pot[r0] = 0
                dq = deque([r0])
                while dq and good:
                    u = dq.popleft()
                    for w, wa, wb in adj[u]:
                        bit = (wa if k & 1 else 0) ^ (wb if k & 2 else 0)
                        if w not in pot:
                            pot[w] = pot[u] ^ bit
                            dq.append(w)
                        elif pot[w] != pot[u] ^ bit:
                            good = False
                            break
                if not good:
                    break
            ok[k] = good
        # 用 side s 的对偶图读出的是「另一侧」的核
        ell_link["in" if s == 0 else "out"] = [LN[k] for k in (1, 2, 3) if ok[k]]
    # ---- 见证
    per = {}
    for i in range(len(pairs)):
        if R_[i] != 1:
            continue
        cnt = Counter()
        for sv, mw in mres.items():
            if (mw >> i) & 1:
                cnt[sd[sv]] += 1
        per[i] = (cnt[1], cnt[0], cnt["T"])
    tab = {}
    for k in (1, 2, 3):
        mem = [i for i in per if LAM[i] == k]
        fit = [i for i in mem if sum(per[i]) > 0]
        tab[LN[k]] = dict(n=len(mem), fit=len(fit),
                          in_only=sum(1 for i in fit if per[i][0] and not per[i][1]),
                          out_only=sum(1 for i in fit if per[i][1] and not per[i][0]),
                          both=sum(1 for i in fit if per[i][0] and per[i][1]),
                          T_only=sum(1 for i in fit if not per[i][0] and not per[i][1]),
                          win=sum(per[i][0] for i in fit), wout=sum(per[i][1] for i in fit))
    fitbits = [i for i in per if sum(per[i]) > 0]
    rec = dict(cls=clsno, gate0=[len(viol), len(degen)], nfaces=len(faces), n3=len(cells3),
               nin3=sum(1 for c in cells3 if sd[c] == 1), nedges=len(edges2), side_mis=side_mis,
               cone_tries=tries, tab=tab,
               ell_in_wit=[k for k in tab if tab[k]["in_only"] + tab[k]["both"] > 0],
               ell_out_wit=[k for k in tab if tab[k]["out_only"] + tab[k]["both"] > 0],
               ell_link=ell_link, fit_idx=fitbits, time=time.time() - T0)
    if clsno == 1:
        rec["p3"] = p3_csaszar(cfg)
    log(f"类{clsno}：闸0 {rec['gate0']} · 面 {len(faces)} · 3-胞 {len(cells3)}（内 {rec['nin3']}）· "
        f"对偶边 {len(edges2)}（侧不一致 {side_mis}）· 锥点尝试 {tries} · "
        + " · ".join(f"{k}:{tab[k]['n']}/{tab[k]['fit']} 内{tab[k]['in_only']} 外{tab[k]['out_only']} "
                     f"双{tab[k]['both']} T{tab[k]['T_only']}" for k in tab)
        + f" · ℓ_in 见证 {rec['ell_in_wit']} 链环 {ell_link['in']} · ℓ_out 见证 {rec['ell_out_wit']} "
          f"链环 {ell_link['out']} · {rec['time']:.0f}s")
    return rec


# =============================================================================
# P3：框架那一族
# =============================================================================
def p3_csaszar(cfg):
    n = 7
    A0 = [tuple(sorted((i % n, (i + 1) % n, (i + 3) % n))) for i in range(n)]
    B0 = [tuple(sorted((i % n, (i + 2) % n, (i + 3) % n))) for i in range(n)]
    T0 = set(A0) | set(B0)

    def dc(u, v):
        d = (u - v) % n
        return min(d, n - d)

    fams = {}
    for d in (1, 2, 3):
        fam = []
        for i in range(n):
            hitj = [j for j in range(n) if len(set(A0[i]) & set(B0[j])) == 2
                    and dc(*sorted(set(A0[i]) & set(B0[j]))) == d]
            assert len(hitj) == 1
            fam.append(tuple(sorted(set(A0[i]) | set(B0[hitj[0]]))))
        assert len(set(fam)) == 7
        fams[d] = fam
    isos = []
    for p in itertools.permutations(range(n)):
        phi = dict(zip(V, p))
        if {tuple(sorted(phi[x] for x in f)) for f in F} == T0:
            isos.append(phi)
    phi = isos[0]
    inv = {z: v for v, z in phi.items()}
    coord = cfg["coord"]
    out = dict(n_iso=len(isos), phi={str(k): v for k, v in phi.items()},
               phiA=sum(1 for f in F if tuple(sorted(phi[x] for x in f)) in set(A0)), fam={})
    for d, fam in fams.items():
        tets = [tuple(sorted(inv[z] for z in t)) for t in fam]
        ov = sum(1 for t1, t2 in itertools.combinations(tets, 2)
                 if RB.relint_intersect([coord[v] for v in t1], [coord[v] for v in t2]))
        tri2 = set(F)
        for t in tets:
            tri2 |= set(itertools.combinations(t, 3))
        Bs = echelon([emask([(f[0], f[1]), (f[0], f[2]), (f[1], f[2])]) for f in tri2])
        ker = [LN[k] for k in (1, 2, 3) if reduce_(REP[k], Bs) == 0]
        out["fam"][d] = dict(tets_K1=tets, overlap_pairs=ov, ker=ker)
    return out


# =============================================================================
# 手算例
# =============================================================================
def hand():
    lines = []
    q = mpq
    C = [(q(x), q(y), q(z)) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
    idx = lambda x, y, z: C.index((q(x), q(y), q(z)))
    quads = [[(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)],
             [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)], [(0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)],
             [(0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1)], [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)]]
    tris = []
    for qd in quads:
        a, b, c, d = [C[idx(*x)] for x in qd]
        tris += [(a, b, c), (a, c, d)]
    s1 = side((q(1, 2), q(1, 2), q(1, 2)), tris)
    s2 = side((q(2), q(1, 3), q(1, 5)), tris)
    ok1 = (s1 == 1 and s2 == 0)
    lines.append(f"手算例 立方体射线奇偶：(1/2,1/2,1/2)→{s1}（期望 1）· (2,1/3,1/5)→{s2}（期望 0）: {'PASS' if ok1 else 'FAIL'}")
    # Hopf：方框 1 在 z=0 平面 [0,2]^2；方框 2 在 y=1 平面，x∈[1,3]，z∈[-1,1] ⟹ 链 1 次
    sq1 = [(q(0), q(0), q(0)), (q(2), q(0), q(0)), (q(2), q(2), q(0)), (q(0), q(2), q(0))]

    def lk(c1, c2):
        ap = (q(7, 13), q(-5, 11), q(9, 17))
        cone = [(ap, c1[i], c1[(i + 1) % 4]) for i in range(4)]
        b = 0
        for i in range(4):
            x = cone_parity(c2[i], c2[(i + 1) % 4], cone)
            if x is None:
                return None
            b ^= x
        return b
    sq2 = [(q(1), q(1), q(-1)), (q(3), q(1), q(-1)), (q(3), q(1), q(1)), (q(1), q(1), q(1))]
    sq3 = [(q(5), q(1), q(-1)), (q(7), q(1), q(-1)), (q(7), q(1), q(1)), (q(5), q(1), q(1))]
    l12, l13 = lk(sq1, sq2), lk(sq1, sq3)
    ok2 = (l12 == 1 and l13 == 0)
    lines.append(f"手算例 锥法 lk mod 2：Hopf 方框 {l12}（期望 1）· 分离方框 {l13}（期望 0）: {'PASS' if ok2 else 'FAIL'}")
    return ok1 and ok2, lines


# =============================================================================
R_ = []
LAM = []
if _MAIN:
    for (A_, B_) in pairs:
        r, lam = pair_lambda(A_, B_)
        R_.append(r)
        LAM.append(lam)


def load_coords():
    txt = io.open(SWEEP_RES, encoding="utf-8").read()
    coords = []
    for line in txt.splitlines():
        m = re.match(r"\s*类(\d+)：(.*?)\s*(?:‖|$)", line)   # 类 24 无第二代表，行内无 ‖
        if m:
            pts = dict((int(v), (int(x), int(y), int(z)))
                       for v, x, y, z in re.findall(r"(\d):\((-?\d+),(-?\d+),(-?\d+)\)", m.group(2)))
            coords.append((int(m.group(1)), pts))
    return coords


def load_tmp():
    if os.path.exists(TMP):
        return json.load(io.open(TMP, encoding="utf-8"))
    return {}


def save_tmp(C):
    with io.open(TMP, "w", encoding="utf-8") as fh:
        json.dump(C, fh, ensure_ascii=False)


def run_batch(i, j):
    C = load_tmp()
    for clsno, P in load_coords():
        if i <= clsno <= j and str(clsno) not in C:
            C[str(clsno)] = eval_coord(clsno, P, print)
            save_tmp(C)


def report():
    L = []
    log = lambda m="": L.append(str(m))
    C = load_tmp()
    coords = load_coords()
    assert len(coords) == 72 and all(str(c) in C for c, _ in coords), "缺类"
    recs = [C[str(c)] for c, _ in coords]
    hand_ok, hand_lines = hand()
    # 回归：r 分布与 rank 脚本
    rdist_sig = Counter(R_[i] for i in range(len(pairs)) if is_sig[i])
    rdist_non = Counter(R_[i] for i in range(len(pairs)) if not is_sig[i])
    B1b = RK.cycle_basis_bits  # noqa
    rk_mis = 0
    rB = RK.rank_bits(B1)
    for i, (A_, B_) in enumerate(pairs):
        cyc = []
        for S in (A_, B_):
            vs = sorted(S)
            es = [e for e in E if e[0] in S and e[1] in S]
            cyc += RK.cycle_basis_bits(vs, es, EIDX)
        rk_mis += (RK.rank_bits(cyc + B1) - rB) != R_[i]
    lam_dist = Counter(LN[LAM[i]] for i in range(len(pairs)) if R_[i] == 1)
    # P1
    p1_fail = [r["cls"] for r in recs if all(r["tab"][k]["fit"] > 0 for k in ("a", "b", "a+b"))]
    # P2
    p2_fail = [r["cls"] for r in recs if any(r["tab"][k]["both"] > 0 or
                                              (r["tab"][k]["in_only"] > 0 and r["tab"][k]["out_only"] > 0)
                                              for k in r["tab"])]
    p2p_fail = [r["cls"] for r in recs if len(r["ell_in_wit"]) != 1 or len(r["ell_out_wit"]) != 1
                or r["ell_in_wit"] == r["ell_out_wit"]]
    link_fail = [r["cls"] for r in recs if len(r["ell_link"]["in"]) != 1 or len(r["ell_link"]["out"]) != 1
                 or r["ell_link"]["in"] != r["ell_in_wit"] or r["ell_link"]["out"] != r["ell_out_wit"]]
    side_mis = sum(r["side_mis"] for r in recs)
    surv = [r["cls"] for r in recs if sum(r["tab"][k]["fit"] for k in r["tab"]) == 0]
    csz = recs[0]
    csz_fit = sum(csz["tab"][k]["fit"] for k in csz["tab"])
    # 有牙
    rng = random.Random(20260924)
    r1 = [i for i in range(len(pairs)) if R_[i] == 1]
    lamv = [LAM[i] for i in r1]
    NPERM = 1000
    fracs = []
    for r in recs:
        fs = set(r["fit_idx"])
        fitpos = [t for t, i in enumerate(r1) if i in fs]
        nf = 0
        for _ in range(NPERM):
            perm = lamv[:]
            rng.shuffle(perm)
            if len(set(perm[t] for t in fitpos)) == 3:
                nf += 1
        fracs.append(nf / NPERM)
    teeth_min = min(fracs)
    teeth_pool = sum(fracs) / len(fracs)
    # P3
    p3 = csz["p3"]
    winners = [d for d, v in p3["fam"].items() if v["overlap_pairs"] == 0]
    p3_ok = (len(winners) == 1 and p3["fam"][winners[0]]["ker"] == csz["ell_in_wit"]
             and csz["ell_in_wit"] == csz["ell_link"]["in"])
    ellin_dist = Counter(tuple(r["ell_in_wit"]) for r in recs)
    ellout_dist = Counter(tuple(r["ell_out_wit"]) for r in recs)
    pairdist = Counter((tuple(r["ell_in_wit"]), tuple(r["ell_out_wit"])) for r in recs)
    third = Counter()
    for r in recs:
        if len(r["ell_in_wit"]) == 1 and len(r["ell_out_wit"]) == 1:
            t3 = [k for k in ("a", "b", "a+b") if k not in r["ell_in_wit"] + r["ell_out_wit"]]
            third[(r["tab"][t3[0]]["n"], r["tab"][t3[0]]["fit"])] += 1

    def J(b):
        return "PASS" if b else "FAIL"
    log("=" * 78)
    log("结论表 · do_the_heegaard_kernels_decide_which_W2_pairs_fit.py")
    log("=" * 78)
    log("| 臂 | FAIL 格 | 读数 | 判 |")
    log("|---|---|---|---|")
    log(f"| P1 第三条线 | 任一坐标三条线都有 r=1 可放成员 | 三线皆可放的坐标 {len(p1_fail)}/72 {p1_fail[:10]} | {J(not p1_fail)} |")
    log(f"| P2 见证站位 | 同坐标同 λ 见证内外皆有 | 违例坐标 {len(p2_fail)}/72 {p2_fail[:10]} | {J(not p2_fail)} |")
    log(f"| P2′ 两核不同 | ℓ_in=ℓ_out 或某侧线数≠1 | 违例坐标 {len(p2p_fail)}/72 {p2p_fail[:10]} | {J(not p2p_fail)} |")
    log(f"| 链环臂 | 链环 ℓ_in/ℓ_out 非恰一线或≠见证读数 | 违例坐标 {len(link_fail)}/72 {link_fail[:10]} · 对偶边侧不一致 {side_mis} | {J(not link_fail and side_mis == 0)} |")
    log(f"| P3 接框架 | Császár ℓ_in ≠ 填满有界侧那族的核 | 赢族 d={winners} 核 {[p3['fam'][d]['ker'] for d in winners]} · ℓ_in 见证 {csz['ell_in_wit']} 链环 {csz['ell_link']['in']} | {J(p3_ok)} |")
    log(f"| 有牙 | λ 重排下 P1 FAIL 比例 < 90% | 逐坐标最小 {teeth_min:.3f} · 72 类平均 {teeth_pool:.3f}（每类 {NPERM} 次） | {J(teeth_min >= 0.9)} |")
    log(f"| 存活 | 某坐标 r=1 可放 = 0 · Császár ≠ 236 | 零可放坐标 {surv} · Császár {csz_fit} | {J(not surv and csz_fit == 236)} |")
    log(f"| 手算例 | 立方体内外 · Hopf lk | 见日志 | {J(hand_ok)} |")
    log(f"| 回归 r | r 分布 ≠ 签名{{2:168}} 非签名{{0:378,1:420}} · 与 rank 脚本逐对不一致 | 签名 {dict(rdist_sig)} 非签名 {dict(sorted(rdist_non.items()))} · 不一致 {rk_mis} | {J(rdist_sig == Counter({2: 168}) and rdist_non == Counter({0: 378, 1: 420}) and rk_mis == 0)} |")
    log("")
    log(f"H_1(T;F2) 基：a = 3-圈 {CYCV[1]}，b = 3-圈 {CYCV[2]}（K1 标号，非面三角形）。r=1 成员按 λ：{dict(lam_dist)}")
    log(f"72 类 (ℓ_in, ℓ_out) 见证读数分布：{dict(pairdist)}")
    log(f"第三条线（非 ℓ_in 非 ℓ_out）上的 (成员数, 可放数) → 类数：{dict(third)}")
    log("")
    log("P3 · Császár（类 1）")
    log(f"  标号同构 φ：K1 → Z/7（14 面 → A∪B）共 {p3['n_iso']} 个，取第一个：{p3['phi']}"
        f"（K1 面被送进 A 的 {p3['phiA']} 张）")
    for d, v in p3["fam"].items():
        log(f"  F_{d}：K1 标号四面体 {v['tets_K1']} · 内部相交对 {v['overlap_pairs']} · 核 {v['ker']}")
    log(f"  ℓ_in（见证）{csz['ell_in_wit']} · ℓ_in（链环）{csz['ell_link']['in']} · ℓ_out（见证）{csz['ell_out_wit']} · ℓ_out（链环）{csz['ell_link']['out']}")
    log("")
    log("辖域：K1 = W^2 单份；r=1 的 420 成员；72 类主代表坐标（类 1 = Császár），弱口径，O = 排列面代表点。")
    log("  侧 = 射线奇偶；ℓ 的链环读法与见证读法共用侧判定与面枚举。P3 只在 Császár。其余嵌入看不到。")
    log("公式：λ = im(H_1(X)→H_1(T)) 的非零类；ℓ_in = {c : lk(c, z) ≡ 0 ∀ z ⊂ W_out}；族核 = Z1(T)∩B1(T∪F_d) 模 B1(T)。")
    log("")
    log("=" * 78)
    log("1 · 每类：三线「r=1 成员数 / 可放数」· P1 · 见证（成员数：仅内/仅外/内外皆有/仅 T）· ℓ")
    log("=" * 78)
    log("| 类 | a n/fit | b n/fit | a+b n/fit | P1 | a 内/外/双/T | b 内/外/双/T | a+b 内/外/双/T | ℓ_in 见证·链环 | ℓ_out 见证·链环 | 有牙 |")
    log("|---|---|---|---|---|---|---|---|---|---|---|")
    for r, fr in zip(recs, fracs):
        t = r["tab"]
        log(f"| {r['cls']} | " + " | ".join(f"{t[k]['n']}/{t[k]['fit']}" for k in ("a", "b", "a+b"))
            + f" | {'FAIL' if r['cls'] in p1_fail else 'PASS'} | "
            + " | ".join(f"{t[k]['in_only']}/{t[k]['out_only']}/{t[k]['both']}/{t[k]['T_only']}" for k in ("a", "b", "a+b"))
            + f" | {r['ell_in_wit']}·{r['ell_link']['in']} | {r['ell_out_wit']}·{r['ell_link']['out']} | {fr:.3f} |")
    log("")
    log("=" * 78)
    log("2 · 见证面计数（面数，不是成员数）与排列规模")
    log("=" * 78)
    log("| 类 | 闸0 | 面 | 3-胞（内） | 对偶边 | 锥点尝试 | a 内/外面 | b 内/外面 | a+b 内/外面 | 用时 s |")
    log("|---|---|---|---|---|---|---|---|---|---|")
    for r in recs:
        t = r["tab"]
        log(f"| {r['cls']} | {r['gate0']} | {r['nfaces']} | {r['n3']}（{r['nin3']}） | {r['nedges']} | {r['cone_tries']} | "
            + " | ".join(f"{t[k]['win']}/{t[k]['wout']}" for k in ("a", "b", "a+b")) + f" | {r['time']:.0f} |")
    log("")
    log("=" * 78)
    log("3 · 日志")
    log("=" * 78)
    for x in hand_lines:
        log(x)
    with io.open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L[:30]))
    os.remove(TMP)


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "batch":
        run_batch(int(sys.argv[2]), int(sys.argv[3]))
    elif len(sys.argv) >= 2 and sys.argv[1] == "report":
        report()
    elif len(sys.argv) >= 2 and sys.argv[1] == "hand":
        ok, ls = hand()
        print("\n".join(ls))
    else:
        run_batch(1, 72)
        report()
