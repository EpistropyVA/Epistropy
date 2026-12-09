"""
where_does_the_three_copy_content_come_from.py

算什么：`does_the_handshake_live_in_no_single_copy.py` 读数「k 份新闭链：k=2 全 0，同宇称 k=3 各 3」的来源。
        以每份拷贝的 T 面（14 张，含其棱与顶点）为子复形 U_b，对拷贝子集 S 的覆盖 {U_b}_{b∈S} 算 Mayer–Vietoris 的原料：
          两两交 U_a∩U_b 与三重交 U_a∩U_b∩U_c 的 b₀、b₁（𝔽₂，抽象单纯复形，退化面按抽象三角形计，与源脚本同口径）；
        并直接算 E²_{1,1} ＝ ker(⊕_{对} H₁(U_ab) → ⊕_b H₁(U_b)) / im(⊕_{三元} H₁(U_abc) → ⊕_{对} H₁(U_ab))
        与 E²_{2,0}（神经的 Čech 部分，按交的连通分支计）。
辖域：典范标号、正规基；构造取自源脚本；𝔽₂。只做 k=2、k=3。
预注册（运行前写）：
  S1 同宇称三元组的 3 维新内容全部来自 E²_{1,1}（两两交的 H₁ 在三角形上对账），E²_{2,0} ＝ 0。
  S2 k=2 时 E²_{1,1} ＝ 0（与「成对新内容 0」一致，复现闸）。
  S3 混宇称三元组 E²_{1,1} ＝ E²_{2,0} ＝ 0。
  FAIL 格：S1 若 E²_{2,0} > 0 或 E²_{1,1} ≠ 3。
证伪臂：MV 恒等式 dim H₂(X_S) ＝ Σ b₂(U_b) ＋ E²_{1,1} ＋ E²_{2,0}（在 E² 退化、无高阶微分时）逐个子集核对；不等则报出差额（说明有 d² 或更高项），不许调参凑。
"""
import io
import itertools
import runpy
import contextlib
from collections import Counter

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT = BASE + "/where_does_the_three_copy_content_come_from_results.txt"
_LOG = []


def log(m=""):
    print(m, flush=True)
    _LOG.append(str(m))


with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(BASE + "/does_the_handshake_live_in_no_single_copy.py")
FACES_OF, wt, rank_bitmask = g["FACES_OF"], g["wt"], g["rank_bitmask"]


def closure(faces):
    F = {frozenset(f) for f in faces}
    E = {frozenset(e) for f in F for e in itertools.combinations(sorted(f), 2)}
    V = {frozenset([v]) for f in F for v in f}
    return V, E, F


U = [closure(FACES_OF[b]) for b in range(8)]


def inter(S):
    V, E, F = U[S[0]]
    for b in S[1:]:
        V, E, F = V & U[b][0], E & U[b][1], F & U[b][2]
    return V, E, F


def vec(items, index):
    v = 0
    for x in items:
        v |= 1 << index[x]
    return v


def boundary_rows(simps, lower_index):
    return [vec([frozenset(c) for c in itertools.combinations(sorted(s), len(s) - 1)], lower_index) for s in simps]


def reduce_basis(rows):
    basis = {}
    for v in rows:
        while v:
            h = v.bit_length() - 1
            if h in basis:
                v ^= basis[h]
            else:
                basis[h] = v
                break
    return basis


def reduce_vec(v, basis):
    while v:
        h = v.bit_length() - 1
        if h in basis:
            v ^= basis[h]
        else:
            return v
    return 0


def full_reduce(v, basis):
    """商空间规范形：清掉所有主元位（逐主元自高而低）。reduce_vec 只保证判零，不保证同类同形。"""
    for h in sorted(basis, reverse=True):
        if (v >> h) & 1:
            v ^= basis[h]
    return v


def kernel(rows_in, n_in):
    """rows_in[i] ＝ 第 i 个生成元的像（位向量）；返回核的基（在生成元坐标下的位向量）。"""
    pivots = {}
    ker = []
    for i, v in enumerate(rows_in):
        tag = 1 << i
        while v:
            h = v.bit_length() - 1
            if h in pivots:
                pv, pt = pivots[h]
                v ^= pv
                tag ^= pt
            else:
                pivots[h] = (v, tag)
                break
        if not v:
            ker.append(tag)
    return ker


def homology(cx):
    """返回 (b0, b1, Z1 基（按棱索引的位向量）, B1 约化基, 棱索引)。"""
    V, E, F = cx
    V, E, F = sorted(V, key=sorted), sorted(E, key=sorted), sorted(F, key=sorted)
    vi = {v: i for i, v in enumerate(V)}
    ei = {e: i for i, e in enumerate(E)}
    d1 = boundary_rows(E, vi)
    d2 = boundary_rows(F, ei)
    r1 = len(reduce_basis(d1))
    r2 = len(reduce_basis(d2))
    Z1 = [sum(1 << j for j in range(len(E)) if (t >> j) & 1) for t in kernel(d1, len(E))]
    return len(V) - r1, len(E) - r1 - r2, Z1, reduce_basis(d2), ei


def h1_coords_map(src_cx, dst_cx):
    """H₁(src) → H₁(dst) 由包含诱导：返回 src 的 H₁ 基在 dst 中是否为边界（按 dst 的 H₁ 商坐标）。"""
    b0s, b1s, Z1s, B1s, eis = homology(src_cx)
    b0d, b1d, Z1d, B1d, eid = homology(dst_cx)
    inv_s = {i: e for e, i in eis.items()}
    # src 的 H₁ 代表元：Z1 模 B1 的补基
    reps = []
    basis = dict(B1s)
    for z in Z1s:
        r = reduce_vec(z, basis)
        if r:
            basis[r.bit_length() - 1] = r
            reps.append(z)
    out = []
    for z in reps:
        v = 0
        for j in range(len(eis)):
            if (z >> j) & 1:
                v |= 1 << eid[inv_s[j]]
        out.append(v)
    return reps, out, B1d, Z1d, eid, eis


def e2_terms(S):
    """直接在链层算 E²_{1,1} 与 E²_{2,0} 的维数（k=2,3）。"""
    pairs = list(itertools.combinations(S, 2))
    triples = list(itertools.combinations(S, 3))
    # ⊕_{对} H₁(U_ab) → ⊕_b H₁(U_b)：把每个对的 H₁ 代表元推到两端（符号 mod 2 可忽略），模各 U_b 的 B₁ 取坐标
    X = closure(set().union(*(FACES_OF[b] for b in S)))
    Vx, Ex, Fx = X
    Ex = sorted(Ex, key=sorted)
    exi = {e: i for i, e in enumerate(Ex)}
    # 各 U_b 的 B₁ 与 H₁ 坐标：在 X 的棱坐标下工作
    def to_X(v, ei_src):
        inv = {i: e for e, i in ei_src.items()}
        return sum(1 << exi[inv[j]] for j in range(len(ei_src)) if (v >> j) & 1)
    Ub_B = {}
    for b in S:
        _, _, _, B1, ei = homology(U[b])
        Ub_B[b] = reduce_basis([to_X(v, ei) for v in B1.values()])
    gens = []
    for (a, c) in pairs:
        cx = inter((a, c))
        b0, b1, Z1, B1, ei = homology(cx)
        basis = dict(B1)
        for z in Z1:
            r = reduce_vec(z, basis)
            if r:
                basis[r.bit_length() - 1] = r
                gens.append(((a, c), to_X(z, ei)))
    # 像：在 ⊕_b C₁(U_b)/B₁(U_b) 中，用分块位向量表示
    nE = len(Ex)
    slot = {b: k for k, b in enumerate(S)}
    def img(pair, z):
        v = 0
        for b in pair:
            v |= full_reduce(z, Ub_B[b]) << (slot[b] * nE)
        return v
    rows = [img(p, z) for p, z in gens]
    ker = kernel(rows, len(gens))
    # 三重交 H₁ 的像（在 ⊕_{对} H₁ 中；此处只需维数：三重交 H₁ 推到三个对上）
    tri_img = []
    pair_B = {}
    for p in pairs:
        _, _, _, B1, ei = homology(inter(p))
        pair_B[p] = reduce_basis([to_X(v, ei) for v in B1.values()])
    pslot = {p: k for k, p in enumerate(pairs)}
    def pair_vec(p, z):
        return full_reduce(z, pair_B[p]) << (pslot[p] * nE)
    ker_vecs = []
    for t in ker:
        v = 0
        for i in range(len(gens)):
            if (t >> i) & 1:
                p, z = gens[i]
                v ^= pair_vec(p, z)
        ker_vecs.append(v)
    for tr in triples:
        b0, b1, Z1, B1, ei = homology(inter(tr))
        for z in Z1:
            zx = to_X(z, ei)
            tri_img.append(sum(pair_vec(p, zx) for p in itertools.combinations(tr, 2)) if False else
                           (lambda zz: __import__("functools").reduce(lambda a, b: a ^ b, [pair_vec(p, zz) for p in itertools.combinations(tr, 2)], 0))(zx))
    rk_ker = len(reduce_basis(ker_vecs))
    rk_both = len(reduce_basis(ker_vecs + tri_img))
    rk_tri = len(reduce_basis(tri_img))
    e11 = rk_ker - (rk_ker + rk_tri - rk_both)
    # E²_{2,0}：Čech 复形 ⊕_{三元} H₀ → ⊕_{对} H₀ → ⊕_b H₀ 在中间以上一格（k=3 时即 ker(⊕_{三元}H₀→⊕_{对}H₀)）
    e20 = 0
    if triples:
        comp_rows = []
        def comps(cx):
            V, E, F = cx
            par = {v: v for v in V}
            def find(x):
                while par[x] != x:
                    par[x] = par[par[x]]
                    x = par[x]
                return x
            for e in E:
                a, b = [frozenset([x]) for x in e]
                par[find(a)] = find(b)
            groups = {}
            for v in V:
                groups.setdefault(find(v), set()).add(v)
            return list(groups.values())
        pc = {p: comps(inter(p)) for p in pairs}
        pidx, k = {}, 0
        for p in pairs:
            for ci, _ in enumerate(pc[p]):
                pidx[(p, ci)] = k
                k += 1
        for tr in triples:
            for comp in comps(inter(tr)):
                v0 = next(iter(comp))
                row = 0
                for p in itertools.combinations(tr, 2):
                    ci = next(i for i, cc in enumerate(pc[p]) if v0 in cc)
                    row ^= 1 << pidx[(p, ci)]
                comp_rows.append(row)
        e20 = len(comp_rows) - len(reduce_basis(comp_rows))
    return e11, e20


log("== 交集的 Betti 数（b₀, b₁）==")
for w in (1, 2, 3):
    c = Counter()
    for a, b in itertools.combinations(range(8), 2):
        if wt(a ^ b) == w:
            b0, b1, *_ = homology(inter((a, b)))
            V, E, F = inter((a, b))
            c[(len(V), len(E), len(F), b0, b1)] += 1
    log(f"  两两交 wt {w}: (V,E,F,b₀,b₁) 分布 {dict(c)}")
c = Counter()
for S in itertools.combinations(range(8), 3):
    V, E, F = inter(S)
    b0, b1, *_ = homology(inter(S))
    par = tuple(sorted(Counter(wt(b) % 2 for b in S).values()))
    c[(par, len(V), len(E), len(F), b0, b1)] += 1
log(f"  三重交: (宇称, V,E,F,b₀,b₁) 分布 {dict(c)}")

log("\n== E² 项与 MV 核对 ==")
res = Counter()
bad = 0
for k in (2, 3):
    for S in itertools.combinations(range(8), k):
        e11, e20 = e2_terms(S)
        X = closure(set().union(*(FACES_OF[b] for b in S)))
        F = sorted(X[2], key=sorted)
        _, K = g["cycles"]({f for f in F})
        h2 = K.shape[0]
        par = tuple(sorted(Counter(wt(b) % 2 for b in S).values()))
        ok = h2 == k + e11 + e20
        bad += not ok
        res[(k, par, h2 - k, e11, e20, ok)] += 1
for key, v in sorted(res.items()):
    log(f"  k={key[0]} 宇称{key[1]}: 新内容 {key[2]} · E²₁₁ {key[3]} · E²₂₀ {key[4]} · MV 和对上 {key[5]} ×{v}")
s1 = all(key[3] == 3 and key[4] == 0 for key in res if key[0] == 3 and len(key[1]) == 1)
s2 = all(key[3] == 0 for key in res if key[0] == 2)
s3 = all(key[3] == 0 and key[4] == 0 for key in res if key[0] == 3 and len(key[1]) == 2)
log(f"\nS1 同宇称三元组新内容全来自 E²₁₁（=3），E²₂₀=0 : {'PASS' if s1 else 'FAIL'}")
log(f"S2 k=2 时 E²₁₁=0 : {'PASS' if s2 else 'FAIL'}")
log(f"S3 混宇称三元组两项皆 0 : {'PASS' if s3 else 'FAIL'}")
log(f"证伪臂 MV 和不等的子集数 : {bad}")
io.open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")
