"""W³ → W² 回读圈：原点只缝合「偶数次翻转」的卦限邻居 ⟹ k＝2 ⟹ W² 顶点读出 3α＝2π（Fano j＝3）⟹ c＝−1/3？

问句来源：v642 W² 决定书 D1（−1/3 的强制来源）。自检圈：
  A（W³ 原点的缝合规则）⟹ W³ 必须值（k, α, c）⟹ W² 读取（每顶点 j 面，jα＝2π？）⟹ B（与 Fano 的 j 对账）。
圈要成为检验，A 不得经过 θ＝arccos(−1/3)（W³ ⟦锚:顶点缝合deck⟧ 现行写法是继承 θ）。
本脚本的 A 只用 𝔽₂³ 的汉明距离 d（两卦限符号差几位 ＝ 隔几次 S⁰ 翻转），不用任何角度输入。

预注册（精确算术，sympy；先写 FAIL 格再跑）：
  [1] 汉明-d 图（d＝1,2,3）的连通分支数 k 依次为 1, 2, 4；每支为 K_{8/k}-型面邻接（d＝1 为立方图 Q₃）
  [2] 每支当作闭三角剖分球面：F＝8/k，E＝3F/2，V＝2+F/2，每顶点角数 n＝3F/V 依次 4, 3, 2；
      α＝2π/n；总面积 8(3α−π)＝4πk 逐 d 成立；c＝cos α/(1−cos α) 依次 0, −1/3, −1/2
  [3] 显式几何（独立实现，不经 Euler 计数）：
      k＝1：卦限 s 的三角形顶点 {s₁e₁, s₂e₂, s₃e₃} · k＝2：顶点为 s 的三个汉明-1 邻居方向（/√3）
      ⟹ 面邻接 ⟺ 汉明距离 1／2；分支数 1／2；每顶点角和 2π；内角 π/2／2π/3；边余弦 0／−1/3
  [4] 关联计数：PG(2,2) 线上点数 ＝ 过点线数 ＝ 3；PG(3,2) 线上点数 3 ≠ 过点线数 7（自对偶计数是 2D 的事）
  [5] 回读圈闭合：在 d∈{1,2,3} 上搜 n(d) ＝ j_Fano，解恰一个且为 d＝2（偶）⟹ c＝−1/3
  证伪臂（预期「不闭合」，若闭合则报 FAIL）：
  [F1] j 换成 PG(3,2) 的过点线数 7 ⟹ d∈{1,2,3} 无一闭合
  [F2] 缝合规则换成「只缝奇数次翻转」（d∈{1,3}）⟹ 与 j_Fano＝3 无一闭合
  [F3] k＝1 的显式链接上取 j_Fano＝3 读 W² 顶点 ⟹ 3α ≠ 2π（δ＝π/2）
辖域：𝔽₂³ 的 8 个卦限、等边球面三角形、每层为闭球面；K（W²）非流形，「W² 顶点读出」是 W³ 对 W² 的回读读法（〔条件〕）。
"""
import itertools
import sympy as sp

PI = sp.pi
OCT = list(itertools.product((0, 1), repeat=3))          # 𝔽₂³ 比特 ↔ 卦限符号（0→+，1→−）
SIGN = {b: sp.Matrix([1 - 2 * x for x in b]) for b in OCT}
ham = lambda a, b: sum(x != y for x, y in zip(a, b))
fails = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        fails.append(name)


def components(nodes, adj):
    seen, comps = set(), []
    for v in nodes:
        if v in seen:
            continue
        stack, comp = [v], []
        seen.add(v)
        while stack:
            u = stack.pop()
            comp.append(u)
            for w in nodes:
                if w not in seen and adj(u, w):
                    seen.add(w)
                    stack.append(w)
        comps.append(sorted(comp))
    return comps


# ── [1][2] 组合路：汉明-d 缝合规则 ⟹ k, n, α, c ──
print("== [1][2] 汉明-d 缝合（只用 𝔽₂³，不用角度）==")
table = {}
for d in (1, 2, 3):
    comps = components(OCT, lambda a, b, d=d: ham(a, b) == d)
    k = len(comps)
    sizes = {len(c) for c in comps}
    F = sp.Rational(8, k)
    E = 3 * F / 2
    V = 2 + F / 2
    n = 3 * F / V
    alpha = 2 * PI / n
    area_ok = sp.simplify(8 * (3 * alpha - PI) - 4 * PI * k) == 0
    ca = sp.cos(alpha)
    c = sp.nsimplify(sp.simplify(ca / (1 - ca)))
    complete = all(ham(a, b) == d for comp in comps for a, b in itertools.combinations(comp, 2))
    table[d] = dict(k=k, F=F, V=V, n=n, alpha=alpha, c=c)
    print(f"d={d}: k={k} 支（每支 {sizes} 面，支内两两相邻={complete}） F={F} V={V} n={n} α={alpha} c={c} GB面积={area_ok}")
check("[1] k 依次 1,2,4", [table[d]["k"] for d in (1, 2, 3)] == [1, 2, 4])
check("[1] d=1 为立方图 Q₃（3-正则连通）",
      all(sum(ham(a, b) == 1 for b in OCT) == 3 for a in OCT) and table[1]["k"] == 1)
check("[2] n 依次 4,3,2", [table[d]["n"] for d in (1, 2, 3)] == [4, 3, 2])
check("[2] c 依次 0,−1/3,−1/2", [table[d]["c"] for d in (1, 2, 3)] == [0, sp.Rational(-1, 3), sp.Rational(-1, 2)])

# ── [3] 显式几何路（独立实现）──
print("\n== [3] 显式几何 ==")


def unit(v):
    return v / sp.sqrt(v.dot(v))


def sph_angle(A, B, C):  # 单位向量，A 处内角
    ab, ac, bc = A.dot(B), A.dot(C), B.dot(C)
    return sp.acos(sp.simplify((bc - ab * ac) / (sp.sqrt(1 - ab ** 2) * sp.sqrt(1 - ac ** 2))))


def tri_k1(s):
    e = sp.eye(3)
    return [tuple(SIGN[s][i] * e[:, i]) for i in range(3)]


def tri_k2(s):
    out = []
    for i in range(3):
        t = list(s)
        t[i] ^= 1
        out.append(tuple(unit(SIGN[tuple(t)])))
    return out


for label, tri, d_exp, k_exp, a_exp, edge_exp in (("k=1", tri_k1, 1, 1, PI / 2, 0),
                                                   ("k=2", tri_k2, 2, 2, 2 * PI / 3, sp.Rational(-1, 3))):
    T = {s: tri(s) for s in OCT}
    adj = lambda a, b: a != b and len(set(T[a]) & set(T[b])) == 2
    adj_ok = all(adj(a, b) == (ham(a, b) == d_exp) for a, b in itertools.combinations(OCT, 2))
    comps = components(OCT, adj)
    verts = sorted({v for s in OCT for v in T[s]}, key=str)
    sums, angles = [], set()
    for v in verts:
        tot = 0
        for s in OCT:
            if v in T[s]:
                A = sp.Matrix(v)
                B, C = [sp.Matrix(w) for w in T[s] if w != v]
                ang = sph_angle(A, B, C)
                angles.add(sp.simplify(ang))
                tot += ang
        sums.append(sp.simplify(tot - 2 * PI) == 0)
    edges = {sp.simplify(sp.Matrix(a).dot(sp.Matrix(b))) for s in OCT for a, b in itertools.combinations(T[s], 2)}
    print(f"{label}: 邻接⟺汉明{d_exp}={adj_ok} 分支={len(comps)} 顶点={len(verts)} 内角={angles} 边余弦={edges} 每顶点角和2π={all(sums)}")
    check(f"[3] {label} 面邻接 ⟺ 汉明距离 {d_exp}", adj_ok)
    check(f"[3] {label} 分支数 {k_exp}", len(comps) == k_exp)
    check(f"[3] {label} 内角 {a_exp}", angles == {a_exp})
    check(f"[3] {label} 边余弦 {edge_exp}", edges == {edge_exp})
    check(f"[3] {label} 每顶点角和 2π", all(sums))
    check(f"[3] {label} 每支顶点数与组合路 V 一致", len(verts) // len(comps) == table[d_exp]["V"])

# ── [4] 关联计数 ──
print("\n== [4] 射影关联计数 ==")


def subspaces(n, dim):
    vecs = [v for v in itertools.product((0, 1), repeat=n)]
    add = lambda a, b: tuple((x + y) % 2 for x, y in zip(a, b))
    out = set()
    for basis in itertools.combinations([v for v in vecs if any(v)], dim):
        span = {tuple([0] * n)}
        for b in basis:
            span |= {add(x, b) for x in span}
        if len(span) == 2 ** dim:
            out.add(frozenset(span))
    return out


for n_amb, name in ((3, "PG(2,2)"), (4, "PG(3,2)")):
    pts = subspaces(n_amb, 1)
    lines = subspaces(n_amb, 2)
    ppl = {len([p for p in pts if p <= L]) for L in lines}
    lpp = {len([L for L in lines if p <= L]) for p in pts}
    print(f"{name}: 点 {len(pts)} 线 {len(lines)} 线上点数 {ppl} 过点线数 {lpp}")
    if name == "PG(2,2)":
        j_fano = lpp.pop() if len(lpp) == 1 else None
        check("[4] PG(2,2) 线上点数 ＝ 过点线数 ＝ 3", ppl == {3} and j_fano == 3)
    else:
        j_pg3 = lpp.pop() if len(lpp) == 1 else None
        check("[4] PG(3,2) 线上点数 3 ≠ 过点线数 7", ppl == {3} and j_pg3 == 7)

# ── [5] 回读圈闭合（搜索）──
print("\n== [5] 回读圈：n(d) ＝ j 的 d ==")


def closures(j, ds=(1, 2, 3)):
    return [d for d in ds if table[d]["n"] == j]


for d in (1, 2, 3):
    delta = sp.simplify(2 * PI - j_fano * table[d]["alpha"])
    print(f"d={d}（{'偶' if d % 2 == 0 else '奇'}翻转）: W² 顶点读出 j·α = {sp.simplify(j_fano * table[d]['alpha'])} · δ = {delta}")
sol = closures(j_fano)
print(f"j_Fano={j_fano} 闭合解 d ∈ {sol}")
check("[5] 闭合解恰一个且为 d=2", sol == [2])
check("[5] 闭合处 c = −1/3", table[2]["c"] == sp.Rational(-1, 3))

# ── 证伪臂：预期不闭合 ──
print("\n== 证伪臂（预期不闭合）==")
f1 = closures(j_pg3)
print(f"[F1] j = PG(3,2) 过点线数 {j_pg3} ⟹ 闭合解 {f1}")
check("[F1] PG(3,2) 的 j 无一闭合", f1 == [])
f2 = closures(j_fano, ds=(1, 3))
print(f"[F2] 只缝奇数次翻转 d∈{{1,3}} ⟹ 闭合解 {f2}")
check("[F2] 奇翻转规则与 j_Fano 无一闭合", f2 == [])
d3 = sp.simplify(2 * PI - j_fano * PI / 2)
print(f"[F3] k=1 显式链接（α=π/2）读 W² 顶点：3α = {sp.simplify(3 * PI / 2)} · δ = {d3}")
check("[F3] k=1 读 W² 顶点不闭合（δ≠0）", d3 != 0)

# ── [6] 对照结构（只做对照，a比b，b比c）──
# 预注册：k＝2 中 ① 缝合对 (a,c) 的公共边两端恰为中介 b（ham(a,b)＝ham(b,c)＝1）的方向，恰 2 个
#        ② 每个卦限在一层作面、在另一层作顶点；x↦x⊕111（−I）交换两层
#        ③ 顶点 b 周围的面恰为 {s : ham(s,b)＝1}（相对读数）；k＝1 顶点 ±eᵢ 不是卦限方向，周围的面为 {s : sᵢ 固定}（绝对读数）
print("\n== [6] 对照结构 ==")
T2 = {s: tri_k2(s) for s in OCT}
T1 = {s: tri_k1(s) for s in OCT}
dirv = {b: tuple(unit(SIGN[b])) for b in OCT}
glued = [(a, c) for a, c in itertools.combinations(OCT, 2) if len(set(T2[a]) & set(T2[c])) == 2]
mids_ok = all(set(T2[a]) & set(T2[c]) == {dirv[b] for b in OCT if ham(a, b) == 1 and ham(b, c) == 1}
              and sum(ham(a, b) == 1 and ham(b, c) == 1 for b in OCT) == 2 for a, c in glued)
print(f"k=2 缝合对 {len(glued)} 个；公共边两端 ＝ 两个中介 b：{mids_ok}")
check("[6①] k=2 缝合边两端恰为 a→b→c 的两个中介 b", mids_ok and len(glued) == 12)
par = lambda s: sum(s) % 2
sheet_faces = {p: {s for s in OCT if par(s) == p} for p in (0, 1)}
sheet_verts = {p: {v for s in sheet_faces[p] for v in T2[s]} for p in (0, 1)}
roles_ok = all(sheet_verts[p] == {dirv[b] for b in sheet_faces[1 - p]} for p in (0, 1))
flip = lambda s: tuple(x ^ 1 for x in s)
deck_ok = all({flip(s) for s in sheet_faces[p]} == sheet_faces[1 - p] for p in (0, 1))
print(f"每层顶点 ＝ 另一层的面（角色互换）：{roles_ok} · −I 交换两层：{deck_ok}")
check("[6②] 每个卦限一层作面、另一层作顶点", roles_ok)
check("[6②] x↦x⊕111 交换两层", deck_ok)
rel_ok = all({s for s in OCT if dirv[b] in T2[s]} == {s for s in OCT if ham(s, b) == 1} for b in OCT)
axis_verts = {v for s in OCT for v in T1[s]}
abs_ok = (not (axis_verts & set(dirv.values()))) and all(
    {s for s in OCT if v in T1[s]} == {s for s in OCT if SIGN[s][i] == sp.Matrix(v)[i]}
    for v in axis_verts for i in range(3) if sp.Matrix(v)[i] != 0)
print(f"k=2 顶点 b 周围 ＝ {{s: ham(s,b)=1}}：{rel_ok} · k=1 顶点为轴向、周围 ＝ {{s: sᵢ 固定}}：{abs_ok}")
check("[6③] k=2 顶点是相对读数（与 b 差一位的卦限）", rel_ok)
check("[6③] k=1 顶点是绝对读数（某一坐标取定号）", abs_ok)

print("\n" + ("全部通过" if not fails else f"FAIL {len(fails)} 项：{fails}"))
