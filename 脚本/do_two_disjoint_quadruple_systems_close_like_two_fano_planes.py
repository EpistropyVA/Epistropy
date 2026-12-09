"""
对象：8 个带标号点 {0..7} 上的 Steiner 四元系 SQS(8)（14 个 4 点集，每个 3 点集恰在一个块里）。
辖域：全量枚举（精确覆盖回溯），整数精确；只在 n=8；不推广到别的 n。
预注册（算前写下）：
 P1 SQS(8) 共 30 个（=8!/1344），S8 传递。
 P2 每个与恰 k 个无公共块，k 对 30 个全同；两两无公共块最大族 = 2（文献印象，未核；以穷举为准）。
 P3 两个无公共块的 SQS 之并（28 个四面体）：每个三角形恰在 2 个四面体里；每顶点 link = 7 顶点环面（8/8）。
 P4 并作为 3 维伪流形：F2 上闭；Z 上是否可定向（不预设）；f-向量、chi、F2 与 Z 同调（含挠）。
 P5 无公共块无序对总数；S8 下轨道数；标准 SQS（14 个 flat）的 k 个伙伴在其稳定子（AGL(3,2)，阶 1344）下的轨道与稳定子阶。
 P6 含标准 SQS 的一对：顶点 b 处 link 是否等于顶点 0 处 link 平移 b（x->x^b）（不预设）。
 D1（证伪格，预期不成立）：存在 3 个两两无公共块的 SQS(8)。
 另格：56 个非 flat 4 点集能否划分成若干 SQS(8)。
 Q7（续问）：见下方 Q7 段注释，预注册 T1 双射、T3 16 R = 16 W_λ（把握不大）。
读数写入同目录 _results.txt（每项：预期 · 读数 · PASS/FAIL；无预期的格标 report）。
"""
import itertools, sys, os
from math import factorial
from fractions import Fraction

N = 8
quads = list(itertools.combinations(range(N), 4))
triples = list(itertools.combinations(range(N), 3))
tidx = {t: i for i, t in enumerate(triples)}
qtrip = [[tidx[t] for t in itertools.combinations(q, 3)] for q in quads]

def exact_cover(allowed):
    """allowed: list of quad indices. 返回所有 SQS（块下标的排序元组）。"""
    by_t = [[] for _ in triples]
    for qi in allowed:
        for t in qtrip[qi]:
            by_t[t].append(qi)
    res = []
    covered = [False] * len(triples)
    chosen = []
    def rec():
        # 选候选最少的未覆盖三元组
        best, bl = None, None
        for t in range(len(triples)):
            if not covered[t]:
                c = [q for q in by_t[t] if all(not covered[x] for x in qtrip[q])]
                if best is None or len(c) < len(bl):
                    best, bl = t, c
                    if not c: return
        if best is None:
            res.append(tuple(sorted(chosen))); return
        for q in bl:
            for x in qtrip[q]: covered[x] = True
            chosen.append(q)
            rec()
            chosen.pop()
            for x in qtrip[q]: covered[x] = False
    rec()
    return res

qid = {q: i for i, q in enumerate(quads)}
sqs = exact_cover(list(range(len(quads))))
sqs.sort()
sets = [frozenset(s) for s in sqs]
n = len(sqs)
std_blocks = frozenset(qid[q] for q in quads if (q[0] ^ q[1] ^ q[2] ^ q[3]) == 0)
std = sets.index(std_blocks)

out = []
def rep(name, expect, got, ok):
    out.append(f"{name} · 预期 {expect} · 读数 {got} · {ok}")

def pf(b): return "PASS" if b else "FAIL"

# ---- 群作用（S8 由生成元）
def act_quad(p, qi):
    return qid[tuple(sorted(p[x] for x in quads[qi]))]
def act_sqs(p, i):
    return sets.index(frozenset(act_quad(p, q) for q in sets[i]))
gens = [tuple([1, 0] + list(range(2, 8))), tuple(list(range(1, 8)) + [0])]
class UF:
    def __init__(s, m): s.p = list(range(m))
    def f(s, x):
        while s.p[x] != x:
            s.p[x] = s.p[s.p[x]]; x = s.p[x]
        return x
    def u(s, a, b): s.p[s.f(a)] = s.f(b)
uf = UF(n)
gact = [[act_sqs(g, i) for i in range(n)] for g in gens]
for ga in gact:
    for i in range(n): uf.u(i, ga[i])
norb = len({uf.f(i) for i in range(n)})
rep("P1 个数", f"30 (=8!/1344={factorial(8)//1344})", f"{n}", pf(n == 30 == factorial(8)//1344))
rep("P1 S8 传递", "1 轨道", f"{norb} 轨道", pf(norb == 1))

# ---- P2
disj = [[i != j and not (sets[i] & sets[j]) for j in range(n)] for i in range(n)]
ks = [sum(disj[i]) for i in range(n)]
kset = sorted(set(ks))
rep("P2 k 各点同", "k 全同", f"k 取值 {kset}", pf(len(kset) == 1))
k = ks[std]
# 最大两两无公共块族（团）
best = 1; cliques3 = 0
def clique(cur, cand):
    global best, cliques3
    best = max(best, len(cur))
    if len(cur) == 3: cliques3 += 1
    for idx, v in enumerate(cand):
        clique(cur + [v], [w for w in cand[idx+1:] if disj[v][w]])
clique([], list(range(n)))
rep("P2 最大族", "2（文献印象未核）", f"{best}", pf(best == 2))
rep("D1 存在 3 个两两无公共块", "不成立", f"3-团数 {cliques3} => {'成立' if cliques3 else '不成立'}", pf(cliques3 == 0))

# ---- P5
npairs = sum(ks) // 2
pairs = [(i, j) for i in range(n) for j in range(i+1, n) if disj[i][j]]
pid = {p: x for x, p in enumerate(pairs)}
uf2 = UF(len(pairs))
for ga in gact:
    for (i, j) in pairs:
        a, b = ga[i], ga[j]
        uf2.u(pid[(i, j)], pid[(min(a, b), max(a, b))])
porb = {}
for p in pairs: porb.setdefault(uf2.f(pid[p]), []).append(p)
rep("P5 无公共块无序对总数", f"{n}*{k}/2", f"{npairs}", pf(npairs == n*k//2))
rep("P5 S8 下对的轨道数", "report", f"{len(porb)}，大小 {sorted(len(v) for v in porb.values())}", "report")

# 标准 SQS 的稳定子：S8 全部 40320 置换里保持 std 的（阶应为 1344）
stab = []
for p in itertools.permutations(range(N)):
    if all(qid[tuple(sorted(p[x] for x in quads[q]))] in std_blocks for q in std_blocks):
        stab.append(p)
partners = [j for j in range(n) if disj[std][j]]
rep("P5 稳定子阶", "1344", f"{len(stab)}", pf(len(stab) == 1344))
orbs = []
seen = set()
for j in partners:
    if j in seen: continue
    o = {act_sqs(p, j) for p in stab}
    seen |= o; orbs.append(sorted(o))
rep("P5 标准 SQS 的 k 个伙伴在 AGL(3,2) 下", "report",
    f"k={k}，轨道 {len(orbs)}，大小 {[len(o) for o in orbs]}，伙伴稳定子阶 {[len(stab)//len(o) for o in orbs]}", "report")

# ---- 并、link、同调
def union_tets(i, j): return sorted(sets[i] | sets[j])
def tri_count(tets):
    c = {}
    for q in tets:
        for t in itertools.combinations(quads[q], 3): c[t] = c.get(t, 0) + 1
    return c
def link(tets, v):
    return sorted(tuple(x for x in quads[q] if x != v) for q in tets if v in quads[q])
def is_torus7(tri):
    verts = {x for t in tri for x in t}
    edges = {}
    for t in tri:
        for e in itertools.combinations(t, 2): edges[e] = edges.get(e, 0) + 1
    if len(verts) != 7 or any(c != 2 for c in edges.values()): return False
    if len(verts) - len(edges) + len(tri) != 0: return False
    for v in verts:  # 顶点 link 为单圈
        es = [tuple(x for x in t if x != v) for t in tri if v in t]
        adj = {}
        for a, b in es:
            adj.setdefault(a, []).append(b); adj.setdefault(b, []).append(a)
        if any(len(x) != 2 for x in adj.values()): return False
        s = next(iter(adj)); prev, cur, cnt = None, s, 0
        while True:
            nx = [y for y in adj[cur] if y != prev]
            nxt = nx[0] if prev is not None or True else None
            prev, cur = cur, nxt; cnt += 1
            if cur == s: break
        if cnt != len(adj): return False
    # 可定向
    return orientable_surface(tri)
def orientable_surface(tri):
    tri = [tuple(t) for t in tri]
    ori = {tri[0]: 1}; stack = [tri[0]]
    def induced(t, e):  # t 的定向在边 e 上诱导的方向 (a,b)
        a, b, c = t
        cyc = [(a, b), (b, c), (c, a)]
        for (x, y) in cyc:
            if {x, y} == set(e): return (x, y)
    emap = {}
    for t in tri:
        for e in itertools.combinations(t, 2): emap.setdefault(e, []).append(t)
    while stack:
        t = stack.pop()
        for e in itertools.combinations(t, 2):
            for u in emap[e]:
                if u == t: continue
                dt = induced(t, e) if ori[t] == 1 else induced(t, e)[::-1]
                du = induced(u, e)
                need = -1 if du == dt else 1  # 需相反方向
                # u 取 +1 时方向 du；取 -1 时反向。要与 dt 相反
                need = 1 if du[::-1] == dt else -1
                if u in ori:
                    if ori[u] != need: return False
                else:
                    ori[u] = need; stack.append(u)
    return len(ori) == len(tri)

res3 = []
for (i, j) in pairs:
    tets = union_tets(i, j)
    c = tri_count(tets)
    ok = len(tets) == 28 and len(c) == 56 and all(v == 2 for v in c.values())
    lk = all(is_torus7(link(tets, v)) for v in range(N))
    res3.append((ok, lk))
rep("P3 每三角形恰在 2 个四面体", f"{npairs}/{npairs} 对", f"{sum(a for a, _ in res3)}/{npairs} 对", pf(all(a for a, _ in res3)))
rep("P3 每顶点 link=7顶点环面", f"{npairs}/{npairs} 对 x 8 顶点", f"{sum(b for _, b in res3)}/{npairs} 对（每对 8/8）", pf(all(b for _, b in res3)))

# 同调
def build(tets):
    V = list(range(N))
    E = list(itertools.combinations(V, 2))
    T = list(itertools.combinations(V, 3))
    Q = [quads[q] for q in tets]
    ei = {e: i for i, e in enumerate(E)}; ti = {t: i for i, t in enumerate(T)}
    d1 = [[0]*len(E) for _ in V]
    for e, i in ei.items():
        d1[e[0]][i] -= 1; d1[e[1]][i] += 1
    d2 = [[0]*len(T) for _ in E]
    for t, i in ti.items():
        for s, f in enumerate(itertools.combinations(t, 2)):
            d2[ei[f]][i] += (-1)**s
    d3 = [[0]*len(Q) for _ in T]
    for i, q in enumerate(Q):
        for s, f in enumerate(itertools.combinations(q, 3)):
            d3[ti[f]][i] += (-1)**s
    return V, E, T, Q, d1, d2, d3
def rank_mod(M, p):
    M = [[x % p for x in r] for r in M]; r = 0
    rows, cols = len(M), len(M[0])
    for c in range(cols):
        piv = next((i for i in range(r, rows) if M[i][c] % p), None)
        if piv is None: continue
        M[r], M[piv] = M[piv], M[r]
        inv = pow(M[r][c], -1, p)
        M[r] = [x*inv % p for x in M[r]]
        for i in range(rows):
            if i != r and M[i][c]:
                f = M[i][c]; M[i] = [(a - f*b) % p for a, b in zip(M[i], M[r])]
        r += 1
    return r
def snf_diag(M):
    A = [r[:] for r in M]; rows, cols = len(A), len(A[0]); d = []; t = 0
    while t < min(rows, cols):
        nz = [(abs(A[i][j]), i, j) for i in range(t, rows) for j in range(t, cols) if A[i][j]]
        if not nz: break
        _, i, j = min(nz)
        A[t], A[i] = A[i], A[t]
        for r in A: r[t], r[j] = r[j], r[t]
        done = False
        while not done:
            done = True
            for i in range(t+1, rows):
                if A[i][t]:
                    q = A[i][t] // A[t][t]
                    A[i] = [a - q*b for a, b in zip(A[i], A[t])]
                    if A[i][t]:
                        A[t], A[i] = A[i], A[t]; done = False
            for j in range(t+1, cols):
                if A[t][j]:
                    q = A[t][j] // A[t][t]
                    for r in A: r[j] -= q*r[t]
                    if A[t][j]:
                        for r in A: r[t], r[j] = r[j], r[t]
                        done = False
            if done:  # 整除性
                for i in range(t+1, rows):
                    for j in range(t+1, cols):
                        if A[i][j] % A[t][t]:
                            A[t] = [a + b for a, b in zip(A[t], A[i])]; done = False; break
                    if not done: break
        d.append(abs(A[t][t])); t += 1
    return d
def homology(tets):
    V, E, T, Q, d1, d2, d3 = build(tets)
    for A, B in ((d1, d2), (d2, d3)):
        assert all(sum(A[i][k]*B[k][j] for k in range(len(B))) == 0 for i in range(len(A)) for j in range(len(B[0])))
    sizes = [len(V), len(E), len(T), len(Q)]
    ds = [d1, d2, d3]
    r2 = [rank_mod(d, 2) for d in ds]
    rq = [rank_mod(d, 1000003) for d in ds]
    h2 = [sizes[0]-r2[0], sizes[1]-r2[0]-r2[1], sizes[2]-r2[1]-r2[2], sizes[3]-r2[2]]
    hq = [sizes[0]-rq[0], sizes[1]-rq[0]-rq[1], sizes[2]-rq[1]-rq[2], sizes[3]-rq[2]]
    tors = [[x for x in snf_diag(d) if x > 1] for d in ds]  # H_{i} 的挠 来自 d_{i+1}
    return sizes, h2, hq, [tors[0], tors[1], tors[2]]
def orientable_pm1(tets):
    """28 个 ±1 使 Z 边界为零：沿三角形传播符号"""
    V, E, T, Q, d1, d2, d3 = build(tets)
    rowsT = {}
    for r in range(len(T)):
        rowsT[r] = [(c, d3[r][c]) for c in range(len(Q)) if d3[r][c]]
    s = {0: 1}; st = [0]
    while st:
        c = st.pop()
        for r, ents in rowsT.items():
            if any(cc == c for cc, _ in ents):
                (c1, a1), (c2, a2) = ents
                o, ao, mine = (c2, a2, a1) if c == c1 else (c1, a1, a2)
                want = -s[c]*mine//ao
                if o in s:
                    if s[o] != want: return False
                else: s[o] = want; st.append(o)
    return len(s) == len(Q)
homs = {}; ors = {}
for (i, j) in pairs:
    tets = union_tets(i, j)
    h = homology(tets)
    key = (tuple(h[0]), tuple(h[1]), tuple(h[2]), tuple(map(tuple, h[3])))
    homs[key] = homs.get(key, 0) + 1
    o = orientable_pm1(tets)
    ors[o] = ors.get(o, 0) + 1
h = next(iter(homs))
rep("P4 F2 上闭（每面在 2 个四面体里 => 边界模2为零）", "闭", "d3 mod 2 的每行和为偶，见 P3", pf(all(a for a, _ in res3)))
rep("P4 Z 上可定向（存在 ±1）", "不预设", f"可定向对数 {ors.get(True,0)}/{npairs}，不可定向 {ors.get(False,0)}", "report")
rep("P4 f-向量 / chi", "不预设", f"f={h[0]}，chi={h[0][0]-h[0][1]+h[0][2]-h[0][3]}", "report")
rep("P4 F2 Betti b0..b3", "不预设", f"{h[1]}（分类数 {len(homs)}）", "report")
rep("P4 Q Betti b0..b3", "不预设", f"{h[2]}", "report")
rep("P4 Z 挠（d1,d2,d3 的非单位不变因子）", "不预设", f"{[list(x) for x in h[3]]}（H0 挠=d1, H1 挠=d2, H2 挠=d3 的非单位因子）", "report")
rep("P4 同调是否对所有对一致", "一致", f"{len(homs)} 类：{list(homs.values())}", pf(len(homs) == 1))

# ---- P6
# 含标准 SQS 的一对 (std, partner)，b 处 link vs 顶点 0 处 link 平移 b
cnt = {}
iso_all = True
detail = []
for pj in partners:
    tets = union_tets(std, pj)
    L0 = set(link(tets, 0))
    good = 0
    for b in range(N):
        Lb = set(link(tets, b))
        tr = {tuple(sorted(x ^ b for x in t)) for t in L0}
        if tr == Lb: good += 1
    detail.append(good)
rep("P6 link 平移像的顶点数（每个伙伴，共 8 顶点）", "不预设", f"各伙伴 {detail}（8=全平移像）", "report")
# link at 0 的结构：Fano 并伙伴 STS
okF = 0
for pj in partners:
    tets = union_tets(std, pj)
    L0 = set(link(tets, 0))
    fano = {tuple(x for x in quads[q] if x != 0) for q in sets[std] if 0 in quads[q]}
    other = {tuple(x for x in quads[q] if x != 0) for q in sets[pj] if 0 in quads[q]}
    okF += (L0 == fano | other and len(fano) == 7 and len(other) == 7 and not (fano & other))
rep("P6 顶点 0 link = Fano ∪ 无公共块 STS(7)", f"{k}/{k}", f"{okF}/{k}", pf(okF == k))

# ---- 另格：56 个非 flat 4 点集能否划分成 SQS
nonflat = [i for i in range(len(quads)) if i not in std_blocks]
parts = exact_cover(nonflat)  # 对 56 个四面体覆盖 56*4/ ... 先找其中的 SQS
# exact_cover 覆盖全部 56 三元组；此处需要的是把 56 个 4 点集分成 4 个 SQS：对 SQS 列表做精确覆盖
cand = [s for s in range(n) if not (sets[s] & std_blocks)]
sol = []
def part(rem, cur):
    if not rem: sol.append(list(cur)); return
    m = min(rem)
    for s in cand:
        if m in sets[s] and sets[s] <= rem:
            cur.append(s); part(rem - sets[s], cur); cur.pop()
part(frozenset(nonflat), [])
rep("另格 56 个非 flat 4 点集可划分为 SQS", "否（D1 不成立蕴含）", f"划分数 {len(sol)}；与标准无公共块的 SQS 数 {len(cand)}={k}", pf(len(sol) == 0) if best <= 2 else "report")


# =====================================================================
# Q7  四元系的 8 个伙伴 与 八元数的 16 个定向
# 预注册(Q7)：T1 是双射；T3「16 个 R = 16 个 W_λ」预期成立，把握不大，落空照报形状。
# 约定：A = 7 条 Fano 线(非零点上 XOR 和为 0 的三元组)；λ = 每条线一个循环序(位 0 = 排序后 (a,b,c)，位 1 = (a,c,b))；
#   八元数乘法 e_i e_i=-1，e_i e_j=±e_{i^j}(按 λ 的循环序 i→j→k 取 +)；交错判据 = 基元素上结合子对(前两位)与(后两位)反对称；
#   W_λ = 含 0 的 flat 取有向四面体 0*(x→y→z)，不含 0 的取其平移(已验良定)；
#   T4 的「闭合」解释 = 存在 B 的定向 μ 使 2-链 A_λ + B_μ 无边界(link 环面可定向于 λ)。
# =====================================================================
def parity_sign(seq):
    inv = sum(1 for a in range(len(seq)) for b in range(a+1, len(seq)) if seq[a] > seq[b])
    return -1 if inv % 2 else 1
flat_list = sorted(std_blocks)
lines = [t for t in itertools.combinations(range(1, 8), 3) if t[0] ^ t[1] ^ t[2] == 0]
assert len(lines) == 7
# 7 点上的 STS 全集(点 1..7)，及与 A 无公共块者
pts7 = list(range(1, 8)); tri7 = list(itertools.combinations(pts7, 3))
pairs7 = list(itertools.combinations(pts7, 2))
sts7 = []
def rec7(cov, ch):
    if len(cov) == 21: sts7.append(frozenset(ch)); return
    p = min(x for x in pairs7 if x not in cov)
    for t in tri7:
        ps = list(itertools.combinations(t, 2))
        if p in ps and all(x not in cov for x in ps):
            rec7(cov | set(ps), ch + [t])
rec7(set(), [])
Aset = frozenset(lines)
Bs = [s for s in sts7 if not (s & Aset)]
rep("Q7 STS(7) 总数 / A 的无公共块伙伴", "30 / 8", f"{len(sts7)} / {len(Bs)}", pf(len(sts7) == 30 and len(Bs) == 8))

def tri_at0(j):
    return frozenset(tuple(x for x in quads[q] if x != 0) for q in sets[j] if 0 in quads[q])
# ---- T1
img = [tri_at0(j) for j in partners]
t1 = len(set(img)) == 8 and all(s in Bs for s in img)
rep("T1 i↦(W'_i 在 0 处的 STS) 是 8 伙伴→A 的 8 个 STS 伙伴 的双射", "是", f"像互异数 {len(set(img))}，落在 A 伙伴内 {sum(s in Bs for s in img)}/8", pf(t1))

# ---- T2
def perm_order(p):
    o, q = 1, p
    idp = tuple(range(N))
    while q != idp:
        q = tuple(p[x] for x in q); o += 1
    return o
t2 = []
for j in partners:
    G = [p for p in stab if act_sqs(p, j) == j]
    ntr = sum(1 for p in G if len({p[x] ^ x for x in range(N)}) == 1)  # 含恒等
    fix = [x for x in range(N) if all(p[x] == x for p in G)]
    spec = {}
    for p in G: spec[perm_order(p)] = spec.get(perm_order(p), 0) + 1
    orb0 = {p[0] for p in G}
    trans = len(orb0) == N
    t2.append((len(G), ntr, fix, dict(sorted(spec.items())), trans))
GLspec = {1: 1, 2: 21, 3: 56, 4: 42, 7: 48}
types = ["GL(3,2)" if s == GLspec else ("AΓL(1,8)型" if tr == 8 else "其他") for (_, tr, _, s, _) in t2]
rep("T2 稳定子阶", "168", f"{[g[0] for g in t2]}", pf(all(g[0] == 168 for g in t2)))
rep("T2 含平移数(含恒等)", "report", f"{[g[1] for g in t2]}", "report")
rep("T2 不动点", "report", f"{[g[2] for g in t2]}；i↦不动点 {'双射' if len({tuple(g[2]) for g in t2})==8 and all(len(g[2])==1 for g in t2) else '非双射/无'}", "report")
rep("T2 型 / 阶谱 / 8点传递", "report", f"{set(types)}；阶谱 {t2[0][3]}；传递 {[g[4] for g in t2]}", "report")

# ---- 八元数 W_λ
def lam_bits_all():
    return itertools.product((0, 1), repeat=7)
def cyc_of(lam, line):
    b = lam[line]
    return line if b == 0 else (line[0], line[2], line[1])
def alt_ok(lam):
    def mul(i, j):
        if i == 0: return (1, j)
        if j == 0: return (1, i)
        if i == j: return (-1, 0)
        k = i ^ j
        c = cyc_of(lam, tuple(sorted((i, j, k))))
        rots = [c, (c[1], c[2], c[0]), (c[2], c[0], c[1])]
        return (1, k) if (i, j, k) in rots else (-1, k)
    def pv(u, v):  # 向量(dict)乘
        r = {}
        for a, ca in u.items():
            for b, cb in v.items():
                s, k = mul(a, b); r[k] = r.get(k, 0) + s*ca*cb
        return {k: c for k, c in r.items() if c}
    def assoc(i, j, k):
        l = pv(pv({i: 1}, {j: 1}), {k: 1}); r = pv({i: 1}, pv({j: 1}, {k: 1}))
        d = dict(l)
        for kk, c in r.items(): d[kk] = d.get(kk, 0) - c
        return {kk: c for kk, c in d.items() if c}
    def add(u, v):
        d = dict(u)
        for kk, c in v.items(): d[kk] = d.get(kk, 0) + c
        return {kk: c for kk, c in d.items() if c}
    for i in range(8):
        for j in range(8):
            for k in range(8):
                a = assoc(i, j, k)
                if add(a, assoc(j, i, k)) or add(a, assoc(i, k, j)): return False
    return True
def W_chain(lam):
    ch = {}
    for F in flat_list:
        fl = quads[F]; vals = set()
        for a in fl:
            F0 = tuple(sorted(v ^ a for v in fl))   # 含 0
            x, y, z = cyc_of(lam, F0[1:])
            seq = tuple(v ^ a for v in (0, x, y, z))
            vals.add(parity_sign(seq) * parity_sign(tuple(sorted(seq))) * 1)
            # 序列 seq 相对排序元组的符号 = parity(seq)（排序元组 parity=+1）
        assert len(vals) == 1, "平移定向不良定"
        ch[F] = vals.pop()
    return tuple(ch[F] for F in flat_list)
alts = []
for bits in lam_bits_all():
    lam = dict(zip(lines, bits))
    if alt_ok(lam): alts.append(lam)
rep("Q7 交错 λ 个数(128 个定向中)", "16", f"{len(alts)}", pf(len(alts) == 16))
Wset = {W_chain(l) for l in alts}
Wneg_ok = all(tuple(-c for c in w) in Wset for w in Wset)
rep("Q7 16 个 W_λ 互异 / 对 ± 封闭", "16 / 是", f"{len(Wset)} / {Wneg_ok}", pf(len(Wset) == 16 and Wneg_ok))

# ---- T3 : 定向解
def orient_solution(tets):
    V, E, T, Q, d1, d2, d3 = build(tets)
    rowsT = [[(c, d3[r][c]) for c in range(len(Q)) if d3[r][c]] for r in range(len(T))]
    s = {0: 1}; st = [0]
    while st:
        c = st.pop()
        for ents in rowsT:
            if any(cc == c for cc, _ in ents):
                (c1, a1), (c2, a2) = ents
                o, ao, mine = (c2, a2, a1) if c == c1 else (c1, a1, a2)
                want = -s[c]*mine//ao
                if o in s:
                    assert s[o] == want
                else: s[o] = want; st.append(o)
    assert len(s) == len(Q)
    assert all(sum(d3[r][c]*s[c] for c in range(len(Q))) == 0 for r in range(len(T)))
    return [s[c] for c in range(len(Q))], Q
def push(chain, p):
    """chain: {sorted tet: coeff}；p 置换；返回像链"""
    out_ = {}
    for t, c in chain.items():
        im = tuple(p[x] for x in t)
        k = tuple(sorted(im)); out_[k] = out_.get(k, 0) + c*parity_sign(im)
    return out_
Rs = []; Rinfo = []
for i, j in enumerate(partners):
    tets = union_tets(std, j)
    s, Q = orient_solution(tets)
    R = {Q[c]: s[c] for c in range(len(Q)) if tets[c] in std_blocks}
    assert len(R) == 14
    inv_strict = all(push(R, tuple(x ^ b for x in range(N))) == R for b in range(N))
    inv_pm = all(push(R, tuple(x ^ b for x in range(N))) in (R, {t: -c for t, c in R.items()}) for b in range(N))
    for sg in (1, -1):
        vec = tuple(sg * R[quads[F]] for F in flat_list)
        Rs.append((i, sg, vec))
    Rinfo.append((inv_strict, inv_pm))
rep("T3 R_i 平移不变(严格 / 至多差号)", "report", f"严格 {sum(a for a,_ in Rinfo)}/8，至多差号 {sum(b for _,b in Rinfo)}/8", "report")
Rvecs = {v for _, _, v in Rs}
neq = len(Rvecs & Wset)
rep("T3 16 个 R = 16 个 W_λ（集合相等）", "是(把握不大)", f"R 互异 {len(Rvecs)}，交集 {neq}/16，R=W_λ 集合相等 {Rvecs == Wset}", pf(Rvecs == Wset))
def lam_of_R(vec):
    d = dict(zip(flat_list, vec)); lam = {}
    for ln in lines:
        F = qid[(0,) + ln]
        lam[ln] = 0 if d[F] == 1 else 1
    return lam
lamR = [lam_of_R(v) for _, _, v in Rs]
altR = [alt_ok(l) for l in lamR]
rep("T3 R 在含 0 的 7 个 flat 上的线定向交错", "report", f"交错 {sum(altR)}/16", "report")
if neq < 16:
    rep("T3 落空形状", "report",
        f"R 的线定向λ_R 互异数 {len({tuple(sorted(l.items())) for l in lamR})}；λ_R 交错者 {sum(altR)}；其 W_λR 与 R 相等数 {sum(W_chain(l)==v for l,(_,_,v) in zip(lamR,Rs))}", "report")

agr = []
for l, (_, _, v) in zip(lamR, Rs):
    w = W_chain(l)
    agr.append(sum(1 for F, a, b in zip(flat_list, v, w) if 0 not in quads[F] and a == b))
rep("T3 落空形状(续)：不含 0 的 7 个 flat 上 R 与 W_λR 同号数", "report", f"分布 {sorted(set(agr))}（7=全同；含 0 的 7 个按构造全同）", "report")
# ---- T4
def edge_chain_A(lam):
    ch = {}
    for ln in lines:
        c = cyc_of(lam, ln)
        for u, v in ((c[0], c[1]), (c[1], c[2]), (c[2], c[0])):
            ch[tuple(sorted((u, v)))] = (1 if u < v else -1)
    return ch
def closing_Bs(lam):
    a = edge_chain_A(lam); res = []
    for bi, B in enumerate(Bs):
        ok = True
        for t in B:
            vals = set()
            for u, v in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                be = 1 if u < v else -1
                vals.add(-a[tuple(sorted((u, v)))] * be)
            if len(vals) != 1: ok = False; break
        if ok: res.append(bi)
    return res
cb = [len(closing_Bs(l)) for l in alts]
rep("T4 每个交错 λ 的闭合 B 个数", "report", f"分布 {sorted(set(cb))}", "report")
same = 0; app = 0
for (i, sg, vec), l in zip(Rs, lamR):
    if vec in Wset:
        app += 1
        c = closing_Bs(l)
        if c == [Bs.index(img[i])]: same += 1
rep("T4 i↦λ↦B(λ) 与 T1 同一", "同/不同/不适用", f"适用 {app}/16，其中与 T1 一致 {same}", "同" if app == 16 and same == 16 else ("不适用" if app == 0 else "report"))


# =====================================================================
# Q8  两个无公共块的四元系怎么贴在一起
# 预注册(Q8)：U1 每对 W'_i,W'_j 恰共 2 块、每个非 flat 恰在 2 个伙伴里(与 STS 的 8 个伙伴两两恰共 1 块同型，高一级)；
#   U2 点稳定子阶 21、2-传递；判据：2-传递 且 点稳定子阶 21 且非交换(阶谱 1:1,3:14,7:6，即 7:3，阶 21 非交换群唯一) ⟹ 与 PSL(2,7) 在 P^1(F_7) 上的作用等同；
#   U3 含 0 的 7 块全是 {b}∪(T_i⊕b 的 B 色面)(b=0)；其余待报；U4 report。
# T_i = A ∪ B_i；B 色面 = B_i 的 7 个三角形；T_i⊕b = 各顶点 x→x^b。
# =====================================================================
nonflat_q = [q for q in range(len(quads)) if q not in std_blocks]
# ---- U1
from collections import Counter
cm = Counter(len(sets[a] & sets[b]) for ia, a in enumerate(partners) for b in partners[ia+1:])
rep("U1 伙伴两两公共块数分布", "全为 2", f"{dict(cm)}（共 28 对）", pf(set(cm) == {2}))
nfc = Counter(sum(q in sets[j] for j in partners) for q in nonflat_q)
rep("U1 每个非 flat(56 个)落在几个伙伴里", "全为 2", f"{dict(nfc)}", pf(set(nfc) == {2}))

# ---- U2
Gi = [p for p in stab if act_sqs(p, partners[0]) == partners[0]]
Gp = [p for p in Gi if p[0] == 0]
def specof(G):
    d = Counter(perm_order(p) for p in G); return dict(sorted(d.items()))
orb_rest = {p[1] for p in Gp}
# 2-传递：点稳定子在其余 7 点传递 + 群传递
trans = len({p[0] for p in Gi}) == 8
sp = specof(Gp)
crit = trans and len(orb_rest) == 7 and len(Gp) == 21 and sp == {1: 1, 3: 14, 7: 6}
rep("U2 点稳定子阶 / 其余 7 点上传递 / 谱", "21 / 是 / {1:1,3:14,7:6}", f"{len(Gp)} / {len(orb_rest)==7} / {sp}", pf(len(Gp) == 21 and len(orb_rest) == 7))
rep("U2 2-传递 且 点稳定子≅7:3 ⟹ 同 PSL(2,7) 在 P^1(F_7) 上的作用", "是", f"群传递 {trans}，判据满足 {crit}（8 个 i 中均取 i=0 验；见下）", pf(crit))
allcrit = True
for j in partners:
    G = [p for p in stab if act_sqs(p, j) == j]; Gq = [p for p in G if p[0] == 0]
    allcrit &= (len({p[0] for p in G}) == 8 and len({p[1] for p in Gq}) == 7 and len(Gq) == 21 and specof(Gq) == {1: 1, 3: 14, 7: 6})
rep("U2 8 个 i 全部满足判据", "是", f"{allcrit}", pf(allcrit))

# ---- U3, U4
def tr_set(Bi, b):
    return {tuple(sorted(x ^ b for x in t)) for t in Bi}
u3 = []; u3_0 = []; u4 = []
for i, j in enumerate(partners):
    Bi = img[i]
    cone_nf = set()
    for b in range(N):
        for t in tr_set(Bi, b):
            cone_nf.add(qid[tuple(sorted((b,) + t))])
    cone_flat = set()
    for b in range(N):
        for t in tr_set(Aset, b):
            cone_flat.add(qid[tuple(sorted((b,) + t))])
    cnt = [q for q in sets[j] if q in cone_nf]
    u3.append(len(cnt))
    u3_0.append(all(q in cone_nf for q in sets[j] if 0 in quads[q]))
    inside = [k2 for k2 in partners if sets[k2] <= cone_nf]
    u4.append((len(cone_nf), cone_nf <= set(nonflat_q), cone_flat <= std_blocks, len(inside), j in inside))
rep("U3 W'_i 的 14 块中形如 {b}∪(T_i⊕b 的 B 色面) 的个数(8 个 i)", "report（含 0 的 7 块全是）", f"{u3}；8 个 i 同 {len(set(u3))==1}", "report")
rep("U3 含 0 的 7 块全是", "是", f"{u3_0}", pf(all(u3_0)))
rep("U4 8 个 B 色锥的非 flat 四面体数(去重) / 全非 flat / A 色锥全是 flat", "56 / 是 / 是", f"{[x[0] for x in u4]} / {all(x[1] for x in u4)} / {all(x[2] for x in u4)}", pf(all(x[0] == 56 and x[1] and x[2] for x in u4)))
rep("U4 该 56 个里含 W₀ 的伙伴个数 / 含 W'_i 自身", "report", f"{[x[3] for x in u4]} / {[x[4] for x in u4]}", "report")

here = os.path.dirname(os.path.abspath(__file__))
name = os.path.splitext(os.path.basename(__file__))[0] + "_results.txt"
with open(os.path.join(here, name), "w", encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")
print("\n".join(out))
