# -*- coding: utf-8 -*-
"""Klein 四次曲线的 56 个三角形怎样分成 8 份 W² 拷贝？分法有几套？单拷贝怎样商回 W²？

构造：G ＝ GL(3,2)（𝔽₂³ 上 168 个可逆阵，作 8 点置换）。取 x（阶 2）、y（阶 3）、xy（阶 7）生成 G，
      Klein 图的 (2,3,7) 陪集实现：面 ＝ g⟨y⟩、顶点 ＝ g⟨xy⟩、边 ＝ g⟨x⟩，陪集相交即关联。
读数：
  K1 F,V,E ＝ 56,24,84，χ ＝ −4（对照：已知 Klein 图）
  K2 一个 21 阶子群 N ＝ N_G(Sylow-7) 在 56 面上的轨道（字面「N 作用下划分」）
  K3 含给定面稳定子 Stab(f₀) 的 21 阶子群个数 ＝ G-等变 7-块系个数；逐套核「每份 7 个互不相交三角形 · 每边属 2 份 · 每顶点属 7 份」
  K4 两套块系是否被反射自同构（y ↦ y⁻¹，x ↦ x）互换
  K5 单拷贝 21 顶点 → 7：按单个 C₃ ⊂ N 的轨道收缩，塌掉几个三角形
  K6 等变商：纤维取左陪集 nK₃（K₃ 为 N 的 7 个 C₃ 之一），像是否为 Fano（7 点、7 三角、21 对各恰一次）
全量精确（整数置换），无浮点无抽样。
"""
import itertools, os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "how_many_ways_do_eight_fano_copies_tile_the_klein_quartic_results.txt")
lines = []
def say(s): lines.append(s)

def matvec(cols, v):
    r = 0
    for i in range(3):
        if (v >> i) & 1:
            r ^= cols[i]
    return r

G = []
for cols in itertools.product(range(1, 8), repeat=3):
    a, b, c = cols
    if len({0, a, b, c, a ^ b, a ^ c, b ^ c, a ^ b ^ c}) == 8:
        G.append(tuple(matvec(cols, v) for v in range(8)))
assert len(G) == 168
ID = tuple(range(8))
def mul(p, q): return tuple(p[q[v]] for v in range(8))
def inv(p):
    r = [0] * 8
    for i, t in enumerate(p): r[t] = i
    return tuple(r)
def order(p):
    k, q = 1, p
    while q != ID: q = mul(q, p); k += 1
    return k
def gen(gens):
    S = {ID}; fr = [ID]
    while fr:
        nf = []
        for s in fr:
            for g in gens:
                t = mul(s, g)
                if t not in S: S.add(t); nf.append(t)
        fr = nf
    return frozenset(S)

x = y = None
for a in G:
    if order(a) != 2: continue
    for b in G:
        if order(b) == 3 and order(mul(a, b)) == 7 and len(gen([a, b])) == 168:
            x, y = a, b; break
    if x: break
S7 = mul(x, y)
Hy, Hs, Hx = gen([y]), gen([S7]), gen([x])
def lc(g, H): return frozenset(mul(g, h) for h in H)
faces = sorted({lc(g, Hy) for g in G}, key=min)
verts = sorted({lc(g, Hs) for g in G}, key=min)
edges = sorted({lc(g, Hx) for g in G}, key=min)
vof = {f: frozenset(v for v in verts if f & v) for f in faces}
eof = {f: frozenset(e for e in edges if f & e) for f in faces}
assert all(len(vof[f]) == 3 and len(eof[f]) == 3 for f in faces)
def act(g, X): return frozenset(mul(g, d) for d in X)
K1 = (len(faces), len(verts), len(edges)) == (56, 24, 84)
say(f"K1 F,V,E = {len(faces)},{len(verts)},{len(edges)} · χ = {len(verts) - len(edges) + len(faces)}")

syl7 = {gen([p]) for p in G if order(p) == 7}
Ns = []
for P in syl7:
    gp = next(iter(P - {ID}))
    Ns.append(frozenset(g for g in G if mul(mul(g, gp), inv(g)) in P))
N0 = Ns[0]
seen, orbs = set(), []
for f in faces:
    if f in seen: continue
    o = {act(g, f) for g in N0}; seen |= o; orbs.append(len(o))
K2 = sorted(orbs)
say(f"K2 Sylow-7 个数 {len(syl7)} · |N| = {sorted({len(N) for N in Ns})} · 单个 N 在 56 面上的轨道 {K2}")

f0 = faces[0]
stab = frozenset(g for g in G if act(g, f0) == f0)
Ks = [N for N in Ns if stab <= N]
systems, ok_all = [], True
for K in Ks:
    b0 = frozenset(act(k, f0) for k in K)
    blocks = {frozenset(act(g, f) for f in b0) for g in G}
    bl = {f: i for i, B in enumerate(blocks) for f in B}
    disj = all(len(set().union(*[vof[f] for f in B])) == 21 for B in blocks)
    e2 = all(len({bl[f] for f in faces if e in eof[f]}) == 2 for e in edges)
    v7 = all(len({bl[f] for f in faces if v in vof[f]}) == 7 for v in verts)
    ok_all &= (len(blocks) == 8 and disj and e2 and v7)
    systems.append(blocks)
    say(f"K3 块系：{len(blocks)} 份 · 每份 7 个互不相交△ {disj} · 每边属 2 份 {e2} · 每顶点属 7 份 {v7}")
say(f"K3 |Stab(f₀)| = {len(stab)} · 含它的 21 阶子群 {len(Ks)} 个 · 两套相等 {systems[0] == systems[1]}")

# 反射自同构：x ↦ x，y ↦ y⁻¹（内自同构或逆转置复合内自同构中搜）
def tinv(p):
    q = inv(p)
    cols = (q[1], q[2], q[4])
    M = [[(cols[c] >> r) & 1 for c in range(3)] for r in range(3)]
    T = [[M[c][r] for c in range(3)] for r in range(3)]
    nc = tuple(sum(T[r][c] << r for r in range(3)) for c in range(3))
    return tuple(matvec(nc, v) for v in range(8))
alpha = None
for h in G:
    for twist in (lambda g: g, tinv):
        A = (lambda g, h=h, tw=twist: mul(mul(h, tw(g)), inv(h)))
        if A(y) == inv(y) and A(x) == x:
            alpha = A; break
    if alpha: break
img = {frozenset(frozenset(alpha(d) for d in f) for f in B) for B in systems[0]}
K4 = alpha is not None and img == systems[1]
say(f"K4 反射自同构存在 {alpha is not None} · 把块系 0 送到块系 1 {img == systems[1]} · 送到自身 {img == systems[0]}")

K = Ks[0]
copy = list({act(k, f0) for k in K})
cverts = set().union(*[vof[f] for f in copy])
c3s = {gen([g]) for g in K if order(g) == 3}
res5 = []
for C in c3s:
    cls = {v: frozenset(act(g, v) for g in C) for v in cverts}
    res5.append((len(set(cls.values())), sum(1 for f in copy if len({cls[v] for v in vof[f]}) < 3)))
say(f"K5 单拷贝面数 {len(copy)} · 顶点 {len(cverts)} · N 中 C₃ 个数 {len(c3s)} · 单个 C₃ 轨道商 (类数, 塌掉的△数)：{sorted(res5)}")

v0 = next(iter(vof[f0]))
res6 = []
for K3 in c3s:
    lab = {act(n, v0): frozenset(mul(n, k) for k in K3) for n in K}
    tri = [frozenset(lab[v] for v in vof[f]) for f in copy]
    if any(len(t) < 3 for t in tri):
        res6.append(("退化", K3 == stab)); continue
    pc = {}
    for t in tri:
        for p, q in itertools.combinations(t, 2):
            pc[frozenset((p, q))] = pc.get(frozenset((p, q)), 0) + 1
    fano = len(set(lab.values())) == 7 and len(pc) == 21 and all(c == 1 for c in pc.values())
    res6.append(("Fano" if fano else "非 Fano", K3 == stab))
say(f"K6 等变商 (结果, K₃ 是否为面稳定子)：{sorted(res6)}")

K5ok = all(r == (7, 1) for r in res5)
K6ok = sorted(res6) == sorted([("退化", True)] + [("Fano", False)] * 6)
verdict = (f"VERDICT: F,V,E 对照 {K1} · N 轨道 {K2} · 块系 {len(Ks)} 套且皆合格 {ok_all} · 镜像互换 {K4} · "
           f"单 C₃ 商每次塌 1 个△ {K5ok} · 等变商 6/7 得 Fano、面稳定子退化 {K6ok}")
with open(OUT, "w", encoding="utf-8") as fh:
    fh.write("\n".join([verdict] + lines) + "\n")
print(verdict)
