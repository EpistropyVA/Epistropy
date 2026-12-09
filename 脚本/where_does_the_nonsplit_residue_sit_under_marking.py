# -*- coding: utf-8 -*-
"""
where_does_the_nonsplit_residue_sit_under_marking.py

算什么：G ＝ 𝕆 的带号单项自同构群（1344 阶，1 → T=(ℤ/2)^3 → G → GL(3,2) → 1，非分裂；
  Fano机制 ⟦锚:1344不裂⟧）。把扩张限制到 GL(3,2) 中各种「标记」的稳定子 H 上，
  问限制后的扩张 1 → T → Ĥ → H → 1 分裂与否（Ĥ 中有无与 T 交平凡、阶 |H| 的子群），
  并列出 H 各元的提升阶比 ord(g)/ord(ḡ) 分布。
  H 取：点稳定子 · 线稳定子 · 旗稳定子（点在线上）· 反旗稳定子（点不在线上，
  e7 与 L∞={e2,e4,e6}）· Singer C7 · 一个 C3。
构造：𝕆 写成 𝔽₂³ 上的扭群代数 e_x e_y = (−1)^{f(x,y)} e_{x⊕y}，
  f(x,y) = Σ_{i≤j} x_i y_j + x1x2y3 + x1y2x3 + y1x2x3（Morier-Genoud–Ovsienko 三次型，文献值）；
  先自检它是八元数（范数乘性 · 交错律 · 非结合）。标号 e_k：k = a + 2b + 4c。
辖域：一张八元数表；不同八元数表的 G 互相共轭，各类标记在 GL(3,2) 下各成一轨，故读数与表无关。
预注册：
  P0 自检：|G| = 1344，G 不分裂（全 GL(3,2) 无补）
  P1 旗稳定子（含 Sylow-2）上不分裂 —— 限制到 Sylow-2 在上同调上单射（标准事实）⟹ 必不分裂
  P2 反旗稳定子（S3）上：分裂与否为本脚本的问句，不预设
  证伪格：若 P1 得「分裂」⟹ 构造或补的搜索有错（该格应 FAIL）
调用方：一次性，读数供讨论（「残余是否落在被选作 ∞ 的线上」），产出已消费。
"""
import sys
from itertools import product
from math import gcd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

V = list(product([0, 1], repeat=3))          # (a,b,c)
def k(v): return v[0] + 2 * v[1] + 4 * v[2]
def xor(x, y): return tuple(i ^ j for i, j in zip(x, y))
def f(x, y):
    s = sum(x[i] * y[j] for i in range(3) for j in range(i, 3))
    s += x[0] * x[1] * y[2] + x[0] * y[1] * x[2] + y[0] * x[1] * x[2]
    return s % 2
def sgn(x, y): return -1 if f(x, y) else 1

fails = 0
def check(name, ok):
    global fails
    print(f"  {name:<58}: {'PASS' if ok else 'FAIL'}")
    if not ok:
        fails += 1

# ---------- 自检：这是八元数 ----------
import random
random.seed(0)
def mul(p, q):
    r = {v: 0 for v in V}
    for x in V:
        for y in V:
            r[xor(x, y)] += sgn(x, y) * p[x] * q[y]
    return r
def norm(p): return sum(c * c for c in p.values())
ok_norm = True
for _ in range(200):
    p = {v: random.randint(-3, 3) for v in V}; q = {v: random.randint(-3, 3) for v in V}
    if norm(mul(p, q)) != norm(p) * norm(q): ok_norm = False
def e(x): return {v: (1 if v == x else 0) for v in V}
alt = all(mul(mul(e(x), e(x)), e(y)) == mul(e(x), mul(e(x), e(y))) for x in V for y in V)
nonassoc = any(mul(mul(e(x), e(y)), e(z)) != mul(e(x), mul(e(y), e(z))) for x in V for y in V for z in V)
print("[0] 自检")
check("范数乘性（200 组随机整系数）", ok_norm)
check("基上交错律", alt)
check("非结合", nonassoc)

# ---------- G ----------
NZ = [v for v in V if any(v)]
mats = []
for cols in product(NZ, repeat=3):
    M = lambda v, c=cols: tuple(sum(c[j][i] * v[j] for j in range(3)) % 2 for i in range(3))
    if len({M(v) for v in NZ}) == 7:
        mats.append(M)
def key(M): return tuple(M(v) for v in V)
GL = {key(M): M for M in mats}
G = []   # (perm tuple over V, signs tuple over V)
for kk, M in GL.items():
    for sbits in product([1, -1], repeat=7):
        s = dict(zip(NZ, sbits)); s[(0, 0, 0)] = 1
        if all(s[x] * s[y] * sgn(M(x), M(y)) == sgn(x, y) * s[xor(x, y)] for x in V for y in V):
            G.append((kk, tuple(s[v] for v in V)))
idx = {v: i for i, v in enumerate(V)}
def gmul(g, h):   # (g∘h)(e_x) = g(h(e_x))
    pg, sg = g; ph, sh = h
    perm = tuple(pg[idx[ph[i]]] for i in range(8))
    sig = tuple(sh[i] * sg[idx[ph[i]]] for i in range(8))
    return (perm, sig)
ID = (tuple(V), tuple([1] * 8))
def order(g):
    n, x = 1, g
    while x != ID:
        x = gmul(x, g); n += 1
    return n
def porder(perm):
    n, x = 1, perm
    idp = tuple(V)
    while x != idp:
        x = tuple(perm[idx[x[i]]] for i in range(8)); n += 1
    return n
print(f"\n|G| = {len(G)}")
check("P0 |G| = 1344", len(G) == 1344)

Gset = set(G)
def generate(gens):
    S = {ID}; frontier = [ID]
    while frontier:
        nf = []
        for x in frontier:
            for g in gens:
                y = gmul(x, g)
                if y not in S:
                    S.add(y); nf.append(y)
        frontier = nf
    return S
Tsub = {g for g in G if g[0] == tuple(V)}
def splits(Hhat, n):
    """Ĥ 中是否有阶 n、与 T 交平凡的子群（试全部 1–2 生成）"""
    L = list(Hhat)
    for a in L:
        Sa = generate([a])
        if len(Sa) == n and not (Sa & Tsub) - {ID}:
            return True
    for i, a in enumerate(L):
        for b in L[i + 1:]:
            S = generate([a, b])
            if len(S) == n and not (S & Tsub) - {ID}:
                return True
    return False

def pt(kidx): return [v for v in V if k(v) == kidx][0]
def fixes_point(perm, p): return perm[idx[p]] == p
def fixes_line(perm, L): return {perm[idx[p]] for p in L} == set(L)
e7 = pt(7)
Linf = [pt(2), pt(4), pt(6)]
Lflag = [pt(1), pt(6), pt(7)]          # 过 e7 的一条线
assert xor(Linf[0], Linf[1]) == Linf[2] and xor(Lflag[0], Lflag[1]) == Lflag[2]

marks = {
    "点稳定子 Stab(e7)": lambda P: fixes_point(P, e7),
    "线稳定子 Stab(L∞)": lambda P: fixes_line(P, Linf),
    "旗 Stab(e7 ∈ (1,6,7))": lambda P: fixes_point(P, e7) and fixes_line(P, Lflag),
    "反旗 Stab(e7, L∞)": lambda P: fixes_point(P, e7) and fixes_line(P, Linf),
}
print("\n[1] 各标记下的限制扩张")
res = {}
for name, cond in marks.items():
    H = [kk for kk in GL if cond(kk)]
    Hhat = {g for g in G if g[0] in set(H)}
    dist = {}
    for g in Hhat:
        r = (porder(g[0]), order(g) // porder(g[0]))
        dist[r] = dist.get(r, 0) + 1
    sp = splits(Hhat, len(H))
    res[name] = sp
    print(f"  {name:<24} |H|={len(H):<3} |Ĥ|={len(Hhat):<4} 分裂={sp}   (ord ḡ, 提升阶比): 个数 {dict(sorted(dist.items()))}")
# Singer C7 与 C3
for want in (7, 3):
    gbar = next(kk for kk in GL if porder(kk) == want)
    H = {tuple(V)}; x = gbar
    while x != tuple(V):
        H.add(x); x = tuple(gbar[idx[x[i]]] for i in range(8))
    Hhat = {g for g in G if g[0] in H}
    print(f"  C{want}{'':<22} |H|={len(H):<3} |Ĥ|={len(Hhat):<4} 分裂={splits(Hhat, len(H))}")

print()
print("  P0 全 GL(3,2) 不分裂：本脚本不复算（1344² 对生成太慢），引 does_the_origin_split_agl.py；P1 是它的必要条件")
check("P1 旗稳定子上不分裂", res["旗 Stab(e7 ∈ (1,6,7))"] is False)
print(f"  P2 反旗稳定子上分裂 = {res['反旗 Stab(e7, L∞)']}  （问句，非预设）")
print(f"\nFAIL = {fails}")
sys.exit(1 if fails else 0)
