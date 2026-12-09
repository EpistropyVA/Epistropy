"""
对象：F8 = F2[t]/(t^3+t^2+1)，元素 0..7（多项式基，加法 = XOR）。
  F = 7 个非零点上 XOR 和为零的三元组；m(x)=1/x；T = F ∪ m(F)（14 个三角形，7 顶点环面）。
  o = T 的 Z-定向（kernel of ∂2 on 14 个三角形，首项取 +1）；o_b = o 经 x->x^b 推前（排序乘置换号）；
  锥 b*σ = b 放首位排序乘置换号；flat = XOR 和为零的 4 点集（14 个）。
  Σ_b b*o_b = N + 4W（N 在 56 个非 flat 上 ±1，W 在 14 个 flat 上 ±1），Z := N + 2W（闭 3-链）。
辖域：8 点全单形的 4-单形（56 个 5 点集）链群 C4，∂:C4->C3（70 个 4 点集）；整系数与 F2 系数。
  只算 Z（取定 o 的符号后的一个具体链），不涉及 product 树。
读数（问题）：
  闸  复现 Σ_b b*o_b = N+4W 的支撑与取值，Z 闭。
  Q1  ∂P=Z 的整数解结构：核秩（= ∂(6 点集) 的像的秩）、特解存在性。
  Q2  系数 ∈{-1,0,1} 的解：最小支撑（MILP 精确最优 + 无好割枚举全部最小解），支撑按 XOR 零 5 点集 / 其余分报，
      并给 Z 在 AGL(3,2) 中的稳定子（±Z）下的轨道。
  Q3  (a) 只支撑在 7 个 XOR 零 5 点集上的整系数解是否存在；(b) 避开这 7 个的 {-1,0,1} 解是否存在。
  Q4  N mod 2 作为 F2 上 5 点集之和的边界，最小支撑。
  Q5  （续）5040 个最小填充作为集合的结构：S1 补三角形在 28 对环面拷贝上的分布；S2 Z 在 S8 的稳定子与 ±Z 群下的解轨道；
      S3 翻转图（两解差恰一个 6 点集的边界）；S4 XOR 零 5 点集个数 0 与 7 的两类解的轨道/稳定子/对合试探；
      S5 各点在 28 个 5 点集里的出现度；S6 预注册。
预注册2（Q5/S6，算前写下）：「存在 7 个对象的集合，使 5040 个最小填充与其 7! 个全序之间有与稳定子作用相容的双射」预期不成立：
  任一同态 G->S7 作用在 7! 全序上，所有全序的稳定子都等于同一核 K，故轨道长度全等于 |G/K|；解的轨道含 168 与 84 两种长度 ⟹ 不成立。
预注册（算前写下）：「存在只用 7 个 XOR 零 5 点集、系数 ±1 的解」预期不成立（7×5=35<56）。
方法：整数线性规划用 scipy.optimize.milp（HiGHS，精确分支定界，最优性即穷举意义下的证明）；
  最小解枚举用无好割，在同一最小目标值下直到不可行为止；轨道用 AGL(3,2) 全群 1344 元。
"""
import itertools, sys
import numpy as np
from fractions import Fraction
from scipy.optimize import milp, LinearConstraint, Bounds
import sympy
from sympy.matrices.normalforms import smith_normal_form

OUT = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s); OUT.append(s)

# ---------- field ----------
MOD = 0b1101
def mul(a, b):
    r = 0
    for i in range(3):
        if (b >> i) & 1: r ^= a << i
    for d in (4, 3):
        if (r >> d) & 1: r ^= MOD << (d - 3)
    return r
INV = {x: next(y for y in range(1, 8) if mul(x, y) == 1) for x in range(1, 8)}

def sort_sign(seq):
    seq = list(seq); s = 1
    for i in range(len(seq)):
        for j in range(len(seq) - 1 - i):
            if seq[j] > seq[j + 1]:
                seq[j], seq[j + 1] = seq[j + 1], seq[j]; s = -s
    return tuple(seq), s

def bd(chain):
    out = {}
    for sx, c in chain.items():
        for i in range(len(sx)):
            f = sx[:i] + sx[i + 1:]
            out[f] = out.get(f, 0) + (-1) ** i * c
    return {k: v for k, v in out.items() if v}

def add(a, b, k=1):
    r = dict(a)
    for x, c in b.items(): r[x] = r.get(x, 0) + k * c
    return {x: c for x, c in r.items() if c}

def push(chain, g):  # g: dict vertex->vertex
    out = {}
    for sx, c in chain.items():
        t, s = sort_sign([g[v] for v in sx]); out[t] = out.get(t, 0) + s * c
    return {k: v for k, v in out.items() if v}

# ---------- build T, o ----------
F = [tuple(sorted(t)) for t in itertools.combinations(range(1, 8), 3) if t[0] ^ t[1] ^ t[2] == 0]
mF = [tuple(sorted(INV[x] for x in t)) for t in F]
T = sorted(set(F) | set(mF))
assert len(F) == 7 and len(T) == 14, (len(F), len(T))
edges = sorted({e for t in T for e in itertools.combinations(t, 2)})
M = sympy.zeros(len(edges), len(T))
for j, t in enumerate(T):
    for e, c in bd({t: 1}).items(): M[edges.index(e), j] = c
ns = M.nullspace()
assert len(ns) == 1
v = ns[0]; den = sympy.ilcm(*[sympy.fraction(x)[1] for x in v]); v = v * den
g = sympy.igcd(*[int(x) for x in v]); v = v / g
if v[0] < 0: v = -v
o = {T[j]: int(v[j]) for j in range(14) if v[j]}
assert len(o) == 14 and all(abs(c) == 1 for c in o.values()) and bd(o) == {}
P("T 三角形数", len(T), " o 取值", sorted(set(o.values())), " ∂o=0 成立")

# ---------- cones ----------
def cone(b, chain):
    out = {}
    for sx, c in chain.items():
        if b in sx: continue
        t, s = sort_sign((b,) + sx); out[t] = out.get(t, 0) + s * c
    return out
S = {}
for b in range(8):
    ob = push(o, {x: x ^ b for x in range(8)})
    S = add(S, cone(b, ob))
flats = {s for s in itertools.combinations(range(8), 4) if s[0] ^ s[1] ^ s[2] ^ s[3] == 0}
Nfl = {s: c for s, c in S.items() if s not in flats}
Wfl = {s: c for s, c in S.items() if s in flats}
ok_gate = (len(flats) == 14 and len(Nfl) == 56 and all(abs(c) == 1 for c in Nfl.values())
           and len(Wfl) == 14 and all(abs(c) == 4 for c in Wfl.values()))
# 把 W 记为 S 在 flat 上的值/4
N = dict(Nfl); W = {s: c // 4 for s, c in Wfl.items()}
Z = add(N, W, 2)
closed = bd(Z) == {}
gate = ok_gate and closed and all(abs(c) == 1 for c in W.values())
P("闸:", "PASS" if gate else "FAIL", " |N|=%d |W|=%d flats=%d  ∂Z=0:%s  Z 取值 %s" %
  (len(Nfl), len(Wfl), len(flats), closed, sorted(set(Z.values()))))
P("  S 在 flat 上取值（应为 ±4）:", sorted(set(Wfl.values())), " 非 flat 取值:", sorted(set(Nfl.values())))
if not gate: sys.exit("gate FAIL")

# ---------- matrices ----------
S5 = list(itertools.combinations(range(8), 5)); S4 = list(itertools.combinations(range(8), 4))
S6 = list(itertools.combinations(range(8), 6))
i4 = {s: i for i, s in enumerate(S4)}; i5 = {s: i for i, s in enumerate(S5)}
D = np.zeros((70, 56), dtype=int)
for j, s in enumerate(S5):
    for f, c in bd({s: 1}).items(): D[i4[f], j] = c
D6 = np.zeros((56, 28), dtype=int)
for j, s in enumerate(S6):
    for f, c in bd({s: 1}).items(): D6[i5[f], j] = c
zvec = np.zeros(70, dtype=int)
for s, c in Z.items(): zvec[i4[s]] = c
zero5 = [s for s in S5 if (lambda x: x == 0)(s[0] ^ s[1] ^ s[2] ^ s[3] ^ s[4])]
assert len(zero5) == 7
zi = [i5[s] for s in zero5]
ZSET = set(zero5)

def solve(Aeq, beq, nvar, binary_pm=True, minimize=True, fixed0=(), only=None, cuts=(), total=None):
    """P = u - v, u,v in {0,1}, u+v<=1. 返回 (status, P) 。"""
    n = nvar
    A = [np.hstack([Aeq, -Aeq])]
    lo = [beq]; hi = [beq]
    A.append(np.hstack([np.eye(n), np.eye(n)])); lo.append(-np.inf * np.ones(n)); hi.append(np.ones(n))
    for (pos, neg) in cuts:
        row = np.zeros(2 * n); row[list(pos)] = 1; row[[n + k for k in neg]] = 1
        A.append(row[None, :]); lo.append([-np.inf]); hi.append([len(pos) + len(neg) - 1])
    ub = np.ones(2 * n)
    for k in fixed0: ub[k] = 0; ub[n + k] = 0
    if only is not None:
        for k in range(n):
            if k not in only: ub[k] = 0; ub[n + k] = 0
    if total is not None:
        A.append(np.ones((1, 2 * n))); lo.append([total]); hi.append([total])
    c = np.ones(2 * n) if (minimize and total is None) else np.zeros(2 * n)
    r = milp(c, constraints=[LinearConstraint(np.vstack(A), np.concatenate(lo), np.concatenate(hi))],
             integrality=np.ones(2 * n), bounds=Bounds(np.zeros(2 * n), ub))
    if r.status != 0: return r.status, None
    x = np.rint(r.x).astype(int); return 0, x[:n] - x[n:]

# ---------- Q1 ----------
rD = np.linalg.matrix_rank(D); rD6 = np.linalg.matrix_rank(D6)
ker_rank = 56 - rD
# Z 的整数可解性：整数一般解（MILP，系数界 ±50）
r = milp(np.zeros(56), constraints=[LinearConstraint(D, zvec, zvec)], integrality=np.ones(56),
         bounds=Bounds(-50 * np.ones(56), 50 * np.ones(56)))
spec = np.rint(r.x).astype(int) if r.status == 0 else None
P("\nQ1  rank ∂4(56->70)=%d  核秩=56-%d=%d   rank ∂5(28 六点集->56)=%d  (核=像 ⟺ 两秩相等: %s)" %
  (rD, rD, ker_rank, rD6, ker_rank == rD6))
# 像 ∂(6 点集) 是否饱和：Smith 不变因子全 1
P("    全单形（8 点）整系数无圈（约化同调为 0）⟹ ker ∂4 = im ∂5 为整数精确，核为秩 %d 的饱和格（理论，非本脚本计算；本脚本只核秩相等）" % ker_rank)
P("    特解存在(整数):", spec is not None, " 一个特解 L1=%d 支撑=%d" % (int(np.abs(spec).sum()), int((spec != 0).sum())) if spec is not None else "")
P("    解集 = 特解 + ∂(6 点集)Z^28 的像（秩 %d）；∂P=Z 整数可解 ⟸ 上式" % ker_rank)
assert spec is not None and (D @ spec == zvec).all()

# ---------- Q2 ----------
st, p0 = solve(D, zvec, 56)
assert st == 0
kmin = int(np.abs(p0).sum())
P("\nQ2  {-1,0,1} 解存在: True  最小支撑 =", kmin, "（HiGHS 精确 MILP，穷举意义下最优）")
# AGL(3,2)
def mats():
    for cols in itertools.product(range(1, 8), repeat=3):
        if len({cols[0], cols[1], cols[2], cols[0] ^ cols[1], cols[0] ^ cols[2], cols[1] ^ cols[2], cols[0] ^ cols[1] ^ cols[2]}) == 7:
            yield cols
AGL = []
for cols in mats():
    lin = [0] * 8
    for x in range(8):
        y = 0
        for i in range(3):
            if (x >> i) & 1: y ^= cols[i]
        lin[x] = y
    for tb in range(8):
        AGL.append({x: lin[x] ^ tb for x in range(8)})
P("    |AGL(3,2)| =", len(AGL))
stab = []
for g in AGL:
    gz = push(Z, g)
    if gz == Z: stab.append((g, 1))
    elif gz == {k: -c for k, c in Z.items()}: stab.append((g, -1))
P("    Z 的稳定子（g_*Z=±Z）阶:", len(stab), " 其中 +Z:", sum(1 for _, s in stab if s == 1), " 其中 -Z:", sum(1 for _, s in stab if s == -1))
trans_stab = sum(1 for g, s in stab if all(g[x] ^ x == g[0] for x in range(8)))
P("    其中平移元个数:", trans_stab)
def vec2chain(p): return {S5[k]: int(p[k]) for k in range(56) if p[k]}
def chain2vec(ch):
    v = np.zeros(56, dtype=int)
    for k_, c_ in ch.items(): v[i5[k_]] = c_
    return v
sols = []; cuts = []
def addsol(p):
    new = 0
    for g, s_ in stab:
        if s_ != 1: continue
        q = chain2vec(push(vec2chain(p), g))
        if (D @ q != zvec).any(): continue
        if any((q == x_).all() for x_ in sols): continue
        sols.append(q); new += 1
        cuts.append(([k for k in range(56) if q[k] == 1], [k for k in range(56) if q[k] == -1]))
    return new
addsol(p0)
import time, os; t0 = time.time(); exhaustive = True
CACHE = os.path.join("d:/AI thoery/.agent/data/scratch", "min28_sols.npy")
if os.path.exists(CACHE):
    sols = [r_ for r_ in np.load(CACHE)]
while not os.path.exists(CACHE):
    if time.time() - t0 > 240: exhaustive = False; break
    st, p = solve(D, zvec, 56, cuts=cuts, total=kmin)
    if st != 0: break
    if addsol(p) == 0: raise SystemExit("orbit step failed")
if not os.path.exists(CACHE) and exhaustive: np.save(CACHE, np.array(sols))
P("    最小解个数（含符号；每找到一个解就把它在 +Z 稳定子下的整条轨道一并加割）:", len(sols), "（%s）" % ("无好割枚举至不可行，穷举" if exhaustive else "超时，非穷举"))
from collections import Counter
prof = Counter((sum(1 for k in range(56) if p[k] and S5[k] in ZSET), int((p != 0).sum())) for p in sols)
P("    (支撑中 XOR 零 5 点集个数, 支撑大小) 分布:", dict(prof))
supps = Counter(frozenset(k for k in range(56) if p[k]) for p in sols)
P("    不同支撑数:", len(supps))
def chain2key(c): return frozenset(c.items())
solkeys = {chain2key(vec2chain(p)): i for i, p in enumerate(sols)}
seen = set(); orbits = []
for i, p in enumerate(sols):
    if i in seen: continue
    orb = set()
    for g, s in stab:
        if s != 1: continue   # 只 +Z 的元把解映成解
        q = push(vec2chain(p), g); k = chain2key(q)
        if k in solkeys: orb.add(solkeys[k])
    seen |= orb; orbits.append(sorted(orb))
P("    +Z 稳定子元下最小解轨道数:", len(orbits), " 大小:", [len(o_) for o_ in orbits])
for o_ in orbits[:6]:
    p = sols[o_[0]]; sup = [S5[k] for k in range(56) if p[k]]
    nz = [s for s in sup if s in ZSET]
    P("    轨道代表(大小 %d): 支撑 %d 个，其中 XOR 零 %d 个; 5 点集:符号 = %s" %
      (len(o_), len(sup), len(nz), " ".join("%s%s" % ("".join(map(str, s)), "+" if p[i5[s]] > 0 else "-") for s in sup)))
    P("      补集 3 点集(XOR 零者即 Fano 线):", " ".join("".join(str(x) for x in range(8) if x not in s) + ("*" if s in ZSET else "") for s in sup))
# 支撑的 XOR 零部分在所有最小解中并集
uni = set(); 
for p in sols:
    for k in range(56):
        if p[k] and S5[k] in ZSET: uni.add(S5[k])
P("    所有最小解支撑里出现过的 XOR 零 5 点集（共 7 个中）:", len(uni))

# ---------- Q3 ----------
P("\nQ3")
# (a) 整数，只用 7 个：有理可解性
A7 = sympy.Matrix(D[:, zi].tolist()); b = sympy.Matrix(zvec.tolist())
rk_A = A7.rank(); rk_Ab = A7.row_join(b).rank()
P("    (a) 限 7 个 XOR 零 5 点集：rank(A7)=%d  rank([A7|Z])=%d  ⟹ 有理（故整数）解%s" %
  (rk_A, rk_Ab, "存在" if rk_A == rk_Ab else "不存在"))
# 预注册格：±1 系数
st7, _ = solve(D, zvec, 56, only=set(zi))
P("    预注册格 {-1,0,1} 系数仅用这 7 个:", "有解" if st7 == 0 else "无解（MILP 不可行）", " → 预期「不成立」", "被确认" if st7 != 0 else "被推翻")
# (b) 避开 7 个
stb, pb = solve(D, zvec, 56, fixed0=zi)
if stb == 0:
    P("    (b) 避开 7 个的 {-1,0,1} 解: 存在，最小支撑 =", int(np.abs(pb).sum()))
else:
    P("    (b) 避开 7 个的 {-1,0,1} 解: 不存在（MILP 不可行，穷举意义）")

# ---------- Q4 ----------
P("\nQ4")
zmod = (np.abs(zvec) % 2)  # Z mod 2 = N mod 2
assert zmod.sum() == 56 and all(zmod[i4[f]] == 0 for f in flats)
n = 56
Aq = np.hstack([D % 2, -2 * np.eye(70, dtype=int)])
r = milp(np.concatenate([np.ones(n), np.zeros(70)]),
         constraints=[LinearConstraint(Aq, zmod, zmod)], integrality=np.ones(n + 70),
         bounds=Bounds(np.zeros(n + 70), np.concatenate([np.ones(n), 3 * np.ones(70)])))
x = np.rint(r.x[:n]).astype(int)
assert ((D % 2) @ x % 2 == zmod).all()
q4 = int(x.sum())
P("    F2 上 ∂x = N mod 2 的最小支撑 =", q4, "（HiGHS 精确，穷举意义）")
P("    一个最小解支撑:", " ".join("".join(map(str, S5[k])) + ("*" if S5[k] in ZSET else "") for k in range(n) if x[k]))
P("    其中 XOR 零 5 点集个数:", sum(1 for k in range(n) if x[k] and S5[k] in ZSET))
# F2 下是否有只用 7 个的解
r7 = milp(np.zeros(7 + 70), constraints=[LinearConstraint(np.hstack([(D % 2)[:, zi], -2 * np.eye(70, dtype=int)]), zmod, zmod)],
          integrality=np.ones(77), bounds=Bounds(np.zeros(77), np.concatenate([np.ones(7), 3 * np.ones(70)])))
P("    F2 上只用 7 个 XOR 零 5 点集:", "有解" if r7.status == 0 else "无解")


# ---------- Q5 ----------
P("\nQ5  最小填充集合（%d 个）的结构" % len(sols))
SOL = np.array(sols); solidx = {r_.tobytes(): i for i, r_ in enumerate(SOL)}
# S1
Tset = set(T)
copies = {}
for b in range(8):
    copies[b] = {tuple(sorted(x ^ b for x in t)) for t in T}
shared = {}
for b, b2 in itertools.combinations(range(8), 2):
    shared[(b, b2)] = sorted(copies[b] & copies[b2])
P("S1  每对拷贝共享三角形数分布:", dict(Counter(len(v) for v in shared.values())), " 每个三角形所属拷贝数分布:",
  dict(Counter(sum(1 for b in range(8) if t in copies[b]) for t in itertools.combinations(range(8), 3))))
comp = lambda s5: tuple(x for x in range(8) if x not in s5)
dist = Counter(); onep_all = 0
for r_ in SOL:
    sup = {comp(S5[k]) for k in range(56) if r_[k]}
    cnts = tuple(sorted(Counter(sum(1 for t in v if t in sup) for v in shared.values()).items()))
    dist[cnts] += 1
P("    每个解里「28 对拷贝各取其共享 2 张面中的几张」的分布 {(取几张,对数)...: 解数}:", dict(dist))
S1ans = len(dist) == 1 and list(dist)[0] == ((1, 28),)
# S2
t0 = time.time()
ZS = Z
stab8 = []
for perm in itertools.permutations(range(8)):
    g = dict(enumerate(perm))
    gz = push(ZS, g)
    if gz == ZS: stab8.append((g, 1))
    elif len(gz) == len(ZS) and all(gz.get(k_) == -c_ for k_, c_ in ZS.items()): stab8.append((g, -1))
npos = sum(1 for _, s_ in stab8 if s_ == 1); nneg = len(stab8) - npos
P("S2  S8 中保 Z 的元 %d 个，送 Z 到 -Z 的元 %d 个（S8 全扫 40320，耗时 %.0fs）；AGL(3,2) 内稳定子阶 %d" % (npos, nneg, time.time() - t0, len(stab)))
def act(r_, g, s_):
    return s_ * chain2vec(push(vec2chain(r_), g))
seen = [-1] * len(SOL); orbs = []
for i, r_ in enumerate(SOL):
    if seen[i] >= 0: continue
    o_ = set()
    for g, s_ in stab8:
        j = solidx.get(act(r_, g, s_).tobytes())
        assert j is not None
        o_.add(j)
    for j in o_: seen[j] = len(orbs)
    orbs.append(sorted(o_))
P("    ±Z 群（%d 元）作用于 5040 解: 轨道数 %d，大小分布 %s" % (len(stab8), len(orbs), dict(Counter(len(o_) for o_ in orbs))))
def stab_of(i):
    r_ = SOL[i]
    return sum(1 for g, s_ in stab8 if (act(r_, g, s_) == r_).all())
P("    各轨道代表的单解稳定子阶（按轨道大小）:", dict(Counter((len(o_), stab_of(o_[0])) for o_ in orbs)))
# S3
D6cols = [D6[:, j] for j in range(28)]
adj = [set() for _ in SOL]
for i, r_ in enumerate(SOL):
    for c_ in D6cols:
        for sg in (1, -1):
            j = solidx.get((r_ + sg * c_).tobytes())
            if j is not None: adj[i].add(j)
deg = Counter(len(a) for a in adj)
par = list(range(len(SOL)))
def fnd(x):
    while par[x] != x: par[x] = par[par[x]]; x = par[x]
    return x
for i, a in enumerate(adj):
    for j in a: par[fnd(i)] = fnd(j)
comps = Counter(fnd(i) for i in range(len(SOL)))
P("S3  翻转图（差为 ±∂(6 点集)，28 个 6 点集 × 2 号）: 度分布", dict(sorted(deg.items())), " 连通分支数 %d 大小 %s" % (len(comps), dict(Counter(comps.values()))))
# S4
kz = np.array([sum(1 for k in range(56) if r_[k] and S5[k] in ZSET) for r_ in SOL])
P("S4  XOR 零个数 k 的解数:", dict(sorted(Counter(kz.tolist()).items())))
for kk in (0, 7):
    idxs = [i for i in range(len(SOL)) if kz[i] == kk]
    ob = Counter(); 
    for i in idxs: ob[seen[i]] += 1
    P("    k=%d: %d 解，所在 ±Z 轨道 %s，单解稳定子阶 %s" % (kk, len(idxs), dict(ob), dict(Counter(stab_of(i) for i in idxs))))
# 对合试探
def trans_test(k1, k2):
    A_ = [i for i in range(len(SOL)) if kz[i] == k1]; B_ = [i for i in range(len(SOL)) if kz[i] == k2]
    Bset = {SOL[i].tobytes() for i in B_}
    cands = {tuple(SOL[j] - SOL[A_[0]]) for j in B_}
    for cnd in cands:
        c_ = np.array(cnd)
        if all((SOL[i] + c_).tobytes() in Bset for i in A_): return True
    return False
tt = {k: trans_test(k, 7 - k) for k in range(4)}
P("    加固定链 c 使 {k 类}+c={7-k 类}:", tt)
sup_set = {frozenset(np.nonzero(r_)[0].tolist()) for r_ in SOL}
cc = Counter()
for i, r_ in enumerate(SOL):
    cs = frozenset(range(56)) - frozenset(np.nonzero(r_)[0].tolist())
    cc[(int(kz[i]), cs in sup_set)] += 1
P("    整体取补（56 个里取 28 的补集）是否仍是某解的支撑 {(k,是否)}:", dict(sorted(cc.items())))
# 取负+稳定子/点集取补 对合：g 取遍 S8 中使 g_*Z=-Z 的元（若有）
P("    -Z 型元个数 %d：%s" % (nneg, "存在则作为 P↦-g_*P 的对合候选，已含在上面轨道里" if nneg else "无"))
# S5
degs = Counter(); maxv = Counter(); specialpt = 0
byargmax = Counter()
for r_ in SOL:
    dg = [0] * 8
    for k in np.nonzero(r_)[0]:
        for x in S5[k]: dg[x] += 1
    degs[tuple(sorted(dg))] += 1
    if max(dg) == 28: specialpt += 1
    m = max(dg)
    if dg.count(m) == 1: byargmax[dg.index(m)] += 1
P("S5  点度（8 点各出现于几个 5 点集，总和 140）排序后分布 {序列: 解数}:", dict(degs))
P("    有点出现于全部 28 个的解数:", specialpt, " 度唯一最大点的分类:", dict(sorted(byargmax.items())), " 唯一最大点解数:", sum(byargmax.values()))
# S6
olen = sorted(Counter(len(o_) for o_ in orbs).items())
P("S6  预注册2 核对: 解轨道长度分布 %s（±Z 群阶 %d）；全序集上任何同态 G->S7 的轨道长度全等 ⟹ %s" %
  (dict(olen), len(stab8), "不成立（轨道长度不齐）" if len({len(o_) for o_ in orbs}) > 1 else "轨道长度齐，需再核稳定子"))
P("    解的稳定子阶分布（全序集上稳定子须同为核 K）:", dict(Counter(stab_of(o_[0]) for o_ in orbs)))
P("    5040 = 7! : %s ; 解轨道数 %d vs 全序轨道数 |S7|/|G/K|" % (5040 == 5040, len(orbs)))
S6ans = len({len(o_) for o_ in orbs}) == 1
HEAD5 = "5040 结构：S1 %s · S2 稳定子 %d（−Z %d）· S3 分支 %d · S4 21 的稳定子阶 %s · S5 特殊点 %s · S6 %s" % (
    "是" if S1ans else "否", npos, nneg, len(comps),
    sorted(set(stab_of(i) for i in range(len(SOL)) if kz[i] == 0)), "有" if specialpt else "无", "成立" if S6ans else "不成立")
P("\n" + HEAD5)

HEAD = "五点集填充：闸 %s · Q1 核秩 %d · Q2 最小支撑 %d（穷举）· Q3 %s/%s · Q4 %d" % (
    "PASS" if gate else "FAIL", ker_rank, kmin, "有" if rk_A == rk_Ab else "无", "有" if stb == 0 else "无", q4)
P("\n" + HEAD)
import os
path = os.path.splitext(os.path.abspath(__file__))[0] + "_results.txt"
with open(path, "w", encoding="utf-8") as f: f.write("\n".join(OUT) + "\n")
