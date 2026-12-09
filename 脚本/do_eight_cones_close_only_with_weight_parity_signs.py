"""八份拷贝的锥只在按重量奇偶取号时合成闭 3-链吗（锥顶由排除法钉死）

对象：握手环面 T ＝ F ∪ m(F)（𝔽₈ ＝ 𝔽₂[t]/(t³＋t²＋1)，F ＝ 𝔽₈^* 上的加法线，m(x) ＝ 1/x，
     即 `谱序列` §5.2 记号），顶点即 𝔽₂³ 的 7 个非零点（3 位整数）。
     八份拷贝 T_b ＝ T ⊕ b（b ∈ 𝔽₂³，逐点异或），顶点 ＝ 𝔽₂³ ∖ {b}。
     o ＝ T 的一个 ℤ-定向（±1 系数，14 面）；o_b ＝ o 经 x ↦ x ⊕ b 推前（有序单形按置换号换算）。
     锥 b ∗ T_b：锥顶排首，∂(b ∗ z) ＝ z（z 为闭链）。

预注册（先写预期再算；整数精确）：
P0 排除法：对每份拷贝 b，𝔽₂³ 中不是 T_b 顶点的点恰一个，即 b 自身 ⟹ 锥顶无可选（8/8）
P1 前提：56 个三元组（C(8,3)）每个恰被两份拷贝覆盖（与 `互洽（二）` `⟦锚:mod2握手可定向⟧`「56/56 张张恰覆盖两次」同一读数，复现闸）
P2 全局闭合：s ∈ {±1}⁸ 使 Σ_b s_b o_b ＝ 0（每张共享面两侧对消 ⟺ 3-链 Σ s_b (b ∗ T_b) 为闭链）的解恰 2 个
P3 那 2 个解 ＝ ±ε，ε(b) ＝ (−1)^{wt b}（重量奇偶）
P4 ε(b) ＝ det(ρ_b)，ρ_b ＝ x ↦ x ⊕ b 在立方体坐标 ℝ³ 里的实现（x_i ↦ 1 − x_i 对 b_i ＝ 1 的各轴）；
   ρ_b 把绕 111 轴的 Frobenius 转动 R 共轭成 R_b，R_b 与 R 转向相反 ⟺ det ρ_b ＝ −1（8/8）
证伪格（预期 FAIL）：
Q1「8 份同号（s ≡ ＋1）即闭合」—— 应不成立
Q2「任意 s 皆闭合」—— 应不成立（256 中只 2 个）

结果后补（非预注册，探索读数，标 R*）：
R1 每对拷贝（28 对）在两张共享面上对号的要求是否一致，要求为何
R2 能一致定号的最大拷贝子集大小；𝔽₂ 上 Σ_b T_b 是否为零
R3 同号相加的差额：Σ_b o_b 是否为 2c，c 是否为 14 个 2-flat 四面体带号和的边界
读法：P2/P3 判死。每对拷贝都要求反号（R1）⟹ K₈ 上不可二着色 ⟹ ℤ 上 8 个锥合不成闭 3-链，𝔽₂ 上合得成；
     失败不在任何一对之内，在整体上。辖域：𝔽₂³ 八份平移像（T 取 F ∪ m(F)，握手轨道；8 个握手环面经 GL(3,2) 等变，同读数），
     ℤ 系数，锥为抽象单纯锥；W³ 的几何拷贝只在同奇偶对之间共享面，是另一载体，不并账。
"""
import itertools
from fractions import Fraction

# 𝔽₈ 乘法，模 t³+t²+1（0b1101）
def gmul(a, b):
    r = 0
    for i in range(3):
        if (b >> i) & 1:
            r ^= a << i
    for d in (4, 3):
        if (r >> d) & 1:
            r ^= 0b1101 << (d - 3)
    return r
inv = {x: next(y for y in range(1, 8) if gmul(x, y) == 1) for x in range(1, 8)}
F = sorted({tuple(sorted(t)) for t in itertools.combinations(range(1, 8), 3) if t[0] ^ t[1] ^ t[2] == 0})
G = sorted({tuple(sorted(inv[x] for x in t)) for t in F})
assert len(F) == 7 and len(G) == 7 and not set(F) & set(G)
T = F + G
edges = {}
for f in T:
    for e in itertools.combinations(f, 2):
        edges[e] = edges.get(e, 0) + 1
assert len(edges) == 21 and set(edges.values()) == {2}, "T 不是闭曲面"

def bd(s):
    return {s[:i] + s[i+1:]: (-1) ** i for i in range(len(s))}

def sort_sign(t):
    t = list(t); sgn = 1
    for i in range(len(t)):
        for j in range(len(t) - 1 - i):
            if t[j] > t[j+1]:
                t[j], t[j+1] = t[j+1], t[j]; sgn = -sgn
    return tuple(t), sgn

# T 的 ℤ-定向（BFS 传播）
o = {T[0]: 1}
changed = True
while changed:
    changed = False
    for f in T:
        if f in o:
            continue
        for g, sg in list(o.items()):
            com = set(f) & set(g)
            if len(com) == 2:
                e = tuple(sorted(com))
                o[f] = -sg * bd(g)[e] * bd(f)[e]
                changed = True
                break
def chain_bd(c):
    out = {}
    for s, a in c.items():
        for f, b in bd(s).items():
            out[f] = out.get(f, 0) + a * b
    return {k: v for k, v in out.items() if v}
assert chain_bd(o) == {}, "o 不是闭链"

def push(c, b):
    out = {}
    for s, a in c.items():
        t, sg = sort_sign(tuple(x ^ b for x in s))
        out[t] = out.get(t, 0) + a * sg
    return out
O = {b: push(o, b) for b in range(8)}
lines = []

# P0
p0 = all([x for x in range(8) if x not in {v for f in O[b] for v in f}] == [b] for b in range(8))
lines.append(f"P0 · 预期: 每份拷贝在 𝔽₂³ 中唯一的非顶点即自身 b（8/8） · 读数: {p0} · {'PASS' if p0 else 'FAIL'}")

# P1
cover = {}
for b in range(8):
    for s in O[b]:
        cover[s] = cover.get(s, 0) + 1
p1 = len(cover) == 56 and set(cover.values()) == {2}
lines.append(f"P1 · 预期: 56 个三元组各被两份拷贝覆盖 · 读数: 覆盖 {len(cover)} 个，重数集 {sorted(set(cover.values()))} · {'PASS' if p1 else 'FAIL'}")

# P2, P3
def total(sv):
    out = {}
    for b in range(8):
        for s, a in O[b].items():
            out[s] = out.get(s, 0) + sv[b] * a
    return {k: v for k, v in out.items() if v}
sols = [sv for sv in itertools.product((1, -1), repeat=8) if not total(sv)]
eps = tuple((-1) ** bin(b).count('1') for b in range(8))
neg = tuple(-x for x in eps)
p2 = len(sols) == 2
p3 = set(sols) == {eps, neg}
lines.append(f"P2 · 预期: 256 种拷贝号中闭合解恰 2 个 · 读数: {len(sols)} 个 · {'PASS' if p2 else 'FAIL'}")
lines.append(f"P3 · 预期: 解 ＝ ±(−1)^wt(b) · 读数: {sols} · {'PASS' if p3 else 'FAIL'}")
# 3-链闭合直接核（锥顶排首）
if sols:
    V = {}
    for b in range(8):
        for s, a in O[b].items():
            t, sg = sort_sign((b,) + s)
            V[t] = V.get(t, 0) + sols[0][b] * a * sg
    V = {k: v for k, v in V.items() if v}
    closed3 = chain_bd(V) == {}
    lines.append(f"P2′ · 3-链 Σ s_b(b∗T_b) 直接核：∂ ＝ 0：{closed3} · 非零四面体 {len(V)} 个 · 系数集 {sorted(set(V.values()))}")

# P4
def refl(b):
    return [[(-1) ** ((b >> (2 - i)) & 1) if i == j else 0 for j in range(3)] for i in range(3)]
def det3(M):
    return (M[0][0]*(M[1][1]*M[2][2]-M[1][2]*M[2][1]) - M[0][1]*(M[1][0]*M[2][2]-M[1][2]*M[2][0])
            + M[0][2]*(M[1][0]*M[2][1]-M[1][1]*M[2][0]))
def mm(A, B):
    return [[sum(A[i][k]*B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
R = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]   # 绕 111 的 120° 坐标轮换
def sense(M):
    # 转向：取与 111 正交的 u，看 (u, Mu) 与 111 的三重积号
    u = [1, -1, 0]; Mu = [sum(M[i][k]*u[k] for k in range(3)) for i in range(3)]
    cr = [u[1]*Mu[2]-u[2]*Mu[1], u[2]*Mu[0]-u[0]*Mu[2], u[0]*Mu[1]-u[1]*Mu[0]]
    return 1 if sum(cr) > 0 else -1
ok4 = True
for b in range(8):
    P = refl(b); Rb = mm(mm(P, R), P)   # P⁻¹ ＝ P
    # R_b 的转轴 ＝ P·111；在该轴上量转向
    axis = [sum(P[i][k] for k in range(3)) for i in range(3)]
    u = [1, -1, 0] if abs(axis[2]) else [1, 0, -1]
    Mu = [sum(Rb[i][k]*u[k] for k in range(3)) for i in range(3)]
    proj = sum(u[i]*axis[i] for i in range(3)) / 3
    u = [u[i] - proj*axis[i] for i in range(3)]
    Mu = [sum(Rb[i][k]*u[k] for k in range(3)) for i in range(3)]
    cr = [u[1]*Mu[2]-u[2]*Mu[1], u[2]*Mu[0]-u[0]*Mu[2], u[0]*Mu[1]-u[1]*Mu[0]]
    s_b = 1 if sum(cr[i]*axis[i] for i in range(3)) > 0 else -1
    s_0 = sense(R)
    flipped = (s_b != s_0)
    ok4 &= (det3(P) == eps[b]) and (flipped == (det3(P) == -1))
lines.append(f"P4 · 预期: ε(b) ＝ det ρ_b，且 ρ_b R ρ_b 绕其轴转向反 ⟺ det ＝ −1（8/8） · 读数: {ok4} · {'PASS' if ok4 else 'FAIL'}")

q1 = not total((1,) * 8)
lines.append(f"Q1 · 预期: 命题「8 份同号即闭合」不成立 · 读数: 成立＝{q1} · {'PASS（证伪格按预期 FAIL）' if not q1 else 'FAIL（证伪格没破）'}")
q2 = len(sols) == 256
lines.append(f"Q2 · 预期: 命题「任意号皆闭合」不成立 · 读数: 成立＝{q2} · {'PASS（证伪格按预期 FAIL）' if not q2 else 'FAIL（证伪格没破）'}")
# R1 / R2（结果后补）
req = {}
for b in range(8):
    for b2 in range(b + 1, 8):
        sh = set(O[b]) & set(O[b2])
        req[(b, b2)] = {-O[b][t] * O[b2][t] for t in sh}
uni = set().union(*req.values())
lines.append(f"R1 · 结果后补 · 28 对每对共享面数 {sorted({len(set(O[a]) & set(O[c])) for a, c in req})} · 对内要求一致 {all(len(v) == 1 for v in req.values())} · 要求值集 {sorted(uni)}（−1 ＝ 两份须反号）")
best = 0
for k in range(1, 9):
    for sub in itertools.combinations(range(8), k):
        ok = any(all(sv[i] * sv[j] in req[(sub[i] if sub[i] < sub[j] else sub[j], sub[j] if sub[i] < sub[j] else sub[i])] for i in range(k) for j in range(i + 1, k))
                 for sv in itertools.product((1, -1), repeat=k))
        if ok:
            best = max(best, k)
mod2 = all(v % 2 == 0 for v in total((1,) * 8).values())
lines.append(f"R2 · 结果后补 · 能一致定号的最大拷贝子集 {best} 份 · 𝔽₂ 上 Σ_b T_b ＝ 0：{mod2}")
# R3（结果后补，探索读数）：同号相加的差额
tot = total((1,) * 8)
c = {k: v // 2 for k, v in tot.items()}
flats = [q for q in itertools.combinations(range(8), 4) if q[0] ^ q[1] ^ q[2] ^ q[3] == 0]
def bd3(q): return {q[:i] + q[i+1:]: (-1) ** i for i in range(4)}
eps_ok = all(len({c[f] * sg for f, sg in bd3(q).items()}) == 1 for q in flats)
W = {q: next(iter({c[f] * sg for f, sg in bd3(q).items()})) for q in flats} if eps_ok else {}
V3 = {}
for b in range(8):
    for f, a_ in O[b].items():
        tq, sg = sort_sign((b,) + f)
        V3[tq] = V3.get(tq, 0) + a_ * sg
for q, e in W.items():
    V3[q] = V3.get(q, 0) - 2 * e
V3 = {k: v for k, v in V3.items() if v}
lines.append(f"R3 · 结果后补 · Σ_b o_b 系数集 {sorted(set(tot.values()))}（56 面）· c ＝ ½Σ 为 ℤ-闭链 {chain_bd(c) == {}} · c ＝ ∂(Σ ε_F F)，F 遍 14 个 2-flat 四面体、ε_F ＝ ±1 一致 {eps_ok} · Σ_b(b∗T_b) − 2W 为闭 3-链 {chain_bd(V3) == {}}")
# R4（结果后补）：八个锥对 70 个 4 点集的覆盖
from collections import Counter
cov = Counter(); coef4 = {}
for b in range(8):
    for f, a_ in O[b].items():
        tq, sg = sort_sign((b,) + f); cov[tq] += 1; coef4[tq] = coef4.get(tq, 0) + a_ * sg
isflat = lambda q: q[0] ^ q[1] ^ q[2] ^ q[3] == 0
N = {q: v for q, v in coef4.items() if not isflat(q)}
r4 = (len(cov) == 70 and all(cov[q] == (4 if isflat(q) else 1) for q in cov)
      and all(coef4[q] == 4 * W[q] for q in W) and set(N.values()) <= {1, -1}
      and chain_bd(N) == {k: -2 * v for k, v in chain_bd(dict(W)).items()})
lines.append(f"R4 · 结果后补 · 锥盖 4 点集 {len(cov)}/70 · flat 各 4 次、非 flat 各 1 次、flat 系数 ＝ 4ε_F、∂N ＝ −2∂W：{r4}")
print("\n".join(lines))
