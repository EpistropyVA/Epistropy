"""
对象: F_2^3 的 8 点 0..7 (加法即异或)。A = 7 条 Fano 线 (非零点上 XOR 和为零的三元组)。
  伙伴 B = 点 1..7 上与 A 无公共块的 Steiner 三元系; T = A u B (7 顶点环面); o = T 的 Z-定向 (±)。
  o_b = o 沿平移 x->x^b 的推前 (有序单形按顶点升序, 重排乘置换号)。2-flat = XOR 和为零的 4 点集 (14 个)。
  线定向 lambda = 每条 Fano 线一个循环序 (2^7=128)。W_lambda = 平移延拓: 含 0 的 flat {0,x,y,z}
  取有向四面体 0*(x->y->z), 不含 0 的 flat 取其平移像 (先核良定)。
  八元数线定向 = 按循环序取 e_x e_y=+e_z (及相反号约定) 所得 8 维代数交错的 lambda。
辖域: 仅整数精确计算, 仅此 5 格 (闸 + P1..P4 + D1); 不涉 product 与旧脚本。
预注册:
  闸: 标准伙伴上 sum_b o_b = 2c, c = d W, W = sum eps_F F 唯一, eps=±1。
  P1 伙伴恰 8 个; (伙伴, ±o) 16 组各得一个 W, 两两不同。
  P2 每个 W 在 7 个含 0 的 flat 上等于 o|_A 经 0 作锥; W 平移不变; 即 W = W_lambda, lambda=o|_A。
  P3 这 16 个 lambda 恰是 16 个八元数线定向。
  P4 对全部 128 个 lambda, c_lambda = d W_lambda: "存在伙伴 B 使 c_lambda 限制在 A u B 的 14 张面上闭合"恰对那 16 个成立。
  D1 (证伪格, 预期不成立): 128 个 lambda 都能闭合。
读数: 见同目录 _results.txt。
"""
import itertools, os
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "is_the_two_flat_chain_the_translated_octonion_orientation_results.txt")

def sort_sign(t):
    t = list(t); s = 1
    for i in range(len(t)):
        for j in range(len(t) - 1 - i):
            if t[j] > t[j+1]:
                t[j], t[j+1] = t[j+1], t[j]; s = -s
    return tuple(t), s

def push(chain, b):
    r = {}
    for k, c in chain.items():
        k2, s = sort_sign(tuple(v ^ b for v in k))
        r[k2] = r.get(k2, 0) + s * c
    return {k: c for k, c in r.items() if c}

def boundary(chain):
    r = {}
    for k, c in chain.items():
        for i in range(len(k)):
            f = k[:i] + k[i+1:]
            r[f] = r.get(f, 0) + (-1) ** i * c
    return {k: c for k, c in r.items() if c}

LINES = sorted(t for t in itertools.combinations(range(1, 8), 3) if t[0] ^ t[1] ^ t[2] == 0)
A = set(LINES)
FLATS = [f for f in itertools.combinations(range(8), 4) if f[0]^f[1]^f[2]^f[3] == 0]
ALLTRI = list(itertools.combinations(range(8), 3))

def partners():
    tr = list(itertools.combinations(range(1, 8), 3)); res = []
    def rec(chosen, covered, start):
        if len(chosen) == 7: res.append(frozenset(chosen)); return
        for i in range(start, len(tr)):
            t = tr[i]; ps = [frozenset(p) for p in itertools.combinations(t, 2)]
            if any(p in covered for p in ps): continue
            rec(chosen + [t], covered | set(ps), i + 1)
    rec([], frozenset(), 0)
    return res
STS = partners()
PARTNERS = [B for B in STS if not (B & A)]

def orient(B):
    T = sorted(A | B); o = {T[0]: 1}; stack = [T[0]]
    def ecoef(t, s, e):
        return boundary({t: s}).get(e, 0)
    while stack:
        t = stack.pop(); s = o[t]
        for e in itertools.combinations(t, 2):
            for t2 in T:
                if t2 != t and set(e) <= set(t2):
                    e1 = ecoef(t, s, e); e2 = ecoef(t2, 1, e)
                    s2 = -e1 // e2
                    if t2 in o: assert o[t2] == s2
                    else: o[t2] = s2; stack.append(t2)
    assert len(o) == 14 and not boundary(o)
    return o

def solve_W(c):
    # d W = c, unknown on 14 flats; exact Gaussian elimination
    cols = [boundary({f: 1}) for f in FLATS]
    rows = ALLTRI
    M = [[Fraction(cols[j].get(r, 0)) for j in range(14)] + [Fraction(c.get(r, 0))] for r in rows]
    piv = []; ri = 0
    for j in range(14):
        p = next((i for i in range(ri, len(M)) if M[i][j] != 0), None)
        if p is None: continue
        M[ri], M[p] = M[p], M[ri]
        M[ri] = [x / M[ri][j] for x in M[ri]]
        for i in range(len(M)):
            if i != ri and M[i][j] != 0:
                f = M[i][j]; M[i] = [x - f * y for x, y in zip(M[i], M[ri])]
        piv.append(j); ri += 1
    consistent = all(M[i][14] == 0 for i in range(ri, len(M)))
    unique = len(piv) == 14
    W = {FLATS[j]: M[i][14] for i, j in enumerate(piv)}
    return consistent, unique, W

def lam_to_W(lam):  # lam: dict sorted line -> ±1
    W = {}
    for (x, y, z), s in lam.items():
        V = (0, x, y, z); W[V] = s
    for F in FLATS:
        if 0 in F: continue
        imgs = []
        for a in F:
            V = tuple(sorted(v ^ a for v in F))
            imgs.append(push({V: W[V]}, a))
        assert all(i == imgs[0] for i in imgs), "translation not well-defined"
        W[F] = imgs[0][F]
    return W

def mult_table(lam, conv):
    mul = {}
    for i in range(8): mul[(0, i)] = (1, i); mul[(i, 0)] = (1, i)
    for i in range(1, 8): mul[(i, i)] = (-1, 0)
    for (x, y, z), s in lam.items():
        cyc = (x, y, z) if s == 1 else (x, z, y)
        for r in range(3):
            p, q, w = cyc[r], cyc[(r+1) % 3], cyc[(r+2) % 3]
            mul[(p, q)] = (conv, w); mul[(q, p)] = (-conv, w)
    return mul

def vmul(mul, u, v):
    r = [0]*8
    for i in range(8):
        if u[i]:
            for j in range(8):
                if v[j]:
                    s, k = mul[(i, j)]; r[k] += s*u[i]*v[j]
    return r
def assoc(mul, a, b, c):
    l = vmul(mul, vmul(mul, a, b), c); r = vmul(mul, a, vmul(mul, b, c))
    return [x - y for x, y in zip(l, r)]
E = [[1 if i == j else 0 for j in range(8)] for i in range(8)]
def alternative(mul):
    # 线性化: 结合子在基向量上对前两位、后两位反对称 (x,x,y)=0 且 (y,x,x)=0 对一切 x,y
    for i in range(8):
        for j in range(8):
            for k in range(8):
                a = assoc(mul, E[i], E[j], E[k]); b = assoc(mul, E[j], E[i], E[k])
                if any(x + y for x, y in zip(a, b)): return False
                a = assoc(mul, E[k], E[i], E[j]); b = assoc(mul, E[k], E[j], E[i])
                if any(x + y for x, y in zip(a, b)): return False
    return True

def lam_from_bits(m):
    return {L: (1 if (m >> i) & 1 else -1) for i, L in enumerate(LINES)}

lines_out = []
def rec(name, exp, got, ok):
    lines_out.append(f"{name} · 预期 {exp} · 读数 {got} · {'PASS' if ok else 'FAIL'}")
    return ok

# ---- 闸 ----
std = sorted(PARTNERS, key=lambda B: sorted(B))[0]
def sumo(o):
    tot = {}
    for b in range(8):
        for k, c in push(o, b).items(): tot[k] = tot.get(k, 0) + c
    return {k: c for k, c in tot.items() if c}
def gate_one(B, sg):
    o = {k: sg * v for k, v in orient(B).items()}
    S = sumo(o)
    ev = all(v % 2 == 0 for v in S.values())
    c = {k: v // 2 for k, v in S.items()}
    cons, uniq, W = solve_W(c)
    eps = all(abs(v) == 1 and v.denominator == 1 for v in W.values())
    return o, ev, cons, uniq, eps, W, c, len(S)
o0, ev, cons, uniq, eps, W0, c0, n0 = gate_one(std, 1)
gate_ok = ev and cons and uniq and eps and len(W0) == 14 and n0 == 56
rec("闸(标准伙伴 %s)" % (sorted(std),), "sum o_b=2c(56面均偶), c=dW, W唯一, eps=±1",
    f"偶={ev} 可解={cons} 唯一={uniq} eps±1={eps} 支撑面数={n0}", gate_ok)

# ---- P1 ----
Ws = []; data = []
allgate = True
for B in PARTNERS:
    for sg in (1, -1):
        o, ev, cons, uniq, eps, W, c, n = gate_one(B, sg)
        allgate &= (ev and cons and uniq and eps)
        Wi = {F: int(v) for F, v in W.items()}
        Ws.append(tuple(sorted(Wi.items()))); data.append((B, sg, o, Wi))
p1 = len(STS) == 30 and len(PARTNERS) == 8 and len(Ws) == 16 and len(set(Ws)) == 16 and allgate
rec("P1", "STS=30, 伙伴=8, 16个W两两不同(且16组皆过闸)",
    f"STS={len(STS)} 伙伴={len(PARTNERS)} 不同W={len(set(Ws))}/16 全过闸={allgate}", p1)

# ---- P2 ----
cone_ok = 0; inv_ok = 0; eqlam = 0; lam_set = set()
for B, sg, o, W in data:
    lam = {L: o[L] for L in LINES}
    lam_set.add(tuple(lam[L] for L in LINES))
    if all(W.get((0,) + L, 0) == lam[L] for L in LINES): cone_ok += 1
    if all(push(W, b) == {k: v for k, v in W.items() if v} for b in range(8)): inv_ok += 1
    if lam_to_W(lam) == W: eqlam += 1
p2 = cone_ok == 16 and inv_ok == 16 and eqlam == 16
rec("P2", "16/16 锥限制吻合, 16/16 平移不变, 16/16 W=W_lambda(lambda=o|_A)",
    f"锥={cone_ok}/16 平移不变={inv_ok}/16 W=W_lambda={eqlam}/16", p2)

# ---- P3 ----
alt = {}
for conv in (1, -1):
    alt[conv] = {m for m in range(128) if alternative(mult_table(lam_from_bits(m), conv))}
bits16 = {sum(1 << i for i, v in enumerate(l) if v == 1) for l in lam_set}
p3 = len(lam_set) == 16 and any(bits16 == alt[c] and len(alt[c]) == 16 for c in alt)
rec("P3", "16个lambda = 16个八元数线定向",
    f"交错数(e_xe_y=+e_z)={len(alt[1])} 交错数(e_xe_y=-e_z)={len(alt[-1])} 集合相等: +号={bits16==alt[1]} -号={bits16==alt[-1]}", p3)

# ---- P4 / D1 ----
good = set()
for m in range(128):
    c = boundary(lam_to_W(lam_from_bits(m)))
    assert len(c) == 56 and all(abs(v) == 1 for v in c.values())
    for B in PARTNERS:
        res = {k: c[k] for k in (A | B)}
        if not boundary(res): good.add(m); break
p4 = good == bits16 and len(good) == 16
rec("P4", "可闭合的lambda恰为那16个", f"可闭合={len(good)}/128 与16个o|_A相同={good==bits16} 与八元数集相同={good==alt[1]}", p4)
rec("D1", "128个lambda都可闭合 (预期不成立)", f"{len(good)}/128 可闭合 -> {'成立' if len(good)==128 else '不成立'}", len(good) != 128)

with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines_out) + "\n")
print("\n".join(lines_out))
