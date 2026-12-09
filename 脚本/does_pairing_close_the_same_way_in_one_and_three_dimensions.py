"""校验成对在 1D 与 3D 是同一条号规则吗：两组 S⁰ 配对拼成闭回路 ／ 两份环面拷贝沿共享面对消。

对象（域 𝔽₈ ＝ 𝔽₂[t]/(t³＋t²＋1)，元素按多项式基记作 0..7；加法即逐位异或，与基无关）：
  1D：6 点 𝔽₈∖𝔽₂；三个对合 a(x) ＝ x＋1 · m(x) ＝ 1/x · t ＝ a∘m∘a（`互洽（二）` `⟦锚:两个S0三条边⟧`），各为 6 点上的完美配对。
      ℤ 定向：每组配对的边一律从一侧指向另一侧，侧取 Tr(x) ∈ 𝔽₂（三对合皆交换两侧，下方 P0 核）。
  3D：握手环面 T ＝ F ∪ m(F)（F ＝ 加法线），拷贝 T ⊕ b；握手一对 ＝ T 与 T ⊕ 1（平移量为域的 1，即 a）。
      e₇ ＝ 域的 1（T 中）· e₇′ ＝ 0（T ⊕ 1 中，即 a(1)）。

预注册（先写预期再算；整数精确）：
P0 a、m、t 在 6 点上两两不交、各为完美配对，且每条边跨两侧（Tr 不同）
P1 1D 号规则：三组配对两两之并皆为一条 6-圈；s ∈ {±1}³ 使 Σ s_i M_i 为 ℤ-闭链者 0 个；每对 (i, j) 恰在 s_i ＝ −s_j 时闭合；能一致定号的最大组数 2
P2 链接：T 中 e₇ 的链接边集 ＝ a ∪ t；T ⊕ 1 中 e₇′ 的链接边集 ＝ a ∪ m；两者共用的恰是 a
P3 3D 号规则复现（同 `do_eight_cones_close_only_with_weight_parity_signs.py` R1）：握手一对 (T, T ⊕ 1) 共享 2 张面且要求反号
证伪格（预期 FAIL）：
Q1「a ∪ m ∪ t 某种 ±1 定号是 ℤ-闭链」—— 应不成立
Q2「T 中 e₇ 的链接 ＝ a ∪ m」—— 应不成立（那是 0 的链接）
结果后补（R*，非预注册）：握手一对共享的 2 张面的顶点、边各属哪组配对；它们与 a 的关系。
辖域：𝔽₈ 这一载体；1D 指 6 点上的配对图，3D 指 𝔽₂³ 八份平移像中的握手一对。
"""
import itertools

def gmul(x, y):
    r = 0
    for i in range(3):
        if (y >> i) & 1:
            r ^= x << i
    for d in (4, 3):
        if (r >> d) & 1:
            r ^= 0b1101 << (d - 3)
    return r
inv = {x: next(y for y in range(1, 8) if gmul(x, y) == 1) for x in range(1, 8)}
def tr(x):
    return (x ^ gmul(x, x) ^ gmul(gmul(x, x), gmul(x, x))) & 1  # Tr ∈ {0,1}：x＋x²＋x⁴ 落在 𝔽₂
SIX = [x for x in range(2, 8)]
def a(x): return x ^ 1
def m(x): return inv[x]
def t(x): return a(m(a(x)))
def matching(f):
    return {tuple(sorted((x, f(x)))) for x in SIX}
M = {'a': matching(a), 'm': matching(m), 't': matching(t)}
lines = []

p0 = all(len(M[k]) == 3 and all(f(x) != x for x in SIX) for k, f in (('a', a), ('m', m), ('t', t)))
p0 &= not (M['a'] & M['m']) and not (M['a'] & M['t']) and not (M['m'] & M['t'])
p0 &= all(tr(u) != tr(v) for k in M for u, v in M[k])
lines.append(f"P0 · 预期: 三组两两不交的完美配对，每边跨 Tr 两侧 · 读数: {p0} · {'PASS' if p0 else 'FAIL'}")

def orient(e):
    u, v = e
    return (u, v) if tr(u) == 1 else (v, u)   # 从 Tr＝1 一侧指向 Tr＝0 一侧
def bd(chain):
    out = {}
    for (u, v), c in chain.items():
        out[v] = out.get(v, 0) + c; out[u] = out.get(u, 0) - c
    return {k: x for k, x in out.items() if x}
def comb(signs):
    ch = {}
    for k, s in signs.items():
        for e in M[k]:
            ch[orient(e)] = ch.get(orient(e), 0) + s
    return ch
def is_6cycle(edges):
    deg = {}
    for u, v in edges:
        deg[u] = deg.get(u, 0) + 1; deg[v] = deg.get(v, 0) + 1
    if sorted(deg.values()) != [2] * 6:
        return False
    adj = {x: [] for x in deg}
    for u, v in edges:
        adj[u].append(v); adj[v].append(u)
    seen, st = set(), [next(iter(adj))]
    while st:
        x = st.pop()
        if x in seen: continue
        seen.add(x); st += adj[x]
    return len(seen) == 6
pairs = [('a', 'm'), ('a', 't'), ('m', 't')]
cyc = all(is_6cycle(M[i] | M[j]) for i, j in pairs)
pair_rule = all((not bd(comb({i: 1, j: -1}))) and bd(comb({i: 1, j: 1})) for i, j in pairs)
triple = [s for s in itertools.product((1, -1), repeat=3) if not bd(comb(dict(zip('amt', s))))]
best = max(k for k in (1, 2, 3) if any(not bd(comb(dict(zip(sub, s)))) for sub in itertools.combinations('amt', k)
                                         for s in itertools.product((1, -1), repeat=k)) or k == 1)
p1 = cyc and pair_rule and not triple and best == 2
lines.append(f"P1 · 预期: 两两之并皆 6-圈；每对反号才闭；三组闭合 0；最大一致 2 · 读数: 6-圈 {cyc} · 对规则 {pair_rule} · 三组闭合 {len(triple)} · 最大 {best} · {'PASS' if p1 else 'FAIL'}")

# 3D
F = sorted({tuple(sorted(s)) for s in itertools.combinations(range(1, 8), 3) if s[0] ^ s[1] ^ s[2] == 0})
G = sorted({tuple(sorted(inv[x] for x in s)) for s in F})
T = F + G
T1 = sorted({tuple(sorted(x ^ 1 for x in s)) for s in T})
def link_edges(faces, v):
    return {tuple(sorted(x for x in f if x != v)) for f in faces if v in f}
L1 = link_edges(T, 1)
L0 = link_edges(T1, 0)
p2 = L1 == (M['a'] | M['t']) and L0 == (M['a'] | M['m']) and (L1 & L0) == M['a']
lines.append(f"P2 · 预期: e₇ 链接 ＝ a∪t，e₇′ 链接 ＝ a∪m，共用恰 a · 读数: {L1 == (M['a'] | M['t'])} · {L0 == (M['a'] | M['m'])} · 交 ＝ a：{(L1 & L0) == M['a']} · {'PASS' if p2 else 'FAIL'}")

def sort_sign(tup):
    tl = list(tup); s = 1
    for i in range(len(tl)):
        for j in range(len(tl) - 1 - i):
            if tl[j] > tl[j + 1]:
                tl[j], tl[j + 1] = tl[j + 1], tl[j]; s = -s
    return tuple(tl), s
def bd2(f): return {f[:i] + f[i+1:]: (-1) ** i for i in range(3)}
o = {T[0]: 1}
ch = True
while ch:
    ch = False
    for f in T:
        if f in o: continue
        for g, sg in list(o.items()):
            c = set(f) & set(g)
            if len(c) == 2:
                e = tuple(sorted(c)); o[f] = -sg * bd2(g)[e] * bd2(f)[e]; ch = True; break
o1 = {}
for f, c in o.items():
    tt, s = sort_sign(tuple(x ^ 1 for x in f)); o1[tt] = c * s
shared = sorted(set(o) & set(o1))
req = {-o[f] * o1[f] for f in shared}
p3 = len(shared) == 2 and req == {-1}
lines.append(f"P3 · 预期: 握手一对共享 2 面、要求反号 · 读数: 共享 {shared} · 要求 {sorted(req)} · {'PASS' if p3 else 'FAIL'}")

q1 = bool(triple)
lines.append(f"Q1 · 预期: 命题「三组配对某定号成闭链」不成立 · 读数: 成立＝{q1} · {'PASS（证伪格按预期 FAIL）' if not q1 else 'FAIL（证伪格没破）'}")
q2 = L1 == (M['a'] | M['m'])
lines.append(f"Q2 · 预期: 命题「e₇ 链接 ＝ a∪m」不成立 · 读数: 成立＝{q2} · {'PASS（证伪格按预期 FAIL）' if not q2 else 'FAIL（证伪格没破）'}")

# R*：握手一对共享面
def which(e):
    return [k for k in M if tuple(sorted(e)) in M[k]] or ['不属三组配对（同侧）']
rows = []
for f in shared:
    es = [tuple(sorted(p)) for p in itertools.combinations(f, 2)]
    rows.append(f"{f}: 边属 {[ (e, which(e)) for e in es ]} · 含 𝔽₂ 点 {[x for x in f if x in (0, 1)]} · a(f) ＝ {tuple(sorted(a(x) for x in f))}")
lines.append("R1 · 结果后补 · 握手一对共享面：" + " ‖ ".join(rows))
print("\n".join(lines))
