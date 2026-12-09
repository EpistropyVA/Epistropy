# -*- coding: utf-8 -*-
"""D2（对抗读 维 · 模2约化 529/531 · B-7）：21 与 7 照判 28 的尺。

命题：二次型轨道 2（Q ＝ ℓ₁ℓ₂，21 个）≅ 线对 ≅ G/B（旗）且 N(B) ＝ B；轨道 4（Q ＝ ℓ，7 个）≅ 线，
      轨道 5（零集 {0,p}，7 个）≅ 点，N(S₄) ＝ S₄ ⟹ 各自等变双射唯一。
对象：G ＝ GL(3,2) 全 168 元（𝔽₂ 3×3，列位掩码），作用于列向量；二次型按函数 𝔽₂³ → 𝔽₂ 存（64 个两两不同），
      (g·Q)(x) ＝ Q(g⁻¹x)；ℓ_w(x) ＝ ⟨w,x⟩；线 ＝ ker ℓ_w ∖ 0；旗 ＝ (p, L)，p ∈ L。
判法：传递 G-集 X → Y 的等变映射由 x₀ 的像 y 定，y 须满足 Stab(x₀) ⊆ Stab(y)；双射 ⟺ Stab(y) ＝ Stab(x₀)。
      逐对数出「等变双射个数」（＝ |N(H)/H|，若 X ≅ Y；否则 0），并逐元核对给定的显式映射。
预期（先写后跑）：轨道谱 [1,21,28,7,7]；显式映射 ℓ₁ℓ₂ ↦ {ker ℓ₁, ker ℓ₂}、ℓ ↦ ker ℓ、Q_p ↦ p 良定、双射、
      等变违例 0；等变双射个数：轨道2→线对 1 · 线对→旗 1 · 轨道2→旗 1 · 轨道2→点对(边) 1 · 轨道4→线 1 · 轨道5→点 1；
      |N(B)| ＝ 8 ＝ |B| · |N(S₄)| ＝ 24。
FAIL 格（预注册）：任一显式映射等变违例 > 0，或任一处等变双射个数 ≠ 1。
证伪臂：①轨道4→点、轨道5→线 的等变双射个数必须 ＝ 0（点与线是两个不同构的 7 元 G-集）；
        ② 显式映射后接一个固定的非等变标号置换（线标号对换一对）⟹ 等变违例必须 > 0。
"""
import itertools, os
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "are_the_21_and_7_quadratic_form_orbits_the_edges_lines_and_points_results.txt")
LOG = []
def say(s=""):
    print(s); LOG.append(s)

def app(g, v):
    r = 0
    for i in range(3):
        if (v >> i) & 1:
            r ^= g[i]
    return r
def rank3(cols):
    s = set([0])
    for c in cols:
        s |= {x ^ c for x in s}
    return len(s) == 8
G = [g for g in itertools.product(range(1, 8), repeat=3) if rank3(g)]
assert len(G) == 168
def mul(g, h):  # (g h)(v) = g(h(v))
    return tuple(app(g, h[i]) for i in range(3))
def inv(g):
    for h in G:
        if mul(g, h) == (1, 2, 4):
            return h
INV = {g: inv(g) for g in G}

PTS = list(range(1, 8))
def dot(w, x): return bin(w & x).count("1") & 1
def ker(w): return frozenset(x for x in PTS if dot(w, x) == 0)
LINES = sorted({ker(w) for w in PTS}, key=sorted)
assert len(LINES) == 7
FLAGS = [(p, L) for L in LINES for p in sorted(L)]
assert len(FLAGS) == 21
LPAIRS = [frozenset(c) for c in itertools.combinations(LINES, 2)]
PPAIRS = [frozenset(c) for c in itertools.combinations(PTS, 2)]

# ---- quadratic forms as functions (value tuple over x = 0..7)
def qfun(q):  # q = (q11,q22,q33,q12,q13,q23)
    vals = []
    for x in range(8):
        b = [(x >> i) & 1 for i in range(3)]
        v = q[0]*b[0] + q[1]*b[1] + q[2]*b[2] + q[3]*b[0]*b[1] + q[4]*b[0]*b[2] + q[5]*b[1]*b[2]
        vals.append(v & 1)
    return tuple(vals)
QS = sorted({qfun(q) for q in itertools.product((0, 1), repeat=6)})
assert len(QS) == 64
def actQ(g, Q):
    gi = INV[g]
    return tuple(Q[app(gi, x)] for x in range(8))

# actions
def actP(g, p): return app(g, p)
def actL(g, L): return frozenset(app(g, p) for p in L)
def actF(g, f): return (app(g, f[0]), actL(g, f[1]))
def actLP(g, S): return frozenset(actL(g, L) for L in S)
def actPP(g, S): return frozenset(app(g, p) for p in S)

def orbits(X, act):
    seen, orbs = set(), []
    for x in X:
        if x in seen: continue
        o = {act(g, x) for g in G}
        seen |= o; orbs.append(sorted(o))
    return orbs
orbs = orbits(QS, actQ)
def zeros(Q): return [x for x in range(8) if Q[x] == 0]
def is_linear(Q): return all(Q[x ^ y] == Q[x] ^ Q[y] for x in range(8) for y in range(8))
desc = sorted([(len(o), len(zeros(o[0])), is_linear(o[0])) for o in orbs], key=lambda t: (-t[0], t[1]))
say("D2 · 21 与 7 照判 28 的尺")
say(f"轨道（大小, 零集大小, 是否线性）: {desc}")
O2 = next(o for o in orbs if len(o) == 21)
O4 = next(o for o in orbs if len(o) == 7 and is_linear(o[0]))
O5 = next(o for o in orbs if len(o) == 7 and not is_linear(o[0]))
O3 = next(o for o in orbs if len(o) == 28)

# explicit maps
def lf(w): return tuple(dot(w, x) for x in range(8))
def phi2(Q):  # Q = l1 l2 -> {ker l1, ker l2}
    sols = [frozenset((ker(w1), ker(w2))) for w1, w2 in itertools.combinations(PTS, 2)
            if tuple(a & b for a, b in zip(lf(w1), lf(w2))) == Q]
    assert len(sols) == 1, (Q, sols)
    return sols[0]
def lp_to_flag(S):
    L1, L2 = sorted(S, key=sorted)
    p = next(iter(L1 & L2))
    L3 = next(L for L in LINES if p in L and L not in (L1, L2))
    return (p, L3)
def phi4(Q):
    w = [w for w in PTS if lf(w) == Q]; assert len(w) == 1
    return ker(w[0])
def phi5(Q):
    z = [x for x in zeros(Q) if x != 0]; assert len(z) == 1
    return z[0]
def pp_to_flag(S):
    p, q = sorted(S)
    L = frozenset((p, q, p ^ q))
    return (p ^ q, L)

def check_map(X, actX, f, actY, name):
    img = [f(x) for x in X]
    bij = len(set(img)) == len(X)
    viol = sum(f(actX(g, x)) != actY(g, f(x)) for g in G for x in X)
    say(f"  显式映射 {name}: 双射 {bij} · 等变违例 {viol}/{len(G)*len(X)}")
    return bij and viol == 0, viol

def stab(x, act): return frozenset(g for g in G if act(g, x) == x)
def count_equiv_bij(X, actX, Y, actY):
    H = stab(X[0], actX)
    n_maps = sum(1 for y in Y if H <= stab(y, actY))
    n_bij = sum(1 for y in Y if H == stab(y, actY)) if len(X) == len(Y) else 0
    return n_maps, n_bij

res = {}
say("显式映射：")
res["m2"] = check_map(O2, actQ, phi2, actLP, "轨道2 → 线对 (ℓ₁ℓ₂ ↦ {ker ℓ₁, ker ℓ₂})")
res["m2f"] = check_map(LPAIRS, actLP, lp_to_flag, actF, "线对 → 旗 ({L₁,L₂} ↦ (L₁∩L₂, 第三条线))")
res["m4"] = check_map(O4, actQ, phi4, actL, "轨道4 → 线 (ℓ ↦ ker ℓ)")
res["m5"] = check_map(O5, actQ, phi5, actP, "轨道5 → 点 (Q_p ↦ p)")
res["mpp"] = check_map(PPAIRS, actPP, pp_to_flag, actF, "点对(边) → 旗 ({p,q} ↦ (p+q, pq 线))")

say("等变映射 / 等变双射个数（传递 X 的像点枚举）：")
pairs = [("轨道2", O2, actQ, "线对", LPAIRS, actLP), ("线对", LPAIRS, actLP, "旗(G/B)", FLAGS, actF),
         ("轨道2", O2, actQ, "旗(G/B)", FLAGS, actF), ("轨道2", O2, actQ, "点对(边)", PPAIRS, actPP),
         ("轨道4", O4, actQ, "线", LINES, actL), ("轨道5", O5, actQ, "点", PTS, actP),
         ("轨道3(28)", O3, actQ, "轨道3(28)", O3, actQ)]
cnt = {}
for a, X, ax, b, Y, ay in pairs:
    m, bj = count_equiv_bij(X, ax, Y, ay)
    cnt[(a, b)] = bj
    say(f"  {a} → {b}: 等变映射 {m} · 等变双射 {bj}")
arms = [("轨道4", O4, actQ, "点", PTS, actP), ("轨道5", O5, actQ, "线", LINES, actL)]
armcnt = []
for a, X, ax, b, Y, ay in arms:
    m, bj = count_equiv_bij(X, ax, Y, ay)
    armcnt.append(bj)
    say(f"  [证伪臂①] {a} → {b}: 等变映射 {m} · 等变双射 {bj}（应 0）")

B = stab(FLAGS[0], actF)
S4 = stab(1, actP)
def normalizer(H): return [g for g in G if frozenset(mul(mul(g, h), INV[g]) for h in H) == H]
nB, nS4 = len(normalizer(B)), len(normalizer(S4))
S4L = stab(LINES[0], actL)
say(f"|B| = {len(B)} · |N(B)| = {nB} · |S₄(点)| = {len(S4)} · |N(S₄)| = {nS4} · |N(S₄(线))| = {len(normalizer(S4L))}")
conj_pl = any(frozenset(mul(mul(g, h), INV[g]) for h in S4) == S4L for g in G)
say(f"点稳定子 S₄ 与线稳定子 S₄ 共轭？ {conj_pl}（7 元 G-集有两类，同构须逐对判，不白送）")

# arm ②: non-equivariant relabel of lines
swap = {LINES[0]: LINES[1], LINES[1]: LINES[0]}
bad = lambda Q: swap.get(phi4(Q), phi4(Q))
_, v_bad = check_map(O4, actQ, bad, actL, "[证伪臂②] 轨道4 → 线 后接线标号对换")

ok_maps = all(v[0] for v in res.values())
ok_cnt = all(cnt[k] == 1 for k in cnt)
ok_norm = nB == len(B) == 8 and nS4 == 24
arm_ok = all(x == 0 for x in armcnt) and v_bad > 0
verdict = "命题成立" if (ok_maps and ok_cnt and ok_norm) else "命中 FAIL 格"
head = (f"VERDICT D2: {verdict} · 显式映射全等变双射 {ok_maps} · 等变双射个数全 1 {ok_cnt} · N(B)=B {nB==8} · N(S₄)=S₄ {nS4==24}"
        f" · 臂 {'FAIL（预期）' if arm_ok else 'PASS（异常）'}")
with open(OUT, "w", encoding="utf-8") as fh:
    fh.write("\n".join([head] + LOG) + "\n")
print(head)
