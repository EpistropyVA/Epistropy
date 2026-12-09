# -*- coding: utf-8 -*-
"""136 = C(17,2) = C(16,2) + 1*16 : 锥/联接计数核对（一次性件，产出被本次普查消费）。
臂：
 A1 手算例：C(17,2), C(16,2), dim Sym2/Λ2(R^16), 256, H~0(S0;F2)
 A2 f-多项式：Δ^15 * {apex} 的面数 (1+t)^16 (1+t) 第 t^2 系数 = C(16,2)*1 + C(16,1)*1
 A3 Λ2(R^16 ⊕ L) = Λ2(R^16) ⊕ R^16⊗L 维数 = 136 = dim Sym2(R^16)
 A4 等变性：Sym2(R^16) vs Λ2(R^16⊕R) 在 S_16 置换 / 符号翻转下的迹（同维不同表示？）
     另：Sym2(R^16) vs 置换表示 R[C({1..17},2)]（S_16 下）迹
 A5 F2 约化同调：锥 apex*16点 · 悬挂 S0*16点 · K_17 一维骨架（rank∂1 / Z1）
 证伪臂 F：若 A4 中 Sym2 与 Λ2(R^17) 在置换 (12) 下迹相等 ⟹ "同维即同表示" 不能被本脚本区分 ⟹ 记 FAIL
"""
from itertools import combinations, combinations_with_replacement
from math import comb
import numpy as np

out = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)

# A1
n = 16
P("== A1 手算例 ==")
P("C(17,2)", comb(17, 2), "C(16,2)", comb(16, 2), "C(16,2)+16", comb(16, 2) + 16)
sym = len(list(combinations_with_replacement(range(n), 2)))
alt = len(list(combinations(range(n), 2)))
P("dim Sym2(R16)", sym, "dim Λ2(R16)", alt, "和", sym + alt, "16^2", n * n)
# H~0(S0;F2): S0 两点，augmented ∂0: C0=F2^2 -> F2, rank 1 ⟹ H~0 = 2-1 = 1
P("H~0(S0;F2) =", 2 - 1)
a1 = (comb(17, 2) == 136 == comb(16, 2) + 16) and sym == 136 and alt == 120 and sym + alt == 256
P("A1", "PASS" if a1 else "FAIL")

# A2 f-polynomial (含空面)
def polymul(a, b):
    r = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            r[i + j] += x * y
    return r
f15 = [comb(16, k) for k in range(17)]       # Δ^15 含空面: (1+t)^16
cone = polymul(f15, [1, 1])                   # * {apex}: (1+t)
P("== A2 f-多项式 ==")
P("(1+t)^16(1+t) 系数 t^0,t^1,t^2 =", cone[:3], " = C(17,k)?", cone[:3] == [comb(17, k) for k in range(3)])
P("t^2 系数拆账: C(16,2)*[t^0 of (1+t)] + C(16,1)*[t^1 of (1+t)] =", comb(16, 2) * 1, "+", 16 * 1)
a2 = cone[2] == 136
P("A2", "PASS" if a2 else "FAIL")

# A3
P("== A3 Λ2(V⊕L) ==")
P("dim Λ2(R17) =", comb(17, 2), "= Λ2(R16)", comb(16, 2), "+ R16⊗L", 16 * 1)

# A4 traces
P("== A4 等变性（迹） ==")
def trace_sym2(g_perm, g_sign):
    # basis e_i e_j (i<=j), g: e_i -> s_i e_{p(i)}
    t = 0
    for i, j in combinations_with_replacement(range(n), 2):
        a, b = sorted((g_perm[i], g_perm[j]))
        if (a, b) == (i, j):
            t += g_sign[i] * g_sign[j]
    return t
def trace_alt2(g_perm, g_sign, m):
    t = 0
    for i, j in combinations(range(m), 2):
        a, b = g_perm[i], g_perm[j]
        if {a, b} == {i, j}:
            t += g_sign[i] * g_sign[j] * (1 if a == i else -1)
    return t
def trace_perm_pairs17(g_perm):
    t = 0
    for i, j in combinations(range(17), 2):
        if {g_perm[i], g_perm[j]} == {i, j}:
            t += 1
    return t
idp = list(range(17))
sw = idp[:]; sw[0], sw[1] = 1, 0              # (12) 置换
ones = [1] * 17
flip = ones[:]; flip[0] = -1                  # e_1 -> -e_1
for name, p, s in [("id", idp, ones), ("(12)", sw, ones), ("flip e1", idp, flip)]:
    ts = trace_sym2(p, s)
    ta = trace_alt2(p, s, 17)                 # Λ2(R16 ⊕ R)，第 17 坐标平凡
    tp = trace_perm_pairs17(p) if s == ones else None
    P(f"{name:8s} tr Sym2(R16)={ts:4d}  tr Λ2(R16⊕R)={ta:4d}  tr R[C(17,2)]={tp}")
ts12, ta12 = trace_sym2(sw, ones), trace_alt2(sw, ones, 17)
F = "PASS" if ts12 != ta12 else "FAIL"
P("证伪臂 F（(12) 下 Sym2 与 Λ2(R17) 迹不等 ⟹ 同维不同 S16 表示）", F, ts12, ta12)
P("Sym2(R16) ≅ R[C(17,2)] as S16-置换表示（(12) 迹相等）:", ts12 == trace_perm_pairs17(sw))

# A5 F2 reduced homology
def rank_f2(M):
    M = M.copy() % 2; r = 0; rows, cols = M.shape
    for c in range(cols):
        piv = None
        for i in range(r, rows):
            if M[i, c]: piv = i; break
        if piv is None: continue
        M[[r, piv]] = M[[piv, r]]
        for i in range(rows):
            if i != r and M[i, c]: M[i] ^= M[r]
        r += 1
        if r == rows: break
    return r
def graph_reduced_betti(V, E):
    # augmented: C1 -> C0 -> F2
    d1 = np.zeros((len(V), len(E)), dtype=np.uint8)
    idx = {v: k for k, v in enumerate(V)}
    for k, (a, b) in enumerate(E):
        d1[idx[a], k] = 1; d1[idx[b], k] = 1
    r1 = rank_f2(d1) if E else 0
    h0 = (len(V) - 1) - r1          # ker ε / im ∂1
    h1 = len(E) - r1
    return h0, h1, r1
pts = list(range(16))
P("== A5 F2 约化同调 ==")
cV = pts + ["a"]; cE = [(i, "a") for i in pts]
P("锥 a*16点       (H~0,H~1,rank∂1) =", graph_reduced_betti(cV, cE))
sV = pts + ["N", "S"]; sE = [(i, "N") for i in pts] + [(i, "S") for i in pts]
P("悬挂 S0*16点    (H~0,H~1,rank∂1) =", graph_reduced_betti(sV, sE), " 期望 H~1 = H~0(S0)·H~0(16点) = 1·15")
kV = list(range(17)); kE = list(combinations(kV, 2))
P("K17 一维骨架    (H~0,H~1,rank∂1) =", graph_reduced_betti(kV, kE), " 136 = rank∂1 + dim Z1")

with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(out) + "\n")
