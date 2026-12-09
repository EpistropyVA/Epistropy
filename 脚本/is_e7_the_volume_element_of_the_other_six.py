"""Bott 钟 2 ↔ 6 那一格：e₇ 是不是其余 6 个单位的体积元？（v615，V 11-08）

背景：`开放问题` L1050 登记 Bott 对极配对 n↔n+4 只在 0↔4、3↔7 成立，1↔5、2↔6 为空格。
主张（预注册）：Cl_{0,n}（e_i² = −1）中体积元 ω = e₁⋯e_n 满足「ω² = −1 且与全部生成元反交换」
  ⟺ n ≡ 2 (mod 4)，周期 8 内恰 n = 2、6 ⟹ 这两格的体积元就是一个新的虚单位。
  n=2：ℍ，i·j = ±k（一条 Fano 线的第三点）· n=6：八元数左乘 L₁⋯L₆ = ±L₇（e₇ 由其余六个合成）。
载体：八元数由 Cayley–Dickson 自造（不手抄乘法表），基 e₀..e₇，e_i e_j = ±e_{i⊕j}。
证伪臂：
  [F1] 对 n=4：ω² = +1 ⟹ 不是虚单位（应 FAIL「n≡2 mod 4」以外的 n）
  [F2] L₁⋯L₅（五个）≠ ±L_{1⊕…⊕5}（奇数个生成元的积不是单个 L）——应查出不等
"""
import numpy as np
from itertools import combinations
FAILS = []
def check(n, c):
    print(("PASS " if c else "FAIL ") + n)
    if not c: FAILS.append(n)

def cd_mul(a, b):
    n = len(a)
    if n == 1: return a * b
    h = n // 2
    conj = lambda x: np.concatenate([x[:1], -x[1:]]) if len(x) > 1 else x
    a1, a2, b1, b2 = a[:h], a[h:], b[:h], b[h:]
    return np.concatenate([cd_mul(a1, b1) - cd_mul(conj(b2), a2), cd_mul(b2, a1) + cd_mul(a2, conj(b1))])
E = np.eye(8)
L = [np.column_stack([cd_mul(E[i], E[j]) for j in range(8)]) for i in range(8)]
check("e_i e_j = ±e_{i⊕j}（CD 基是 XOR 标号）", all(np.allclose(np.abs(cd_mul(E[i], E[j])), E[i ^ j]) for i in range(8) for j in range(8)))
I8 = np.eye(8)
check("L₁..L₇ 平方为 −1、两两反交换（Cl_{0,7} 在 ℝ⁸ 上的表示）",
      all(np.allclose(L[i] @ L[i], -I8) for i in range(1, 8)) and
      all(np.allclose(L[i] @ L[j] + L[j] @ L[i], 0) for i, j in combinations(range(1, 8), 2)))

def prod(ms):
    out = I8
    for m in ms: out = out @ m
    return out

print("\n[A] 体积元 ω = L_{i1}⋯L_{in}：ω² 与反交换性，n = 1..7（取 e₁..e_n）")
for n in range(1, 8):
    w = prod([L[i] for i in range(1, n + 1)])
    sq = "−1" if np.allclose(w @ w, -I8) else ("+1" if np.allclose(w @ w, I8) else "?")
    anti = all(np.allclose(w @ L[i] + L[i] @ w, 0) for i in range(1, n + 1))
    print(f"  n={n}: ω²={sq} · 与生成元{'反交换' if anti else '不全反交换'} · {'⟹ 新虚单位' if sq == '−1' and anti else ''}")
    check(f"n={n}：新虚单位 ⟺ n≡2 mod 4", (sq == "−1" and anti) == (n % 4 == 2))

print("\n[B] n=2：一条 Fano 线 {i,j,i⊕j}（v615 当场更正：初稿要求在整个 𝕆 上 L_iL_j = ±L_{i⊕j}，21/21 FAIL ——")
print("    八元数不结合，左乘的复合不是左乘。保留为证伪臂 [F3]；成立的是限制在该线张成的 ℍ 上）")
def on_sub(M, N, idx):
    P = np.zeros((8, 8)); P[idx, idx] = 1
    return np.allclose(M @ P, N @ P)
full = sum(np.allclose(L[i] @ L[j], L[i ^ j]) or np.allclose(L[i] @ L[j], -L[i ^ j]) for i, j in combinations(range(1, 8), 2))
sub = sum(on_sub(L[i] @ L[j], L[i ^ j], [0, i, j, i ^ j]) or on_sub(L[i] @ L[j], -L[i ^ j], [0, i, j, i ^ j]) for i, j in combinations(range(1, 8), 2))
print(f"  在整个 𝕆 上成立 {full}/21 · 限制在该线的 ℍ 上成立 {sub}/21")
check("[F3] 整个 𝕆 上：0/21（不结合）", full == 0)
check("限制在线的 ℍ 上：21/21", sub == 21)

print("\n[C] n=6：去掉任一单位 k，其余六个之积 = ±L_k")
for k in range(1, 8):
    six = [L[i] for i in range(1, 8) if i != k]
    w = prod(six)
    s = "+" if np.allclose(w, L[k]) else ("−" if np.allclose(w, -L[k]) else "?")
    print(f"  去掉 e{k}：其余六个之积 = {s}L{k}")
    check(f"六个之积 = ±L_{k}", s in "+−")
w7 = prod([L[i] for i in range(1, 8)])
print("  七个之积 L₁⋯L₇ =", "+I" if np.allclose(w7, I8) else ("−I" if np.allclose(w7, -I8) else "非标量"))

print("\n[F2] 五个之积 L₁⋯L₅ vs ±L_{1⊕2⊕3⊕4⊕5}")
x = 1 ^ 2 ^ 3 ^ 4 ^ 5
w5 = prod([L[i] for i in range(1, 6)])
check(f"[F2] L₁⋯L₅ ≠ ±L_{x}（奇数个之积不是单个单位）", not (np.allclose(w5, L[x]) or np.allclose(w5, -L[x])))

print("\n" + ("0 FAIL" if not FAILS else f"{len(FAILS)} FAIL: {FAILS}"))
