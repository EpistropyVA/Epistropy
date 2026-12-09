"""立方体八个角点上的 Clifford 扭群代数 Cl(0,3)（Fano机制 §3：e_x e_y = (−1)^{f(x,y)} e_{x⊕y}，f 取重排计数）
里，两分量步进是不是其中一块；两块的标签是不是手征；(ω, Γ₈, Lᵢ) 的对易型是不是 (γ₅, β, αᵢ)。

对象：ℝ⁸ 以 𝔽₂³ 为指标；生成元 g₁,g₂,g₃ ↔ 100,010,001，g_i² = −1，异指标反交换；L_i := 左乘 g_i。
  ω := L₁L₂L₃（体积元，指标 111 = e₇）· Γ := (−1)^{Hamming 重}（次数对合）
  步进 U(k) := exp(L₁k_x/2)·exp(L₂k_y/2)·exp(L₃k_z/2)
预注册：
  B1 L_i² = −I，两两反交换；ω² = +I，与三个 L_i 全对易；ω 把指标 b 送到 b⊕111
  B2 ω = ±1 两块各 4 维；块内 L₃ = ∓L₁L₂（即 (g₁,g₂,g₃) 在两块里是左手／右手的四元数三元组）
  B3 Γ L_i Γ = −L_i ，Γ ω Γ = −ω ⟹ (ω, Γ, L_i) 的型 = [ω,L]=0 · {Γ,L}=0 · {Γ,ω}=0（Dirac 的 γ₅, β, αᵢ）
  B4 U(k) 与 ω 对易；限制到 ω = ±1 块，本征相位满足 ω = +1 块取 +s_xs_ys_z，ω = −1 块取 −（cos φ = c_xc_yc_z ± s_xs_ys_z；两块 = 两手征；c,s 取 k/2）
  B5 把三个因子的次序换成奇置换，两块的 ∓ 对调
  证伪格：B4 若两块给同一个号，则「块 = 手征」判否
"""
import itertools
import numpy as np
from scipy.linalg import expm

idx = list(itertools.product((0, 1), repeat=3))           # b = (b1,b2,b3)
pos = {b: n for n, b in enumerate(idx)}
def mul_sign(a, b):
    # 单项式 g^a · g^b 的重排号（把 b 的因子按升序插入）与平方号（g_i² = −1）
    s = 0
    for i in range(3):
        if b[i]:
            s += sum(a[j] for j in range(i + 1, 3))        # 越过 a 中下标更大的因子
            if a[i]: s += 1                                # g_i² = −1
    return -1 if s % 2 else 1
def L(a):
    M = np.zeros((8, 8))
    for b in idx:
        c = tuple(x ^ y for x, y in zip(a, b))
        M[pos[c], pos[b]] = mul_sign(a, b)
    return M
Ls = [L((1, 0, 0)), L((0, 1, 0)), L((0, 0, 1))]
I8 = np.eye(8)
b1 = all(np.allclose(M @ M, -I8) for M in Ls) and all(np.allclose(Ls[i] @ Ls[j], -Ls[j] @ Ls[i]) for i in range(3) for j in range(i))
om = Ls[0] @ Ls[1] @ Ls[2]
b1 &= np.allclose(om @ om, I8) and all(np.allclose(om @ M, M @ om) for M in Ls)
perm_ok = all(abs(om[pos[tuple(1 - x for x in b)], pos[b]]) == 1 for b in idx)
print("B1", "PASS" if b1 and perm_ok else "FAIL", "· ω 即 b ↦ b⊕111（带号）:", perm_ok)

w, v = np.linalg.eigh((om + om.T) / 2)
blocks = {+1: v[:, w > 0.5], -1: v[:, w < -0.5]}
b2 = blocks[1].shape[1] == 4 and blocks[-1].shape[1] == 4
hand = {}
for sgn, Bq in blocks.items():
    r = lambda M: Bq.T @ M @ Bq
    hand[sgn] = +1 if np.allclose(r(Ls[2]), r(Ls[0] @ Ls[1])) else (-1 if np.allclose(r(Ls[2]), -r(Ls[0] @ Ls[1])) else 0)
print("B2", "PASS" if b2 and set(hand.values()) == {1, -1} else "FAIL", "· 块 ω=+1: L₃ =", hand[1], "·L₁L₂ ； 块 ω=−1: L₃ =", hand[-1], "·L₁L₂")

G = np.diag([(-1) ** sum(b) for b in idx]).astype(float)
b3 = all(np.allclose(G @ M @ G, -M) for M in Ls) and np.allclose(G @ om @ G, -om)
print("B3", "PASS" if b3 else "FAIL", "（[ω,L]=0 · {Γ,L}=0 · {Γ,ω}=0）")

def U(k, order=(0, 1, 2)):
    out = I8
    for a in order:
        out = out @ expm(Ls[a] * k[a] / 2)
    return out
rng = np.random.default_rng(5)
def signs(order):
    res = {}
    for sgn, Bq in blocks.items():
        ok = {+1: True, -1: True}
        for _ in range(6):
            k = rng.uniform(-2, 2, 3)
            Ub = Bq.T @ U(k, order) @ Bq
            cph = np.real(np.linalg.eigvals(Ub))          # cos φ（成对）
            c, s = np.cos(k / 2), np.sin(k / 2)
            for e in (+1, -1):
                ok[e] &= np.allclose(cph, c.prod() + e * s.prod(), atol=1e-10)
        res[sgn] = [e for e in ok if ok[e]]
    return res
k = rng.uniform(-2, 2, 3)
comm = np.allclose(U(k) @ om, om @ U(k))
r_xyz = signs((0, 1, 2)); r_xzy = signs((0, 2, 1))
print("B4", "PASS" if comm and r_xyz[1] != r_xyz[-1] and len(r_xyz[1]) == 1 else "FAIL", "· 次序 xyz：块 ω=+1 的 sss 号", r_xyz[1], "，块 ω=−1 的", r_xyz[-1])
print("B5", "PASS" if r_xzy[1] == r_xyz[-1] and r_xzy[-1] == r_xyz[1] else "FAIL", "· 次序 xzy：块 ω=+1 的 sss 号", r_xzy[1], "，块 ω=−1 的", r_xzy[-1])
# 读数：偶重角点（000 与三个面对角点）在左乘下是否闭成 ℍ
even = [b for b in idx if sum(b) % 2 == 0]
closed = all(sum(tuple(x ^ y for x, y in zip(a, b))) % 2 == 0 for a in even for b in even)
print("读数：偶重四点", even, "乘法封闭:", closed, "· 各自平方的号:", [mul_sign(b, b) for b in even])
