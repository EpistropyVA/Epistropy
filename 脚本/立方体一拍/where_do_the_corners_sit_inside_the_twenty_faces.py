"""试运转（探索）：八个角点在 20 张面里住在哪——纯角点面、𝒟、Z、五重点各自怎么坐。

面的编号（build_T 的次序）：偶四面体 0..5 含体心（体心 ＋ 两个同宇称角点 ＝ 该四面体的一条棱），6..9 纯角点（四面体的一张面 ↔ 它不含的那个角点）；
奇四面体 10..15 含体心，16..19 纯角点。C := 8 张纯角点面的张成；Bc := 12 张含体心面的张成。
读数：
  E1 Z 是否保 C；Z|_C 的 4×4 非对角块是否 = (过体心反演的置换) − ½·全 1 阵（树里 §2.4.10），即 反演 ∘ 4 阶 Hadamard
  E2 𝒟（六字母公共核）与 C 的关系：dim(𝒟∩C)、主角余弦
  E3 T₀ 在 C 上：是否每个四面体内 = 全 1 − 单位（K₄，谱 3, −1, −1, −1）
  E4 H(0) 的 E = 3 态与 E = −1 五重态在 C／Bc 上的权重；五重空间的「3」那边是不是一个四面体四张纯角点面上「和为零」的三个模式
闸：H(0) 谱（同上一份 A1）。
"""
import itertools
import numpy as np
from scipy.linalg import null_space, subspace_angles

def faces_of(i, j, k):
    bc = ('bc', i, j, k); even, odd = [], []
    for dx, dy, dz in itertools.product((0, 1), repeat=3):
        v = ('c', i + dx, j + dy, k + dz)
        (even if (dx + dy + dz) % 2 == 0 else odd).append(v)
    out = []
    for tet in (even, odd):
        for combo in itertools.combinations([bc] + tet, 3):
            out.append(frozenset(combo))
    return out, even, odd
F0, EVEN, ODD = faces_of(0, 0, 0)
def block(shift):
    B = faces_of(*shift)[0]
    return np.array([[1.0 if len(a & b) == 2 else 0.0 for b in B] for a in F0])
T = [block(s) for s in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
T0 = block((0, 0, 0))
pure = [n for n, f in enumerate(F0) if all(v[0] == 'c' for v in f)]
withbc = [n for n in range(20) if n not in pure]
print("纯角点面编号:", pure, "· 含体心面:", withbc)
H0 = T0 + sum(t + t.T for t in T)
w, v = np.linalg.eigh(H0)
print("闸 H(0) 谱含 3(×1)、−1(×5):", int(np.sum(np.isclose(w, 3))), int(np.sum(np.isclose(w, -1))))

# Z
gens = T + [t.T for t in T] + [T0]
ns = null_space(np.vstack([np.kron(np.eye(20), g) - np.kron(g.T, np.eye(20)) for g in gens]), rcond=1e-9)
X = ns[:, 0].reshape(20, 20, order='F'); Y = ns[:, 1].reshape(20, 20, order='F')
C_ = X if not np.allclose(X, np.trace(X) / 20 * np.eye(20), atol=1e-8) else Y
C_ = C_ - np.trace(C_) / 20 * np.eye(20); C_ = (C_ + C_.T) / 2
Z = C_ / np.max(np.abs(np.linalg.eigvalsh(C_)))

mix = np.abs(Z[np.ix_(pure, withbc)]).max()
print("\nE1 Z 的（纯角点 × 含体心）块最大元:", round(float(mix), 10), "⟹ Z 保 C:", mix < 1e-9)
ZC = Z[np.ix_(pure, pure)]
print("   Z|_C（行列按 偶四面体 4 张 | 奇四面体 4 张）:\n", np.round(ZC, 3))
missing = {}
for n in pure:
    tet = EVEN if n < 10 else ODD
    missing[n] = [c for c in tet if c not in F0[n]][0][1:]
print("   每张纯角点面不含的角点:", {n: missing[n] for n in pure})
ap = lambda c: tuple(1 - x for x in c)
Pi = np.array([[1.0 if missing[a] == ap(missing[b]) else 0.0 for b in pure[4:]] for a in pure[:4]])
M = ZC[:4, 4:]
for sgn in (+1, -1):
    print(f"   非对角块 = {sgn:+d}·(Π_反演 − ½J₄):", np.allclose(M, sgn * (Pi - 0.5 * np.ones((4, 4))), atol=1e-9))
print("   对角块为零:", np.allclose(ZC[:4, :4], 0, atol=1e-9) and np.allclose(ZC[4:, 4:], 0, atol=1e-9))

# 𝒟
Dsp = null_space(np.vstack(T + [t.T for t in T]), rcond=1e-10)
Cb = np.eye(20)[:, pure]
ang = subspace_angles(Dsp, Cb)
print("\nE2 dim 𝒟 =", Dsp.shape[1], "· 𝒟 与 C 的主角余弦:", np.round(np.cos(ang), 4))
print("   𝒟 的向量在 C／Bc 上的权重占比:", round(float(np.linalg.norm(Dsp[pure, :]) ** 2 / 8), 4), "/", round(float(np.linalg.norm(Dsp[withbc, :]) ** 2 / 8), 4))

print("\nE3 T₀ 在 C 上:\n", T0[np.ix_(pure, pure)].astype(int))

# E4
for E, name in ((3, "E = 3"), (-1, "E = −1 五重")):
    V = v[:, np.isclose(w, E)]
    wc = np.linalg.norm(V[pure[:4], :]) ** 2, np.linalg.norm(V[pure[4:], :]) ** 2, np.linalg.norm(V[withbc[:6], :]) ** 2, np.linalg.norm(V[withbc[6:], :]) ** 2
    print(f"\nE4 {name}（{V.shape[1]} 维）权重：偶四面体纯角点 {wc[0]:.4f} · 奇四面体纯角点 {wc[1]:.4f} · 偶含体心 {wc[2]:.4f} · 奇含体心 {wc[3]:.4f}")
    if V.shape[1] == 1:
        print("   向量:", np.round(V[:, 0] / np.max(np.abs(V[:, 0])), 3))
V5 = v[:, np.isclose(w, -1)]
Vs = [1j * (t - t.T) for t in T]
Ks = [V5.conj().T @ x @ V5 for x in Vs]
G = null_space(np.vstack([np.kron(np.eye(5), K) + np.kron(K.T, np.eye(5)) for K in Ks]), rcond=1e-10)[:, 0].reshape(5, 5, order='F')
G = (G + G.conj().T) / 2; gw, gv = np.linalg.eigh(G)
three = V5 @ (gv[:, gw > 1e-9] if np.sum(gw > 1e-9) == 3 else gv[:, gw < -1e-9])
two = V5 @ (gv[:, gw > 1e-9] if np.sum(gw > 1e-9) == 2 else gv[:, gw < -1e-9])
for nm, S in (("「3」那边", three), ("「2」那边", two)):
    wc = [np.linalg.norm(S[idx, :]) ** 2 for idx in (pure[:4], pure[4:], withbc[:6], withbc[6:])]
    print(f"   {nm} 权重：偶纯角点 {wc[0]:.4f} · 奇纯角点 {wc[1]:.4f} · 偶含体心 {wc[2]:.4f} · 奇含体心 {wc[3]:.4f}")
    for lab, idx in (("偶纯角点", pure[:4]), ("奇纯角点", pure[4:])):
        sub = S[idx, :]
        if np.linalg.norm(sub) > 1e-8:
            print(f"      在{lab}四张面上各列之和（和为零 ⟺ 0）:", np.round(np.abs(sub.sum(axis=0)), 6))
