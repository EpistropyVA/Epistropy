"""树里 H(k) = T₀ + Σ(T_i e^{ik_i} + T_iᵀ e^{−ik_i}) 在 E₀ = −1 的五重 Dirac 点，拆开看它是什么。

预注册：
  A1 H(0) 谱 = 树里 §2.7.1：3, −1(×5), −3(×6), 1±2√2(各×3), 7±2√7(各×1)        —— 对象没搭错的闸
  A2 一阶有效算子 K(u) = P·(Σ u_i·i(T_i − T_iᵀ))·P 的非零本征值² = 「diag(u_x²,u_y²,u_z²) 压到 (1,1,1) 的垂面」的两个本征值
       （即树里 v±² = [1 ± √(1−3e₂)]/3 的另一种写法；任取 4 个 u 比）
  A3 五重空间 = 2 ⊕ 3 二部：存在与 u 无关的劈分，K(u) 在其上纯反对角（按轴编号的验证在 `is_the_dirac_multiplet…`）
  A4 五重空间整个住在 𝒜 的一块里（E₁ 或 E₂），另一块的五重点在 k = (π,π,π)
  证伪格：A2 若不等 ⟹ 「垂面压缩」读法判否；A4 若劈成 4+1／3+2 ⟹ 「两块 = 两个谷」判否
"""
import itertools
import numpy as np
from scipy.linalg import null_space

def faces_of(i, j, k):
    bc = ('bc', i, j, k); even, odd = [], []
    for dx, dy, dz in itertools.product((0, 1), repeat=3):
        v = ('c', i + dx, j + dy, k + dz)
        (even if (dx + dy + dz) % 2 == 0 else odd).append(v)
    out = []
    for tet in (even, odd):
        for combo in itertools.combinations([bc] + tet, 3):
            out.append(frozenset(combo))
    return out
F0 = faces_of(0, 0, 0)
def block(shift):
    B = faces_of(*shift)
    return np.array([[1.0 if len(a & b) == 2 else 0.0 for b in B] for a in F0])
T = [block(s) for s in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
T0 = block((0, 0, 0))
def H(k):
    return T0 + sum(T[i] * np.exp(1j * k[i]) + T[i].T * np.exp(-1j * k[i]) for i in range(3))

ev = np.sort(np.linalg.eigvalsh(H(np.zeros(3))))
want = np.sort([3] + [-1] * 5 + [-3] * 6 + [1 + 2 * 2 ** .5] * 3 + [1 - 2 * 2 ** .5] * 3 + [7 + 2 * 7 ** .5, 7 - 2 * 7 ** .5])
print("A1", "PASS" if np.allclose(ev, want) else "FAIL", np.round(ev, 4))

w, v = np.linalg.eigh(H(np.zeros(3)))
P5 = v[:, np.isclose(w, -1)]                       # 20×5
V = [1j * (T[i] - T[i].T) for i in range(3)]
def K(u):
    return P5.conj().T @ sum(u[i] * V[i] for i in range(3)) @ P5
PE = np.eye(3) - np.ones((3, 3)) / 3
rng = np.random.default_rng(1); ok2 = True
for _ in range(4):
    u = rng.normal(size=3); u /= np.linalg.norm(u)
    lam2 = np.sort(np.linalg.eigvalsh(K(u)) ** 2)[::-1]          # 两对 + 一个 0
    comp = np.sort(np.linalg.eigvalsh(PE @ np.diag(u ** 2) @ PE))[::-1][:2]
    ok2 &= np.allclose(lam2[[0, 2]], comp, atol=1e-10) and np.allclose(lam2[4], 0, atol=1e-10)
print("A2", "PASS" if ok2 else "FAIL", "（锥速² = diag(u²) 在 (1,1,1) 垂面上的压缩谱）")

# A3: 找与 u 无关的对合 G（5×5，G² = 1），与全部 K(e_i) 反对易
Ks = [K(np.eye(3)[i]) for i in range(3)]
rows = []
for Ki in Ks:
    # 线性条件 G·Ki + Ki·G = 0，对 vec(G)
    rows.append(np.kron(np.eye(5), Ki) + np.kron(Ki.T, np.eye(5)))
ns = null_space(np.vstack(rows), rcond=1e-10)
print("A3 与三个 K_i 全反对易的 5×5 矩阵空间维数:", ns.shape[1])
if ns.shape[1] >= 1:
    G = ns[:, 0].reshape(5, 5, order='F')
    _i = np.argmax(np.abs(G)); G = G * (np.conj(G.flat[_i]) / abs(G.flat[_i]))   # 乘相位使最大模元素为实数
    G = (G + G.conj().T) / 2
    g = np.linalg.eigvalsh(G); g = g / np.max(np.abs(g))
    print("   其（归一后）本征值:", np.round(g, 4), "⟹ 劈分", int(np.sum(g > 0.5)), "|", int(np.sum(g < -0.5)), "· 零", int(np.sum(np.abs(g) < 1e-6)))
    wg, vg = np.linalg.eigh(G)
    big = vg[:, np.sign(wg) == np.sign(wg[np.argmax(np.abs(wg) * (np.bincount((np.sign(wg) > 0).astype(int), minlength=2)[(np.sign(wg) > 0).astype(int)] == 3))])] if False else None
    pos, neg = vg[:, wg > 1e-9], vg[:, wg < -1e-9]
    three, two = (pos, neg) if pos.shape[1] == 3 else (neg, pos)
    if three.shape[1] == 3 and two.shape[1] == 2:
        u = np.array([0.3, -0.5, 0.81]); u /= np.linalg.norm(u)
        Bm = two.conj().T @ K(u) @ three                    # 2×3
        BtB = Bm.conj().T @ Bm                              # 3×3
        # 3 那边若按轴编号：存在基使 BᵀB = diag(u) P_E diag(u)
        target = np.diag(u) @ PE @ np.diag(u)
        print("   BᵀB 的谱:", np.round(np.sort(np.linalg.eigvalsh(BtB)), 6), "· diag(u)·P_E·diag(u) 的谱:", np.round(np.sort(np.linalg.eigvalsh(target)), 6))
        diag_blocks_zero = np.allclose(two.conj().T @ K(u) @ two, 0, atol=1e-10) and np.allclose(three.conj().T @ K(u) @ three, 0, atol=1e-10)
        print("   K 在 2|3 上纯反对角:", diag_blocks_zero)

# A4: 中心对合 Z（与七生成元全对易的 20×20 实矩阵空间 = span{I, Z}）
gens = T + [t.T for t in T] + [T0]
rows = [np.kron(np.eye(20), g_) - np.kron(g_.T, np.eye(20)) for g_ in gens]
ns = null_space(np.vstack(rows), rcond=1e-9)
print("A4 交换子维数:", ns.shape[1], "（树里 2）")
if ns.shape[1] == 2:
    X = ns[:, 0].reshape(20, 20, order='F'); Y = ns[:, 1].reshape(20, 20, order='F')
    C = X if not np.allclose(X, np.trace(X) / 20 * np.eye(20), atol=1e-8) else Y
    C = C - np.trace(C) / 20 * np.eye(20); C = (C + C.T) / 2
    cw = np.linalg.eigvalsh(C); Z = C / np.max(np.abs(cw))
    E1 = (np.eye(20) + Z) / 2
    print("   Z² = I:", np.allclose(Z @ Z, np.eye(20), atol=1e-8), "· rank E₁ =", int(round(np.trace(E1))))
    d1 = np.real(np.trace(P5.conj().T @ E1 @ P5))
    print(f"   五重点（k=0）在 E₁ 里的维数: {d1:.6f} ，在 E₂ 里: {5 - d1:.6f}")
    Q = np.array([np.pi] * 3)
    wq, vq = np.linalg.eigh(H(Q)); P5q = vq[:, np.isclose(wq, -1)]
    print(f"   k=(π,π,π) 处 E=−1 的重数: {P5q.shape[1]} ，在 E₁ 里的维数: {np.real(np.trace(P5q.conj().T @ E1 @ P5q)):.6f}")
    # 每块各自的 k=0 谱
    for nm, E in (("E₁", E1), ("E₂", np.eye(20) - E1)):
        wE, vE = np.linalg.eigh(E); Bs = vE[:, wE > 0.5]
        print(f"   {nm} 块 H(0) 谱:", np.round(np.sort(np.linalg.eigvalsh(Bs.T @ H(np.zeros(3)) @ Bs)), 4))
