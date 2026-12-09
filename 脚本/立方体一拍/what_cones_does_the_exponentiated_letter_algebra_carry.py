"""试运转（探索，无预注册主张）：把边界层析 §2.1 的六字母自己指数化成幺正步进，看它带什么锥。

对象：D_a(k) := (T_a·e^{ik_a} + T_aᵀ·e^{−ik_a})/3（a = x,y,z；T_a 照 build_T 重建）。
  由树里两条恒等式 T_a² = 0、T_aT_aᵀT_a = 9T_a ⟹ D_a³ = D_a（本征值 0, ±1），D_a² = P_a + P′_a 与 k 无关
  ⟹ W_a(θ; k) := exp(−iθ·D_a(k)) = 1 + (cos θ − 1)·D_a² − i·sin θ·D_a(k)   最近邻、幺正
步进：U(k) := W_x·W_y·W_z（次序可换）。读数：k = 0 处本征相位的简并结构；各简并层沿 轴／面对角／体对角 的一阶斜率（速度）。
闸（只保对象没搭错）：C1 三恒等式 · C2 D³ = D · C3 闭式 = 矩阵指数 · C4 U 幺正。
k = 0 处零斜率由反演对称强制，不说明有无锥
"""
import itertools
import numpy as np
from scipy.linalg import expm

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

def block(shift):
    A, B = faces_of(0, 0, 0), faces_of(*shift)
    return np.array([[1.0 if len(a & b) == 2 else 0.0 for b in B] for a in A])

T = [block(s) for s in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
c1 = all(np.allclose(t @ t, 0) and np.allclose(t @ t.T @ t, 9 * t) for t in T)

def D(a, k):
    return (T[a] * np.exp(1j * k[a]) + T[a].T * np.exp(-1j * k[a])) / 3

def W(a, k, th):
    d = D(a, k)
    return np.eye(20) + (np.cos(th) - 1) * (d @ d) - 1j * np.sin(th) * d

def U(k, th, order=(0, 1, 2)):
    out = np.eye(20, dtype=complex)
    for a in order:
        out = out @ W(a, k, th)
    return out

k0 = np.array([0.3, -0.7, 1.1])
c2 = all(np.allclose(np.linalg.matrix_power(D(a, k0), 3), D(a, k0)) for a in range(3))
c3 = all(np.allclose(W(a, k0, 0.37), expm(-1j * 0.37 * D(a, k0))) for a in range(3))
Uk = U(k0, np.pi / 2)
c4 = np.allclose(Uk @ Uk.conj().T, np.eye(20))
print("C1–C4:", c1, c2, c3, c4)
print("D_a 本征值重数（0, +1, −1）:", [int(np.sum(np.isclose(np.linalg.eigvalsh(D(0, k0)), v))) for v in (0, 1, -1)])

def phases(M):
    return np.sort(np.angle(np.linalg.eigvals(M)))

def levels(vals, tol=1e-7):
    out = []
    for v in vals:
        if out and abs(v - out[-1][0]) < tol:
            out[-1][1] += 1
        else:
            out.append([v, 1])
    return out

dirs = {'轴': (1, 0, 0), '面对角': (1, 1, 0), '体对角': (1, 1, 1), '一般': (3, 1, 2)}
for th, tag in ((np.pi / 2, "θ = π/2（整条件步）"), (np.pi / 4, "θ = π/4"), (0.2, "θ = 0.2（小步）")):
    print(f"\n===== {tag} · 次序 xyz =====")
    lv = levels(phases(U(np.zeros(3), th)))
    print("k=0 本征相位（值/π, 重数）:", [(round(v / np.pi, 5), m) for v, m in lv])
    eps = 1e-4
    for d, u in dirs.items():
        u = np.array(u, float); u /= np.linalg.norm(u)
        p_plus = phases(U(eps * u, th)); p_minus = phases(U(np.zeros(3), th))
        slopes = (p_plus - p_minus) / eps
        # 按 k=0 的层归组
        out = []; idx = 0
        for v, m in lv:
            s = np.sort(np.round(slopes[idx:idx + m], 4)); idx += m
            nz = [float(x) for x in s if abs(x) > 1e-3]
            out.append((round(v / np.pi, 4), m, nz))
        print(f"  沿{d}: ", [(v, m, nz) for v, m, nz in out if nz])

print("\n===== 次序奇偶（θ = π/2，沿体对角，各层非零斜率）=====")
u = np.ones(3) / np.sqrt(3); eps = 1e-4
for order in ((0, 1, 2), (0, 2, 1)):
    lv = levels(phases(U(np.zeros(3), np.pi / 2, order)))
    sl = (phases(U(eps * u, np.pi / 2, order)) - phases(U(np.zeros(3), np.pi / 2, order))) / eps
    print("  次序", ''.join('xyz'[a] for a in order), ": 层", [(round(v / np.pi, 4), m) for v, m in lv], "· 非零斜率", sorted({round(float(x), 4) for x in sl if abs(x) > 1e-3}))
