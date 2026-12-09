"""另一个谷：Γ·H(k)·Γ = H(k + (π,π,π)) 是否作为算子恒等式成立；k = (π,π,π) 处 E = −1 五重态是否就是 Γ 乘 k = 0 的五重态。
预注册：V1 恒等式对 5 个随机 k 成立 · V2 两个五重空间经 Γ 互为像（投影相等）
证伪格：把 Γ 换成过体心反演的面置换 ⟹ V1 应 FAIL
"""
import itertools
import numpy as np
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
F0 = faces_of(0, 0, 0); fidx = {f: n for n, f in enumerate(F0)}
def block(shift):
    B = faces_of(*shift)
    return np.array([[1.0 if len(a & b) == 2 else 0.0 for b in B] for a in F0])
T = [block(s) for s in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]; T0 = block((0, 0, 0))
H = lambda k: T0 + sum(T[i] * np.exp(1j * k[i]) + T[i].T * np.exp(-1j * k[i]) for i in range(3))
G = np.diag([1.0] * 10 + [-1.0] * 10)
Q = np.array([np.pi] * 3); rng = np.random.default_rng(0)
v1 = all(np.allclose(G @ H(k) @ G, H(k + Q)) for k in rng.uniform(-3, 3, (5, 3)))
def P5(k):
    w, v = np.linalg.eigh(H(k)); V = v[:, np.isclose(w, -1)]; return V @ V.conj().T, V.shape[1]
P0, n0 = P5(np.zeros(3)); PQ, nq = P5(Q)
print("V1", "PASS" if v1 else "FAIL", "· V2", "PASS" if n0 == nq == 5 and np.allclose(G @ P0 @ G, PQ) else "FAIL")
inv = np.zeros((20, 20))
for n, f in enumerate(F0):
    g = frozenset(v if v[0] == 'bc' else ('c',) + tuple(1 - x for x in v[1:]) for v in f); inv[fidx[g], n] = 1
print("证伪臂（Γ 换成反演置换）恒等式:", all(np.allclose(inv @ H(k) @ inv.T, H(k + Q)) for k in rng.uniform(-3, 3, (5, 3))), "（应为 False）")
