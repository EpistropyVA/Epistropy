"""试运转（探索）：六字母自己的幺正步进在 k = 0 没有一阶斜率（由反演对称强制：J T_a J = T_aᵀ ⟹ U(−k) = J U(k) J，不说明有无锥）；加上 T₀ 之后呢。

对象同上一份：W_a(θ;k) = exp(−iθ·D_a(k))，D_a(k) = (T_a e^{ik_a} + T_aᵀ e^{−ik_a})/3；T₀ = 同胞内共享恰 2 顶点的邻接块。
  U_移(k)   := W_x W_y W_z
  U(k)      := exp(−iτ·T₀) · W_x W_y W_z ，θ = 3τ 时小 τ 极限即树里的 H(k) = T₀ + Σ(T e^{ik} + Tᵀ e^{−ik})
预注册：
  N1 U_移(k) 的谱是否与 k 无关——读数：不是，随 k 变
读数：有限步（θ = π/2，几个 τ）下各层的一阶斜率。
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

F0 = faces_of(0, 0, 0)
def block(shift):
    B = faces_of(*shift)
    return np.array([[1.0 if len(a & b) == 2 else 0.0 for b in B] for a in F0])
T = [block(s) for s in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
T0 = block((0, 0, 0))
print("T₀ 对称:", np.allclose(T0, T0.T), "· ‖T₀‖² =", int((T0 ** 2).sum()), "（树里 120）· ⟨T₀,T_x⟩ =", float((T0 * T[0]).sum()))

def D(a, k):
    return (T[a] * np.exp(1j * k[a]) + T[a].T * np.exp(-1j * k[a])) / 3
def W(a, k, th):
    d = D(a, k); return np.eye(20) + (np.cos(th) - 1) * (d @ d) - 1j * np.sin(th) * d
def Umove(k, th):
    return W(0, k, th) @ W(1, k, th) @ W(2, k, th)
E0 = {}
def U(k, th, tau):
    if tau not in E0:
        E0[tau] = expm(-1j * tau * T0)
    return E0[tau] @ Umove(k, th)
def phases(M):
    return np.sort(np.angle(np.linalg.eigvals(M)))

rng = np.random.default_rng(3)
ref = phases(Umove(np.zeros(3), np.pi / 2))
n1 = all(np.allclose(phases(Umove(rng.uniform(-3, 3, 3), np.pi / 2)), ref, atol=1e-9) for _ in range(5))
n1b = all(np.allclose(phases(Umove(rng.uniform(-3, 3, 3), 0.4)), phases(Umove(np.zeros(3), 0.4)), atol=1e-9) for _ in range(5))
print("N1 U_移(k) 的谱与 k 无关（θ = π/2，θ = 0.4 各取 5 个 k）:", n1, n1b)

dirs = {'轴': (1, 0, 0), '面对角': (1, 1, 0), '体对角': (1, 1, 1)}
def level_slopes(th, tau, eps=1e-5, tol=1e-6):
    p0 = phases(U(np.zeros(3), th, tau))
    lv = []
    for v in p0:
        if lv and abs(v - lv[-1][0]) < tol: lv[-1][1] += 1
        else: lv.append([v, 1])
    out = {}
    for d, u in dirs.items():
        u = np.array(u, float); u /= np.linalg.norm(u)
        # 简并微扰：在每个简并层内对角化 (U(εu) − U(0)) 的投影，避免排序抵消
        vals, vecs = np.linalg.eig(U(np.zeros(3), th, tau))
        ang = np.angle(vals); res = []
        dU = (U(eps * u, th, tau) - U(-eps * u, th, tau)) / (2 * eps)
        for v, m in lv:
            idx = np.where(np.abs(np.angle(np.exp(1j * (ang - v)))) < 1e-5)[0]
            Q, _ = np.linalg.qr(vecs[:, idx])
            K = Q.conj().T @ (1j * dU @ U(np.zeros(3), th, tau).conj().T) @ Q     # i·dU·U† 的压缩 = −dω/dk 的生成元
            s = np.sort(np.real(np.linalg.eigvals(K)))
            res.append((v, m, [round(float(x), 4) for x in s]))
        out[d] = res
    return lv, out

print("小步对照未执行：三轴分裂步在 τ² 阶把五重层劈成 1+3+1，分组失效；锥速的直接核对见 anatomy_of_the_fivefold_dirac_point.py 的 A2")

for th, tau in ((np.pi / 2, np.pi / 6), (np.pi / 2, 0.3), (np.pi / 2, np.pi / 2), (np.pi / 4, np.pi / 12)):
    lv, out = level_slopes(th, tau)
    print(f"\n===== θ = {th/np.pi:.3f}π , τ = {tau/np.pi:.4f}π · k=0 层（相位/π, 重数）: {[(round(v/np.pi,4), m) for v, m in lv]}")
    for d in dirs:
        shown = [(round(v / np.pi, 4), m, [x for x in s if abs(x) > 1e-3]) for v, m, s in out[d]]
        print(f"   沿{d}: ", [x for x in shown if x[2]])
