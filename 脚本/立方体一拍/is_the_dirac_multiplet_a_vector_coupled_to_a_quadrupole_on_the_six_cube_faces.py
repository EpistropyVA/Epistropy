"""把 12 张含体心面按（四面体 p，轴 a，层 s）重新编号——即「立方体的哪张面 (a,s) 上的哪条对角线 p」——
在这组基下看 Z、E = 3 单态、E = −1 五重态各是什么。

编号：含体心面 {体心, c₁, c₂}，c₁⊕c₂ ∈ {011, 101, 110}；a := 两角点坐标相同的那根轴，s := 该坐标的公共值，p := 四面体宇称。
预注册：
  F1 Z 在含体心面上 ＝ −（同一张立方体面上两条对角线对调）：(p,a,s) ↦ −(1−p,a,s)
  F2 E = −1 五重态整个落在「两条对角线同号相加」或「反号相减」的某一支（报哪支），在六张立方体面上是「全体函数减去常数」
  F3 五重态的「3」＝ 对 s ↔ 1−s 为奇的函数（一个矢量 (v_x,v_y,v_z)）；「2」＝ 为偶且三轴之和为零的函数
  F4 有效算子在这两组基下的 2×3 块 ∝ P_E·diag(u)（逐元比，报比例常数）
  F5 E = 3 单态 ＝ 另一支里的常数函数
  证伪格：F3 若奇偶对不上（3 不是奇函数那边），则「矢量 ⇄ 四极」读法判否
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

lab = {}                                   # (p,a,s) -> 面编号
for n, f in enumerate(F0):
    cs = [v[1:] for v in f if v[0] == 'c']
    if len(cs) == 2:
        same = [i for i in range(3) if cs[0][i] == cs[1][i]]
        assert len(same) == 1
        a = same[0]; s = cs[0][a]; p = sum(cs[0]) % 2
        lab[(p, a, s)] = n
assert len(lab) == 12
order = [(p, a, s) for p in (0, 1) for a in range(3) for s in (0, 1)]
Q = np.zeros((20, 12))
for col, key in enumerate(order):
    Q[lab[key], col] = 1.0

gens = T + [t.T for t in T] + [T0]
ns = null_space(np.vstack([np.kron(np.eye(20), g) - np.kron(g.T, np.eye(20)) for g in gens]), rcond=1e-9)
X = ns[:, 0].reshape(20, 20, order='F'); Y = ns[:, 1].reshape(20, 20, order='F')
C_ = X if not np.allclose(X, np.trace(X) / 20 * np.eye(20), atol=1e-8) else Y
C_ = C_ - np.trace(C_) / 20 * np.eye(20); C_ = (C_ + C_.T) / 2
Z = C_ / np.max(np.abs(np.linalg.eigvalsh(C_)))
Zb = Q.T @ Z @ Q
swap = np.kron(np.array([[0, 1], [1, 0]]), np.eye(6))
f1 = [np.allclose(Zb, sg * swap, atol=1e-9) for sg in (-1, +1)]
print("F1", "PASS" if f1[0] else ("号相反（Z 的整体号随块标号）" if f1[1] else "FAIL"), "· Z|含体心面 = −对调:", f1[0], " = +对调:", f1[1])
zs = -1 if f1[0] else +1

H0 = T0 + sum(t + t.T for t in T)
w, v = np.linalg.eigh(H0)
V5 = v[:, np.isclose(w, -1)]; V3 = v[:, np.isclose(w, 3)]
sym = np.kron(np.array([[1], [1]]) / np.sqrt(2), np.eye(6))       # 两条对角线同号相加
asym = np.kron(np.array([[1], [-1]]) / np.sqrt(2), np.eye(6))     # 反号相减
def weight(V, Bs):
    return float(np.linalg.norm((Q @ Bs).T @ V) ** 2)
print("   五重态权重：同号支", round(weight(V5, sym), 6), "· 反号支", round(weight(V5, asym), 6), "（总 5）")
print("   E=3 单态权重：同号支", round(weight(V3, sym), 6), "· 反号支", round(weight(V3, asym), 6), "（总 1）")
branch, other, bname = (sym, asym, "同号相加") if weight(V5, sym) > 4.999 else (asym, sym, "反号相减")
ok2 = weight(V5, branch) > 4.999
# 六张立方体面上的函数：下标 (a,s) = 2a+s
const = np.ones((6, 1)) / np.sqrt(6)
odd = np.zeros((6, 3)); even0 = np.zeros((6, 3))
for a in range(3):
    odd[2 * a, a], odd[2 * a + 1, a] = 1 / np.sqrt(2), -1 / np.sqrt(2)
    even0[2 * a, a], even0[2 * a + 1, a] = 1 / np.sqrt(2), 1 / np.sqrt(2)
PE = np.eye(3) - np.ones((3, 3)) / 3
ew, ev = np.linalg.eigh(PE); Ebasis3 = ev[:, ew > 0.5]            # 3×2：(1,1,1) 垂面的正交基
evenE = even0 @ Ebasis3                                            # 6×2
five = (Q @ branch).T @ V5                                         # 五重态在该支六面函数里的坐标（6×5）
print("F2", "PASS" if ok2 and np.allclose(const.T @ five, 0, atol=1e-9) and np.linalg.matrix_rank(five, tol=1e-9) == 5 else "FAIL", f"· 五重态整个在「{bname}」支，且与常数函数正交")

Vs = [1j * (t - t.T) for t in T]
Ks = [V5.conj().T @ x @ V5 for x in Vs]
G = null_space(np.vstack([np.kron(np.eye(5), K) + np.kron(K.T, np.eye(5)) for K in Ks]), rcond=1e-10)[:, 0].reshape(5, 5, order='F')
G = (G + G.conj().T) / 2; gw, gv = np.linalg.eigh(G)
three = V5 @ (gv[:, gw > 1e-9] if np.sum(gw > 1e-9) == 3 else gv[:, gw < -1e-9])
two = V5 @ (gv[:, gw > 1e-9] if np.sum(gw > 1e-9) == 2 else gv[:, gw < -1e-9])
c3 = (Q @ branch).T @ three; c2 = (Q @ branch).T @ two
w_3_odd = np.linalg.norm(odd.T @ c3) ** 2; w_3_even = np.linalg.norm(evenE.T @ c3) ** 2
w_2_odd = np.linalg.norm(odd.T @ c2) ** 2; w_2_even = np.linalg.norm(evenE.T @ c2) ** 2
print("F3", "PASS" if np.isclose(w_3_odd, 3) and np.isclose(w_2_even, 2) else "FAIL", f"· 「3」在奇函数（矢量）上权重 {w_3_odd:.6f}/3，在偶零和上 {w_3_even:.6f} · 「2」在偶零和上 {w_2_even:.6f}/2，在奇上 {w_2_odd:.6f}")

# F4：在 (偶零和, 奇) 基下的块
Bq = Q @ branch
vecB = Bq @ odd; quadB = Bq @ evenE                                 # 20×3 · 20×2
rng = np.random.default_rng(2); ok4 = True; ratio = None
for _ in range(3):
    u = rng.normal(size=3)
    Kfull = sum(u[i] * Vs[i] for i in range(3))
    blk = quadB.T @ Kfull @ vecB                                    # 2×3
    target = Ebasis3.T @ np.diag(u)                                 # 2×3 = (P_E diag(u)) 在垂面基下
    r = blk[np.abs(target) > 1e-6] / target[np.abs(target) > 1e-6]
    ok4 &= np.allclose(r, r[0], atol=1e-9); ratio = r[0]
print("F4", "PASS" if ok4 else "FAIL", "· 块 = c·E·diag(u)（E ＝ 零和平面的 2×3 正交归一基），c =", np.round(ratio, 6), " |c|² =", round(float(abs(ratio) ** 2), 6))
c5 = (Q @ other).T @ V3
print("F5", "PASS" if np.isclose(abs(float((const.T @ c5)[0, 0])), 1, atol=1e-9) else "FAIL", "· E=3 单态 = 另一支里的常数函数")
# 读数：同一支里 T₀ 的作用（六面函数上）
T0b = (Q @ branch).T @ T0 @ (Q @ branch)
print("读数：T₀ 在该支六面函数上：奇函数（矢量）本征值", np.round(np.linalg.eigvalsh(odd.T @ T0b @ odd), 4), "· 偶零和", np.round(np.linalg.eigvalsh(evenE.T @ T0b @ evenE), 4), "· 常数", np.round((const.T @ T0b @ const)[0, 0], 4))
