"""20 维面空间在 k = 0 的全部本征态认领：每个能级属 Z 的哪块、住在含体心面还是纯角点面、是立方点群 O_h 的哪个不可约表示。

对象同前（build_T 的 20 张面）。O_h 48 元 = 带号置换矩阵 M，作用在角点上 x ↦ M(x − ½) + ½，体心不动，面随顶点走。
闸：G1 48 个面置换全与 H(0) 对易、与 Z 对易 · G2 各能级的不可约分解重数为非负整数且维数相符
读数：一张表。另报：含体心面 12 维按（两对角线和／差）×（前后面奇／偶）的四格里各是什么表示。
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
F0 = faces_of(0, 0, 0); fidx = {f: n for n, f in enumerate(F0)}
def block(shift):
    B = faces_of(*shift)
    return np.array([[1.0 if len(a & b) == 2 else 0.0 for b in B] for a in F0])
T = [block(s) for s in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
T0 = block((0, 0, 0))
H0 = T0 + sum(t + t.T for t in T)
pure = [n for n, f in enumerate(F0) if all(v[0] == 'c' for v in f)]
withbc = [n for n in range(20) if n not in pure]

gens = T + [t.T for t in T] + [T0]
ns = null_space(np.vstack([np.kron(np.eye(20), g) - np.kron(g.T, np.eye(20)) for g in gens]), rcond=1e-9)
X = ns[:, 0].reshape(20, 20, order='F'); Y = ns[:, 1].reshape(20, 20, order='F')
C_ = X if not np.allclose(X, np.trace(X) / 20 * np.eye(20), atol=1e-8) else Y
C_ = C_ - np.trace(C_) / 20 * np.eye(20); C_ = (C_ + C_.T) / 2
Z = C_ / np.max(np.abs(np.linalg.eigvalsh(C_)))
# 钉号：含体心面 12 张（按 is_the_dirac_multiplet… 的 (p,a,s) 编号法）上 Z 的块若等于 +对调 就令 Z := −Z，再断言 = −对调
_lab = {}
for n, f in enumerate(F0):
    cs = [x[1:] for x in f if x[0] == 'c']
    if len(cs) == 2:
        a = [i for i in range(3) if cs[0][i] == cs[1][i]][0]
        _lab[(sum(cs[0]) % 2, a, cs[0][a])] = n
_swap = np.zeros((20, 20))
for a in range(3):
    for s_ in (0, 1):
        _swap[_lab[(0, a, s_)], _lab[(1, a, s_)]] = _swap[_lab[(1, a, s_)], _lab[(0, a, s_)]] = 1
_ix = np.ix_(withbc, withbc)
if np.allclose(Z[_ix], _swap[_ix], atol=1e-8):
    Z = -Z
assert np.allclose(Z[_ix], -_swap[_ix], atol=1e-8), "Z 在含体心面上既不是 +对调 也不是 −对调"
# 群
group = []
for perm in itertools.permutations(range(3)):
    for sg in itertools.product((1, -1), repeat=3):
        M = np.zeros((3, 3), int)
        for i in range(3):
            M[i, perm[i]] = sg[i]
        group.append(M)
def act_vertex(M, v):
    if v[0] == 'bc': return v
    x = np.array(v[1:]) - 0.5
    y = M @ x + 0.5
    return ('c',) + tuple(int(round(t)) for t in y)
def rep(M):
    R = np.zeros((20, 20))
    for n, f in enumerate(F0):
        R[fidx[frozenset(act_vertex(M, v) for v in f)], n] = 1
    return R
def cls(M):
    d = round(np.linalg.det(M)); Rm = M if d == 1 else -M
    tr = int(np.trace(Rm))
    c = {3: 'E', 0: 'C3', 1: 'C4', -1: ('C2' if np.count_nonzero(Rm - np.diag(np.diag(Rm))) == 0 else "C2'")}[tr]
    return c, d
chi_O = {'A1': {'E': 1, 'C3': 1, "C2'": 1, 'C4': 1, 'C2': 1}, 'A2': {'E': 1, 'C3': 1, "C2'": -1, 'C4': -1, 'C2': 1},
         'E': {'E': 2, 'C3': -1, "C2'": 0, 'C4': 0, 'C2': 2}, 'T1': {'E': 3, 'C3': 0, "C2'": -1, 'C4': 1, 'C2': -1},
         'T2': {'E': 3, 'C3': 0, "C2'": 1, 'C4': -1, 'C2': -1}}
reps = [(rep(M),) + cls(M) for M in group]
g1 = all(np.allclose(R @ H0, H0 @ R) and np.allclose(R @ Z, Z @ R, atol=1e-8) for R, _, _ in reps)
print("G1", "PASS" if g1 else "FAIL", "（48 元与 H(0)、Z 全对易）")

def decompose(P):
    out = {}
    for name, ch in chi_O.items():
        for par, plab in ((1, 'g'), (-1, 'u')):
            m = sum(ch[c] * (1 if d == 1 else par) * np.trace(R @ P) for R, c, d in reps) / 48
            if abs(m) > 1e-8:
                out[name + plab] = round(float(m), 6)
    return out

w, v = np.linalg.eigh(H0)
levels = []
for val in sorted(set(np.round(w, 6))):
    V = v[:, np.isclose(w, val, atol=1e-5)]
    for zsign in (+1, -1):
        Pz = (np.eye(20) + zsign * Z) / 2
        Vz = Pz @ V
        r = np.linalg.matrix_rank(Vz, tol=1e-8)
        if r == 0: continue
        U, s, _ = np.linalg.svd(Vz, full_matrices=False); B = U[:, :r]
        P = B @ B.T
        levels.append((val, zsign, r, round(float(np.trace(P[np.ix_(withbc, withbc)])), 4), round(float(np.trace(P[np.ix_(pure, pure)])), 4), decompose(P)))
ok2 = all(abs(sum({'A': 1, 'E': 2, 'T': 3}[k[0]] * m for k, m in d.items()) - r) < 1e-6 and all(abs(m - round(m)) < 1e-6 for m in d.values()) for _, _, r, _, _, d in levels)
print("G2", "PASS" if ok2 else "FAIL")
print("\n能级 | Z | 重数 | 在含体心面的维数 | 在纯角点面的维数 | O_h 表示")
for val, zs, r, wb, wp, d in levels:
    print(f"{val:9.4f} | {zs:+d} | {r} | {wb:6.3f} | {wp:6.3f} | {d}")

# 含体心面四格
lab = {}
for n, f in enumerate(F0):
    cs = [x[1:] for x in f if x[0] == 'c']
    if len(cs) == 2:
        a = [i for i in range(3) if cs[0][i] == cs[1][i]][0]
        lab[(sum(cs[0]) % 2, a, cs[0][a])] = n
print("\n含体心面 12 维的四格（两对角线 和／差）×（前后面 偶／奇）：")
for pn, pv in (("和", (1, 1)), ("差", (1, -1))):
    for sn, sv in (("偶", (1, 1)), ("奇", (1, -1))):
        B = np.zeros((20, 3))
        for a in range(3):
            for p in (0, 1):
                for s in (0, 1):
                    B[lab[(p, a, s)], a] = pv[p] * sv[s] / 2
        print(f"  对角线{pn} · 前后{sn}: {decompose(B @ B.T)}")
print("\n纯角点面 8 维：", decompose(np.eye(20)[:, pure] @ np.eye(20)[:, pure].T))
