"""Z = +1 块与 Z = −1 块作为立方点群 O_h 的表示，是否恰好相差一个 A₂u 因子：(Z=+1 块) ≅ (Z=−1 块) ⊗ A₂u。

机制预注册：Γ（两个四面体的分次号）满足 ΓZΓ = −Z，且对每个 g ∈ O_h 有 R_g Γ R_g⁻¹ = χ_{A₂u}(g)·Γ
  ⟹ Γ 把一块同构地送到另一块，并把表示扭一个 A₂u。
  X1 ΓZΓ = −Z
  X2 48 个 g 逐个：R_g Γ R_g⁻¹ = ±Γ，号 = A₂u 的特征标（真转动里 C₄、C₂′ 取 −1；乘反演再变号）
  X3 特征标层面：48 个 g 逐个 Tr(R_g E₊) = χ_{A₂u}(g)·Tr(R_g E₋)，E± := (I ± Z)/2
  证伪格：把 A₂u 换成 A₁u（只对非真转动变号），X3 应 FAIL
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
    Bf = faces_of(*shift)
    return np.array([[1.0 if len(a & b) == 2 else 0.0 for b in Bf] for a in F0])
T = [block(s) for s in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]; T0 = block((0, 0, 0))
gens = T + [t.T for t in T] + [T0]
ns = null_space(np.vstack([np.kron(np.eye(20), g) - np.kron(g.T, np.eye(20)) for g in gens]), rcond=1e-9)
assert ns.shape[1] == 2
X = ns[:, 0].reshape(20, 20, order='F'); Y = ns[:, 1].reshape(20, 20, order='F')
C = X if not np.allclose(X, np.trace(X) / 20 * np.eye(20), atol=1e-8) else Y
C = C - np.trace(C) / 20 * np.eye(20); C = (C + C.T) / 2
Z = C / np.max(np.abs(np.linalg.eigvalsh(C)))
G = np.diag([1.0] * 10 + [-1.0] * 10)
print("X1", "PASS" if np.allclose(G @ Z @ G, -Z, atol=1e-8) else "FAIL")

def rep(M):
    R = np.zeros((20, 20))
    for n, f in enumerate(F0):
        g = frozenset(v if v[0] == 'bc' else ('c',) + tuple(int(round(t)) for t in (M @ (np.array(v[1:]) - 0.5) + 0.5)) for v in f)
        R[fidx[g], n] = 1
    return R
def chi_A2u(M):
    d = round(np.linalg.det(M)); Rm = M if d == 1 else -M
    tr = int(np.trace(Rm)); offdiag = np.count_nonzero(Rm - np.diag(np.diag(Rm)))
    a2 = -1 if (tr == 1 or (tr == -1 and offdiag)) else 1        # C₄ 与 C₂′ 取 −1
    return a2 * (1 if d == 1 else -1)
def chi_A1u(M):
    return 1 if round(np.linalg.det(M)) == 1 else -1
group = []
for perm in itertools.permutations(range(3)):
    for sg in itertools.product((1, -1), repeat=3):
        M = np.zeros((3, 3), int)
        for i in range(3): M[i, perm[i]] = sg[i]
        group.append(M)
Ep, Em = (np.eye(20) + Z) / 2, (np.eye(20) - Z) / 2
x2 = all(np.allclose(rep(M) @ G @ rep(M).T, chi_A2u(M) * G) for M in group)
x3 = all(np.isclose(np.trace(rep(M) @ Ep), chi_A2u(M) * np.trace(rep(M) @ Em), atol=1e-8) for M in group)
bad = all(np.isclose(np.trace(rep(M) @ Ep), chi_A1u(M) * np.trace(rep(M) @ Em), atol=1e-8) for M in group)
print("X2", "PASS" if x2 else "FAIL", "· 48 元逐个 R_g Γ R_g⁻¹ = χ_A₂u(g)·Γ")
print("X3", "PASS" if x3 else "FAIL", "· 48 元逐个 Tr(R_g E₊) = χ_A₂u(g)·Tr(R_g E₋)")
print("证伪臂（换成 A₁u）X3 成立:", bad, "（应为 False）")
