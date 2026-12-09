"""与 Γ₁..Γ₇ 全反交换的 16×16 实矩阵空间，维数恰为 2 吗（Fano机制「第八生成元」卡 ◇ 的 ≤2 一半）。

算什么：在 ℝ¹⁶ = 𝕆 ⊕ 𝕆 上取 Γ_i = [[0, L_i], [L_i, 0]]（i ≤ 7，L_i 为八元数左乘 e_i）、Γ₈ = [[0, I], [−I, 0]]，
       解线性方程组 X Γ_i + Γ_i X = 0（i = 1..7），X 有 256 个未知数；维数 = 256 − rank（rank 用 sympy 有理数精确算）。
推导（卡内 ◇ 所指的路径）：X 全反交换 ⟹ X Γ₈ 与 Γ₁..Γ₇ 全交换 ⟹ X Γ₈ ∈ Cl(0,7) 的交换子 ＝ span{I, ω₇}（Cl(0,7) ≅ M₈(ℝ) ⊕ M₈(ℝ)，
       两个不等价实型不可约模，文献值）⟹ X ∈ span{Γ₈, ω₈}，ω₈ ＝ Γ₁⋯Γ₈。
辖域：八元数取 Cayley–Dickson 递推 (a,b)(c,d) = (ac − d̄b, da + bc̄)，与「Bott 基例」卡的构造同型（左乘矩阵 L_i，非 Fano 符号约定）。
预注册：A Clifford 关系（Γ_iΓ_j + Γ_jΓ_i = −2δ_ij，i, j ≤ 8）全过 · B 反交换空间维数 ＝ 2 · C Γ₈ 与 ω₈ 都在该空间且线性无关。
        FAIL 格：B 的维数 ≠ 2（> 2 ⟹ 卡上 ◇ 的「≤2」为假）。
证伪臂：只取 Γ₁..Γ₆ 时维数应 > 2（约束少一条，空间必变大）；若仍为 2 ⟹ 方程组搭错。
运行：python is_the_eighth_generator_space_exactly_two_dimensional.py
"""
import sympy as sp

def conj(v):
    return [v[0]] + [-t for t in v[1:]]

def cd(x, y):
    n = len(x)
    if n == 1:
        return [x[0] * y[0]]
    h = n // 2
    a, b, c, d = x[:h], x[h:], y[:h], y[h:]
    left = [p - q for p, q in zip(cd(a, c), cd(conj(d), b))]
    right = [p + q for p, q in zip(cd(d, a), cd(b, conj(c)))]
    return left + right

def basis(i):
    v = [0] * 8
    v[i] = 1
    return v

L = []
for i in range(8):
    M = sp.zeros(8, 8)
    for j in range(8):
        col = cd(basis(i), basis(j))
        for r in range(8):
            M[r, j] = col[r]
    L.append(M)

Z8, I8 = sp.zeros(8, 8), sp.eye(8)
G = [None] + [sp.BlockMatrix([[Z8, L[i]], [L[i], Z8]]).as_explicit() for i in range(1, 8)]
G.append(sp.BlockMatrix([[Z8, I8], [-I8, Z8]]).as_explicit())  # G[8]
I16 = sp.eye(16)

okA = all((G[i] * G[j] + G[j] * G[i]) == (-2 * I16 if i == j else sp.zeros(16, 16)) for i in range(1, 9) for j in range(1, 9))

def anticommutant_dim(gens):
    X = sp.Matrix(16, 16, sp.symbols("x0:256"))
    eqs = []
    for g in gens:
        eqs.extend(list(X * g + g * X))
    A, _ = sp.linear_eq_to_matrix(eqs, list(X))
    return 256 - A.rank(), A

dim7, A7 = anticommutant_dim(G[1:8])
dim6, _ = anticommutant_dim(G[1:7])
omega8 = I16
for i in range(1, 9):
    omega8 = omega8 * G[i]
vec = lambda M: sp.Matrix(list(M))
inC = all(sp.simplify(A7 * vec(M)) == sp.zeros(A7.rows, 1) for M in (G[8], omega8))
indep = sp.Matrix.hstack(vec(G[8]), vec(omega8)).rank() == 2

print(f"A Clifford 关系 Γ₁..Γ₈ : {'PASS' if okA else 'FAIL'}")
print(f"B 与 Γ₁..Γ₇ 全反交换的空间维数 = {dim7}（预注册 2）: {'PASS' if dim7 == 2 else 'FAIL'}")
print(f"C Γ₈ 与 ω₈ 在该空间且线性无关 : {'PASS' if inC and indep else 'FAIL'}")
print(f"证伪臂 只取 Γ₁..Γ₆ 维数 = {dim6}（应 > 2）: {'PASS' if dim6 > 2 else 'FAIL'}")
