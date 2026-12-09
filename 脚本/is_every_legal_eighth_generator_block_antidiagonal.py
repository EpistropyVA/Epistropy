"""合法第八生成元 X = aΓ₈ + bω₈（a² − b² = 1）在哪个分解下是纯块反对角（Fano机制「第八生成元」卡「每个合法 X 都是纯块反对角」一行）。

算什么：同 `is_the_eighth_generator_space_exactly_two_dimensional.py` 的构造（ℝ¹⁶ = 𝕆 ⊕ 𝕆，Γ_i = [[0, L_i], [L_i, 0]]，Γ₈ = [[0, I], [−I, 0]]），
       ω₇ = Γ₁⋯Γ₇，ω₈ = Γ₁⋯Γ₈；取有理点 (a, b) = (5/4, 3/4) 与 (1, 0)，sympy 精确算。
两种「两个 8 维半」：① 𝕆 ⊕ 𝕆 坐标（= ω₈ 的 ±1 本征空间 S±，「三个 8 维」卡）② ω₇ 的 ±1 本征空间（Cl(0,7) 的两个不等价不可约模）。
预注册：A ω₈ 在 ① 下块对角（非对角块为 0）· B X(5/4, 3/4) 合法（X² = −I）且在 ① 下对角块非零 ⟹ 「纯块反对角」在 ① 下对 b ≠ 0 不成立
        C Γ₈ 与 ω₈ 都与 ω₇ 反交换 ⟹ 在 ② 下 X 纯块反对角 · D 在 ② 的基下 X(5/4, 3/4) 的对角块为 0、非对角块可逆
        FAIL 格：A 不成立（ω₈ 在 ① 下非块对角）⟹ 原文按 ① 读也对，「原文错」的判断撤。
证伪臂：(a, b) = (1, 0)（X = Γ₈）在 ① 下应纯块反对角——若也报对角块非零 ⟹ 块切分写错。
运行：python is_every_legal_eighth_generator_block_antidiagonal.py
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
    return [p - q for p, q in zip(cd(a, c), cd(conj(d), b))] + [p + q for p, q in zip(cd(d, a), cd(b, conj(c)))]

def e(i):
    v = [0] * 8; v[i] = 1; return v

L = [sp.Matrix(8, 8, lambda r, j: cd(e(i), e(j))[r]) for i in range(8)]
Z, I8 = sp.zeros(8, 8), sp.eye(8)
G = [None] + [sp.BlockMatrix([[Z, L[i]], [L[i], Z]]).as_explicit() for i in range(1, 8)] + [sp.BlockMatrix([[Z, I8], [-I8, Z]]).as_explicit()]
w7 = sp.eye(16)
for i in range(1, 8):
    w7 = w7 * G[i]
w8 = w7 * G[8]
I16 = sp.eye(16)

def blocks(M):
    return M[:8, :8], M[:8, 8:], M[8:, :8], M[8:, 8:]

def X(a, b):
    return a * G[8] + b * w8

A11, A12, A21, A22 = blocks(w8)
okA = A12 == Z and A21 == Z
Xab = X(sp.Rational(5, 4), sp.Rational(3, 4))
B11, B12, B21, B22 = blocks(Xab)
okB = (Xab * Xab == -I16) and (B11 != Z or B22 != Z)
okC = (G[8] * w7 + w7 * G[8] == sp.zeros(16, 16)) and (w8 * w7 + w7 * w8 == sp.zeros(16, 16))
# ② 的基：ω₇ 的 ±1 本征空间（ω₇² = I 时）
w7sq = w7 * w7
Pp, Pm = (I16 + w7) / 2, (I16 - w7) / 2
basis_p = Pp.columnspace(); basis_m = Pm.columnspace()
okD = False
if w7sq == I16 and len(basis_p) == 8 and len(basis_m) == 8:
    Q = sp.Matrix.hstack(*basis_p, *basis_m)
    Y = Q.inv() * Xab * Q
    D11, D12, D21, D22 = blocks(Y)
    okD = D11 == Z and D22 == Z and D12.det() != 0 and D21.det() != 0
F11, F12, F21, F22 = blocks(X(1, 0))
okF = F11 == Z and F22 == Z

print(f"ω₇² = {'I' if w7sq == I16 else '−I' if w7sq == -I16 else '其他'}")
print(f"A ω₈ 在 𝕆⊕𝕆（S±）下块对角 : {'PASS' if okA else 'FAIL'}")
print(f"B X(5/4,3/4) 合法且在 𝕆⊕𝕆 下对角块非零 : {'PASS' if okB else 'FAIL'}")
print(f"C Γ₈ · ω₈ 都与 ω₇ 反交换 : {'PASS' if okC else 'FAIL'}")
print(f"D 在 ω₇ 本征分解下 X(5/4,3/4) 纯块反对角且非对角块可逆 : {'PASS' if okD else 'FAIL'}")
print(f"证伪臂 X(1,0) = Γ₈ 在 𝕆⊕𝕆 下纯块反对角 : {'PASS' if okF else 'FAIL'}")
