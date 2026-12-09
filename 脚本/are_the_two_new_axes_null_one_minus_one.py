"""
are_the_two_new_axes_null_one_minus_one.py

算什么：O⊕O ＝ ℝ¹⁶ 上 Cl(0,8)（γ_x，`边界层析 §3.1`）。读法：16*16 的矩阵分别占用 xy 轴，然后是两个正交轴，类 4D 空间，
        只不过读数是 0（该有而未有）；两个 +1 给的是（16，16，0，0）；0 不是无内容。
        候选形式（参数记忆，非联网：光锥分解 ℝ^{9,1} ＝ ℝ⁸ ⊕ ℝ^{1,1}，Kugo–Townsend 1983 · Baez–Huerta）：
          第 9 轴 ＝ 手征 ω ＝ γ₀⋯γ₇（已在 ℝ¹⁶ 内，即今晚的「方」位）；第 10 轴须把 16 加倍成 16 ⊕ 16；
          两新轴的光锥组合 Γ± 平方为 0，且 Γ±² ＝ Γ₉² ＋ Γ₀² ＝ (＋1) ＋ (−1)——即 `谱序列 ⟦锚:零的三型⟧` 的型 B（1−1）。
辖域：Cayley–Dickson 基；整数精确（Γ± 不除 √2）。
预注册（运行前写）：
  V1 ω 与 8 个 γ_x 全反交换，ω² ＝ ＋1（与 γ_x² ＝ −1 号相反）。FAIL 格：任一不符。
  V2 ℝ¹⁶ 上与 9 个（γ_x, ω）全反交换的 16×16 实矩阵空间维数 0（第 10 轴装不进 16）。FAIL 格：维数 > 0。
  V3 ℝ³² ＝ ℝ¹⁶ ⊗ ℝ²：Γ_x ＝ γ_x ⊗ 1，Γ₉ ＝ ω ⊗ σ₁，Γ₀ ＝ ω ⊗ J（J ＝ [[0,1],[−1,0]]）两两反交换，
     平方 (−1)×9（γ 与 Γ₀）、(＋1)×1（Γ₉）⟹ Cl(1,9)，洛伦兹 10D。FAIL 格：任一关系不符。
  V4 Γ± ＝ Γ₉ ± Γ₀：Γ±² ＝ 0，Γ± ≠ 0，秩各 16，{Γ₊,Γ₋} ＝ 4·I，且 Γ± 只占 16⊕16 的一个非对角块（对角块为 0）。FAIL 格：任一不符。
  V5 证伪臂：第 10 轴改取同号 Γ₀′ ＝ ω ⊗ σ₃（平方 ＋1，⟹ Cl(2,8)）：Γ₉ ± Γ₀′ 平方 ≠ 0（非零模）。
     FAIL 格：仍为 0 ⟹ V4 的「零」不依赖 1−1 对消，判据空转。
"""
import numpy as np

OUT = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/are_the_two_new_axes_null_one_minus_one_results.txt"


def conj(x):
    return [x[0]] + [-t for t in x[1:]]


def cd_mul(x, y):
    n = len(x)
    if n == 1:
        return [x[0] * y[0]]
    h = n // 2
    a, b, c, d = x[:h], x[h:], y[:h], y[h:]
    ac, dbb = cd_mul(a, c), cd_mul(conj(d), b)
    da, bcc = cd_mul(d, a), cd_mul(b, conj(c))
    return [p - q for p, q in zip(ac, dbb)] + [p + q for p, q in zip(da, bcc)]


def e8(i):
    v = [0] * 8
    v[i] = 1
    return v


def gamma(x):
    X, Xb = e8(x), conj(e8(x))
    G = np.zeros((16, 16), dtype=np.int64)
    for j in range(16):
        col = ([0] * 8 + [-t for t in cd_mul(Xb, e8(j))]) if j < 8 else (cd_mul(X, e8(j - 8)) + [0] * 8)
        G[:, j] = col
    return G


g = [gamma(x) for x in range(8)]
I16 = np.eye(16, dtype=np.int64)
omega = I16.copy()
for x in range(8):
    omega = omega @ g[x]

lines = []
log = lines.append
ok = {}

v1 = all(np.array_equal(omega @ g[x] + g[x] @ omega, 0 * I16) for x in range(8)) and np.array_equal(omega @ omega, I16)
ok["V1"] = v1
log(f"V1 ω 与 γ_x 全反交换 · ω² ＝ ＋1: {'PASS' if v1 else 'FAIL'}（ω 对角？{np.array_equal(omega, np.diag(np.diag(omega)))} · 对角 {list(np.diag(omega))}）")

# V2 解 X γ ＋ γ X ＝ 0（9 个），X ∈ M16(ℝ)：vec 形式 (I⊗A ＋ Aᵀ⊗I) vec X ＝ 0
rows = []
for A in g + [omega]:
    rows.append(np.kron(I16, A) + np.kron(A.T, I16))
Msys = np.vstack(rows).astype(float)
dim_sol = 256 - np.linalg.matrix_rank(Msys)
ok["V2"] = dim_sol == 0
log(f"V2 ℝ¹⁶ 上第 10 个反交换生成元解空间维数 {dim_sol}: {'PASS' if ok['V2'] else 'FAIL'}")

I2 = np.eye(2, dtype=np.int64)
s1 = np.array([[0, 1], [1, 0]])
J = np.array([[0, 1], [-1, 0]])
s3 = np.array([[1, 0], [0, -1]])
G10 = [np.kron(gx, I2) for gx in g] + [np.kron(omega, s1), np.kron(omega, J)]
I32 = np.eye(32, dtype=np.int64)
sq = [int(np.round((M @ M)[0, 0])) for M in G10]
sq_ok = all(np.array_equal(M @ M, s * I32) for M, s in zip(G10, sq))
anti = all(np.array_equal(G10[i] @ G10[j] + G10[j] @ G10[i], 0 * I32) for i in range(10) for j in range(i + 1, 10))
ok["V3"] = sq_ok and anti and sorted(sq) == [-1] * 9 + [1]
log(f"V3 ℝ³² 上 10 生成元两两反交换 {anti} · 平方 {sq} ⟹ Cl(1,9): {'PASS' if ok['V3'] else 'FAIL'}")

G9, G0 = G10[8], G10[9]
Gp, Gm = G9 + G0, G9 - G0
null = np.array_equal(Gp @ Gp, 0 * I32) and np.array_equal(Gm @ Gm, 0 * I32)
nz = Gp.any() and Gm.any()
rk = (np.linalg.matrix_rank(Gp.astype(float)), np.linalg.matrix_rank(Gm.astype(float)))
anticomm = np.array_equal(Gp @ Gm + Gm @ Gp, 4 * I32)
# 16⊕16 分块：ℝ¹⁶⊗ℝ² 的 kron 次序把第二因子放在内层 ⟹ 按 (i,k) ↦ 2i＋k，块 ＝ k 的取值
perm = [2 * i + k for k in (0, 1) for i in range(16)]
Bp, Bm = Gp[np.ix_(perm, perm)], Gm[np.ix_(perm, perm)]
blocks = lambda B: [[bool(B[16 * r:16 * r + 16, 16 * c:16 * c + 16].any()) for c in (0, 1)] for r in (0, 1)]
ok["V4"] = null and nz and rk == (16, 16) and anticomm and sorted(map(str, [blocks(Bp), blocks(Bm)])) == sorted(map(str, [[[False, True], [False, False]], [[False, False], [True, False]]]))
log(f"V4 Γ±² ＝ 0 {null} · 非零 {nz} · 秩 {rk} · {{Γ₊,Γ₋}} ＝ 4I {anticomm} · 块占位 Γ₊ {blocks(Bp)} Γ₋ {blocks(Bm)}: {'PASS' if ok['V4'] else 'FAIL'}")

G0p = np.kron(omega, s3)
sqp = int(np.round((G0p @ G0p)[0, 0]))
Hp = G9 + G0p
v5 = not np.array_equal(Hp @ Hp, 0 * I32)
ok["V5"] = v5
log(f"V5 证伪臂 同号第 10 轴（平方 {sqp:+d}）：(Γ₉＋Γ₀′)² ＝ {int(np.round((Hp @ Hp)[0, 0]))}·I ≠ 0: {'PASS' if v5 else 'FAIL'}")
log("")
log("读数：第 9 轴就是手征 ω（ℝ¹⁶ 内自带，号 ＋1）；第 10 轴装不进 16，须 16⊕16；两新轴取光锥组合各自平方 0（＋1 −1 对消，零的型 B），")
log("合起来 {Γ₊,Γ₋} ＝ 4I 非退化；Γ± 各占 16⊕16 的一个非对角 16×16 块，对角块空。")
log(f"总: {'ALL PASS' if all(ok.values()) else 'FAIL ' + str([k for k, v in ok.items() if not v])}")

if __name__ == "__main__":
    txt = "\n".join(lines)
    print(txt)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(txt + "\n")
