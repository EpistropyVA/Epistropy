"""把两种手征的对角步进用「原地换手征」耦合起来：幺正要求什么，静止频率与色散是什么。

对象：D(k) = [[ n·A(k) , i·m·I ],[ i·m·I , n·A(k)† ]]，A(k) = u·I − i·n⃗·σ 为上一份脚本的幺正号型（六个全跑：(1,1,−1,−1),(1,−1,1,−1),(1,−1,−1,1),(−1,1,1,−1),(−1,1,−1,1),(−1,−1,1,1)；含义同 symbol(eps)），n、m 实数。
预注册：
  M1 D 幺正 ⟺ n² + m² = 1（n² + m² ≠ 1 时不幺正：证伪格）
  M2 本征值 e^{±iω} 满足 cos ω = n·u(k)
  M3 静止（k = 0）频率 ω₀ = arcsin m（n ≥ 0）；m = 1 时 ω₀ = π/2 且完全不传播（ω 与 k 无关）
  M4 小 m、小 k：ω² ≈ m² + k²/4（即 E² = m² + c²p²，c = 1/2）
"""
import numpy as np

sig = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]], complex), np.array([[1, 0], [0, -1]], complex)]
I2 = np.eye(2, dtype=complex)

def A_of(k, eps):
    c = np.cos(np.array(k) / 2); s = np.sin(np.array(k) / 2)
    u = c[0] * c[1] * c[2] + eps[0] * s[0] * s[1] * s[2]
    n = (s[0] * c[1] * c[2] + eps[1] * c[0] * s[1] * s[2], c[0] * s[1] * c[2] + eps[2] * s[0] * c[1] * s[2], c[0] * c[1] * s[2] + eps[3] * s[0] * s[1] * c[2])
    return u, u * I2 - 1j * sum(ni * si for ni, si in zip(n, sig))

def D_of(k, n, m, eps):
    u, A = A_of(k, eps)
    return u, np.block([[n * A, 1j * m * I2], [1j * m * I2, n * A.conj().T]])

EPS6 = [(1, 1, -1, -1), (1, -1, 1, -1), (1, -1, -1, 1), (-1, 1, 1, -1), (-1, 1, -1, 1), (-1, -1, 1, 1)]
for eps in EPS6:
    print("== 号型", eps, "==")
    rng = np.random.default_rng(0)
    ok1 = ok2 = True; bad = False
    for _ in range(200):
        k = rng.uniform(-3, 3, 3); m = rng.uniform(0, 1); n = np.sqrt(1 - m * m)
        u, D = D_of(k, n, m, eps)
        ok1 &= np.allclose(D @ D.conj().T, np.eye(4), atol=1e-12)
        ev = np.linalg.eigvals(D)
        ok2 &= np.allclose(np.sort(ev.real), np.sort(np.array([n * u] * 4)), atol=1e-10)
        _, D2 = D_of(k, n * 1.1, m, eps)
        bad |= not np.allclose(D2 @ D2.conj().T, np.eye(4), atol=1e-6)
    print("M1", "PASS" if ok1 and bad else "FAIL", "（n²+m²=1 幺正；放大 n 后不幺正:", bad, "）")
    print("M2", "PASS" if ok2 else "FAIL")
    for m in (0.1, 0.5, 1.0):
        n = np.sqrt(1 - m * m)
        w0 = np.arccos(n * A_of((0, 0, 0), eps)[0]); wk = np.arccos(n * A_of((0.7, -0.4, 1.1), eps)[0])
        print(f"M3 m={m}: ω₀ = {w0:.6f} · arcsin m = {np.arcsin(m):.6f} · 某 k 处 ω = {wk:.6f}")
    m = 1e-3; k = np.array([2e-3, 1e-3, -1.5e-3]); n = np.sqrt(1 - m * m)
    w = np.arccos(n * A_of(k, eps)[0])
    print(f"M4 ω² = {w*w:.6e} · m² + |k|²/4 = {m*m + k @ k / 4:.6e} · 相对差 {abs(w*w - (m*m + k@k/4))/(w*w):.2e}")
print("质量上限 m = 1 ⟹ 每拍相位 π/2（四分之一圈）；以拍 = t_P 计，M_max·c² = (π/2)·ħ/t_P ⟹ M_max/M_P =", np.pi / 2, " 对照树里最小黑洞 M_P/√2 =", 2 ** -0.5)
