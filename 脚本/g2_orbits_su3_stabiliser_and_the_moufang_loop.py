"""g2_orbits_su3_stabiliser_and_the_moufang_loop.py

算什么：从 Cayley–Dickson 递推独立造 𝕆（不读框架乘法表），精确有理算术求
  A  Der(𝕆) ＝ 𝔤₂ 的维数
  B  𝔤₂ 在单位虚元 e₁ 处的轨道切空间秩（＝ 6 ⟹ G₂ 在 S⁶ 上局部传递，开且闭 ⟹ 传递）
  C  Stab_{𝔤₂}(e₇)：维数 · 反对称（紧）· 完全（[𝔥,𝔥]＝𝔥）· 中心 0 ⟹ 8 维紧半单 ＝ su(3)
  D  Stab(e₇) 在 e₇^⊥ ∩ Im𝕆 上：e₁ 处轨道秩（＝ 5 ⟹ S⁵）与稳定子维数（＝ 3 ⟹ su(2)）
  E  16 元 {±e_i} 的结合律 / Moufang 恒等式 z(x(zy)) = ((zx)z)y 失败数；对照 Cl(0,3) 的 16 元 {±e_I}
  M  变异：翻乘法表一个符号 ⟹ Moufang 闸须 FAIL
辖域：李代数层（切空间秩），群层的传递性由「开且闭」推出，不另测；E 只测 16 元有限圈。
预注册：A 14 · B 6 · C (8, 紧, 完全, 中心 0) · D (5, 3) · E 𝕆 结合失败 >0 且 Moufang 0、Cl 结合 0 · M FAIL。
调用方：一次性，读数供 Fano机制「8 维模带 O 须选单位」卡的「G₂ 传递为文献值，未测」一格与 SU(3) 认同，产出已消费。
"""
from fractions import Fraction
from itertools import product
import sympy as sp

N = 8


def cd_mul(a, b):
    """Cayley–Dickson：(p,q)(r,s) = (pr − s̄q, sp + q r̄)，长度 2^k 的有理向量。"""
    n = len(a)
    if n == 1:
        return [a[0] * b[0]]
    h = n // 2
    p, q, r, s = a[:h], a[h:], b[:h], b[h:]
    conj = lambda x: [x[0]] + [-t for t in x[1:]]
    sub = lambda x, y: [u - v for u, v in zip(x, y)]
    add = lambda x, y: [u + v for u, v in zip(x, y)]
    return sub(cd_mul(p, r), cd_mul(conj(s), q)) + add(cd_mul(s, p), cd_mul(q, conj(r)))


def basis(i):
    v = [0] * N
    v[i] = 1
    return v


TABLE = {(i, j): cd_mul(basis(i), basis(j)) for i in range(N) for j in range(N)}


def mul(x, y, table=TABLE):
    out = [0] * N
    for i, xi in enumerate(x):
        if xi:
            for j, yj in enumerate(y):
                if yj:
                    out = [o + xi * yj * t for o, t in zip(out, table[(i, j)])]
    return out


# A：导子方程 D(e_i e_j) = D(e_i) e_j + e_i D(e_j)，未知 D 的 64 个元（D[r][c]：e_c ↦ Σ_r D[r][c] e_r）
def der_matrix():
    rows = []
    for i, j in product(range(N), repeat=2):
        for k in range(N):                      # 第 k 个分量
            row = [0] * (N * N)
            eij = TABLE[(i, j)]
            for c in range(N):                  # D(e_i e_j)_k = Σ_c D[k][c] (e_i e_j)_c
                if eij[c]:
                    row[k * N + c] += eij[c]
            for r in range(N):                  # (D e_i) e_j = Σ_r D[r][i] (e_r e_j)
                if TABLE[(r, j)][k]:
                    row[r * N + i] -= TABLE[(r, j)][k]
                if TABLE[(i, r)][k]:            # e_i (D e_j) = Σ_r D[r][j] (e_i e_r)
                    row[r * N + j] -= TABLE[(i, r)][k]
            rows.append(row)
    return sp.Matrix(rows)


ns = der_matrix().nullspace()
G2 = [sp.Matrix(N, N, list(v)) for v in ns]
out = [f"A dim Der(𝕆) = {len(G2)}  ⟹ {'PASS' if len(G2) == 14 else 'FAIL'}"]


def orbit_rank(algebra, v):
    return sp.Matrix.hstack(*[X * v for X in algebra]).rank() if algebra else 0


def stabiliser(algebra, v):
    M = sp.Matrix.hstack(*[X * v for X in algebra])
    return [sum((c * X for c, X in zip(w, algebra)), sp.zeros(N, N)) for w in M.nullspace()]


e = [sp.Matrix(basis(i)) for i in range(N)]
rB = orbit_rank(G2, e[1])
out.append(f"B 𝔤₂·e₁ 切空间秩 = {rB}（dim S⁶ = 6）  ⟹ {'PASS' if rB == 6 else 'FAIL'}")

H = stabiliser(G2, e[7])
flat = lambda Xs: sp.Matrix.hstack(*[X.reshape(N * N, 1) for X in Xs])
anti = all(X.T == -X for X in H)
brackets = [A * B - B * A for A in H for B in H]
perfect = flat(brackets).rank() == len(H)
# 中心：Z ∈ 𝔥 与全部 𝔥 对易
cs = sp.symbols(f"c0:{len(H)}")
Z = sum((c * X for c, X in zip(cs, H)), sp.zeros(N, N))
eqs = [x for X in H for x in (Z * X - X * Z)]
center_dim = len(H) - sp.Matrix([[sp.diff(q, c) for c in cs] for q in eqs if q != 0]).rank() if eqs else len(H)
c_ok = len(H) == 8 and anti and perfect and center_dim == 0
out.append(f"C Stab(e₇): dim {len(H)} · 反对称 {anti} · 完全 {perfect} · 中心维数 {center_dim}  ⟹ {'PASS（8 维紧半单 ＝ su(3)）' if c_ok else 'FAIL'}")

# D：e₇ 的稳定子在 e₁（∈ e₇^⊥ ∩ Im𝕆）处
rD = orbit_rank(H, e[1])
K = stabiliser(H, e[1])
out.append(f"D Stab(e₇)·e₁ 切空间秩 = {rD}（dim S⁵ = 5）· Stab(e₇, e₁) dim = {len(K)}（su(2) = 3）  ⟹ {'PASS' if (rD, len(K)) == (5, 3) else 'FAIL'}")


# E：16 元有限圈
def loop_checks(table):
    els = [(s, i) for s in (1, -1) for i in range(N)]
    vec = lambda el: [el[0] * t for t in basis(el[1])]
    m = lambda x, y: mul(x, y, table)
    assoc = moufang = 0
    for x, y, z in product(els, repeat=3):
        X, Y, Zv = vec(x), vec(y), vec(z)
        assoc += m(m(X, Y), Zv) != m(X, m(Y, Zv))
        moufang += m(Zv, m(X, m(Zv, Y))) != m(m(m(Zv, X), Zv), Y)
    return assoc, moufang


aO, mO = loop_checks(TABLE)
# Cl(0,3)：基 e_I（I ⊆ {1,2,3}），e_a e_b = −1，交换反号；以位掩码编码 8 维
def cl_sign(I, J):
    s = 1
    for b in range(3):
        if J >> b & 1:
            s *= (-1) ** bin(I >> (b + 1)).count("1")   # 越过 I 中更高位
            if I >> b & 1:
                s *= -1                                  # e_b e_b = −1
    return s


CL = {(i, j): [cl_sign(i, j) if k == i ^ j else 0 for k in range(N)] for i in range(N) for j in range(N)}
aC, mC = loop_checks(CL)
e_ok = aO > 0 and mO == 0 and aC == 0
out.append(f"E 𝕆 16 元：结合失败 {aO}/4096 · Moufang 失败 {mO}；Cl(0,3) 16 元：结合失败 {aC} · Moufang 失败 {mC}  ⟹ {'PASS' if e_ok else 'FAIL'}")

# M：翻一个符号
BAD = dict(TABLE)
BAD[(1, 2)] = [-t for t in TABLE[(1, 2)]]
aB, mB = loop_checks(BAD)
out.append(f"M 变异（e₁e₂ 翻号）：Moufang 失败 {mB}  ⟹ 闸 {'FAIL（预期）' if mB > 0 else '未 FAIL（闸空）'}")
ok = len(G2) == 14 and rB == 6 and c_ok and (rD, len(K)) == (5, 3) and e_ok and mB > 0
out.append("全部 " + ("PASS" if ok else "FAIL"))
print("\n".join(out))
