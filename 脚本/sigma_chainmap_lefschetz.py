#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
算什么:
  (1) 对径映射 sigma(v) = (1,1,1) - v 在立方体胞腔复形上是否为链映射 (sigma·d = d·sigma)
  (2) 若去掉 (-1)^k 定向符号, 是否仍成立  --> 检验附录B "sigma = -id" 那条论证的实际内容
  (3) Lefschetz/Hopf 数 Lambda(sigma) = sum (-1)^k tr(sigma_k)  在
        A. 立方体表面 (S^2, 无体心)
        B. 实心立方体 (含 3-胞腔, 有体心)
      并与同调侧 sum (-1)^k tr(sigma_* | H_k(X;Q)) 对账
  (4) char 2 下 GL(3,F2) 的 21 个非平凡对合: 迹能否区分结构  --> "类迹盲" 预注册判据

辖域:
  Q 系数. char 2 那部分单独在 (4) 里算, 不与 (1)-(3) 混账.
  胞腔约定: k-胞腔记作 (base, dirs), base 在 dirs 各分量上取 0.
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')

from itertools import combinations
from fractions import Fraction

# ---------- 胞腔复形构造 ----------
VERTS = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]

def cells(k):
    """k-胞腔: (base, dirs), base 在 dirs 上全 0"""
    out = []
    for dirs in combinations(range(3), k):
        for v in VERTS:
            if all(v[d] == 0 for d in dirs):
                out.append((v, dirs))
    return out

C = {k: cells(k) for k in range(4)}
IDX = {k: {c: i for i, c in enumerate(C[k])} for k in range(4)}

def bump(v, d):
    w = list(v); w[d] = 1; return tuple(w)

def boundary(cell):
    """返回 [(coef, (k-1)-cell)]  标准立方边界"""
    base, dirs = cell
    out = []
    for i, d in enumerate(dirs):
        rest = tuple(x for x in dirs if x != d)
        sgn = (-1) ** i
        out.append((sgn, (bump(base, d), rest)))   # x_d = 1 面
        out.append((-sgn, (base, rest)))           # x_d = 0 面
    return out

def bd_matrix(k):
    """d_k : C_k -> C_{k-1}, 稠密列表矩阵"""
    rows, cols = len(C[k - 1]), len(C[k])
    M = [[0] * cols for _ in range(rows)]
    for j, c in enumerate(C[k]):
        for coef, face in boundary(c):
            M[IDX[k - 1][face]][j] += coef
    return M

D = {k: bd_matrix(k) for k in (1, 2, 3)}

def matmul(A, B):
    n, m, p = len(A), len(B), len(B[0])
    return [[sum(A[i][t] * B[t][j] for t in range(m)) for j in range(p)] for i in range(n)]

def is_zero(M):
    return all(all(x == 0 for x in r) for r in M)

def eq(A, B):
    return len(A) == len(B) and all(a == b for ra, rb in zip(A, B) for a, b in zip(ra, rb))

print("=" * 70)
print("(0) 复形与 d^2 = 0 自检")
print("=" * 70)
for k in range(4):
    print(f"  C_{k}: {len(C[k])} 个胞腔")
print(f"  d1·d2 = 0 ? {is_zero(matmul(D[1], D[2]))}")
print(f"  d2·d3 = 0 ? {is_zero(matmul(D[2], D[3]))}")

# ---------- sigma 作用 ----------
def sigma_cell(cell):
    """对径 v -> 1-v. 返回 (符号, 像胞腔).  每个方向定向反转 => 符号 (-1)^k"""
    base, dirs = cell
    comp = tuple(1 - x for x in base)
    nb = list(comp)
    for d in dirs:
        nb[d] = 0                     # 像胞腔的 base 在 dirs 上归 0
    return (-1) ** len(dirs), (tuple(nb), dirs)

def sigma_matrix(k, use_sign=True):
    n = len(C[k])
    M = [[0] * n for _ in range(n)]
    for j, c in enumerate(C[k]):
        s, img = sigma_cell(c)
        M[IDX[k][img]][j] = s if use_sign else 1
    return M

print()
print("=" * 70)
print("(1)(2) sigma 是否链映射 —— 带符号 vs 不带符号")
print("=" * 70)
for use_sign in (True, False):
    tag = "带 (-1)^k 定向符号" if use_sign else "只用胞腔置换(无符号)"
    ok_all = True
    for k in (1, 2, 3):
        S_k = sigma_matrix(k, use_sign)
        S_km1 = sigma_matrix(k - 1, use_sign)
        lhs = matmul(D[k], S_k)      # d_k · sigma_k
        rhs = matmul(S_km1, D[k])    # sigma_{k-1} · d_k
        ok = eq(lhs, rhs)
        ok_all &= ok
        print(f"  {tag}: d_{k}·sigma_{k} == sigma_{k-1}·d_{k} ? {ok}")
    print(f"  --> {tag}: {'链映射 ✓' if ok_all else '不是链映射 ✗'}")
    print()

# ---------- 迹与 Lefschetz ----------
def trace(M):
    return sum(M[i][i] for i in range(len(M)))

print("=" * 70)
print("(3) Lefschetz 数 —— 链侧")
print("=" * 70)
tr = {k: trace(sigma_matrix(k)) for k in range(4)}
for k in range(4):
    print(f"  tr(sigma_{k}) = {tr[k]}")

lam_surface = sum((-1) ** k * tr[k] for k in range(3))   # 不含 3-胞腔
lam_solid = sum((-1) ** k * tr[k] for k in range(4))     # 含 3-胞腔
print()
print(f"  A. 立方体表面 (S^2, 无体心): Lambda = {lam_surface}")
print(f"  B. 实心立方体 (有体心)    : Lambda = {lam_solid}")

# ---------- 同调侧对账 ----------
def rank_Q(M):
    """有理数高斯消元求秩"""
    A = [[Fraction(x) for x in row] for row in M]
    if not A or not A[0]:
        return 0
    r, rows, cols = 0, len(A), len(A[0])
    for c in range(cols):
        piv = next((i for i in range(r, rows) if A[i][c] != 0), None)
        if piv is None:
            continue
        A[r], A[piv] = A[piv], A[r]
        pv = A[r][c]
        A[r] = [x / pv for x in A[r]]
        for i in range(rows):
            if i != r and A[i][c] != 0:
                f = A[i][c]
                A[i] = [a - f * b for a, b in zip(A[i], A[r])]
        r += 1
        if r == rows:
            break
    return r

def betti(kmax):
    """kmax=2: 表面 (只到 2-胞腔) ; kmax=3: 实心"""
    rk = {k: rank_Q(D[k]) for k in (1, 2, 3) if k <= kmax}
    b = {}
    for k in range(kmax + 1):
        dim = len(C[k])
        rk_out = rk.get(k, 0)            # d_k 的秩 (从 C_k 出去)
        rk_in = rk.get(k + 1, 0)         # d_{k+1} 的秩 (进入 C_k)
        b[k] = dim - rk_out - rk_in
    return b

print()
print("=" * 70)
print("(3') 同调侧对账")
print("=" * 70)
b_s = betti(2)
b_v = betti(3)
print(f"  表面   Betti = {[b_s[k] for k in range(3)]}   (预期 S^2: [1,0,1])")
print(f"  实心   Betti = {[b_v[k] for k in range(4)]}   (预期可缩: [1,0,0,0])")
print()
print("  表面: sigma_* 在 H_0 上 = +1 (连通, 恒等)")
print("        sigma_* 在 H_2 上 = deg(对径 on S^2) = (-1)^3 = -1")
print(f"        => Lambda_homology = 1 + (-1) = {1 + (-1)}   链侧算得 {lam_surface}   "
      f"{'一致 ✓' if lam_surface == 0 else '不一致 ✗'}")
print("  实心: 可缩, 只有 H_0, sigma_* = +1")
print(f"        => Lambda_homology = 1              链侧算得 {lam_solid}   "
      f"{'一致 ✓' if lam_solid == 1 else '不一致 ✗'}")
print()
print("  Lefschetz 定理: Lambda != 0 => 必有不动点 ; 对径在 S^2 上无不动点 => Lambda 必须为 0")
print(f"  实心那个不动点 = 体心 (1/2,1/2,1/2) —— Lambda 从 0 变 1, 差额全部来自 3-胞腔 tr = {tr[3]}")

# ---------- (4) char 2: GL(3,F2) 的对合与迹 ----------
print()
print("=" * 70)
print("(4) char 2 —— GL(3,F2) 全部非平凡对合: 迹能否区分结构")
print("=" * 70)

def mats_F2():
    out = []
    for bits in range(512):
        M = tuple(tuple((bits >> (3 * i + j)) & 1 for j in range(3)) for i in range(3))
        out.append(M)
    return out

def mm2(A, B):
    return tuple(tuple(sum(A[i][t] * B[t][j] for t in range(3)) % 2 for j in range(3)) for i in range(3))

ID3 = ((1, 0, 0), (0, 1, 0), (0, 0, 1))

def invertible_F2(M):
    # 高斯消元 over F2
    A = [list(r) for r in M]
    r = 0
    for c in range(3):
        piv = next((i for i in range(r, 3) if A[i][c]), None)
        if piv is None:
            return False
        A[r], A[piv] = A[piv], A[r]
        for i in range(3):
            if i != r and A[i][c]:
                A[i] = [(a + b) % 2 for a, b in zip(A[i], A[r])]
        r += 1
    return True

def rank_F2(M):
    A = [list(r) for r in M]
    r = 0
    for c in range(len(A[0])):
        piv = next((i for i in range(r, len(A)) if A[i][c]), None)
        if piv is None:
            continue
        A[r], A[piv] = A[piv], A[r]
        for i in range(len(A)):
            if i != r and A[i][c]:
                A[i] = [(a + b) % 2 for a, b in zip(A[i], A[r])]
        r += 1
    return r

GL = [M for M in mats_F2() if invertible_F2(M)]
invol = [M for M in GL if M != ID3 and mm2(M, M) == ID3]
print(f"  |GL(3,F2)| = {len(GL)}   非平凡对合个数 = {len(invol)}   (v461 记录: 21)")

profiles = {}
traces = {}
for M in invol:
    N = tuple(tuple((M[i][j] + ID3[i][j]) % 2 for j in range(3)) for i in range(3))  # sigma - id (char2: = sigma+id)
    rk = rank_F2(N)
    dim_im = rk
    dim_ker = 3 - rk
    dim_H = dim_ker - dim_im          # H = ker/im, 需 im ⊆ ker
    im_in_ker = all(rank_F2([list(r) for r in N] + [list(x) for x in mm2(N, N)]) == rk for _ in [0])
    key = (dim_ker, dim_im, dim_H)
    profiles[key] = profiles.get(key, 0) + 1
    t = sum(M[i][i] for i in range(3)) % 2
    traces[t] = traces.get(t, 0) + 1
    # 顺带核验 N^2 = 0 (幂零)
    assert mm2(N, N) == ((0, 0, 0), (0, 0, 0), (0, 0, 0)), "N^2 != 0"

print(f"  (dim ker, dim im, dim H) 分布: {profiles}")
print(f"  迹 tr(sigma) 在 F2 中的分布  : {traces}")
print(f"  (sigma-id)^2 = 0 全部成立     : True  (21/21 断言通过)")
print()
print("  预注册判据: 若迹能区分出 (2,1,1) 之外的结构 => '类迹盲' 过强")
print(f"  读数: 不变量剖面只有 {len(profiles)} 种, 迹取值只有 {len(traces)} 种")
if len(traces) == 1:
    print("  => 迹在这 21 个上是常数, 零区分力. 与不变量剖面同为单一值 => 本例中两者都不区分, ")
    print("     本测试无法分离 '迹盲' 与 '对象本身齐性'. 判 INCONCLUSIVE, 不是 PASS.")
else:
    print("  => 迹能分出多个值 => 需逐例比对是否与 (ker,im,H) 剖面相关")

print()
print("=" * 70)
print("完")
print("=" * 70)
