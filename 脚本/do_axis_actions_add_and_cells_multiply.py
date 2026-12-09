"""两问并跑：界面的 MV 判据 · 轴数与动作数的组合律。

A 臂 · Mayer–Vietoris 连接同态 δ 作为「界面」判据（候选：U∩V 是界面 ⟺ δ ≠ 0）
  载体（单纯复形，子复形覆盖）：S¹ 两弧 · 圆盘两三角 · 立方体表面 3+3 面 · RP² 顶点星+Möbius · 3×3 环面两环带
  系数：F₂ 与 F₃（F₃ 看得见符号，F₂ 看不见）
  dim im δ_n = dim H_{n-1}(U∩V) − rank(H_{n-1}(U∩V) → H_{n-1}(U) ⊕ H_{n-1}(V))
  预注册：
    A1  S¹：δ₁ ≠ 0，核向量 F₃ 上为 p−q（差），F₂ 上为 p+q          —— 否则 FAIL
    A2  圆盘：δ 全零                                                 —— 判据的否定格；非零 ⟹ 判据空转
    A3  RP²：δ₂ 在 F₂ 非零、在 F₃ 为零                                —— 「界面」身份随系数变
    A4  MV 正合核账：dim H_n(X) = dim coker_n + dim im δ_n，全载体全度 —— 管道闸

B 臂 · n 根轴：Iⁿ 的胞腔链复形 = I 的 n 次张量积（Koszul 符号）
  B1  胞数 = 3ⁿ（相乘），k-胞数 = C(n,k)·2^{n−k}
  B2  ∂ = Σᵢ ∂ᵢ（每轴一个动作，相加）；∂ᵢ² = 0；i≠j 时 ∂ᵢ∂ⱼ + ∂ⱼ∂ᵢ = 0（反交换）
  B3  对消对数：∂² 的交叉项 ∂ᵢ∂ⱼ 的非零对 = C(n,2)
  B4  证伪臂：去掉 Koszul 符号（全取 +），ℤ 上 ∂² ≠ 0（n ≥ 2）；同一无符号版 mod 2 下 ∂² = 0
  B5  Künneth：H(X×Y; ℤ) 逐度 = ⊕ H_p⊗H_q ⊕ ⊕ Tor(H_p,H_q)[+1]；RP²×RP² 必须出现 Tor 项（H₃ = ℤ/2）
      FAIL 格：RP²×RP² 的 H₃ = 0 ⟹「相乘 + 重叠」错
"""
from itertools import combinations
from math import comb, gcd
import numpy as np
from sympy import Matrix, ZZ
from sympy.matrices.normalforms import smith_normal_form

res = []


def check(name, ok, detail=''):
    res.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


# ---------------- 有限域线性代数 ----------------
def rank_p(M, p):
    M = np.array(M, dtype=np.int64) % p
    if M.size == 0:
        return 0
    M = M.copy()
    r = 0
    rows, cols = M.shape
    for c in range(cols):
        piv = None
        for i in range(r, rows):
            if M[i, c] % p:
                piv = i
                break
        if piv is None:
            continue
        M[[r, piv]] = M[[piv, r]]
        inv = pow(int(M[r, c]), p - 2, p)
        M[r] = (M[r] * inv) % p
        for i in range(rows):
            if i != r and M[i, c]:
                M[i] = (M[i] - M[i, c] * M[r]) % p
        r += 1
        if r == rows:
            break
    return r


def nullspace_p(M, p):
    M = np.array(M, dtype=np.int64) % p
    rows, cols = M.shape
    A = M.copy()
    pivcols = []
    r = 0
    for c in range(cols):
        piv = next((i for i in range(r, rows) if A[i, c] % p), None)
        if piv is None:
            continue
        A[[r, piv]] = A[[piv, r]]
        A[r] = (A[r] * pow(int(A[r, c]), p - 2, p)) % p
        for i in range(rows):
            if i != r and A[i, c]:
                A[i] = (A[i] - A[i, c] * A[r]) % p
        pivcols.append(c)
        r += 1
    free = [c for c in range(cols) if c not in pivcols]
    basis = []
    for f in free:
        v = np.zeros(cols, dtype=np.int64)
        v[f] = 1
        for i, pc in enumerate(pivcols):
            v[pc] = (-A[i, f]) % p
        basis.append(v)
    return basis


# ---------------- 单纯复形 ----------------
def closure(maxs):
    S = set()
    for s in maxs:
        s = tuple(sorted(s))
        for k in range(1, len(s) + 1):
            for f in combinations(s, k):
                S.add(f)
    return S


def by_dim(S):
    D = {}
    for s in S:
        D.setdefault(len(s) - 1, []).append(s)
    for d in D:
        D[d].sort()
    return D


def bd_matrix(rowsimp, colsimp):
    idx = {s: i for i, s in enumerate(rowsimp)}
    M = np.zeros((len(rowsimp), len(colsimp)), dtype=np.int64)
    for j, s in enumerate(colsimp):
        for k in range(len(s)):
            f = s[:k] + s[k + 1:]
            M[idx[f], j] = (-1) ** k
    return M


class Cx:
    def __init__(self, maxs):
        self.S = closure(maxs)
        self.D = by_dim(self.S)
        self.top = max(self.D)

    def simp(self, d):
        return self.D.get(d, [])

    def bd(self, d):  # C_d -> C_{d-1}
        if d <= 0 or not self.simp(d):
            return np.zeros((len(self.simp(d - 1)), len(self.simp(d))), dtype=np.int64)
        return bd_matrix(self.simp(d - 1), self.simp(d))

    def betti(self, d, p):
        n = len(self.simp(d))
        if n == 0:
            return 0
        rk = rank_p(self.bd(d), p) if d > 0 else 0
        rk_up = rank_p(self.bd(d + 1), p) if self.simp(d + 1) else 0
        return n - rk - rk_up


def embed(sub_simps, amb_simps):
    idx = {s: i for i, s in enumerate(amb_simps)}
    E = np.zeros((len(amb_simps), len(sub_simps)), dtype=np.int64)
    for j, s in enumerate(sub_simps):
        E[idx[s], j] = 1
    return E


def cycles_basis(cx, d, p):
    if not cx.simp(d):
        return np.zeros((0, 0), dtype=np.int64)
    if d == 0:
        return np.eye(len(cx.simp(0)), dtype=np.int64)
    ns = nullspace_p(cx.bd(d), p)
    return np.array(ns, dtype=np.int64).T if ns else np.zeros((len(cx.simp(d)), 0), dtype=np.int64)


def mv_delta(X_maxs, U_maxs, V_maxs, p):
    X, U, V = Cx(X_maxs), Cx(U_maxs), Cx(V_maxs)
    A = Cx(list(U.S & V.S)) if U.S & V.S else None
    out = {}
    for n in range(0, X.top + 1):
        hX = X.betti(n, p)
        hU, hV = U.betti(n, p), V.betti(n, p)
        # H_{n-1}(A) -> H_{n-1}(U) ⊕ H_{n-1}(V)
        def ind_rank(m):
            if A is None or not A.simp(m):
                return 0, 0
            ZA = cycles_basis(A, m, p)
            parts_Z, parts_B = [], []
            for Y in (U, V):
                EY = embed(A.simp(m), Y.simp(m))
                parts_Z.append(EY @ ZA)
                parts_B.append(Y.bd(m + 1) if Y.simp(m + 1) else np.zeros((len(Y.simp(m)), 0), dtype=np.int64))
            Zs = np.vstack(parts_Z)
            Bs = np.block([[parts_B[0], np.zeros((parts_B[0].shape[0], parts_B[1].shape[1]), dtype=np.int64)],
                           [np.zeros((parts_B[1].shape[0], parts_B[0].shape[1]), dtype=np.int64), parts_B[1]]])
            rB = rank_p(Bs, p) if Bs.size else 0
            rZB = rank_p(np.hstack([Zs, Bs]), p)
            return A.betti(m, p), rZB - rB
        hA_nm1, rk_nm1 = ind_rank(n - 1) if n >= 1 else (0, 0)
        hA_n, rk_n = ind_rank(n)
        delta = hA_nm1 - rk_nm1
        coker_n = hU + hV - rk_n
        out[n] = dict(hX=hX, delta=delta, coker=coker_n, exact=(hX == coker_n + delta))
    return out


def tri_square(a, b, c, d):  # 方格 a-b-c-d 切两三角
    return [(a, b, c), (a, c, d)]


# 载体
S1_X = [(i, (i + 1) % 6) for i in range(6)]
S1_U = [(0, 1), (1, 2), (2, 3)]
S1_V = [(3, 4), (4, 5), (5, 0)]
DISK_X = [(0, 1, 2), (0, 2, 3)]
DISK_U = [(0, 1, 2)]
DISK_V = [(0, 2, 3)]
# 立方体表面：顶点 (x,y,z) -> 4x+2y+z
def v(x, y, z):
    return 4 * x + 2 * y + z
faces0 = [tri_square(v(0, 0, 0), v(0, 1, 0), v(0, 1, 1), v(0, 0, 1)),   # x=0
          tri_square(v(0, 0, 0), v(1, 0, 0), v(1, 0, 1), v(0, 0, 1)),   # y=0
          tri_square(v(0, 0, 0), v(1, 0, 0), v(1, 1, 0), v(0, 1, 0))]   # z=0
faces1 = [tri_square(v(1, 0, 0), v(1, 1, 0), v(1, 1, 1), v(1, 0, 1)),
          tri_square(v(0, 1, 0), v(1, 1, 0), v(1, 1, 1), v(0, 1, 1)),
          tri_square(v(0, 0, 1), v(1, 0, 1), v(1, 1, 1), v(0, 1, 1))]
CUBE_U = [t for f in faces0 for t in f]
CUBE_V = [t for f in faces1 for t in f]
CUBE_X = CUBE_U + CUBE_V
RP2_X = [(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 5), (0, 5, 1), (1, 2, 4), (2, 3, 5), (3, 4, 1), (4, 5, 2), (5, 1, 3)]
RP2_V = RP2_X[:5]
RP2_U = RP2_X[5:]
def tv(i, j):
    return 3 * (i % 3) + (j % 3)
TOR_X, TOR_U, TOR_V = [], [], []
for i in range(3):
    for j in range(3):
        sq = tri_square(tv(i, j), tv(i + 1, j), tv(i + 1, j + 1), tv(i, j + 1))
        TOR_X += sq
        (TOR_V if j == 2 else TOR_U).extend(sq)

carriers = [('S¹ 两弧', S1_X, S1_U, S1_V), ('圆盘 两三角', DISK_X, DISK_U, DISK_V),
            ('立方体表面 3+3', CUBE_X, CUBE_U, CUBE_V), ('RP² 星+Möbius', RP2_X, RP2_U, RP2_V),
            ('环面 两环带', TOR_X, TOR_U, TOR_V)]

print('=== A 臂 · MV 连接同态 ===')
tab = {}
exact_ok = True
for name, X, U, V in carriers:
    for p in (2, 3):
        r = mv_delta(X, U, V, p)
        tab[(name, p)] = r
        exact_ok &= all(x['exact'] for x in r.values())
        print(f"  {name:14s} F{p}: " + '  '.join(f"n={n}: H={x['hX']} δ={x['delta']} coker={x['coker']}" for n, x in r.items()))

# A1 核向量
for p in (2, 3):
    # H0(S⁰) -> H0(U)⊕H0(V)：两点 0,3 → 各自连通分支
    M = np.array([[1, 1], [1, 1]])  # 每片只有一个分支，两点都映到它
    ker = nullspace_p(M, p)
    tab[('S1ker', p)] = [list(map(int, k)) for k in ker]
k2, k3 = tab[('S1ker', 2)], tab[('S1ker', 3)]
check('A1 S¹ δ₁≠0 · 核 F₃=p−q · F₂=p+q',
      tab[('S¹ 两弧', 2)][1]['delta'] == 1 and tab[('S¹ 两弧', 3)][1]['delta'] == 1
      and k3 == [[2, 1]] and k2 == [[1, 1]], f"F₃ 核 {k3}（2≡−1）· F₂ 核 {k2}")
check('A2 圆盘 δ 全零', all(x['delta'] == 0 for p in (2, 3) for x in tab[('圆盘 两三角', p)].values()))
check('A3 RP² δ₂：F₂ 非零 · F₃ 零', tab[('RP² 星+Möbius', 2)][2]['delta'] == 1 and tab[('RP² 星+Möbius', 3)][2]['delta'] == 0)
check('A4 MV 正合核账 全载体全度', exact_ok)

# ---------------- B 臂 ----------------
print('\n=== B 臂 · n 根轴 ===')
# 区间 I：C0 = {v0, v1}, C1 = {e}, ∂e = v1 − v0
I_dims = [2, 1]
I_bd = {1: np.array([[-1], [1]], dtype=np.int64)}


def tensor_complex(dimsA, bdA, dimsB, bdB, koszul=True):
    """链复形张量积。返回 (dims, bd, cell_index, axis_part)。axis_part[d][s] 为分到「第 s 因子动作」的部分。"""
    topA, topB = len(dimsA) - 1, len(dimsB) - 1
    blocks = {}  # n -> list of (p,q,offset,size)
    dims = []
    for n in range(topA + topB + 1):
        off = 0
        bl = []
        for p_ in range(max(0, n - topB), min(topA, n) + 1):
            q = n - p_
            sz = dimsA[p_] * dimsB[q]
            bl.append((p_, q, off, sz))
            off += sz
        blocks[n] = bl
        dims.append(off)
    bdA_ = lambda p_: bdA.get(p_, np.zeros((dimsA[p_ - 1] if p_ >= 1 else 0, dimsA[p_]), dtype=np.int64))
    bdB_ = lambda q: bdB.get(q, np.zeros((dimsB[q - 1] if q >= 1 else 0, dimsB[q]), dtype=np.int64))
    bd, partA, partB = {}, {}, {}
    for n in range(1, len(dims)):
        MA = np.zeros((dims[n - 1], dims[n]), dtype=np.int64)
        MB = np.zeros_like(MA)
        tgt = {(p_, q): off for p_, q, off, _ in blocks[n - 1]}
        for p_, q, off, sz in blocks[n]:
            if p_ >= 1:
                o = tgt[(p_ - 1, q)]
                blk = np.kron(bdA_(p_), np.eye(dimsB[q], dtype=np.int64))
                MA[o:o + blk.shape[0], off:off + sz] += blk
            if q >= 1:
                o = tgt[(p_, q - 1)]
                sgn = (-1) ** p_ if koszul else 1
                blk = sgn * np.kron(np.eye(dimsA[p_], dtype=np.int64), bdB_(q))
                MB[o:o + blk.shape[0], off:off + sz] += blk
        bd[n] = MA + MB
        partA[n], partB[n] = MA, MB
    return dims, bd, partA, partB


def cube(n, koszul=True):
    """Iⁿ。返回 dims, bd, 以及每根轴的动作 parts[i][d]。"""
    dims, bd = list(I_dims), dict(I_bd)
    parts = [dict(I_bd)]
    for _ in range(n - 1):
        dims_new, bd_new, pA, pB = tensor_complex(dims, bd, I_dims, I_bd, koszul)
        # 旧各轴动作经 ⊗ id 延拓：只存在于 pA 内，需按旧轴拆
        new_parts = []
        for old in parts:
            _, _, pAi, _ = tensor_complex(dims, old, I_dims, {}, koszul)
            new_parts.append(pAi)
        new_parts.append(pB)
        dims, bd, parts = dims_new, bd_new, new_parts
    return dims, bd, parts


B_ok = {k: True for k in ('B1', 'B2', 'B3', 'B4')}
for n in range(1, 6):
    dims, bd, parts = cube(n)
    B_ok['B1'] &= sum(dims) == 3 ** n and all(dims[k] == comb(n, k) * 2 ** (n - k) for k in range(n + 1))
    # B2
    for d in range(1, n + 1):
        B_ok['B2'] &= np.array_equal(bd[d], sum(parts[i].get(d, 0 * bd[d]) for i in range(n)))
    pairs_nonzero = 0
    for d in range(2, n + 1):
        for i in range(n):
            Pi_d, Pi_dm = parts[i].get(d), parts[i].get(d - 1)
            if Pi_d is not None and Pi_dm is not None:
                B_ok['B2'] &= not np.any(Pi_dm @ Pi_d)
        for i, j in combinations(range(n), 2):
            a = parts[i][d - 1] @ parts[j][d] if (d in parts[j] and d - 1 in parts[i]) else 0
            b = parts[j][d - 1] @ parts[i][d] if (d in parts[i] and d - 1 in parts[j]) else 0
            s = a + b
            B_ok['B2'] &= not np.any(s)
            if np.any(a):
                pairs_nonzero += 1 if d == 2 else 0
    # B3：在 2-胞层数「交叉项非零的轴对」
    B_ok['B3'] &= pairs_nonzero == comb(n, 2)
    # B4
    _, bdu, _ = cube(n, koszul=False)
    zsq = [bdu[d - 1] @ bdu[d] for d in range(2, n + 1)]
    if n >= 2:
        B_ok['B4'] &= any(np.any(z) for z in zsq) and all(not np.any(z % 2) for z in zsq)
    print(f"  n={n}: 胞 {dims} 总 {sum(dims)} · 动作 {n} · 2-胞层非零交叉对 {pairs_nonzero} = C({n},2)={comb(n, 2)} · "
          f"无符号 ℤ 上 ∂²≠0 处 {sum(int(np.count_nonzero(z)) for z in zsq)}")
check('B1 胞相乘 3ⁿ · C(n,k)2^{n−k}', B_ok['B1'])
check('B2 ∂=Σ∂ᵢ · ∂ᵢ²=0 · 反交换', B_ok['B2'])
check('B3 对消对数 = C(n,2)', B_ok['B3'])
check('B4 证伪臂 无符号：ℤ 上 ∂²≠0，mod 2 上 ∂²=0', B_ok['B4'])


# B5 Künneth
def Z_homology(dims, bd):
    H = []
    for d in range(len(dims)):
        n = dims[d]
        rk_out = int(Matrix(bd[d]).rank()) if d in bd and bd[d].size else 0
        if d + 1 in bd and bd[d + 1].size:
            M = Matrix(bd[d + 1])
            rk_in = int(M.rank())
            snf = smith_normal_form(M, domain=ZZ)
            tors = sorted(abs(int(snf[i, i])) for i in range(min(snf.shape)) if abs(int(snf[i, i])) > 1)
        else:
            rk_in, tors = 0, []
        H.append((n - rk_out - rk_in, tors))
    return H


def kunneth_predict(HA, HB):
    top = len(HA) + len(HB) - 1
    out = []
    for n in range(top):
        free, tors = 0, []
        for p_ in range(len(HA)):
            q = n - p_
            if 0 <= q < len(HB):
                fA, tA = HA[p_]
                fB, tB = HB[q]
                free += fA * fB
                tors += tA * fB + tB * fA + [gcd(a, b) for a in tA for b in tB if gcd(a, b) > 1]
            q = n - 1 - p_
            if 0 <= q < len(HB):
                tors += [gcd(a, b) for a in HA[p_][1] for b in HB[q][1] if gcd(a, b) > 1]  # Tor
        out.append((free, sorted(tors)))
    return out


def primary(H):
    """挠部分化为初等因子（素数幂）再比：SNF 给不变因子 ℤ/6，预测给 ℤ/2⊕ℤ/3，同一个群。"""
    from sympy import factorint
    return [(f, sorted(p_ ** e for t in ts for p_, e in factorint(t).items())) for f, ts in H]


cw = {
    'S¹': ([1, 1], {1: np.zeros((1, 1), dtype=np.int64)}),
    'RP²': ([1, 1, 1], {1: np.zeros((1, 1), dtype=np.int64), 2: np.array([[2]], dtype=np.int64)}),
    'Klein': ([1, 2, 1], {1: np.zeros((1, 2), dtype=np.int64), 2: np.array([[2], [0]], dtype=np.int64)}),
    'M(ℤ/3)': ([1, 1, 1], {1: np.zeros((1, 1), dtype=np.int64), 2: np.array([[3]], dtype=np.int64)}),
}
kun_ok, tor_seen = True, None
print()
for a, b in [('S¹', 'S¹'), ('RP²', 'S¹'), ('RP²', 'RP²'), ('Klein', 'RP²'), ('RP²', 'M(ℤ/3)')]:
    dA, bA = cw[a]
    dB, bB = cw[b]
    dims, bd, _, _ = tensor_complex(dA, bA, dB, bB)
    for d in range(2, len(dims)):
        assert not np.any(bd[d - 1] @ bd[d])
    H = Z_homology(dims, bd)
    P = kunneth_predict(Z_homology(dA, bA), Z_homology(dB, bB))
    kun_ok &= primary(H) == primary(P)
    if (a, b) == ('RP²', 'RP²'):
        tor_seen = H[3]
    fmt = lambda h: ' · '.join(f"ℤ^{f}" + ''.join(f"⊕ℤ/{t}" for t in ts) if f or ts else '0' for f, ts in h)
    print(f"  {a}×{b}: H = {fmt(H)}")
check('B5 Künneth 实算 = 预测（⊗ ⊕ Tor）', kun_ok)
check('B5′ RP²×RP² 的 H₃ = ℤ/2（纯 Tor 项）', tor_seen == (0, [2]), f"H₃={tor_seen}")

print(f"\n{sum(res)}/{len(res)} PASS")
