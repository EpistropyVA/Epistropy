"""H²(GL(3,2); 𝔽₂³) 与 H¹：把 `Fano机制 ⟦锚:两个1344即H2两类⟧` 的「文献值，未算」换成计算。

方法：Cartan–Eilenberg 稳定元。P = 上三角幺幂（Sylow 2，阶 8）；
  H^n(G;M) ≅ { z ∈ H^n(P;M) : ∀g∈G, res_{P∩gPg⁻¹} z = res (c_g* z) }，c_g* z(a,b) = g·z(g⁻¹ag, g⁻¹bg)。
  M 为 2-群 ⟹ H^n 全部是 2-准素部分，定理给出整个群。
模：自然 g·m = gm · 对偶 g·m = (g⁻¹)ᵀm · 平凡 𝔽₂。

预注册（文献值）：
  N1 自然模 H¹ = 𝔽₂ · N2 自然模 H² = 𝔽₂ · D1/D2 对偶模同（转置逆外自同构对调二者）
  T1 平凡 H¹ = 0（单群）· T2 平凡 H² = 𝔽₂（Schur 乘子 ℤ/2）
证伪臂：
  A1 H¹ 两路：稳定元 vs 全群直接解导子（Der/Inn），三种模逐一相等 —— 不等 ⟹ 稳定元机器错，H² 读数作废
  A2 P 阶 8 且为 Sylow（168 = 8·21）；G 由两元生成且闭包 168
"""
import itertools
import numpy as np

res = []


def check(name, ok, detail=''):
    res.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


# ---------- F₂ 线性代数 ----------
def rref(M):
    M = (np.array(M, dtype=np.uint8) % 2).copy()
    rows, cols = M.shape
    piv = []
    r = 0
    for c in range(cols):
        if r == rows:
            break
        nz = np.nonzero(M[r:, c])[0]
        if len(nz) == 0:
            continue
        i = r + nz[0]
        M[[r, i]] = M[[i, r]]
        others = np.nonzero(M[:, c])[0]
        for j in others:
            if j != r:
                M[j] ^= M[r]
        piv.append(c)
        r += 1
    return M[:r], piv


def rank(M):
    if np.size(M) == 0:
        return 0
    return len(rref(M)[1])


def nullspace(M):
    M = np.array(M, dtype=np.uint8) % 2
    cols = M.shape[1]
    R, piv = rref(M) if M.shape[0] else (np.zeros((0, cols), np.uint8), [])
    free = [c for c in range(cols) if c not in piv]
    B = []
    for f in free:
        v = np.zeros(cols, np.uint8)
        v[f] = 1
        for i, pc in enumerate(piv):
            v[pc] = R[i, f]
        B.append(v)
    return np.array(B, dtype=np.uint8).reshape(len(B), cols)


# ---------- GL(3,2) ----------
def mat(bits):
    return np.array(bits, dtype=np.uint8).reshape(3, 3)


G = []
for bits in itertools.product((0, 1), repeat=9):
    A = mat(bits)
    if round(np.linalg.det(A.astype(float))) % 2:
        G.append(A)
key = lambda A: tuple(int(x) for x in A.flatten())
idx = {key(A): i for i, A in enumerate(G)}
N = len(G)
mul = np.zeros((N, N), dtype=np.int32)
for i, A in enumerate(G):
    for j, B in enumerate(G):
        mul[i, j] = idx[key((A @ B) % 2)]
e = idx[key(np.eye(3, dtype=np.uint8))]
inv = np.zeros(N, dtype=np.int32)
for i in range(N):
    inv[i] = int(np.nonzero(mul[i] == e)[0][0])

P = [i for i, A in enumerate(G) if np.all(np.tril(A, -1) == 0) and np.all(np.diag(A) == 1)]

# 生成元：找两元闭包为全群
def closure(gens):
    S = {e}
    frontier = [e]
    while frontier:
        nf = []
        for x in frontier:
            for s in gens:
                y = int(mul[x, s])
                if y not in S:
                    S.add(y)
                    nf.append(y)
        frontier = nf
    return S

gens = None
for a in range(N):
    for b in range(a + 1, N):
        if len(closure([a, b])) == N:
            gens = [a, b]
            break
    if gens:
        break
check('A2 |G|=168 · |P|=8 · 两元生成', N == 168 and len(P) == 8 and gens is not None, f"gens={gens}")


# ---------- 模 ----------
def module(kind):
    if kind == 'nat':
        return 3, [G[i] for i in range(N)]
    if kind == 'dual':
        return 3, [G[int(inv[i])].T.copy() for i in range(N)]
    return 1, [np.eye(1, dtype=np.uint8) for _ in range(N)]


# ---------- 小群上的余链 ----------
def cochain_maps(Q, act, d):
    """Q: 元素下标表（含 e）。返回 δ0: C⁰→C¹, δ1: C¹→C², δ2: C²→C³ 的矩阵（非规范化余链，dim d 系数）。"""
    q = len(Q)
    pos = {g: k for k, g in enumerate(Q)}
    def c1(a):
        return pos[a] * d
    def c2(a, b):
        return (pos[a] * q + pos[b]) * d
    def c3(a, b, c):
        return ((pos[a] * q + pos[b]) * q + pos[c]) * d
    D0 = np.zeros((q * d, d), np.uint8)
    for a in Q:
        D0[c1(a):c1(a) + d, :] ^= act[a]
        D0[c1(a):c1(a) + d, :] ^= np.eye(d, dtype=np.uint8)
    D1 = np.zeros((q * q * d, q * d), np.uint8)
    for a in Q:
        for b in Q:
            r = c2(a, b)
            D1[r:r + d, c1(b):c1(b) + d] ^= act[a]
            D1[r:r + d, c1(int(mul[a, b])):c1(int(mul[a, b])) + d] ^= np.eye(d, dtype=np.uint8)
            D1[r:r + d, c1(a):c1(a) + d] ^= np.eye(d, dtype=np.uint8)
    D2 = np.zeros((q ** 3 * d, q * q * d), np.uint8)
    I = np.eye(d, dtype=np.uint8)
    for a in Q:
        for b in Q:
            for c in Q:
                r = c3(a, b, c)
                D2[r:r + d, c2(b, c):c2(b, c) + d] ^= act[a]
                ab, bc = int(mul[a, b]), int(mul[b, c])
                D2[r:r + d, c2(ab, c):c2(ab, c) + d] ^= I
                D2[r:r + d, c2(a, bc):c2(a, bc) + d] ^= I
                D2[r:r + d, c2(a, b):c2(a, b) + d] ^= I
    return D0 % 2, D1 % 2, D2 % 2, pos


def H_dim(Q, act, d, n):
    D0, D1, D2, _ = cochain_maps(Q, act, d)
    if n == 1:
        return nullspace(D1).shape[0] - rank(D0)
    return nullspace(D2).shape[0] - rank(D1)


def stable_H(act, d, n):
    D0P, D1P, D2P, posP = cochain_maps(P, act, d)
    Dn, Dprev = (D1P, D0P) if n == 1 else (D2P, D1P)
    Z = nullspace(Dn)                   # 行 = Z^n(P) 基
    BP = rref(Dprev.T)[0] if rank(Dprev) else np.zeros((0, Dn.shape[1]), np.uint8)
    q = len(P)
    conds = []
    seenQ = {}
    Pset = set(P)
    for g in range(N):
        gPg = {int(mul[mul[g, p], inv[g]]) for p in P}
        Q = sorted(Pset & gPg)
        if len(Q) == 1:
            continue
        D0Q, D1Q, D2Q, posQ = cochain_maps(Q, act, d)
        BQ_gen = D0Q if n == 1 else D1Q
        qq = len(Q)
        rowsZ = []
        for z in Z:
            v = np.zeros((qq ** n) * d, np.uint8)
            for tup in itertools.product(Q, repeat=n):
                # res z
                kP = 0
                for t in tup:
                    kP = kP * q + posP[t]
                kQ = 0
                for t in tup:
                    kQ = kQ * qq + posQ[t]
                val = z[kP * d:(kP + 1) * d].copy()
                # c_g* z：g · z(g⁻¹ t g)
                conj = [int(mul[mul[inv[g], t], g]) for t in tup]
                kc = 0
                for t in conj:
                    kc = kc * q + posP[t]
                val ^= (act[g] @ z[kc * d:(kc + 1) * d]) % 2
                v[kQ * d:(kQ + 1) * d] = val
            rowsZ.append(v)
        # 条件：Σ c_i v_i ∈ im(BQ_gen)  ⟺ 投影到 im 的补为零
        Bspace = rref(BQ_gen.T)[0] if rank(BQ_gen) else np.zeros((0, (qq ** n) * d), np.uint8)
        # 求补空间投影：对 [Bspace; V] 做消元，取 V 在 Bspace 外的坐标
        Vt = np.array(rowsZ, np.uint8)
        # 线性映射 c ↦ c·V mod B：用 B 的零化子 W（W·b=0 ∀b∈B）
        W = nullspace(Bspace) if Bspace.shape[0] else np.eye((qq ** n) * d, dtype=np.uint8)
        conds.append((W @ Vt.T) % 2)   # 每行一条线性条件，作用于 Z 坐标
    C = np.vstack(conds) if conds else np.zeros((0, Z.shape[0]), np.uint8)
    S = nullspace(C) if C.shape[0] else np.eye(Z.shape[0], dtype=np.uint8)
    dimS = S.shape[0]
    # B^n(P) 在 Z 坐标里的维数 = rank(BP)
    return dimS - rank(BP), Z.shape[0], rank(BP)


def direct_H1(act, d):
    count = 0
    s0, s1 = gens
    for va in itertools.product((0, 1), repeat=d):
        for vb in itertools.product((0, 1), repeat=d):
            dv = {e: np.zeros(d, np.uint8)}
            ok = True
            frontier = [e]
            sval = {s0: np.array(va, np.uint8), s1: np.array(vb, np.uint8)}
            while frontier and ok:
                nf = []
                for x in frontier:
                    for s in gens:
                        y = int(mul[x, s])
                        val = (dv[x] + act[x] @ sval[s]) % 2
                        if y in dv:
                            if not np.array_equal(dv[y], val):
                                ok = False
                                break
                        else:
                            dv[y] = val
                            nf.append(y)
                    if not ok:
                        break
                frontier = nf
            count += ok
    dimDer = int(round(np.log2(count)))
    fixed = sum(all(np.array_equal((act[g] @ np.array(m, np.uint8)) % 2, np.array(m, np.uint8)) for g in gens)
                for m in itertools.product((0, 1), repeat=d))
    dimInn = d - int(round(np.log2(fixed)))
    return dimDer - dimInn


expect = {'nat': (1, 1), 'dual': (1, 1), 'triv': (0, 1)}
for kind in ('nat', 'dual', 'triv'):
    d, act = module(kind)
    h1s, _, _ = stable_H(act, d, 1)
    h1d = direct_H1(act, d)
    h2s, zP, bP = stable_H(act, d, 2)
    h2P = H_dim(P, act, d, 2)
    print(f"  {kind:5s}: H¹ 稳定元 {h1s} · H¹ 直接 {h1d} · H²(P) {h2P} · H²(G) 稳定元 {h2s}")
    check(f'A1 {kind} H¹ 两路一致', h1s == h1d)
    check(f'{kind} H¹ = {expect[kind][0]}', h1s == expect[kind][0])
    check(f'{kind} H² = {expect[kind][1]}', h2s == expect[kind][1])

print(f"\n{sum(res)}/{len(res)} PASS")
