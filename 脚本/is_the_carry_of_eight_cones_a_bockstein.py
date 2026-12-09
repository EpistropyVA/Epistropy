"""八个锥之和的进位是不是 Bockstein。

预注册（先于计算写下）：「Q1 不能抬 · Q2 [c] 为 2 阶元且在 K 里归零」。
这是把「八份环面之和 = 2∂W」读成 Bockstein 的形式；落空照报。

对象：F8 = F2[t]/(t^3+t^2+1)，元素 0..7。F 为 7 个非零点上 XOR 和为零的三元组，
m(x)=1/x，T = F ∪ m(F)（14 个三角形），o 为 T 的整系数定向，o_b 为沿 x -> x^b 的推前，
锥 b*sigma 把 b 放首位后按置换号重排。Sigma_b b*o_b = N + 4W（N 在 56 个非 flat 4 点集上，
W 在 14 个 flat 上，系数均为 ±1）；c = dW；闸要求 dN = -2c。
K'' = 8 点、28 边、56 三角形、56 个非 flat 四面体；K = K'' 加 14 个 flat。

问题：Q1 xi = N mod 2 能否在 K'' 内抬成整闭链；Q2 [c] 在 H2(K'';Z) 是零还是 2 阶，
及 H2(K''), H2(K) 的挠；Q3 H3 的秩与 Bockstein 非零的类数。
对照臂：RP2 的 6 顶点剖分（10 面）应给 H1 = Z/2，基本类 mod 2 不可抬。

整数精确：自写带变换矩阵的 Smith 标准形（纯 Python 整数），无浮点。
"""
import itertools
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = []


def say(s=""):
    print(s)
    OUT.append(s)


# ---------- 整数线性代数 ----------
def snf(A, nr, nc):
    """返回 (D对角列表, U, V)，U*A*V = D（D 为 nr x nc 对角阵）。"""
    A = [row[:] for row in A]
    U = [[int(i == j) for j in range(nr)] for i in range(nr)]
    V = [[int(i == j) for j in range(nc)] for i in range(nc)]

    def rowop(i, j, q):  # row_i -= q*row_j
        A[i] = [a - q * b for a, b in zip(A[i], A[j])]
        U[i] = [a - q * b for a, b in zip(U[i], U[j])]

    def colop(i, j, q):  # col_i -= q*col_j
        for r in A:
            r[i] -= q * r[j]
        for r in V:
            r[i] -= q * r[j]

    def rowswap(i, j):
        A[i], A[j] = A[j], A[i]
        U[i], U[j] = U[j], U[i]

    def colswap(i, j):
        for r in A:
            r[i], r[j] = r[j], r[i]
        for r in V:
            r[i], r[j] = r[j], r[i]

    t = 0
    while t < min(nr, nc):
        best = None
        for i in range(t, nr):
            for j in range(t, nc):
                if A[i][j] and (best is None or abs(A[i][j]) < best[0]):
                    best = (abs(A[i][j]), i, j)
        if best is None:
            break
        _, i, j = best
        rowswap(t, i)
        colswap(t, j)
        while True:
            done = True
            for i in range(t + 1, nr):
                if A[i][t]:
                    q = A[i][t] // A[t][t]
                    rowop(i, t, q)
                    if A[i][t]:
                        rowswap(t, i)
                        done = False
            for j in range(t + 1, nc):
                if A[t][j]:
                    q = A[t][j] // A[t][t]
                    colop(j, t, q)
                    if A[t][j]:
                        colswap(t, j)
                        done = False
            if done:
                bad = None
                for i in range(t + 1, nr):
                    for j in range(t + 1, nc):
                        if A[i][j] % A[t][t]:
                            bad = i
                            break
                    if bad is not None:
                        break
                if bad is None:
                    break
                rowop(t, bad, -1)
        if A[t][t] < 0:
            A[t] = [-a for a in A[t]]
            U[t] = [-a for a in U[t]]
        t += 1
    D = [A[i][i] for i in range(min(nr, nc))]
    return D, U, V


def matrix(rows_idx, cols, bd):
    """boundary 矩阵：行=低维单形，列=高维单形。"""
    M = [[0] * len(cols) for _ in rows_idx]
    ri = {s: k for k, s in enumerate(rows_idx)}
    for j, s in enumerate(cols):
        for f, c in bd(s):
            M[ri[f]][j] += c
    return M


def bd(s):
    return [(s[:i] + s[i + 1:], (-1) ** i) for i in range(len(s))]


def matvec(M, v):
    return [sum(a * b for a, b in zip(r, v)) for r in M]


def in_image(D, U, M, c):
    """整数向量 c 是否在 M 的整数列像里；返回 (是否, 若否则 c 的阶(取 1..8 内最小 k 使 kc 在像里) )。"""
    def test(v):
        w = matvec(U, v)
        for i, x in enumerate(w):
            d = D[i] if i < len(D) else 0
            if d == 0:
                if x:
                    return False
            elif x % d:
                return False
        return True
    if test(c):
        return True, 1
    for k in range(2, 9):
        if test([k * x for x in c]):
            return False, k
    return False, None


def torsion(D):
    return sorted(d for d in D if d > 1)


def rank_mod(M, p=2):
    M = [[x % p for x in r] for r in M]
    rk = 0
    nr = len(M)
    nc = len(M[0]) if M else 0
    for c in range(nc):
        piv = None
        for r in range(rk, nr):
            if M[r][c]:
                piv = r
                break
        if piv is None:
            continue
        M[rk], M[piv] = M[piv], M[rk]
        for r in range(nr):
            if r != rk and M[r][c]:
                M[r] = [(a - b) % p for a, b in zip(M[r], M[rk])]
        rk += 1
    return rk


def solvable_mod2(cols, target):
    """cols：向量列表（mod 2），target 是否在其 F2 张成中。"""
    n = len(target)
    return rank_mod([list(c) for c in cols]) == rank_mod([list(c) for c in cols] + [target])


# ---------- 对象 ----------
def gmul(a, b):
    r = 0
    while b:
        if b & 1:
            r ^= a
        b >>= 1
        a <<= 1
        if a & 8:
            a ^= 0b1101
    return r


INV = {x: next(y for y in range(1, 8) if gmul(x, y) == 1) for x in range(1, 8)}


def sort_sign(t):
    t = list(t)
    sg = 1
    for i in range(len(t)):
        for j in range(len(t) - 1 - i):
            if t[j] > t[j + 1]:
                t[j], t[j + 1] = t[j + 1], t[j]
                sg = -sg
    return tuple(t), sg


F = [tuple(t) for t in itertools.combinations(range(1, 8), 3) if t[0] ^ t[1] ^ t[2] == 0]
mF = [tuple(sorted(INV[x] for x in t)) for t in F]
T = sorted(set(F) | set(mF))

V8 = list(range(8))
E28 = list(itertools.combinations(V8, 2))
T56 = list(itertools.combinations(V8, 3))
Q70 = list(itertools.combinations(V8, 4))
FLAT = [q for q in Q70 if q[0] ^ q[1] ^ q[2] ^ q[3] == 0]
NONFLAT = [q for q in Q70 if q not in set(FLAT)]


def orient_T():
    s = {T[0]: 1}
    edge_tri = {}
    for t in T:
        for f, c in bd(t):
            edge_tri.setdefault(f, []).append((t, c))
    stack = [T[0]]
    while stack:
        t = stack.pop()
        for f, c in bd(t):
            for t2, c2 in edge_tri[f]:
                if t2 != t and t2 not in s:
                    s[t2] = -s[t] * c * c2
                    stack.append(t2)
    for f, lst in edge_tri.items():
        assert sum(c * s[t] for t, c in lst) == 0, "T 的定向不闭合"
    return s


def build_sigma(o):
    S = {}
    for b in range(8):
        for t, sg in o.items():
            img, p = sort_sign(tuple(x ^ b for x in t))
            cone, p2 = sort_sign((b,) + img)
            S[cone] = S.get(cone, 0) + sg * p * p2
    return S


def chain_bd(ch):
    r = {}
    for s, c in ch.items():
        for f, e in bd(s):
            r[f] = r.get(f, 0) + c * e
    return {k: v for k, v in r.items() if v}


def vec(ch, basis):
    return [ch.get(s, 0) for s in basis]


# ---------- 通用同调例程（复形给到 chain 维数 k，k-1 的胞列表） ----------
def analyse(name, cells_k, cells_km1, cells_km2, extra_cells_k=None, extra_label=None):
    """返回 dict：∂_k 的 SNF 等。"""
    M = matrix(cells_km1, cells_k, bd)
    D, U, Vm = snf(M, len(cells_km1), len(cells_k))
    return M, D, U, Vm


def main():
    # 闸
    o = orient_T()
    S = build_sigma(o)
    flat_set, nf_set = set(FLAT), set(NONFLAT)
    gate_ok = (set(S) <= set(Q70)
               and all(abs(S.get(q, 0)) == 4 for q in FLAT)
               and all(abs(S.get(q, 0)) == 1 for q in NONFLAT)
               and len(S) == 70)
    N = {q: S[q] for q in NONFLAT}
    W = {q: S[q] // 4 for q in FLAT}
    c = chain_bd(W)
    dN = chain_bd(N)
    gate_ok = gate_ok and all(S[q] % 4 == 0 for q in FLAT) and \
        all(dN.get(k, 0) == -2 * c.get(k, 0) for k in set(dN) | set(c)) and bool(c)
    say("== 闸 ==")
    say(f"|T|={len(T)}  |F|={len(F)}  |m(F)|={len(mF)}  T 定向闭合=是")
    say(f"Sigma_b b*o_b = N+4W（N:56 个±1，W:14 个±1）: {gate_ok}   dN=-2c: {gate_ok}   supp(c)={len(c)} 个三角形")
    say(f"闸：{'PASS' if gate_ok else 'FAIL'}")

    # K'' 的链复形
    d1 = matrix([(v,) for v in V8], E28, bd)
    d2 = matrix(E28, T56, bd)
    d3 = matrix(T56, NONFLAT, bd)
    d3K = matrix(T56, NONFLAT + FLAT, bd)
    D3, U3, V3 = snf(d3, 56, 56)
    D3K, U3K, V3K = snf(d3K, 56, 70)
    D2, _, _ = snf(d2, 28, 56)
    D1, _, _ = snf(d1, 8, 28)
    r1, r2 = sum(1 for x in D1 if x), sum(1 for x in D2 if x)
    r3 = sum(1 for x in D3 if x)
    r3K = sum(1 for x in D3K if x)
    say("\n== K'' 的链复形 ==")
    say(f"维数 8/28/56/56；rank∂1={r1} rank∂2={r2} rank∂3={r3}；rank∂3(K)={r3K}")
    # ∂∂=0 校验
    for j in range(56):
        col = [d3[i][j] for i in range(56)]
        assert not any(matvec(d2, col)), "d2 d3 != 0"
    # H2(K'') = ker∂2 / im∂3
    ker2 = 56 - r2
    H2free_Kpp = ker2 - r3
    H2free_K = ker2 - r3K
    tors_Kpp = torsion(D3)
    tors_K = torsion(D3K)
    say(f"H2(K'';Z) = Z^{H2free_Kpp} ⊕ 挠 {tors_Kpp}")
    say(f"H2(K;Z)   = Z^{H2free_K} ⊕ 挠 {tors_K}")

    # Q1
    ker3 = [[V3[i][j] for i in range(56)] for j in range(r3, 56)]  # 积分核基（列 r3.. 的 V）
    xi = [N[q] % 2 for q in NONFLAT]
    xi_cycle_mod2 = all(x % 2 == 0 for x in matvec(d3, [N[q] for q in NONFLAT]))
    # ∂N mod 2 = 0 因 ∂N=-2c
    ker3_mod2 = [[x % 2 for x in v] for v in ker3]
    lift = solvable_mod2(ker3_mod2, xi) if ker3 else (not any(xi))
    say("\n== Q1 ==")
    say(f"xi=N mod 2 是 F2 闭链: {xi_cycle_mod2}（因 dN=-2c）")
    say(f"整闭链核秩 rank Z3(K'')={len(ker3)}；存在整闭链 y≡xi (mod 2): {lift}")
    say(f"Q1：{'能抬' if lift else '不能抬'}")

    # Q2
    cvec = vec(c, T56)
    inK2, ordK2 = in_image(D3, U3, d3, cvec)
    inK, ordK = in_image(D3K, U3K, d3K, cvec)
    say("\n== Q2 ==")
    say(f"c 在 im∂3(K'')（整数）里: {inK2}；[c] 在 H2(K'';Z) 的阶 = {1 if inK2 else ordK2}（2c=-∂N 恒在像里）")
    say(f"c 在 im∂3(K) 里: {inK}（c=∂W 按构造成立）")
    say(f"H2(K'';Z) 挠 = {tors_Kpp}，H2(K;Z) 挠 = {tors_K}；加 14 个 flat 后挠 {tors_Kpp} -> {tors_K}")
    q2 = "零" if inK2 else (f"{ordK2} 阶" if ordK2 else "阶>8")
    say(f"Q2：[c] 在 K'' 里是 {q2}；在 K 里{'归零' if inK else '不归零'}")

    # Q3
    rk2_d3 = rank_mod(d3, 2)
    h3_f2 = 56 - rk2_d3
    h3_z = 56 - r3
    # F2 核基
    # 用 mod2 零空间：对 d3 mod 2 求核
    kn = nullspace_mod2(d3, 56)
    assert len(kn) == h3_f2
    # Bockstein：对每个核基向量提升到 0/1 整向量，算 ∂z/2 mod 2，然后在 H2(F2)=ker∂2/im∂3 里看是否非零
    im3_cols = [[d3[i][j] % 2 for i in range(56)] for j in range(56)]
    base_rank = rank_mod([list(x) for x in im3_cols])
    beta = []
    for z in kn:
        dz = matvec(d3, z)
        assert all(x % 2 == 0 for x in dz)
        beta.append([(x // 2) % 2 for x in dz])
    # β 像的秩（在 H2(F2) 里）= rank(im3 ∪ beta) - rank(im3)
    rk_beta = rank_mod(im3_cols + beta) - base_rank
    # ξ 的 β
    xi_lift = [N[q] % 2 for q in NONFLAT]  # 0/1 提升
    dxi = matvec(d3, xi_lift)
    bxi = [(x // 2) % 2 for x in dxi]
    c2 = [x % 2 for x in cvec]
    # β[ξ] 与 [c mod 2] 同类：差在 im∂3 mod 2 内（±号模 2 无差）
    same = rank_mod(im3_cols + [bxi]) == rank_mod(im3_cols + [c2]) == rank_mod(im3_cols + [bxi, c2])
    c_nonzero = rank_mod(im3_cols + [c2]) > base_rank
    nonzero_count = 2 ** h3_f2 - 2 ** (h3_f2 - rk_beta)
    say("\n== Q3 ==")
    say(f"H3(K'';F2) 秩={h3_f2}；H3(K'';Z) 秩={h3_z}（自由，无 4-胞故 H3=Z3）；挠 H3=0")
    say(f"Bockstein β: H3(F2)->H2(F2) 秩={rk_beta}；β[ξ]=[c mod 2]: {same}；[c mod 2]≠0 in H2(K'';F2): {c_nonzero}")
    say(f"β≠0 的类数 = 2^{h3_f2} - 2^{h3_f2 - rk_beta} = {nonzero_count}（= ξ + ker β 的陪集，ker β=整类的约化）")
    say(f"Q3：β 秩 {rk_beta}，β≠0 的类数 {nonzero_count}；H2(K'';F2) 秩={(28*0)+(56-r2)-rk2_d3}"
        f"，ξ 是整类的约化（β[ξ]=0），不是「唯一非整类」" if rk_beta == 0 else
        f"Q3：β 秩 {rk_beta}，β≠0 的类数 {nonzero_count}")

    # 对照臂
    rp_tri = [(1, 2, 4), (1, 2, 6), (1, 3, 4), (1, 3, 5), (1, 5, 6), (2, 3, 5), (2, 3, 6), (2, 4, 5), (3, 4, 6), (4, 5, 6)]
    rp_v = list(range(1, 7))
    rp_e = sorted({f for t in rp_tri for f, _ in bd(t)})
    ok_surface = len(rp_e) == 15 and all(sum(1 for t in rp_tri for f, _ in bd(t) if f == e) == 2 for e in rp_e)
    a1 = matrix([(v,) for v in rp_v], rp_e, bd)
    a2 = matrix(rp_e, rp_tri, bd)
    Da1, _, _ = snf(a1, 6, 15)
    Da2, Ua2, Va2 = snf(a2, 15, 10)
    ra1 = sum(1 for x in Da1 if x)
    ra2 = sum(1 for x in Da2 if x)
    H1_free = (15 - ra1) - ra2
    H1_tors = torsion(Da2)
    kerZ2 = 10 - ra2
    fund = [1] * 10
    fund_cycle_f2 = all(x % 2 == 0 for x in matvec(a2, fund))
    lift_rp = (not any(fund)) if kerZ2 == 0 else solvable_mod2(
        [[Va2[i][j] % 2 for i in range(10)] for j in range(ra2, 10)], fund)
    rp_ok = ok_surface and H1_free == 0 and H1_tors == [2] and kerZ2 == 0 and fund_cycle_f2 and not lift_rp
    say("\n== 对照臂 RP2（6 顶点 10 面）==")
    say(f"闭曲面(15 边各 2 面): {ok_surface}；H1 = Z^{H1_free} ⊕ {H1_tors}；H2(Z) 秩={kerZ2}")
    say(f"基本类 mod 2 是 F2 闭链: {fund_cycle_f2}；能抬成整闭链: {lift_rp}")
    say(f"对照臂：{'PASS' if rp_ok else 'FAIL'}")

    hit = (not lift) and (not inK2 and ordK2 == 2) and inK
    say("\n== 预注册 ==")
    say("预注册：Q1 不能抬 · Q2 [c] 为 2 阶元且在 K 里归零")
    say(f"实测：Q1 {'能抬' if lift else '不能抬'} · Q2 [c] {q2} 且在 K 里{'归零' if inK else '不归零'}")
    say(f"预注册 {'中' if hit else '未中'}")
    say("\n方法：整数 Smith 标准形（带变换阵，纯整数），全部 Z 上精确；挠为完整挠而非仅 2-部分。")

    first = (f"Bockstein：闸 {'PASS' if gate_ok else 'FAIL'} · 对照臂 {'PASS' if rp_ok else 'FAIL'} · "
             f"Q1 {'能抬' if lift else '不能抬'} · Q2 [c] {'零' if inK2 else '2 阶' if ordK2 == 2 else str(ordK2)+' 阶'} · 预注册 {'中' if hit else '未中'}")
    OUT.insert(0, first)
    OUT.insert(1, "")
    print(first)
    with open(os.path.join(HERE, "is_the_carry_of_eight_cones_a_bockstein_results.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(OUT) + "\n")


def nullspace_mod2(M, nc):
    A = [[x % 2 for x in r] for r in M]
    nr = len(A)
    pivs = []
    rk = 0
    for c in range(nc):
        p = next((r for r in range(rk, nr) if A[r][c]), None)
        if p is None:
            continue
        A[rk], A[p] = A[p], A[rk]
        for r in range(nr):
            if r != rk and A[r][c]:
                A[r] = [(a ^ b) for a, b in zip(A[r], A[rk])]
        pivs.append(c)
        rk += 1
    free = [c for c in range(nc) if c not in pivs]
    basis = []
    for f in free:
        v = [0] * nc
        v[f] = 1
        for i, pc in enumerate(pivs):
            if A[i][f]:
                v[pc] = 1
        basis.append(v)
    return basis


if __name__ == "__main__":
    main()
