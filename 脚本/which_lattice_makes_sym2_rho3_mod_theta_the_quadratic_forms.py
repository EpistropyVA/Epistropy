# -*- coding: utf-8 -*-
"""D1（对抗读 维 · 模2约化 487 · B-6）：Sym²(ρ₃) 模 (θ) ≅ S²V；𝔽₂³ 上二次型空间 ＝ S²(V*)；二者不同构（单子模分别 V、V*）。

构造：ρ₃ 取 ATLAS L27G1-Ar3aB0 生成元（与 `does_rho3_reduce_mod_two_to_the_natural_rep.py` 同一对）
      a ＝ [[1,θ,θ̄],[0,−1,0],[0,0,−1]] · b ＝ [[0,1,0],[0,0,1],[1,0,0]]，θ² ＋ θ ＋ 2 ＝ 0，ℤ[θ] 元记 (x,y) ＝ x ＋ yθ。
      模 (θ)：x ＋ yθ ↦ x mod 2；模 (θ̄)：θ ↦ −1，x ＋ yθ ↦ x − y mod 2。ρ₃' ＝ 逐元复共轭（θ ↔ θ̄）。
      V := ρ₃ 模 (θ)（列向量作用）；V* := (M⁻¹)ᵀ；S²(W) := 单项式基 x_ix_j（i ≤ j）上的对称幂；
      二次型空间 QF ＝ S²(V*)（Q ↦ Q∘g⁻¹）。Sym²(ρ₃) 的两种 ℤ[θ]-格：
        格 S ＝ 单项式基（对称幂格）· 格 Γ ＝ 对称张量基 {eᵢ⊗eᵢ, eᵢ⊗eⱼ＋eⱼ⊗eᵢ}。
判法：模同构 ⟺ ∃ 可逆 P 使 P·A₁(g) ＝ A₂(g)·P 对两生成元成立（𝔽₂ 线性方程组解空间全枚举）；
      子模格：63 个循环子模，极小者 ＝ 单子模，socle ＝ 其和；每个单子模与 V、V* 比同构。
预期（先写后跑）：
  P1 格 S 的 Sym²(ρ₃) 模 (θ) 与 S²(V) 逐元相等（函子性）· P2 S²V ≇ S²V* · P3 S²V 唯一单子模 ≅ V · P4 S²V* 唯一单子模 ≅ V*
  P5 二次型（函数）中「线性型 7 个 ＋ 0」对加法封闭，「零集 {0,p} 的 7 个 ＋ 0」不封闭
  P6 Sym²(ρ₃') 模 (θ) ≅ S²V*，Sym²(ρ₃) 模 (θ̄) ≅ S²V*（对抗读的改法）
  另报：格 Γ 模 (θ) 与 S²V、S²V* 各同构否（「Sym²(ρ₃) 模 (θ)」不指定格时的歧义）。
FAIL 格（预注册）：S²V ≅ S²V*。
证伪臂：① 同构判据对 S²V 与其随机共轭 P S²V P⁻¹ 必须报同构；② V 与 V* 必须报不同构（canon R7 读数）。
"""
import itertools, os, random
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "which_lattice_makes_sym2_rho3_mod_theta_the_quadratic_forms_results.txt")
LOG = []
def say(s=""):
    print(s); LOG.append(s)

# ---------------- Z[theta]
def zadd(x, y): return (x[0] + y[0], x[1] + y[1])
def zmul(x, y):
    a, b = x; c, d = y
    return (a * c - 2 * b * d, a * d + b * c - b * d)
def zconj(x): return (x[0] - x[1], -x[1])
Z0, Z1 = (0, 0), (1, 0)
TH, THB = (0, 1), (-1, -1)
assert zmul(TH, THB) == (2, 0)
def zmat_mul(A, B):
    n, m, k = len(A), len(B[0]), len(B)
    R = [[Z0] * m for _ in range(n)]
    for i in range(n):
        for j in range(m):
            s = Z0
            for t in range(k):
                s = zadd(s, zmul(A[i][t], B[t][j]))
            R[i][j] = s
    return R
ga = [[Z1, TH, THB], [Z0, (-1, 0), Z0], [Z0, Z0, (-1, 0)]]
gb = [[Z0, Z1, Z0], [Z0, Z0, Z1], [Z1, Z0, Z0]]
GENS = {"a": ga, "b": gb}
def red_theta(x): return x[0] & 1
def red_thetabar(x): return (x[0] - x[1]) & 1

# ---------------- symmetric square over a commutative ring (generic, with given add/mul)
PAIRS = [(i, j) for i in range(3) for j in range(i, 3)]  # 6 monomials
def sym2_monomial(M, add, mul, zero):
    # column action: e_i e_j -> (M e_i)(M e_j) = sum_{k,l} M[k][i] M[l][j] e_k e_l
    R = [[zero] * 6 for _ in range(6)]
    for c, (i, j) in enumerate(PAIRS):
        for k in range(3):
            for l in range(3):
                t = mul(M[k][i], M[l][j])
                r = PAIRS.index((min(k, l), max(k, l)))
                R[r][c] = add(R[r][c], t)
    return R
def sym2_tensor(M, add, mul, zero):
    # basis: f_(i,i) = e_i⊗e_i ; f_(i,j) = e_i⊗e_j + e_j⊗e_i (i<j). image of tensor: sum M[k][i]M[l][j] e_k⊗e_l (+sym)
    R = [[zero] * 6 for _ in range(6)]
    for c, (i, j) in enumerate(PAIRS):
        T = {}
        terms = [(i, j)] if i == j else [(i, j), (j, i)]
        for (p, q) in terms:
            for k in range(3):
                for l in range(3):
                    T[(k, l)] = add(T.get((k, l), zero), mul(M[k][p], M[l][q]))
        # express symmetric tensor T in basis: coefficient of f_(k,k) = T[k,k]; of f_(k,l) (k<l) = T[k,l] (= T[l,k])
        for r, (k, l) in enumerate(PAIRS):
            R[r][c] = T[(k, l)]
    return R

# ---------------- F2 linear algebra (matrices as list of rows of ints 0/1)
def f2(M): return [[x & 1 for x in row] for row in M]
def mmul(A, B):
    return [[sum(A[i][t] & B[t][j] for t in range(len(B))) & 1 for j in range(len(B[0]))] for i in range(len(A))]
def transpose(A): return [list(r) for r in zip(*A)]
def rank(M):
    rows = [int("".join(map(str, r)), 2) for r in M]
    r = 0
    ncol = len(M[0])
    for bit in reversed(range(ncol)):
        piv = next((k for k in range(r, len(rows)) if (rows[k] >> bit) & 1), None)
        if piv is None: continue
        rows[r], rows[piv] = rows[piv], rows[r]
        for k in range(len(rows)):
            if k != r and (rows[k] >> bit) & 1:
                rows[k] ^= rows[r]
        r += 1
    return r
def inv_f2(M):
    n = len(M)
    A = [row[:] + [1 if i == j else 0 for j in range(n)] for i, row in enumerate(M)]
    for c in range(n):
        p = next(r for r in range(c, n) if A[r][c])
        A[c], A[p] = A[p], A[c]
        for r in range(n):
            if r != c and A[r][c]:
                A[r] = [x ^ y for x, y in zip(A[r], A[c])]
    return [row[n:] for row in A]
def nullspace(rows, ncols):
    # rows: list of equations (lists of 0/1 length ncols); return basis of solutions
    R = [r[:] for r in rows]
    piv_cols, r = [], 0
    for c in range(ncols):
        p = next((k for k in range(r, len(R)) if R[k][c]), None)
        if p is None: continue
        R[r], R[p] = R[p], R[r]
        for k in range(len(R)):
            if k != r and R[k][c]:
                R[k] = [x ^ y for x, y in zip(R[k], R[r])]
        piv_cols.append(c); r += 1
    free = [c for c in range(ncols) if c not in piv_cols]
    basis = []
    for f in free:
        v = [0] * ncols; v[f] = 1
        for i, pc in enumerate(piv_cols):
            v[pc] = R[i][f]
        basis.append(v)
    return basis
def isomorphic(rep1, rep2):
    """rep: dict gen -> n×n F2 matrix. return (#intertwiner space dim, exists invertible)"""
    n = len(next(iter(rep1.values())))
    eqs = []
    for g in rep1:
        A, B = rep1[g], rep2[g]
        # (P A - B P)[i][j] = sum_k P[i][k]A[k][j] - B[i][k]P[k][j]; unknown P[i][k] index i*n+k
        for i in range(n):
            for j in range(n):
                row = [0] * (n * n)
                for k in range(n):
                    if A[k][j]: row[i * n + k] ^= 1
                    if B[i][k]: row[k * n + j] ^= 1
                eqs.append(row)
    basis = nullspace(eqs, n * n)
    found = False
    for coeffs in itertools.product((0, 1), repeat=len(basis)):
        if not any(coeffs): continue
        v = [0] * (n * n)
        for c, b in zip(coeffs, basis):
            if c: v = [x ^ y for x, y in zip(v, b)]
        P = [v[i * n:(i + 1) * n] for i in range(n)]
        if rank(P) == n:
            found = True; break
    return len(basis), found

def apply(M, v):  # v as list
    return [sum(M[i][j] & v[j] for j in range(len(v))) & 1 for i in range(len(M))]
def span(vecs, n):
    S = {tuple([0] * n)}
    for v in vecs:
        S |= {tuple(x ^ y for x, y in zip(s, v)) for s in S}
    return frozenset(S)
def cyclic_sub(rep, v):
    n = len(v)
    S = span([v], n); frontier = [v]
    while True:
        new = []
        for w in S:
            for M in rep.values():
                u = tuple(apply(M, list(w)))
                if u not in S: new.append(list(u))
        if not new: return S
        S = span([list(x) for x in S] + new, n)
def submodule_info(rep, Vrep, Vsrep):
    n = len(next(iter(rep.values())))
    cyc = {}
    for bits in range(1, 2 ** n):
        v = [(bits >> i) & 1 for i in range(n)]
        cyc[tuple(v)] = cyclic_sub(rep, v)
    subs = set(cyc.values())
    minimal = [S for S in subs if all(cyc[w] == S for w in S if any(w))]
    soc = span([list(w) for S in minimal for w in S], n)
    out = []
    for S in minimal:
        d = len(S).bit_length() - 1
        # basis of S
        B = []
        for w in S:
            if any(w) and len(span(B + [list(w)], n)) > len(span(B, n)):
                B.append(list(w))
        # restricted matrices: solve M b_j = sum c_ij b_i
        Bm = transpose(B)  # n×d
        res = {}
        for g, M in rep.items():
            cols = []
            for b in B:
                img = apply(M, b)
                # find coeffs c with Bm c = img (brute force, d <= 6)
                for c in itertools.product((0, 1), repeat=d):
                    if apply(Bm, list(c)) == img:
                        cols.append(list(c)); break
            res[g] = transpose(cols)
        tag = []
        if d == 3:
            tag.append("≅V" if isomorphic(res, Vrep)[1] else "")
            tag.append("≅V*" if isomorphic(res, Vsrep)[1] else "")
        out.append((d, "".join(tag) or "其他"))
    return len(subs), sorted(out), len(soc).bit_length() - 1

# ---------------- build modules
V = {g: f2([[red_theta(x) for x in row] for row in M]) for g, M in GENS.items()}
Vs = {g: transpose(inv_f2(V[g])) for g in V}
f2add = lambda x, y: (x + y) & 1
f2mul = lambda x, y: x & y
S2V = {g: sym2_monomial(V[g], f2add, f2mul, 0) for g in V}
S2Vs = {g: sym2_monomial(Vs[g], f2add, f2mul, 0) for g in Vs}
Sym2_rho3_S = {g: f2([[red_theta(x) for x in row] for row in sym2_monomial(M, zadd, zmul, Z0)]) for g, M in GENS.items()}
Sym2_rho3_G = {g: f2([[red_theta(x) for x in row] for row in sym2_tensor(M, zadd, zmul, Z0)]) for g, M in GENS.items()}
Sym2_rho3_S_bar = {g: f2([[red_thetabar(x) for x in row] for row in sym2_monomial(M, zadd, zmul, Z0)]) for g, M in GENS.items()}
GENSc = {g: [[zconj(x) for x in row] for row in M] for g, M in GENS.items()}
Sym2_rho3p_S = {g: f2([[red_theta(x) for x in row] for row in sym2_monomial(M, zadd, zmul, Z0)]) for g, M in GENSc.items()}

say("D1 · Sym²(ρ₃) 模 (θ) vs 𝔽₂³ 上二次型空间")
# sanity: relations of the reduced generators (a^2 = b^3 = (ab)^7 = 1)
def mpow(M, k):
    R = [[1 if i == j else 0 for j in range(len(M))] for i in range(len(M))]
    for _ in range(k): R = mmul(R, M)
    return R
I3 = mpow(V["a"], 0)
say(f"V 生成元关系 a²=1 {mpow(V['a'],2)==I3} · b³=1 {mpow(V['b'],3)==I3} · (ab)⁷=1 {mpow(mmul(V['a'],V['b']),7)==I3}")
P1 = all(Sym2_rho3_S[g] == S2V[g] for g in V)
say(f"P1 格 S：Sym²(ρ₃) 模 (θ) 与 S²V 逐元相等 : {P1}")
d12, iso_S2V_S2Vs = isomorphic(S2V, S2Vs)
say(f"P2 S²V ≅ S²V* ? {iso_S2V_S2Vs}（互缠空间维数 {d12}）")
n_sub, mins, socd = submodule_info(S2V, V, Vs)
say(f"P3 S²V : 子模数 {n_sub} · 单子模 {mins} · socle 维数 {socd}")
P3 = mins == [(3, "≅V")]
n_sub2, mins2, socd2 = submodule_info(S2Vs, V, Vs)
say(f"P4 S²V*（二次型）: 子模数 {n_sub2} · 单子模 {mins2} · socle 维数 {socd2}")
P4 = mins2 == [(3, "≅V*")]

# P5: quadratic forms as functions (value tuples), GL(3,2) orbit of linear forms and of zero-set-{0,p} forms
def qfun(q):
    vals = []
    for x in range(8):
        b = [(x >> i) & 1 for i in range(3)]
        v = q[0]*b[0] + q[1]*b[1] + q[2]*b[2] + q[3]*b[0]*b[1] + q[4]*b[0]*b[2] + q[5]*b[1]*b[2]
        vals.append(v & 1)
    return tuple(vals)
QS = {qfun(q) for q in itertools.product((0, 1), repeat=6)}
lin = {Q for Q in QS if all(Q[x ^ y] == Q[x] ^ Q[y] for x in range(8) for y in range(8)) and any(Q)}
z2 = {Q for Q in QS if sum(1 for v in Q if v == 0) == 2}
def closed(S):
    T = S | {tuple([0] * 8)}
    return all(tuple(a ^ b for a, b in zip(x, y)) in T for x in T for y in T)
P5 = len(lin) == 7 and len(z2) == 7 and closed(lin) and not closed(z2)
say(f"P5 线性型 {len(lin)} 个 ＋ 0 封闭 {closed(lin)} · 零集 {{0,p}} 型 {len(z2)} 个 ＋ 0 封闭 {closed(z2)}")
iso6a = isomorphic(Sym2_rho3p_S, S2Vs)[1]
iso6b = isomorphic(Sym2_rho3_S_bar, S2Vs)[1]
say(f"P6 Sym²(ρ₃') 模 (θ) ≅ S²V* : {iso6a} · Sym²(ρ₃) 模 (θ̄) ≅ S²V* : {iso6b}")
gS = isomorphic(Sym2_rho3_G, S2V)[1]; gSs = isomorphic(Sym2_rho3_G, S2Vs)[1]
n_subG, minsG, socG = submodule_info(Sym2_rho3_G, V, Vs)
say(f"另报 格 Γ（对称张量基）Sym²(ρ₃) 模 (θ): ≅S²V {gS} · ≅S²V* {gSs} · 单子模 {minsG}")

# arms
random.seed(0)
while True:
    P = [[random.randint(0, 1) for _ in range(6)] for _ in range(6)]
    if rank(P) == 6: break
Pi = inv_f2(P)
conjS2V = {g: mmul(mmul(P, S2V[g]), Pi) for g in S2V}
arm1 = isomorphic(S2V, conjS2V)[1]
arm2 = isomorphic(V, Vs)[1]
say(f"证伪臂① S²V vs 随机共轭：判同构 {arm1}（应 True）· 证伪臂② V vs V*：判同构 {arm2}（应 False）")
ok = P1 and (not iso_S2V_S2Vs) and P3 and P4 and P5 and iso6a and iso6b
arm_ok = arm1 and not arm2
head = (f"VERDICT D1: {'命题成立' if ok else ('命中 FAIL 格' if iso_S2V_S2Vs else '命题部分不符')} · S²V≅S²V* {iso_S2V_S2Vs} · "
        f"soc(S²V)={mins} · soc(S²V*)={mins2} · 格Γ≅S²V {gS} / ≅S²V* {gSs} · 臂 {'正常' if arm_ok else '异常'}")
with open(OUT, "w", encoding="utf-8") as fh:
    fh.write("\n".join([head] + LOG) + "\n")
print(head)
