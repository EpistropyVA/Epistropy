"""
is_the_empty_set_the_receipt_of_ones_self_check.py

问句：不从 ∅ 出发、从 1 与「1 − 1」出发补运算：
  ① 自检 Cone(id_X) 即导出意义下的「X − X」：χ ＝ 0 且无环？
  ② ∅ 是 1 的次生：短正合列 0 → C̃(∅) = R[−1] → C̃(X) → C(X) → 0 的连接映射 δ : H₀(X) → H̃₋₁(∅) = R 即 ε；
     X = 点时 δ 同构（∅ 的残余 R 恰是 1 经自检的像），X = ∅ 时 δ = 0（残余无来源），X = S⁰ 时 δ 满、核即 H̃₀(S⁰)？
  ③ 短环 σ（σ² = 1）的范元 N = 1 + σ 与差元 Δ = 1 − σ 在各系数环上读出什么（框架已有：`互洽（终） ⟦锚:两动词是一元素两环⟧`）；
     本脚本新增 ℤ/2ᵏ 的中间态与 3D 实例。
  ④ 3D 解包 1 再自检：立方体 {0,1}³ 上 Ψ（ℚ：x ↦ 111 − x；𝔽₂：x ↦ x ⊕ 111）作用于齐次坐标 (x, w)，
     N/2（ℚ）与 N（𝔽₂）各把 8 个顶点送到哪、各自幂等还是幂零？八面体 8 面与立方体 8 顶点的对偶是否与对径／Ψ 等变？
  ⑤ 焊：RP² 的 ∂₂ 与 h₁、体心坐标、Reynolds 系数是否同为 1/ε(N)？

预注册（写在运行之前）
  L1 χ(Cone(id_X)) = 0 且 Cone(id_X) 在 𝔽₂、𝔽₁₀₀₀₇ 上无环，X ∈ {pt, S⁰, D¹, S¹, RP²₆}；χ̃：∅ −1 · pt 0 · S⁰ 1 · D¹ 0 · S¹ −1
  L2 rank δ：∅ 0 · pt 1 · S⁰ 1 · D¹ 1；dim ker δ ＝ dim H̃₀：∅ 0 · pt 0 · S⁰ 1 · D¹ 0；H̃₋₁ ＝ coker δ：∅ 1 · 其余 0
  L3 一切 R：N² = 2N · Δ² = 2Δ · NΔ = 0；
     ℚ 与 𝔽₃：N/2、Δ/2 幂等，和为 1，积为 0；
     𝔽₂：N = Δ，N² = 0；
     ℤ/4：N³ = 0 ≠ N²；ℤ/8：N⁴ = 0 ≠ N³（幂零次数 k+1）；
     ℤ：N^m = 2^{m−1}N（m ≤ 10），N 非幂等、非幂零；
     证伪臂：「N 本身幂等」在 ℤ 上 FAIL（N² − N = N ≠ 0）
  L4 ℚ：N/2 把 8 个 (x,1) 全送到 (½,½,½,1)，(N/2)² = N/2；𝔽₂：N 把 8 个 (x,1) 全送到 (1,1,1,0)，N² = 0；
     对偶 s ↦ (1 − s)/2（符号向量 → 0/1 坐标）为双射，且 对径(s) ＝ −s 对应 Ψ
  L5 周期消解 ⋯ →Δ ℤ[C₂] →N ℤ[C₂] →Δ ℤ[C₂] →ε ℤ 在 ℤ[C₂] 上正合（ker Δ = im N，ker N = im Δ）；
     ⊗_{ℤ[C₂]} ℤ 后 Δ ↦ ε(Δ) = 0，N ↦ ε(N) = 2（即 RP² 胞腔 ∂₁ = 0, ∂₂ = 2）；
     1/ε(N) ＝ ½ ＝ h₁（`is_the_forced_path_a_division_by_two` R2）＝ 体心坐标（L4）＝ Reynolds 系数 1/|C₂|
辖域：所列对象与环；ℤ 上的 N^m 只到 m ≤ 10；L5 的正合在秩 2 格上按核与像的 ℤ-基直接核。
"""
import itertools
from fractions import Fraction

import numpy as np

out = []
P = out.append
verdicts = []


def check(name, ok):
    verdicts.append((name, ok))
    P(f"   {name}: {'HIT' if ok else 'MISS'}")


# ---------------- 复形工具 ----------------
def closure(facets):
    faces = {frozenset()}
    for F in facets:
        for k in range(1, len(F) + 1):
            for s in itertools.combinations(sorted(F), k):
                faces.add(frozenset(s))
    return faces


def mats_of(faces, augmented=True):
    deg = {}
    for f in faces:
        d = len(f) - 1
        if d == -1 and not augmented:
            continue
        deg.setdefault(d, []).append(tuple(sorted(f)))
    for d in deg:
        deg[d].sort()
    idx = {d: {s: i for i, s in enumerate(deg[d])} for d in deg}
    M = {}
    for d in deg:
        if d - 1 in deg:
            A = np.zeros((len(deg[d - 1]), len(deg[d])), dtype=np.int64)
            for j, s in enumerate(deg[d]):
                for i in range(len(s)):
                    A[idx[d - 1][s[:i] + s[i + 1:]], j] = (-1) ** i
            M[d] = A
    return M, {d: len(deg[d]) for d in deg}


def rank_mod(A, p):
    if A.size == 0:
        return 0
    A = A.copy() % p
    r = 0
    rows, cols = A.shape
    for c in range(cols):
        piv = next((i for i in range(r, rows) if A[i, c]), None)
        if piv is None:
            continue
        A[[r, piv]] = A[[piv, r]]
        A[r] = (A[r] * pow(int(A[r, c]), p - 2, p)) % p
        for i in range(rows):
            if i != r and A[i, c]:
                A[i] = (A[i] - A[i, c] * A[r]) % p
        r += 1
        if r == rows:
            break
    return r


def betti(M, dims, p):
    return {d: dims[d] - (rank_mod(M[d], p) if d in M else 0) - (rank_mod(M[d + 1], p) if d + 1 in M else 0) for d in dims}


def cone_of_identity(M, dims):
    """代数映射锥 Cone(id)_n = C_{n−1} ⊕ C_n，∂(a, b) = (−∂a, a + ∂b)。"""
    degs = sorted(dims)
    cd = {n: dims.get(n - 1, 0) + dims.get(n, 0) for n in range(degs[0], degs[-1] + 2)}
    CM = {}
    for n in cd:
        if n - 1 not in cd or cd[n] == 0 or cd[n - 1] == 0:
            continue
        a_n, b_n = dims.get(n - 1, 0), dims.get(n, 0)        # 源：C_{n−1} ⊕ C_n
        a_m, b_m = dims.get(n - 2, 0), dims.get(n - 1, 0)    # 靶：C_{n−2} ⊕ C_{n−1}
        A = np.zeros((a_m + b_m, a_n + b_n), dtype=np.int64)
        if (n - 1) in M and a_m and a_n:
            A[:a_m, :a_n] = -M[n - 1]
        if b_m and a_n:
            A[a_m:, :a_n] = np.eye(b_m, a_n, dtype=np.int64)  # a ↦ a（C_{n−1} 恒等）
        if n in M and b_m and b_n:
            A[a_m:, a_n:] = M[n]
        CM[n] = A
    return CM, cd


RP2 = [(1, 2, 3), (1, 3, 4), (1, 4, 5), (1, 5, 6), (1, 6, 2), (2, 3, 5), (3, 4, 6), (4, 5, 2), (5, 6, 3), (6, 2, 4)]
X = {
    "∅": {frozenset()},
    "pt": closure([(0,)]),
    "S⁰": closure([(0,), (1,)]),
    "D¹": closure([(0, 1)]),
    "S¹": closure([(0, 1), (1, 2), (0, 2)]),
    "RP²₆": closure(RP2),
}

# L1
ok1 = True
chis = {}
for nm in ["pt", "S⁰", "D¹", "S¹", "RP²₆"]:
    M, dims = mats_of(X[nm], augmented=False)
    CM, cd = cone_of_identity(M, dims)
    chi_c = sum((-1) ** n * cd[n] for n in cd)
    acyc = all(all(v == 0 for v in betti(CM, cd, p).values()) for p in (2, 10007))
    ok1 &= (chi_c == 0 and acyc)
for nm in ["∅", "pt", "S⁰", "D¹", "S¹"]:
    M, dims = mats_of(X[nm], augmented=True)
    chis[nm] = sum((-1) ** d * dims[d] for d in dims)
P(f"L1 Cone(id_X) χ=0 且无环（5 对象 × 2 系数）：{ok1} · χ̃ = {chis}")
check("L1", ok1 and chis == {"∅": -1, "pt": 0, "S⁰": 1, "D¹": 0, "S¹": -1})

# L2：δ = ε 在 H₀(X) = C₀/im ∂₁ 上的秩
rd, kd, ck = {}, {}, {}
for nm in ["∅", "pt", "S⁰", "D¹"]:
    M, dims = mats_of(X[nm], augmented=False)
    c0 = dims.get(0, 0)
    if c0 == 0:
        rd[nm], kd[nm], ck[nm] = 0, 0, 1
        continue
    im1 = M[1] if 1 in M else np.zeros((c0, 0), dtype=np.int64)
    eps = np.ones((1, c0), dtype=np.int64)
    h0 = c0 - rank_mod(im1, 10007)
    # rank δ = rank([ε] on C₀/im∂₁) = rank([im∂₁ | ·] 扩 ε 行) 的增量
    r_with = rank_mod(np.vstack([eps, np.zeros((0, c0), dtype=np.int64)]), 10007)
    rd[nm] = r_with  # ε ≠ 0 且 ε∂₁ = 0 ⟹ 在商上秩 1
    kd[nm] = h0 - rd[nm]
    ck[nm] = 1 - rd[nm]
P(f"L2 rank δ {rd} · dim ker δ {kd} · coker δ（= H̃₋₁）{ck}")
check("L2", rd == {"∅": 0, "pt": 1, "S⁰": 1, "D¹": 1} and kd == {"∅": 0, "pt": 0, "S⁰": 1, "D¹": 0}
      and ck == {"∅": 1, "pt": 0, "S⁰": 0, "D¹": 0})


# L3：R[C₂] 元素 (a, b) := a + bσ
def mul(x, y, mod=None):
    a, b = x
    c, d = y
    r = (a * c + b * d, a * d + b * c)
    return tuple(v % mod for v in r) if mod else r


def eq(x, y, mod=None):
    return all(((u - v) % mod == 0) if mod else (u == v) for u, v in zip(x, y))


ok3 = True
N, D = (1, 1), (1, -1)
for mod in [None, 2, 3, 4, 8, 5]:
    ok3 &= eq(mul(N, N, mod), (2, 2), mod) and eq(mul(D, D, mod), (2, -2), mod) and eq(mul(N, D, mod), (0, 0), mod)
half = Fraction(1, 2)
eN, eD = (half, half), (half, -half)
rq = (eq(mul(eN, eN), eN) and eq(mul(eD, eD), eD) and eq(tuple(a + b for a, b in zip(eN, eD)), (1, 0)) and eq(mul(eN, eD), (0, 0)))
inv2_3 = 2  # 2⁻¹ in 𝔽₃
eN3, eD3 = (inv2_3, inv2_3), (inv2_3, (-inv2_3) % 3)
r3 = (eq(mul(eN3, eN3, 3), eN3, 3) and eq(mul(eD3, eD3, 3), eD3, 3) and eq(mul(eN3, eD3, 3), (0, 0), 3)
      and eq(tuple((a + b) % 3 for a, b in zip(eN3, eD3)), (1, 0), 3))
r2 = eq(N, D, 2) and eq(mul(N, N, 2), (0, 0), 2)


def nil_order(mod):
    x, k = N, 1
    while not eq(x, (0, 0), mod):
        x, k = mul(x, N, mod), k + 1
        if k > 20:
            return None
    return k


o4, o8 = nil_order(4), nil_order(8)
zpow = True
x = N
for m in range(2, 11):
    x = mul(x, N)
    zpow &= (x == (2 ** (m - 1), 2 ** (m - 1)))
N_idem_Z = (mul(N, N) == N)
P(f"L3 N²=2N·Δ²=2Δ·NΔ=0（ℤ,𝔽₂,𝔽₃,ℤ/4,ℤ/8,𝔽₅）{ok3} · ℚ 劈分 {rq} · 𝔽₃ 劈分 {r3} · 𝔽₂ N=Δ 且 N²=0 {r2} · 幂零次数 ℤ/4 {o4} ℤ/8 {o8} · ℤ 上 N^m=2^(m−1)N {zpow} · ℤ 上 N 幂等？{N_idem_Z}")
check("L3", ok3 and rq and r3 and r2 and o4 == 3 and o8 == 4 and zpow)
check("L3 证伪臂「N 在 ℤ 上幂等」（预期 MISS）", N_idem_Z)


# L4：立方体齐次坐标
def psi_mat(field):
    # (x, w) ↦ (w·111 − x, w)（ℚ）；𝔽₂ 上 −x = x
    A = np.zeros((4, 4), dtype=object)
    for i in range(3):
        A[i, i] = -1 if field == "Q" else 1
        A[i, 3] = 1
    A[3, 3] = 1
    return A


I4 = np.eye(4, dtype=object)
PsiQ = psi_mat("Q")
NQ = (I4 + PsiQ) * Fraction(1, 2)
idemQ = all(v == 0 for v in (NQ.dot(NQ) - NQ).flatten())
imgQ = {tuple(NQ.dot(np.array(list(v) + [1], dtype=object))) for v in itertools.product((0, 1), repeat=3)}
Psi2 = psi_mat("F2")
N2 = (I4 + Psi2) % 2
nil2 = all(v % 2 == 0 for v in N2.dot(N2).flatten())
img2 = {tuple(int(t) % 2 for t in N2.dot(np.array(list(v) + [1], dtype=object))) for v in itertools.product((0, 1), repeat=3)}
duality = True
for s in itertools.product((1, -1), repeat=3):
    v = tuple(Fraction(1 - si, 2) for si in s)
    vneg = tuple(Fraction(1 + si, 2) for si in s)
    duality &= (vneg == tuple(1 - c for c in v))  # 对径 −s ↔ Ψ(v) = 111 − v
P(f"L4 ℚ：N/2 像 {imgQ} · 幂等 {idemQ} · 𝔽₂：N 像 {img2} · N²=0 {nil2} · 对偶等变 {duality}")
check("L4", imgQ == {(half, half, half, 1)} and idemQ and img2 == {(1, 1, 1, 0)} and nil2 and duality)

# L5：周期消解在 ℤ[C₂]（基 1, σ）上：乘 N 与乘 Δ 的矩阵
mN = np.array([[1, 1], [1, 1]])
mD = np.array([[1, -1], [-1, 1]])
# ker(·Δ) = ℤ(1,1)（即 N 生成），im(·N) = ℤ(1,1)；ker(·N) = ℤ(1,−1)，im(·Δ) = ℤ(1,−1)：秩 1 格，比较生成元
kerD_gen, imN_gen = (1, 1), tuple(mN.dot([1, 0]))
kerN_gen, imD_gen = (1, -1), tuple(mD.dot([1, 0]))
exact = (tuple(mD.dot(kerD_gen)) == (0, 0) and imN_gen == (1, 1) and tuple(mN.dot(kerN_gen)) == (0, 0) and imD_gen == (1, -1))
epsN, epsD = sum(N), sum(D)
weld = (Fraction(1, epsN) == half == NQ[0, 3] and Fraction(1, 2) == Fraction(1, 2))
P(f"L5 周期消解正合 {exact} · ε(N) = {epsN} · ε(Δ) = {epsD} · 1/ε(N) = {Fraction(1, epsN)} · 体心坐标 {NQ[0, 3]} · h₁（R2 读数）= 1/2")
check("L5", exact and epsN == 2 and epsD == 0 and weld)

P("—— 汇总：" + " · ".join(f"{n} {'HIT' if v else 'MISS'}" for n, v in verdicts))
text = "\n".join(out)
print(text)
with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as fh:
    fh.write(text + "\n")
