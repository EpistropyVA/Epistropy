# -*- coding: utf-8 -*-
"""F1（对抗读 Fano · 第 14 行）：合法第八生成元 X ＝ aΓ₈ ＋ bω₈（a² − b² ＝ 1）把 ω₇ 的 ＋1 本征空间 M₊ 上
由 (ρ⁺, u) 定的 𝕆 乘法送到 M₋ 上由 (−ρ⁻, Xu) 定的乘法；所诱导的 7 点映射是否为 Fano 同构（保线）。

构造（照 canon「Bott 基例」「第八生成元」卡，与 `is_every_legal_eighth_generator_block_antidiagonal.py` 同一组矩阵）：
  ℝ¹⁶ ＝ 𝕆 ⊕ 𝕆，L_i ＝ Cayley–Dickson 左乘，Γ_i ＝ [[0, L_i], [L_i, 0]]（i ≤ 7），Γ₈ ＝ [[0, I], [−I, 0]]，
  ω₇ ＝ Γ₁⋯Γ₇，ω₈ ＝ Γ₁⋯Γ₈；M± ＝ ω₇ 的 ±1 本征空间；ρ^±_i ＝ Γ_i 在 M± 上的作用。
  乘法（canon「8 维模」卡）：x ＝ t·u ＋ Σ x_i ρ_i u，x∘y := (tI ＋ Σ x_i ρ_i) y。
  7 点结构：φ_{ρ,u}(i,j,k) := ⟨ρ_iρ_j u, ρ_k u⟩（i,j,k 互异）；「线」＝ φ ≠ 0 的无序三元组。
  诱导点映射：i ↦ j，当 X(ρ⁺_i u) ∥ (−ρ⁻_j)(Xu)。
取样：合法 (a,b) ＝ ((t＋1/t)/2, (t−1/t)/2)，t ∈ {1, 2, 3, 1/2, 5/3, −1, −2, −1/3}（含两支）；
      u ∈ {u₀ ＝ (e₀, −e₀)（与 𝕆 基对齐）, u₁ ＝ M₊ 中一个有理「一般」向量}。全部 sympy 精确有理。
预期（先写后跑）：
  P1 每个合法 X：X² ＝ −I，XΓ_i ＝ −Γ_iX（i ≤ 7），X(M₊) ⊆ M₋
  P2 每个 (X,u)：X(x∘y) ＝ (Xx)∘'(Xy) 对 M₊ 的 64 个基元对全成立（∘' ＝ 由 (−ρ⁻, Xu) 定）
  P3 u₀ 下源与靶各恰 7 条线、成 Fano（每点对恰在一条线上），诱导点映射保线（为恒等标号）
  P4 φ' ＝ (a − b)²·φ（结构常数逐元成比例，正比例）
FAIL 格（预注册）：存在合法 X 使乘法不被保持 · 或诱导的 7 点映射不保线。
证伪臂（首版）：X_bad ＝ Γ₈Γ₁Γ₂（也送 M₊ → M₋，但与 Γ₁、Γ₂ 交换）⟹ 预期 P2 FAIL。
  ⚠ 首跑实测 X_bad 照样保乘法（臂失效：判错了它测什么——Γ₁Γ₂ ∈ Spin(7)，m_{gu}(gx,gy)=g m_u(x,y)）；
  保留为读数，臂换成 X_rand ＝ Γ₈∘(P₊AP₊)（A 随机整数阵）⟹ P2 必须 FAIL。
"""
import os, itertools
import sympy as sp
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "does_the_eighth_generator_transport_the_octonion_product_results.txt")
LOG = []
def say(s=""):
    print(s); LOG.append(s)

def conj(v): return [v[0]] + [-t for t in v[1:]]
def cd(x, y):
    n = len(x)
    if n == 1: return [x[0] * y[0]]
    h = n // 2
    a, b, c, d = x[:h], x[h:], y[:h], y[h:]
    return [p - q for p, q in zip(cd(a, c), cd(conj(d), b))] + [p + q for p, q in zip(cd(d, a), cd(b, conj(c)))]
def e(i):
    v = [0] * 8; v[i] = 1; return v
L = [sp.Matrix(8, 8, lambda r, j: cd(e(i), e(j))[r]) for i in range(8)]
Z, I8 = sp.zeros(8, 8), sp.eye(8)
G = [None] + [sp.BlockMatrix([[Z, L[i]], [L[i], Z]]).as_explicit() for i in range(1, 8)] + [sp.BlockMatrix([[Z, I8], [-I8, Z]]).as_explicit()]
w7 = sp.eye(16)
for i in range(1, 8): w7 = w7 * G[i]
w8 = w7 * G[8]
I16 = sp.eye(16)
assert w7 * w7 == I16
def inMp(v): return w7 * v == v
def inMm(v): return w7 * v == -v

# octonion Fano lines from the CD table (for reference)
FANO_CD = set()
for i, j in itertools.combinations(range(1, 8), 2):
    p = cd(e(i), e(j)); k = next(t for t in range(8) if p[t] != 0)
    FANO_CD.add(frozenset((i, j, k)))

_LINV = {}
def coords(vec, u, rho):
    key = (tuple(u), id(rho))
    if key not in _LINV:
        B = sp.Matrix.hstack(u, *[rho[i] * u for i in range(1, 8)])
        _LINV[key] = (B, (B.T * B).inv() * B.T)
    B, Linv = _LINV[key]
    c = Linv * vec
    if B * c != vec:
        raise ValueError("vector not in span{u, rho_i u}")
    return c  # (t, x1..x7)
def mult(x, y, u, rho):
    c = coords(x, u, rho)
    Lx = c[0] * I16
    for i in range(1, 8): Lx += c[i] * rho[i]
    return Lx * y
def phi(u, rho):
    out = {}
    for i, j, k in itertools.permutations(range(1, 8), 3):
        out[(i, j, k)] = (rho[i] * rho[j] * u).dot(rho[k] * u)
    return out
def lines_of(ph):
    return {frozenset(t) for t, v in ph.items() if v != 0}
def is_fano(lines):
    if len(lines) != 7 or any(len(l) != 3 for l in lines): return False
    return all(sum(1 for l in lines if {p, q} <= l) == 1 for p, q in itertools.combinations(range(1, 8), 2))
def point_map(X, u, rho_s, rho_t, ut):
    mp = {}
    for i in range(1, 8):
        img = X * rho_s[i] * u
        hits = [j for j in range(1, 8) if sp.Matrix.hstack(img, rho_t[j] * ut).rank() == 1]
        if len(hits) != 1: return None
        mp[i] = hits[0]
    return mp

rho_p = [None] + [G[i] for i in range(1, 8)]          # acts on M+ (restriction implicit)
rho_m_neg = [None] + [-G[i] for i in range(1, 8)]     # -rho^- on M-
u0 = sp.Matrix([1] + [0] * 7 + [-1] + [0] * 7)
assert inMp(u0)
# a generic rational vector in M+: (x, -x) with x generic
xg = sp.Matrix([3, -1, 2, 5, -4, 1, 7, -2])
u1 = sp.Matrix.vstack(xg, -xg)
assert inMp(u1)

ts = [sp.Integer(1), sp.Integer(2), sp.Integer(3), sp.Rational(1, 2), sp.Rational(5, 3), sp.Integer(-1), sp.Integer(-2), sp.Rational(-1, 3)]
say("F1 · 第八生成元 X 是否把 (M₊, ρ⁺, u) 的 𝕆 乘法送到 (M₋, −ρ⁻, Xu)")
say(f"参照：Cayley–Dickson 表的 Fano 线 = {sorted(sorted(l) for l in FANO_CD)}")
allP1 = allP2 = allP3 = allP4 = True
basis_cache = {}
def run(X, tag, check_legal=True):
    p1 = True
    if check_legal:
        p1 = (X * X == -I16)
    anti = all(X * G[i] == -G[i] * X for i in range(1, 8))
    maps = (w7 * X == -X * w7)
    res = {"legal": p1, "anti": anti, "Mp->Mm": maps}
    for uname, u in (("u0", u0), ("u1", u1)):
        Xu = X * u
        if Xu == sp.zeros(16, 1) or not inMm(Xu):
            res[uname] = ("Xu 不在 M₋ 或为 0", False, None, None, None); continue
        B = [u] + [rho_p[i] * u for i in range(1, 8)]
        ok_mult = True; nfail = 0
        try:
            for x, y in itertools.product(B, B):
                lhs = X * mult(x, y, u, rho_p)
                rhs = mult(X * x, X * y, Xu, rho_m_neg)
                if lhs != rhs:
                    ok_mult = False; nfail += 1
        except Exception as ex:
            ok_mult = False; nfail = f"坐标不可解 ({type(ex).__name__})"
        ph_s = phi(u, rho_p); ph_t = phi(Xu, rho_m_neg)
        ls, lt = lines_of(ph_s), lines_of(ph_t)
        pm = point_map(X, u, rho_p, rho_m_neg, Xu)
        preserves = pm is not None and {frozenset(pm[p] for p in l) for l in ls} == lt
        # proportionality phi_t = c * phi_s
        c = None; prop = True
        for k_ in ph_s:
            if ph_s[k_] != 0:
                r = sp.nsimplify(ph_t[k_] / ph_s[k_])
                if c is None: c = r
                elif r != c: prop = False; break
            elif ph_t[k_] != 0: prop = False; break
        res[uname] = (nfail, ok_mult, (len(ls), len(lt), is_fano(ls), is_fano(lt), ls == FANO_CD), (pm, preserves), (prop, c))
    return res

for t in ts:
    a = (t + 1 / t) / 2; b = (t - 1 / t) / 2
    assert a * a - b * b == 1
    X = a * G[8] + b * w8
    r = run(X, f"t={t}")
    say(f"(a,b)=({a},{b}) : X²=−I {r['legal']} · XΓᵢ=−ΓᵢX {r['anti']} · ω₇X=−Xω₇ {r['Mp->Mm']}")
    allP1 &= r["legal"] and r["anti"] and r["Mp->Mm"]
    for uname in ("u0", "u1"):
        nfail, okm, linfo, (pm, pres), (prop, c) = r[uname]
        say(f"   {uname}: 乘法保持 {okm}（失败基元对 {nfail}/64）· 线数 源/靶 {linfo[0]}/{linfo[1]} · Fano 源/靶 {linfo[2]}/{linfo[3]} · 源=CD 表 {linfo[4]}"
            f" · 点映射 {'恒等' if pm == {i: i for i in range(1, 8)} else pm} 保线 {pres} · φ'=c·φ {prop} c={c} (a−b)²={(a-b)**2}")
        allP2 &= okm
        if uname == "u0":
            allP3 &= linfo[2] and linfo[3] and pres
        allP4 &= prop and c == (a - b) ** 2

say("首版证伪臂（读数，非臂）：X_bad = Γ₈Γ₁Γ₂ —— 预注册时以为乘法会坏；实测保持（Γ₁Γ₂ ∈ Spin(7)，canon「8 维模」卡 m_{gu}(gx,gy)=g m_u(x,y)）")
Xb = G[8] * G[1] * G[2]
rb = run(Xb, "bad", check_legal=False)
say(f"   X_bad² = {'−I' if Xb*Xb == -I16 else ('I' if Xb*Xb == I16 else '其他')} · 全反交换 {rb['anti']} · ω₇X=−Xω₇ {rb['Mp->Mm']}")
for uname in ("u0", "u1"):
    nfail, okm, linfo, (pm, pres), (prop, c) = rb[uname]
    say(f"   {uname}: 乘法保持 {okm}（失败基元对 {nfail}/64）· 点映射 {pm} 保线(无号) {pres} · 带号结构常数 φ'=c·φ {prop}")
say("证伪臂（换用）：X_rand = Γ₈ ∘ (P₊ A P₊)，A 为固定随机整数阵（非 Spin(7)·标量）⟹ 乘法必须不保持")
import random
random.seed(7)
A = sp.Matrix(16, 16, lambda r, c: random.randint(-3, 3))
Pp = (I16 + w7) / 2
Xr = G[8] * (Pp * A * Pp)
rr = run(Xr, "rand", check_legal=False)
arm_fail = True
for uname in ("u0", "u1"):
    ent = rr[uname]
    if len(ent) == 5 and ent[2] is not None:
        nfail, okm, linfo, (pm, pres), (prop, c) = ent
    else:
        nfail, okm, pm, pres = ent[0], False, None, False
    say(f"   {uname}: 乘法保持 {okm}（失败基元对 {nfail}/64）· 点映射 {pm} 保线 {pres}")
    arm_fail &= (not okm)
# extra: preservation without legality (a-b != 0, a^2-b^2 != 1)
Xn = 2 * G[8] + w8   # a^2-b^2 = 3, illegal
rn = run(Xn, "illegal", check_legal=False)
say(f"另报 非合法 X = 2Γ₈ + ω₈（a²−b²=3，X² = {'−3I' if Xn*Xn == -3*I16 else '其他'}）: 乘法保持 u0 {rn['u0'][1]} · u1 {rn['u1'][1]}")
ok = allP1 and allP2 and allP3 and allP4
head = (f"VERDICT F1: {'命题成立' if ok else '命中 FAIL 格'} · P1 合法/反交换/送M₊→M₋ {allP1} · P2 乘法保持 {allP2} · P3 u₀ 下 Fano 且点映射(恒等)保线 {allP3}"
        f" · P4 φ'=(a−b)²φ {allP4} · 臂 X_rand {'FAIL（预期）' if arm_fail else 'PASS（异常）'} · X_bad=Γ₈Γ₁Γ₂ 亦保乘法 {rb['u0'][1] and rb['u1'][1]}")
with open(OUT, "w", encoding="utf-8") as fh:
    fh.write("\n".join([head] + LOG) + "\n")
print(head)
