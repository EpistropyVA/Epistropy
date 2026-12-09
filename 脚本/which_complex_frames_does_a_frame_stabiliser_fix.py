# -*- coding: utf-8 -*-
"""D3（对抗读 维 · 模2约化 459 · B-5）：标架稳定子 S₃ 上 ρ₃|S₃ ≅ sgn ⊗ 置换；S₃-不变 ℂ 标架成单参数族（det ∝ (b−a)²(b+2a)）。

构造：ρ₃ ＝ ATLAS 3a 生成元（ℤ[θ]，θ ＝ (−1＋√−7)/2），BFS 生成 168 元；ρ̄₃ ＝ 模 (θ) 约化（canon：单射、像 ＝ GL(3,𝔽₂)）。
      𝔽₂³ 标架取 {e₁,e₂,e₃}（列向量作用），稳定子 ＝ 约化后为置换阵的 6 元，记其对 {1,2,3} 的置换 π。
      ℂ 侧精确算在 ℚ(θ)（sympy，√−7 代数数）。
「S₃-不变 ℂ 标架」读法（本脚本的定义，命题未给）：ℂ³ 中三条线 {ℓ₁,ℓ₂,ℓ₃} 张满 ℂ³，ρ₃(π)ℓᵢ ＝ ℓ_{π(i)}（与 𝔽₂ 标架同样被置换）。
      ⟹ ℓ₁ 须为 ρ₃(τ₁) 的特征线（τ₁ ＝ 固定 1 的对换），ℓ₂、ℓ₃ 由 3-轮换搬出。
参数化：在 ρ₃|S₃ 的 sgn⊗置换基 w₁,w₂,w₃ 下（ρ₃(π)wᵢ ＝ sgn(π)w_{π(i)}），v ＝ x·w₁ ＋ y·(w₂＋w₃)；
      x ＝ 自身系数，y ＝ 另两个的系数。另写内禀坐标 v ＝ α·s ＋ β·d（s ∈ sgn 分量，d ∈ std 分量且 τ₁d ＝ −d）。
预期（先写后跑）：
  P1 S₃ 六元上 Tr ρ₃ ＝ (3, −1×3, 0×2) ＝ sgn⊗置换 的特征标，≠ 置换特征标 (3,1,0)
  P2 ρ₃(τ₁) 的 −1 特征空间 2 维、＋1 特征空间 1 维（⟹ 候选 ℓ₁ ＝ P¹ 一族 ＋ 一条孤立线）
  P3 能造出 sgn⊗置换 基（6 元逐元为带号置换阵）
  P4 det[v, σv, σ²v] ∝ (x − y)²(x + 2y)，等价于 α·β²；＋1 特征线给 det ＝ 0
  另报：1＋2 型不变标架 {sgn 线, σ 的 ω 线, σ 的 ω² 线}（浮点）
FAIL 格（预注册）：不变标架只有离散个，或 det 形式不符。
⚠ 命题写 (b − a)²(b + 2a)，未定义 a、b：若 b ＝ 自身系数、a ＝ 另两个的系数，即本脚本 (x − y)²(x + 2y)；反过来命名则不符。
证伪臂：① P1 判据对「置换特征标」必须报不符；② ℓ₁ 取 τ₁ 的 ＋1 特征线 ⟹ det 必须 ＝ 0。
"""
import os
import sympy as sp
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "which_complex_frames_does_a_frame_stabiliser_fix_results.txt")
LOG = []
def say(s=""):
    print(s); LOG.append(s)

TH = (-1 + sp.sqrt(-7)) / 2
THB = (-1 - sp.sqrt(-7)) / 2
def simp(M): return M.applyfunc(lambda z: sp.nsimplify(sp.expand(z), [sp.sqrt(7)]) if z != 0 else z)
def ex(M): return M.applyfunc(lambda z: sp.expand(z))
ga = sp.Matrix([[1, TH, THB], [0, -1, 0], [0, 0, -1]])
gb = sp.Matrix([[0, 1, 0], [0, 0, 1], [1, 0, 0]])

# Z[theta] pair representation for exact grouping & reduction
def to_pair(z):
    z = sp.expand(z)
    # z = p + q*theta, theta = (-1+i sqrt7)/2 => imag part = q*sqrt7/2
    q = sp.nsimplify(2 * sp.im(z) / sp.sqrt(7))
    p = sp.nsimplify(sp.re(z) + q / 2)
    return (int(p), int(q))
def key(M): return tuple(to_pair(z) for z in M)
def red(M): return tuple(to_pair(z)[0] & 1 for z in M)  # mod (theta): p + q*theta -> p mod 2

elems = {key(sp.eye(3)): sp.eye(3)}
frontier = [sp.eye(3)]
while frontier:
    nf = []
    for M in frontier:
        for g in (ga, gb):
            P = ex(M * g)
            k = key(P)
            if k not in elems:
                elems[k] = P; nf.append(P)
    frontier = nf
say("D3 · 标架稳定子 S₃ 上的 ρ₃ 与不变 ℂ 标架")
say(f"群阶 {len(elems)}")
reds = {}
for k, M in elems.items():
    reds.setdefault(red(M), []).append(M)
say(f"约化像大小 {len(reds)}（单射 ⟺ 168）")
perm_elems = []
for r, Ms in reds.items():
    R = np.array(r).reshape(3, 3)
    if (R.sum(axis=0) == 1).all() and (R.sum(axis=1) == 1).all():
        pi = tuple(int(np.argmax(R[:, j])) for j in range(3))  # column j -> e_{pi(j)}
        perm_elems.append((pi, Ms[0]))
assert len(perm_elems) == 6
def sgn(pi):
    inv = sum(1 for i in range(3) for j in range(i + 1, 3) if pi[i] > pi[j])
    return -1 if inv % 2 else 1
def nfix(pi): return sum(1 for i in range(3) if pi[i] == i)
P1 = True; P1_perm = True
for pi, M in sorted(perm_elems):
    tr = sp.simplify(M.trace())
    sp_ = sgn(pi) * nfix(pi)
    say(f"  π={pi} sgn={sgn(pi):+d} Tr ρ₃ = {tr} · sgn⊗置换 {sp_} · 置换 {nfix(pi)}")
    P1 &= sp.simplify(tr - sp_) == 0
    P1_perm &= sp.simplify(tr - nfix(pi)) == 0
say(f"P1 Tr ＝ sgn⊗置换 : {P1} · 证伪臂① Tr ＝ 置换特征标 : {P1_perm}（应 False）")

R = {pi: M for pi, M in perm_elems}
tau1 = (0, 2, 1); sigma = (1, 2, 0)
T1 = R[tau1]; S = R[sigma]
Em = (T1 + sp.eye(3)).nullspace(simplify=True)
Ep = (T1 - sp.eye(3)).nullspace(simplify=True)
say(f"P2 ρ₃(τ₁): dim E₋₁ = {len(Em)} · dim E₊₁ = {len(Ep)}")
P2 = len(Em) == 2 and len(Ep) == 1

# sgn-isotypic vector s, std component d in E_-1(tau1)
stack = sp.Matrix.vstack(*[R[pi] - sgn(pi) * sp.eye(3) for pi in R])
sv = stack.nullspace(simplify=True)
assert len(sv) == 1
s = sv[0]
chi_std = lambda pi: {3: 2, 1: 0, 0: -1}[nfix(pi)]
Pstd = sp.zeros(3, 3)
for pi, M in R.items():
    Pstd += sp.Rational(2, 6) * chi_std(pi) * M
Pstd = ex(Pstd)
d = None
for e in Em:
    cand = ex(Pstd * e)
    if any(sp.simplify(z) != 0 for z in cand):
        d = cand; break
assert all(sp.simplify(z) == 0 for z in ex(T1 * d + d))
# w-basis: w1 = (s + d)/3 ; w_{pi(1)} = sgn(pi) rho(pi) w1
w1 = ex((s + d) / 3)
W = {}
consistent = True
for pi, M in R.items():
    j = pi[0]
    v = ex(sgn(pi) * M * w1)
    if j in W:
        consistent &= all(sp.simplify(a - b) == 0 for a, b in zip(W[j], v))
    else:
        W[j] = v
Wm = sp.Matrix.hstack(W[0], W[1], W[2])
detW = sp.simplify(Wm.det())
P3 = consistent and detW != 0
signed_perm_ok = True
Wi = Wm.inv()
for pi, M in R.items():
    C = sp.simplify(Wi * M * Wm)
    target = sp.zeros(3, 3)
    for i in range(3):
        target[pi[i], i] = sgn(pi)
    signed_perm_ok &= (sp.simplify(C - target) == sp.zeros(3, 3))
P3 = P3 and signed_perm_ok
say(f"P3 sgn⊗置换 基存在且一致 : {P3}（det W = {detW}）")

x, y, al, be = sp.symbols('x y alpha beta')
v = x * W[0] + y * (W[1] + W[2])
F = sp.Matrix.hstack(v, ex(S * v), ex(S * S * v))
detF = sp.factor(sp.simplify(F.det() / detW))
say(f"P4 det[v,σv,σ²v] / det W = {detF}")
ratio = sp.simplify(F.det() / (detW * (x - y) ** 2 * (x + 2 * y)))
P4a = ratio.free_symbols == set()
say(f"    ÷ [(x−y)²(x+2y)] = {ratio}（常数 ⟺ 形式符合）")
ratio_swapped = sp.simplify(F.det() / (detW * (y - x) ** 2 * (y + 2 * x)))
say(f"    ÷ [(y−x)²(y+2x)]（a、b 反过来命名）= {ratio_swapped}（含变量 ⟹ 该命名下不符）")
v2 = al * s + be * d
F2 = sp.Matrix.hstack(v2, ex(S * v2), ex(S * S * v2))
det2 = sp.factor(sp.simplify(F2.det()))
P4b = sp.simplify(det2 / (al * be ** 2)).free_symbols == set()
say(f"    内禀坐标 v = α s + β d : det = {det2} ⟹ ∝ α β² : {P4b}")
vp = Ep[0]
Fp = sp.Matrix.hstack(vp, ex(S * vp), ex(S * S * vp))
detp = sp.simplify(Fp.det())
say(f"证伪臂② ℓ₁ = E₊₁(τ₁) : det = {detp}（应 0）")
# isolated 1+2 frame, numeric
Sn = np.array(S.evalf(), dtype=complex); Tn = np.array(T1.evalf(), dtype=complex)
ev, evec = np.linalg.eig(Sn)
sn = np.array(s.evalf(), dtype=complex).ravel()
om = [evec[:, i] for i in range(3) if abs(ev[i] - 1) > 1e-8]
Fiso = np.column_stack([sn] + om)
cosang = abs(np.vdot(Tn @ om[0], om[1])) / (np.linalg.norm(Tn @ om[0]) * np.linalg.norm(om[1]))
cos_self = abs(np.vdot(Tn @ om[0], om[0])) / (np.linalg.norm(Tn @ om[0]) * np.linalg.norm(om[0]))
swap_ok = abs(cosang - 1) < 1e-10 and cos_self < 1 - 1e-6
say(f"另报 1＋2 型不变标架 {{sgn 线, ω 线, ω² 线}}: |det| = {abs(np.linalg.det(Fiso)):.6f} · τ₁ 互换 ω/ω² 线 {swap_ok}")
ok = P1 and (not P1_perm) and P2 and P3 and P4a and P4b and sp.simplify(detp) == 0
head = (f"VERDICT D3: {'命题成立（det 形式按 b＝自身系数读）' if ok else '命中 FAIL 格'} · Tr=sgn⊗置换 {P1} · "
        f"dimE₋₁={len(Em)} (单参数族 P¹) · det∝(x−y)²(x+2y) {P4a} · ∝αβ² {P4b} · 臂①{'正常' if not P1_perm else '异常'} 臂②{'正常' if sp.simplify(detp)==0 else '异常'}")
with open(OUT, "w", encoding="utf-8") as fh:
    fh.write("\n".join([head] + LOG) + "\n")
print(head)
