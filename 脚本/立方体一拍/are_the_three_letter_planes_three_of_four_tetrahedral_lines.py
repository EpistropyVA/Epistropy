"""边界层析 §2.1 的三张秩 2 平面 P′_x, P′_y, P′_z（P′_i := T_iᵀT_i/9，两两等斜、余弦 1/3）
是不是「ℝ³ 里四条体对角线中的三条」⊗ ℝ²——即存不存在第四张平面，使四张合成紧框架。

对象：T_a 照 `角亏格与边界微扰/rebuild_four_numbers_A0_73_center3_residual_D44.py` 的 build_T 重建
（body-center 的 20 个局部面；跨胞共享恰 2 顶点记 1）。先核 §2.1 三恒等式（搭错即停）。
判据（三条单位向量两两内积 c 的 Gram 谱为 1+2c, 1−c, 1−c）：
  c = −1/3（四面体四向取三）: Σ P′_i 在其 6 维像上的谱 = {1/3 ×2, 4/3 ×4}，且 P′_4 := (4/3)Π − ΣP′_i 是秩 2 正交投影
  c = +1/3                 : 谱 = {5/3 ×2, 2/3 ×4}，P′_4 不是投影
  带非平凡 2×2 和乐         : 谱不落在上两型
预注册：
  L1 §2.1 三恒等式成立；P′_i 秩 2；P′_iP′_jP′_i = P′_i/9
  L2 ΣP′_i 的非零谱属上两型之一（报是哪型）；ΣP_i（P_i := T_iT_iᵀ/9）同报
  L3 若 c = −1/3 型：P′_4 为秩 2 投影，且与三张各自等斜 1/3（四张成紧框架 ΣP = (4/3)Π）
  证伪格：L2 两型都不中 ⟹ 「三条体对角」读法判否，照报谱
读数：P′_4（若存在）与 T₀、与对角跳 T_d（位移 (1,1,1) 的同法邻接块）的关系。
"""
import itertools
import numpy as np
from fractions import Fraction
import sympy as sp

def faces_of(i, j, k):
    bc = ('bc', i, j, k); even, odd = [], []
    for dx, dy, dz in itertools.product((0, 1), repeat=3):
        v = ('c', i + dx, j + dy, k + dz)
        (even if (dx + dy + dz) % 2 == 0 else odd).append(v)
    out = []
    for tet in (even, odd):
        for combo in itertools.combinations([bc] + tet, 3):
            out.append(frozenset(combo))
    return out

def block(shift):
    A, Bf = faces_of(0, 0, 0), faces_of(*shift)
    return sp.Matrix(20, 20, lambda a, b: 1 if len(A[a] & Bf[b]) == 2 else 0)

T = {n: block(s) for n, s in (('x', (1, 0, 0)), ('y', (0, 1, 0)), ('z', (0, 0, 1)))}
A0, B0 = faces_of(0, 0, 0), faces_of(0, 0, 0)
T0 = sp.Matrix(20, 20, lambda a, b: 1 if (a != b and len(A0[a] & B0[b]) == 2) else 0)
Z20 = sp.zeros(20, 20)
ok = all(T[a] * T[a] == Z20 and T[a] * T[a].T * T[a] == 9 * T[a] for a in T)
Pp = {a: T[a].T * T[a] / 9 for a in T}     # P′
P = {a: T[a] * T[a].T / 9 for a in T}      # P
ok &= all(Pp[a].rank() == 2 and Pp[a] * Pp[a] == Pp[a] for a in T)
ok &= all(Pp[a] * Pp[b] * Pp[a] == Pp[a] / 9 for a in T for b in T if a != b)
print("L1", "PASS" if ok else "FAIL -- STOP")
if not ok:
    raise SystemExit(1)

def spec(M):
    return {sp.nsimplify(k): v for k, v in M.eigenvals().items() if k != 0}

res = {}
for name, fam in (("ΣP′", Pp), ("ΣP", P)):
    S = fam['x'] + fam['y'] + fam['z']
    sv = spec(S); res[name] = (S, sv)
    typ = "c=−1/3 型" if sv == {sp.Rational(1, 3): 2, sp.Rational(4, 3): 4} else ("c=+1/3 型" if sv == {sp.Rational(5, 3): 2, sp.Rational(2, 3): 4} else "两型都不中")
    print(f"L2 {name} 非零谱: {sv} ⟹ {typ}")

for name, fam in (("P′", Pp), ("P", P)):
    S, sv = res["Σ" + name]
    if sv != {sp.Rational(1, 3): 2, sp.Rational(4, 3): 4}:
        print(f"L3 {name}: 不适用"); continue
    # Π := 像空间投影 = S 的值域投影：由谱 {1/3, 4/3}，Π = −(9/4)(S − 1/3)(S − 4/3) + … 用多项式：p(S) 在 1/3、4/3 取 1、在 0 取 0
    lam = sp.symbols('lam')
    p = sp.interpolate([(0, 0), (sp.Rational(1, 3), 1), (sp.Rational(4, 3), 1)], lam)
    Pi = sp.zeros(20, 20); Sk = sp.eye(20)
    for c in reversed(sp.Poly(p, lam).all_coeffs()):
        Pi += c * Sk; Sk = Sk * S
    P4 = sp.Rational(4, 3) * Pi - S
    is_proj = (P4 * P4 == P4) and P4.rank() == 2 and P4.T == P4
    iso = all(fam[a] * P4 * fam[a] == fam[a] / 9 and P4 * fam[a] * P4 == P4 / 9 for a in fam)
    print(f"L3 {name}: 第四张 := (4/3)Π − Σ 是秩 2 投影: {is_proj} · 与三张各等斜 1/3: {iso}")
    if is_proj:
        # 第四张与 T₀、对角跳的关系
        Td = block((1, 1, 1))
        for lab, X in (("T₀", T0), ("T_d(111)", Td), ("T_d(111)ᵀ", Td.T), ("D₁=Σ T_σxT_σyT_σz", sum((T[a] * T[b] * T[c] for a, b, c in itertools.permutations('xyz')), Z20))):
            XtX = X.T * X if name == "P′" else X * X.T
            r = (P4 * XtX * P4 - XtX).norm() == 0 if XtX.rank() else None
            comm = (P4 * XtX - XtX * P4).norm() == 0
            tr = (P4 * XtX).trace()
            print(f"     与 {lab}: 秩 {XtX.rank()} · Tr(P4·XᵀX) = {tr} · 对易 {comm} · XᵀX 整个住在 P4 内: {r}")
        v = P4.columnspace()
        par = [sum(abs(x) for x in vec[:10]) != 0 for vec in v], [sum(abs(x) for x in vec[10:]) != 0 for vec in v]
        print(f"     P4 的像在（偶四面体面 0..9 | 奇四面体面 10..19）上有分量: {par}")
