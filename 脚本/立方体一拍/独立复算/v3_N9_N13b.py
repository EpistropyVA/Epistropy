# -*- coding: utf-8 -*-
# verify3 · N9-N13 独立重算（面代数）。v3_N9_N13.py 的快版：
#   对易子改为 数值零空间 → 有理化 → 精确复核；无理能级的投影改用最小多项式。其余同。
import itertools, os
import numpy as np
import sympy as sp

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'v3_N9_N13b_results.txt')
open(OUT, 'w', encoding='utf-8').close()
def log(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    with open(OUT, 'a', encoding='utf-8') as f_:
        f_.write(s + chr(10))

def faces_of_cell(shift):
    cells = []
    for par in (0, 1):
        tet = [tuple(shift[i] + b[i] for i in range(3)) for b in itertools.product((0, 1), repeat=3) if sum(b) % 2 == par]
        simplex = [('bc',) + tuple(shift)] + tet
        for combo in itertools.combinations(simplex, 3):
            cells.append(frozenset(combo))
    return cells
F0 = faces_of_cell((0, 0, 0))
assert len(F0) == 20 and len(set(F0)) == 20
def adj(A, B):
    return sp.Matrix(20, 20, lambda i, j: 1 if len(A[i] & B[j]) == 2 else 0)
T = [adj(F0, faces_of_cell(e)) for e in [(1,0,0), (0,1,0), (0,0,1)]]
Tm = [adj(F0, faces_of_cell(e)) for e in [(-1,0,0), (0,-1,0), (0,0,-1)]]
T0 = adj(F0, F0)
log('T_{-a} == T_aᵀ :', all(Tm[i] == T[i].T for i in range(3)), ' T0 对称 :', T0 == T0.T)
I20 = sp.eye(20); Z20 = sp.zeros(20, 20)
def info(f):
    hasbc = any(v[0] == 'bc' for v in f)
    cs = [v for v in f if v[0] != 'bc']
    p = sum(cs[0]) % 2
    if hasbc:
        a = [i for i in range(3) if cs[0][i] == cs[1][i]]
        assert len(a) == 1
        return ('b', p, a[0], cs[0][a[0]])
    return ('c', p, None, None)
INFO = [info(f) for f in F0]
bcidx = [i for i in range(20) if INFO[i][0] == 'b']; cidx = [i for i in range(20) if INFO[i][0] == 'c']
log('含体心面', len(bcidx), ' 纯角点面', len(cidx))
Gam = sp.diag(*[1 if INFO[i][1] == 0 else -1 for i in range(20)])
def find(tag, p, a, s):
    return [i for i in range(20) if INFO[i] == (tag, p, a, s)][0]

log('==== 字母指数化 ====')
log('T_a² = 0 :', all(t * t == Z20 for t in T), ' ; T Tᵀ T = 9T :', all(t * t.T * t == 9 * t for t in T), ' ; rank T_a :', [t.rank() for t in T])
zz = sp.symbols('z')
ok = True
for t_ in T:
    D = (t_ * zz + t_.T / zz) / 3
    ok = ok and (D**3 - D).applyfunc(sp.expand) == Z20
D0 = (T[0] + T[0].T) / 3
log('D_a³ − D_a = 0（z = e^{ik} 形式展开，三轴）:', ok, ' ; D_x(0) 谱 :', D0.eigenvals())
log('Γ T_a Γ = −T_a :', all(Gam * t * Gam == -t for t in T), ' ; Γ T0 Γ = T0 :', Gam * T0 * Gam == T0)

log('==== 对易子与 Z ====')
gens = T + [t.T for t in T] + [T0]
def comm_null(Gs):
    rows = []
    for G in Gs:
        Gn = np.array(G.tolist(), dtype=float)
        rows.append(np.kron(Gn.T, np.eye(20)) - np.kron(np.eye(20), Gn))   # vec([X,G])
    A = np.vstack(rows)
    U_, S_, Vt_ = np.linalg.svd(A)
    dimc = int(np.sum(S_ < 1e-9)) + (400 - len(S_))
    return dimc, Vt_[400 - dimc:]
dimc, null = comm_null(gens)
log('{T_i, T_iᵀ, T0} 的对易子维数 :', dimc)
log('只取六字母 {T_i, T_iᵀ}（不含 T0）的对易子维数 :', comm_null(T + [t.T for t in T])[0])
cand = []
if dimc == 2:
    Xn = [v.reshape(20, 20, order='F') for v in null]
    t0, t1 = np.trace(Xn[0]), np.trace(Xn[1])
    Y = Xn[0] * t1 - Xn[1] * t0
    Y = Y / np.abs(Y).max()
    Y2 = Y @ Y
    a_ = np.trace(Y2) / 20
    log('无迹元 Y : Y² − (TrY²/20)·I 残差 :', float(np.abs(Y2 - a_ * np.eye(20)).max()))
    for sgn_ in (1, -1):
        Zn = sgn_ * Y / np.sqrt(a_)
        cand.append(sp.Matrix(20, 20, lambda i, j: sp.nsimplify(round(float(Zn[i, j]), 9), rational=True)))
    log('有理化后的候选精确复核 : Z²=I', [z * z == I20 for z in cand], ' 与七个生成元全对易', [all(z * G == G * z for G in gens) for z in cand])
log('非标量对合解的个数（对易子 2 维 ⟹ 恰 ±Z 两个）:', len(cand))
Zl = [z for z in cand if all(z[find('b', 1 - INFO[i][1], INFO[i][2], INFO[i][3]), i] == -1 for i in bcidx)]
log('其中在含体心面上 = −(p↔1−p , a,s 不变) 的个数 :', len(Zl))
alt = [z for z in cand if all(abs(z[find('b', 1 - INFO[i][1], INFO[i][2], 1 - INFO[i][3]), i]) == 1 for i in bcidx)]
log('（对照）在含体心面上 = ±(p↔1−p , s↔1−s)（中心反演型）的个数 :', len(alt))
Z = Zl[0]
log('Z² = I :', Z * Z == I20, ' ; Z 对称 :', Z == Z.T, ' ; Tr Z =', Z.trace(), ' ; Γ Z Γ = −Z :', Gam * Z * Gam == -Z)
log('Z 的含体心面块每列恰一个非零元 :', all(sum(1 for i in bcidx if Z[i, j] != 0) == 1 for j in bcidx), ' ; Z 在 含体心↔纯角点 之间的块为零 :', all(Z[i, j] == 0 for i in bcidx for j in cidx))
log('Z 的纯角点 8×8 块（行列按下列面）:')
for i in cidx: log('   ', [str(Z[i, j]) for j in cidx], ' p=', INFO[i][1], sorted(F0[i]))

log('==== H(0) 与五重空间 ====')
H0 = T0 + sum((t + t.T for t in T), Z20)
lam = sp.symbols('lambda')
cp = sp.factor(H0.charpoly(lam).as_expr())
log('H(0) 特征多项式 :', cp)
target = (lam-3)*(lam+1)**5*(lam+3)**6*(lam**2-14*lam+21)*(lam**2-2*lam-7)**3
log('与文档式之差 :', sp.expand(cp - target))
N5 = (H0 + I20).nullspace()
B5 = sp.Matrix.hstack(*N5)
log('E=−1 空间维数 :', B5.shape[1], ' ; Z·B5 + B5 = 0（整个在 Z=−1）:', Z * B5 + B5 == sp.zeros(20, 5), ' ; 在纯角点面上的分量全零 :', all(B5[i, j] == 0 for i in cidx for j in range(5)))
def vec(fn):
    v = sp.zeros(20, 1)
    for i in bcidx:
        _, p, a, s = INFO[i]; v[i] = fn(p, a, s)
    return v
V3 = [vec(lambda p, a, s, aa=aa: sp.Rational((-1) ** s, 2) if a == aa else 0) for aa in range(3)]
E3 = [vec(lambda p, a, s, aa=aa: sp.Rational(1, 2) if a == aa else 0) for aa in range(3)]
Emat = sp.Matrix([[1/sp.sqrt(2), -1/sp.sqrt(2), 0], [1/sp.sqrt(6), 1/sp.sqrt(6), -2/sp.sqrt(6)]])
PE = sp.eye(3) - sp.ones(3, 3) / 3
log('EᵀE − P_E = 0 :', sp.simplify(Emat.T * Emat - PE) == sp.zeros(3, 3))
V2 = [sum((Emat[r, a] * E3[a] for a in range(3)), sp.zeros(20, 1)) for r in range(2)]
B = sp.Matrix.hstack(*(V2 + V3))
log('自定义 5 向量（「2」: 对 s 偶、三轴零和 ; 「3」: 对 s 奇 ; 皆两条对角线同号相加）正交归一 :', sp.simplify(B.T * B) == sp.eye(5), ' ; 都是 H(0) 的 −1 本征向量 :', sp.simplify(H0 * B + B) == sp.zeros(20, 5))
u = sp.symbols('u_x u_y u_z', real=True)
Kfull = sum((u[i] * sp.I * (T[i] - T[i].T) for i in range(3)), Z20)
K = sp.simplify(B.H * Kfull * B)
log('K(u) 5×5（基序 2|3）:')
for r in range(5): log('   ', [sp.simplify(K[r, c]) for c in range(5)])
cpK = sp.factor(K.charpoly(lam).as_expr())
u2 = sum(q**2 for q in u); e2u = u[0]**2*u[1]**2 + u[1]**2*u[2]**2 + u[2]**2*u[0]**2
log('det(λ−K) :', cpK, ' ; 与 λ(λ⁴ − ⅔|u|²λ² + ⅓e₂) 之差 :', sp.expand(cpK - lam*(lam**4 - sp.Rational(2,3)*u2*lam**2 + e2u/3)))
blk = K[0:2, 2:5]
ratio = [sp.simplify(blk[r, c] / (Emat[r, c] * u[c])) if Emat[r, c] != 0 else ('E=0 处块元', sp.simplify(blk[r, c])) for r in range(2) for c in range(3)]
log('2×3 块 / (E·diag(u)) 逐元 :', ratio, ' ; 对角块为零 :', K[0:2, 0:2] == sp.zeros(2, 2) and K[2:5, 2:5] == sp.zeros(3, 3))
dg = sp.diag(*u)
log('块†块 − diag(u)P_E diag(u) = 0 :', sp.simplify(blk.H * blk - dg * PE * dg) == sp.zeros(3, 3),
    ' ; 块块† − E diag(u²) Eᵀ = 0 :', sp.simplify(blk * blk.H - Emat * dg * dg * Emat.T) == sp.zeros(2, 2))
cp2 = sp.factor((Emat * dg * dg * Emat.T).charpoly(lam).as_expr()); cp3 = sp.factor((dg * PE * dg).charpoly(lam).as_expr())
log('E diag(u²) Eᵀ 特征多项式 :', cp2)
log('diag(u)P_E diag(u) 特征多项式 :', cp3)
Xs5 = sp.Matrix(5, 5, lambda i, j: sp.Symbol('y_%d_%d' % (i, j)))
eq = []
for i in range(3):
    Ki = K.subs({u[j]: (1 if j == i else 0) for j in range(3)})
    eq += list(Xs5 * Ki + Ki * Xs5)
s5 = sp.solve(eq, list(Xs5), dict=True)[0]
X5 = Xs5.subs(s5)
log('与三个 K(e_i) 全反对易的 5×5 矩阵 : 自由参数', len(X5.free_symbols), ' ; 形如', X5.tolist())

log('==== O_h 与不可约分解 ====')
def signed_perms():
    out = []
    for perm in itertools.permutations(range(3)):
        for sg in itertools.product((1, -1), repeat=3):
            M = sp.zeros(3, 3)
            for i in range(3): M[i, perm[i]] = sg[i]
            out.append(M)
    return out
Oh = signed_perms()
def act_vertex(g, v):
    if v[0] == 'bc': return v
    w = g * sp.Matrix([2 * x - 1 for x in v])
    return tuple(int((x + 1) / 2) for x in w)
fidx = {f: i for i, f in enumerate(F0)}
def Rg(g):
    M = sp.zeros(20, 20)
    for i, f in enumerate(F0):
        M[fidx[frozenset(act_vertex(g, v) for v in f)], i] = 1
    return M
RG = [Rg(g) for g in Oh]
def perm_sign(g):
    return sp.Matrix(3, 3, lambda i, j: abs(g[i, j])).det()
def fixed_axes(g):
    return sum(1 for i in range(3) if g[i, i] != 0)
chars = {
 'A1g': lambda g: 1, 'A1u': lambda g: g.det(),
 'A2g': lambda g: perm_sign(g), 'A2u': lambda g: perm_sign(g) * g.det(),
 'Eg': lambda g: fixed_axes(g) - 1, 'Eu': lambda g: (fixed_axes(g) - 1) * g.det(),
 'T1u': lambda g: g.trace(), 'T1g': lambda g: g.trace() * g.det(),
 'T2g': lambda g: g.trace() * g.det() * perm_sign(g), 'T2u': lambda g: g.trace() * perm_sign(g)}
CH = {nm: [ch(g) for g in Oh] for nm, ch in chars.items()}
okc = all(sum(x * y_ for x, y_ in zip(CH[a], CH[b])) == (48 if a == b else 0) for a in CH for b in CH)
log('10 个特征标正交归一 :', okc, ' ; A2u(g) == g 各非零元之积（xyz 的变换号）:', all(CH['A2u'][n] == sp.prod([x for x in g if x != 0]) for n, g in enumerate(Oh)))
log('[R_g, H(0)] = 0 ∀g :', all(R * H0 == H0 * R for R in RG), ' ; [R_g, Z] = 0 ∀g :', all(R * Z == Z * R for R in RG),
    ' ; R_g Γ R_g⁻¹ = χ_A2u(g) Γ ∀g :', all(R * Gam * R.T == CH['A2u'][n] * Gam for n, R in enumerate(RG)))
def decomp(Pproj):
    tr = [sum(Pproj[i, j] * R[j, i] for i in range(20) for j in range(20) if R[j, i] != 0) for R in RG]
    out = {}
    for nm in CH:
        m = sp.nsimplify(sp.simplify(sum(c_ * t for c_, t in zip(CH[nm], tr)) / 48))
        if m != 0: out[nm] = m
    return out
def proj_rat(Mx):
    N = Mx.nullspace()
    Bn = sp.Matrix.hstack(*N)
    return Bn * (Bn.T * Bn).inv() * Bn.T
Pbc = sp.diag(*[1 if INFO[i][0] == 'b' else 0 for i in range(20)])
Zp = (I20 + Z) / 2; Zm = (I20 - Z) / 2
log('Z=+1 块 :', decomp(Zp), ' 维', Zp.trace(), ' | Z=−1 块 :', decomp(Zm), ' 维', Zm.trace())
log('χ(Z=+1 块)(g) == χ(Z=−1 块)(g)·χ_A2u(g) ∀g :', all((R * Zp).trace() == (R * Zm).trace() * CH['A2u'][n] for n, R in enumerate(RG)))
log('含体心面 12 :', decomp(Pbc), ' | 纯角点面 8 :', decomp(I20 - Pbc))
def branch(sym_p, sym_s):
    M = sp.zeros(20, 20)
    for i in bcidx:
        _, p, a, s = INFO[i]
        for pp in (0, 1):
            for ss in (0, 1):
                j = find('b', pp, a, ss)
                M[j, i] += sp.Rational(1, 4) * (sym_p if pp != p else 1) * (sym_s if ss != s else 1)
    return M
for nm, (a_, b_) in {'和·偶': (1, 1), '和·奇': (1, -1), '差·偶': (-1, 1), '差·奇': (-1, -1)}.items():
    log('   含体心面', nm, decomp(branch(a_, b_)))
# 纯角点面按「对面角点的 Hamming 重」：面 = 四面体去掉一个角点
s7 = sp.sqrt(7); s2 = sp.sqrt(2)
Pq7 = proj_rat(H0**2 - 14*H0 + 21*I20)
Pq2 = proj_rat(H0**2 - 2*H0 - 7*I20)
LV = [('λ=−1', proj_rat(H0 + I20)), ('λ=−3', proj_rat(H0 + 3*I20)), ('λ=3', proj_rat(H0 - 3*I20)),
      ('7+2√7', Pq7 * (H0 - (7 - 2*s7) * I20) / (4*s7)), ('7−2√7', Pq7 * (H0 - (7 + 2*s7) * I20) / (-4*s7)),
      ('1+2√2', Pq2 * (H0 - (1 - 2*s2) * I20) / (4*s2)), ('1−2√2', Pq2 * (H0 - (1 + 2*s2) * I20) / (-4*s2))]
tot = sp.zeros(20, 20)
for nm, Pl in LV:
    tot += Pl
    for zs, PZ in ((1, Zp), (-1, Zm)):
        PP = (Pl * PZ).applyfunc(sp.expand)
        dz = sp.simplify(PP.trace())
        if dz != 0:
            wbc = sp.radsimp(sp.simplify((PP * Pbc).trace() / dz))
            log('能级', nm, ' Z=%+d' % zs, ' 重数', dz, ' 含体心面权重', wbc, '≈', sp.N(wbc, 6), ' 表示', decomp(PP))
log('各能级投影之和 = I :', tot.applyfunc(sp.simplify) == I20)
log('对照值 : ½ − √7/14 ≈', sp.N(sp.Rational(1, 2) - s7/14, 6), ' ; ½ + √7/14 ≈', sp.N(sp.Rational(1, 2) + s7/14, 6))

log('==== N13 ====')
Pp_ = [t.T * t / 9 for t in T]
log("P′ 为投影 :", all(P * P == P for P in Pp_), ' rank', [P.rank() for P in Pp_])
log("P′_aP′_bP′_a = P′_a/9 (全部 6 对) :", all(Pp_[a] * Pp_[b] * Pp_[a] == Pp_[a] / 9 for a in range(3) for b in range(3) if a != b))
log("P′_xP′_yP′_zP′_x − P′_x/27 = 0 :", Pp_[0] * Pp_[1] * Pp_[2] * Pp_[0] == Pp_[0] / 27, " ; Tr(P′_xP′_yP′_z) =", (Pp_[0] * Pp_[1] * Pp_[2]).trace(), " ; Tr(P′_zP′_yP′_x) =", (Pp_[2] * Pp_[1] * Pp_[0]).trace())
S = Pp_[0] + Pp_[1] + Pp_[2]
log('ΣP′ 谱 :', S.eigenvals())
Q_ = [t * t.T / 9 for t in T]
log("（对照）另一侧 Q_a := T_aT_aᵀ/9 : Tr(Q_xQ_yQ_z) =", (Q_[0] * Q_[1] * Q_[2]).trace(), ' ; ΣQ 谱 :', (Q_[0] + Q_[1] + Q_[2]).eigenvals())
dd = [sp.Matrix(v) / sp.sqrt(3) for v in [(1,1,1), (1,-1,-1), (-1,1,-1), (-1,-1,1)]]
for trip in itertools.combinations(range(4), 3):
    pr = [dd[i] * dd[i].T for i in trip]
    tr3 = sp.simplify((pr[0] * pr[1] * pr[2]).trace()) * 2
    spec = (sp.kronecker_product(pr[0] + pr[1] + pr[2], sp.eye(2))).eigenvals()
    log('体对角三条', trip, ' ⊗I₂ 三重迹 =', tr3, ' ; Σ 谱', spec, ' ; p_a p_b p_a = p_a/9 :', sp.simplify(pr[0]*pr[1]*pr[0] - pr[0]/9) == sp.zeros(3, 3))
log('DONE')
