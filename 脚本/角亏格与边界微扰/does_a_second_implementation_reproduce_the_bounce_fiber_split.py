"""第二实现：复算「弹跳纤维 1+1 分裂」六条主张。精确算术（整数 / Fraction / sympy DomainMatrix over QQ）。
构造取自独立重建脚本的构造段（源码文本截取 exec，不跑它的检验段）；其余对象本脚本自造。
未读、未 import 第一份实现及其四份构造脚本。调用方：/end E0 复算臂（一次性）。
"""
import itertools, re, sys
from fractions import Fraction
import numpy as np
import sympy as sp
from sympy.polys.matrices import DomainMatrix
from sympy import QQ, ZZ

HERE = __file__.replace('\\', '/').rsplit('/', 1)[0]
SRC = HERE.rsplit('/', 1)[0] + '/does_an_independent_rebuild_of_the_bcc_face_algebra_reproduce_section_two.py'
OUT = __file__.replace('.py', '_results.txt')
lines = []
def log(s=''):
    print(s); lines.append(s)

# ---- 构造：截取源文件 "import" 到 "I20 = sp.eye(20)" 之间的构造段
txt = open(SRC, encoding='utf-8').read()
i0 = txt.index('import itertools'); i1 = txt.index('I20 = sp.eye(20)')
seg = txt[i0:i1].replace("OUT = __file__.replace('.py', '_results.txt')", "OUT = None")
ns = {'__file__': SRC}
exec(seg, ns)
Tsym = ns['T']; T0sym = ns['T0']
toI = lambda M: np.array(M.tolist(), dtype=np.int64)
T = {a: toI(Tsym[a]) for a in 'xyzXYZ'}
T0 = toI(T0sym)
assert all((T[a].T == T[ns['NEG'][a]]).all() for a in 'xyzXYZ')
GENS = [T[a] for a in 'xyzXYZ'] + [T0]
LET = list('xyzXYZ') + ['0']
MAT = {a: T[a] for a in 'xyzXYZ'}; MAT['0'] = T0
I = np.eye(20, dtype=np.int64)

# ---- 工具
def dm(rows):  # list of int rows -> DomainMatrix QQ
    return DomainMatrix([[QQ(int(v)) for v in r] for r in rows], (len(rows), len(rows[0])), QQ)
def rank_exact(rows):
    return dm(rows).rank()

def closure(gens, p=1000003):
    """生成代数：模 p 选无关整数矩阵作候选基，再精确验独立与封闭。返回整数矩阵列表。"""
    basis = [I.copy()]
    ech = {}  # pivot -> row(mod p)
    def reduce(v):
        v = v.copy() % p
        for piv in sorted(ech):
            if v[piv]:
                v = (v - v[piv] * ech[piv]) % p
        return v
    def add(M):
        v = reduce(M.reshape(-1) % p)
        nz = np.nonzero(v)[0]
        if len(nz) == 0: return False
        piv = nz[0]; inv = pow(int(v[piv]), -1, p); v = (v * inv) % p
        for k in list(ech):
            if ech[k][piv]:
                ech[k] = (ech[k] - ech[k][piv] * v) % p
        ech[piv] = v
        return True
    add(I)
    frontier = [I]
    while frontier:
        new = []
        for M in frontier:
            for g in gens:
                for N in (M @ g, g @ M):
                    if add(N % p if False else N):
                        basis.append(N); new.append(N)
        frontier = new
    return basis

def commutant_in_span(basis, gens):
    """span(basis) 中与全体 gens 对易的元：解 sum c_i [b_i,g]=0（精确 QQ 零空间）。返回 Fraction 20x20 矩阵列表。"""
    cols = []
    for b in basis:
        col = []
        for g in gens:
            col.extend((b @ g - g @ b).reshape(-1).tolist())
        cols.append(col)
    A = dm(cols).transpose()   # (7*400) x d
    ns_ = A.nullspace().to_Matrix()  # rows = null vectors
    res = []
    for r in range(ns_.rows):
        M = sp.zeros(20, 20)
        for i, b in enumerate(basis):
            if ns_[r, i] != 0:
                M += ns_[r, i] * sp.Matrix(b.tolist())
        res.append(M)
    return res

# ---- Γ
adj = {i: [] for i in range(20)}
for a in 'xyzXYZ':
    for i, j in zip(*np.nonzero(T[a])): adj[int(i)].append((int(j), -1))
for i, j in zip(*np.nonzero(T0)): adj[int(i)].append((int(j), +1))
G = {0: 1}; st = [0]; bad = 0
while st:
    u = st.pop()
    for v, s in adj[u]:
        if v not in G: G[v] = G[u] * s; st.append(v)
        elif G[v] != G[u] * s: bad += 1
assert len(G) == 20 and bad == 0, (len(G), bad)
Gam = np.diag([G[i] for i in range(20)]).astype(np.int64)
assert all((Gam @ T[a] @ Gam == -T[a]).all() for a in 'xyzXYZ') and (Gam @ T0 @ Gam == T0).all()

# ---- 𝒜、Z
log('== 构造 ==')
Abasis = closure(GENS)
dimA = len(Abasis)
exA = rank_exact([b.reshape(-1).tolist() for b in Abasis])
# 封闭精确验
ext = [b.reshape(-1).tolist() for b in Abasis] + [(b @ g).reshape(-1).tolist() for b in Abasis for g in GENS] + [(g @ b).reshape(-1).tolist() for b in Abasis for g in GENS]
exAc = rank_exact(ext)
log(f'dim 𝒜 (mod p 选基) = {dimA}; 精确秩 = {exA}; 加入全部 gen 乘积后精确秩 = {exAc}')
cent = commutant_in_span(Abasis, GENS)
log(f'中心维数 = {len(cent)}')
Zm = None
if len(cent) == 2:
    # 取非标量元 N，N^2 = q N + r I
    N = None
    for c in cent:
        if c != c[0, 0] * sp.eye(20): N = c; break
    # 解 N^2 = q N + r I
    q, r = sp.symbols('q r')
    N2 = N * N
    # 选两个位置解
    flat = list(N); f2 = list(N2)
    sol = None
    idx = [k for k in range(400) if flat[k] != 0]
    k1 = idx[0]
    diag_idx = [k for k in range(400)]
    eqs = [sp.Eq(f2[k], q * flat[k] + (r if k % 21 == 0 else 0)) for k in range(400)]
    sol = sp.solve(eqs, [q, r], dict=True)
    log(f'N^2 = qN + rI 解 = {sol}')
    q0, r0 = sol[0][q], sol[0][r]
    s = sp.sqrt(q0 ** 2 + 4 * r0)
    log(f's = sqrt(q^2+4r) = {s}')
    Zm = (2 * N - q0 * sp.eye(20)) / s
Zm = Zm.applyfunc(sp.nsimplify) if Zm is not None else None
assert Zm is not None and all(x.is_Rational for x in Zm)
assert Zm * Zm == sp.eye(20)
assert all(Zm * sp.Matrix(g.tolist()) == sp.Matrix(g.tolist()) * Zm for g in GENS)
assert Zm != sp.eye(20) and Zm != -sp.eye(20)
inA = rank_exact(ext[:dimA] and [b.reshape(-1).tolist() for b in Abasis] + [[sp.Rational(x) for x in list(Zm)]]) if False else None
rows = [b.reshape(-1).tolist() for b in Abasis] + [list(Zm)]
rows = [[sp.Rational(x) for x in r_] for r_ in rows]
inA = DomainMatrix([[QQ(int(x.p), int(x.q)) for x in r_] for r_ in rows], (len(rows), 400), QQ).rank()
log(f'Z 在 ℚ 上精确: Z^2=I 与对易已验; Z ∈ 𝒜: rank(基∪Z)={inA} vs {exA}; tr Z = {Zm.trace()} (E1 秩 {(20+Zm.trace())/2}, E2 秩 {(20-Zm.trace())/2})')
den = sp.ilcm(*[x.q for x in Zm]); Zi = np.array((Zm * den).tolist(), dtype=np.int64)
log(f'Z 分母 d = {den}')
E1 = (sp.eye(20) + Zm) / 2; E2 = (sp.eye(20) - Zm) / 2
Bm = {a: T[a] @ T[a].T for a in 'xyz'}

summary = []
# ---- 主张 1
log('\n== 主张 1: rank(E1 P_a) = rank(E2 P_a) = 1 ==')
r1 = {}
for a in 'xyz':
    P = sp.Matrix(Bm[a].tolist()) / 9
    r1[a] = ((E1 * P).rank(), (E2 * P).rank(), P.rank())
    log(f'  a={a}: rank(E1P)={r1[a][0]} rank(E2P)={r1[a][1]} rank(P)={r1[a][2]}; P^2==P: {P*P==P}')
ok1 = all(v[0] == 1 and v[1] == 1 for v in r1.values())
summary.append(('1 rank(E1P_a)=rank(E2P_a)=1', str({a: r1[a][:2] for a in r1}), ok1))

# ---- 主张 2, 3
words = [w for L in range(1, 5) for w in itertools.product(range(7), repeat=L)]
assert len(words) == 2800
def wmat(w):
    M = I
    for c in w: M = M @ MAT[LET[c]]
    return M
WM = {w: wmat(w) for w in words}
def solve_span(M, B, ZB):
    """BwB ∈ span{B, ZiB}？返回 (在内?, α, β)（相对 B 与 Zi·B 的系数；Z 系数 β 对 Zi 的缩放折回 Z）"""
    u = B.reshape(-1); v = ZB.reshape(-1); m = M.reshape(-1)
    # 精确：用整数秩判定 + Fraction 解
    A = sp.Matrix([list(map(int, u)), list(map(int, v))]).T
    aug = A.row_join(sp.Matrix(list(map(int, m))))
    if aug.rank() > A.rank(): return False, None, None
    # A 秩 2 时解
    sol = A.gauss_jordan_solve(sp.Matrix(list(map(int, m))))[0]
    return True, sol[0], sol[1]
log('\n== 主张 2/3: 2800 个词 ==')
out2 = {}; out3 = {}
# 为速度：先把 P_a w P_a 线性约化——span 判定用 3 向量秩，向量化的整数 numpy 前筛 + 精确复核
for a in 'xyz':
    B = Bm[a]; ZB = Zi @ B
    A = sp.Matrix([list(map(int, B.reshape(-1))), list(map(int, ZB.reshape(-1)))]).T
    assert A.rank() == 2
    # 取两个无关行(位置)以快速求解，然后在全 400 位上精确验
    Aall = np.stack([B.reshape(-1), ZB.reshape(-1)], 1)
    # 选位置对
    pos = None
    for i_, j_ in itertools.combinations(range(400), 2):
        d_ = int(Aall[i_, 0]) * int(Aall[j_, 1]) - int(Aall[i_, 1]) * int(Aall[j_, 0])
        if d_ != 0: pos = (i_, j_, d_); break
    i_, j_, d_ = pos
    outside = 0; viol = 0; viol_detail = []
    for w in words:
        k = sum(1 for c in w if c < 6)
        M = B @ WM[w] @ B  # = 81 * P w P
        m = M.reshape(-1)
        # 解 m_i = α B_i + β ZB_i（整数克莱姆）
        al = Fraction(int(m[i_]) * int(Aall[j_, 1]) - int(m[j_]) * int(Aall[i_, 1]), d_)
        be = Fraction(int(Aall[i_, 0]) * int(m[j_]) - int(Aall[j_, 0]) * int(m[i_]), d_)
        # 精确验全位置: d_*m == num_al*B + num_be*ZB
        na = int(m[i_]) * int(Aall[j_, 1]) - int(m[j_]) * int(Aall[i_, 1])
        nb = int(Aall[i_, 0]) * int(m[j_]) - int(Aall[j_, 0]) * int(m[i_])
        inside = bool(((d_ * m) == (na * Aall[:, 0] + nb * Aall[:, 1])).all())
        if not inside:
            outside += 1; viol += 1
            if len(viol_detail) < 3: viol_detail.append((w, k, 'outside'))
            continue
        # β 是 ZB 的系数，Zi = d·Z，所以对 ZP 的系数 = β·den；是否为零不受影响
        if k % 2 == 0: bad_ = (be != 0)
        else: bad_ = (al != 0)
        if bad_:
            viol += 1
            if len(viol_detail) < 3: viol_detail.append((w, k, f'α={al} β={be}'))
    out2[a] = outside; out3[a] = (viol, viol_detail)
    log(f'  a={a}: 落在 span{{P,ZP}} 外的词数 = {outside}; 主张3 违例数 = {viol} {viol_detail}')
summary.append(('2 PwP∈span{P,ZP}, 外部词数/2800', str(out2), all(v == 0 for v in out2.values())))
summary.append(('3 偶k→标量·P, 奇k→标量·ZP, 违例数', str({a: out3[a][0] for a in out3}), all(v[0] == 0 for v in out3.values())))

# ---- 主张 4
log('\n== 主张 4: P_a T0 P_a = 2 P_a ==')
r4 = {}
for a in 'xyz':
    P = sp.Matrix(Bm[a].tolist()) / 9
    D = P * sp.Matrix(T0.tolist()) * P - 2 * P
    r4[a] = (D == sp.zeros(20, 20))
    log(f'  a={a}: {r4[a]}')
    if not r4[a]:
        # 报是否为标量倍
        Q = P * sp.Matrix(T0.tolist()) * P
        pv = [(i, j) for i in range(20) for j in range(20) if P[i, j] != 0][0]
        lam = Q[pv] / P[pv]
        log(f'    不符: PT0P = {lam}·P ? {Q == lam * P}; 比值 {lam}')
summary.append(('4 P_a T0 P_a = 2P_a', str(r4), all(r4.values())))

# ---- 主张 5
log('\n== 主张 5: T_a T_b T_a ==')
AXV = {'x': (1,0,0), 'y': (0,1,0), 'z': (0,0,1), 'X': (-1,0,0), 'Y': (0,-1,0), 'Z': (0,0,-1)}
cnt = {'异轴': [0, 0, 0], '反向': [0, 0, 0], '同向': [0, 0, 0]}
fails = []
for a in 'xyzXYZ':
    for b in 'xyzXYZ':
        M = T[a] @ T[b] @ T[a]
        if a.lower() == b.lower() and a != b: kind, exp = '反向', 9 * T[a]
        elif a == b: kind, exp = '同向', np.zeros((20, 20), dtype=np.int64)
        else: kind, exp = '异轴', T[a]
        cnt[kind][0] += 1
        if (M == exp).all(): cnt[kind][1] += 1
        else:
            cnt[kind][2] += 1; fails.append((a, b, kind))
for k, v in cnt.items(): log(f'  {k}: 对数={v[0]} 相符={v[1]} 不符={v[2]}')
log(f'  不符清单 {fails}')
summary.append(('5 异轴24→T_a, 反向6→9T_a, 同向6→0', str({k: f'{v[1]}/{v[0]}' for k, v in cnt.items()}), not fails))

# ---- 主张 6
log('\n== 主张 6: A0 (六轴字母生成) 在 Γ 共轭下偶/奇 ==')
A0 = closure([T[a] for a in 'xyzXYZ'])
d0 = len(A0)
ex0 = rank_exact([b.reshape(-1).tolist() for b in A0])
ext0 = [b.reshape(-1).tolist() for b in A0] + [(b @ T[a]).reshape(-1).tolist() for b in A0 for a in 'xyzXYZ'] + [(T[a] @ b).reshape(-1).tolist() for b in A0 for a in 'xyzXYZ']
ex0c = rank_exact(ext0)
log(f'  dim A0 (mod p 选基) = {d0}; 精确秩 = {ex0}; 加入全部生成元乘积后精确秩 = {ex0c}')
conj = [(Gam @ b @ Gam).reshape(-1).tolist() for b in A0]
base = [b.reshape(-1).tolist() for b in A0]
stable = rank_exact(base + conj) == ex0
even = rank_exact([[x + y for x, y in zip(u, v)] for u, v in zip(base, conj)])
odd = rank_exact([[x - y for x, y in zip(u, v)] for u, v in zip(base, conj)])
log(f'  Γ 共轭保 A0: {stable}; 偶部维数 = {even}; 奇部维数 = {odd}; 和 = {even+odd}')
summary.append(('6 dim A0=73, 偶37/奇36', f'dim={ex0}, 偶={even}, 奇={odd}', ex0 == 73 and even == 37 and odd == 36))

# ---- 首屏
head = ['== 六行表（主张 · 独立值 · 相符/不符）==']
for i, (c, v, ok) in enumerate(summary):
    head.append(f'{c} | {v} | {"相符" if ok else "不符"}')
head.append(f'(𝒜 dim={dimA}, 中心维={len(cent)}, tr Z={Zm.trace()})')
head.append('')
open(OUT, 'w', encoding='utf-8').write('\n'.join(head + lines) + '\n')
print('\n'.join(head))
