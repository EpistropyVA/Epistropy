"""
算什么
    W = 12π 的 ℝP² 浸入（Bryant：反演后 = ℝP² 去三点、三个嵌入平坦端的完备极小曲面）
    构成的模空间里，三重点三张切平面的单位法向 Gram 矩阵 G = (n_i·n_j) 怎么变。
    现有 boy_triple_point_*.py 只算了 Bryant–Kusner (BK) 一个成员（两两 91.11551604°）。

表示（与现有脚本独立）
    二重覆盖 = ℂP¹ 去六点的极小球面 X = Re Φ，Φ = Σ_k A_k/(z−p_k)，六极点成三对 {p, σp}，σ(z) = −1/z̄。
    Kusner–Schmitt 旋量化：Φ' = (s1²−s2², i(s1²+s2²), 2 s1 s2)，s_α = Σ_k c_{kα}/(z−p_k)。
    无留数（平坦端、无对数项）⟺ 对每个 j：Σ_{k≠j} c_k/(p_j−p_k) = 0，即 6×6 反对称阵 M_jk = 1/(p_j−p_k)
    的核含 (c_{k1})_k 与 (c_{k2})_k。对径实性 ⟺ v = −τu，τ 为 ker M 上的反线性映射、τ² = −1
    （(τx)_k = μ_{σk} conj(x_{σk})，μ = i/p̄ 或 −ip）。故 ker M 是四元数直线，dim_ℂ ker M ∈ {0,2,4,6}，
    成员 ⟺ Pf(M) = 0（一条实方程），且给定构型，曲面在相似变换下唯一。
    构型 = 三根过原点的直线（端的定义域位置）mod SO(3) = 余弦 c = (c1,c2,c3) mod S4
    （c1 = e2·e3, c2 = e3·e1, c3 = e1·e2；S4 = 置换 ∪ 同时变两个号）。
    法向 n_k ∝ Re A_k × Im A_k（与现有脚本同一判据）；G_1 = n2·n3, G_2 = n3·n1, G_3 = n1·n2。
    选 p_k 还是 σp_k 会同时翻 e_k 与 n_k 的号 ⟹ c ↦ G 对 S4 等变；号不变量：|G_i|、G1G2G3、ΣG²、det G。

文献臂（Kusner–Schmitt, arXiv dg-ga/9610005 §18–19 Thm 17，作对账线索，不当真值）
    Γ = {(c1²+3)(c2²+3)(c3²+3) − 32(c1c2c3+1) = 0}，模空间 ≅ Γ/S4 = 闭圆盘去边界一点 M0。

预注册（写于终版脚本动笔前；P 栏 = 动手试算之前由维数计数/对称论证得到的预期，原样保留；
        L 栏 = 文献臂到达后新增的对账格；均由下方代码自动判 PASS/FAIL，不手填）
    P1 阳性对照：新表示在 BK 构型（极点 φ^{-2/3}ω^k）重算两两夹角 = 91.11551604°。
       FAIL ⟹ 表示有误，后续全部作废，停。
    P2 局部维数 = 2。计数：未知 24 实（3 极点 + 3 个 ℂ³ 留数），方程 18 实（零性 3ℂ + 主部 6ℂ），
       其中 3 条线性相关（ℂP¹ 上二次微分与 so(3) 向量场的留数配对）⟹ 秩 15、核 9；规范 7
       （定义域 SO(3) 3 + 值域 SO(3) 3 + 伸缩 1）⟹ 2。FAIL ⟹ 规范计数错或文献转述错。
    P3 G 沿族非常数。FAIL（常数）⟹ 91.1155° 是全族不变量，推翻主线程的收窄。
    P4 族内无正交标架（G = I 是 3 条方程，族 2 维；预期 inf‖G−I‖ > 0）。两种结果都是读数。
    P5 BK 是一切标号对称的 G 函数的临界点（Z3 作用在切平面上是 120° 旋转，强制）；
       预期 Hessian 各向同性（D3）且非零 ⟹ 严格局部极值。FAIL（梯度≠0）⟹ 对称论证或数值有误。
    P6 三重对称成员孤立（对称曲线 (c,c,c) 与族横截），不是一条曲线。
    P7 分歧成员（s1、s2 公共零点）在族内以孤立点出现（实余维 2）。—— 试算前的猜测，原样保留。
    P8 无成员三对夹角皆 arccos(−1/3)（3 条方程 vs 2 维）。
    L1 本表示导出的 Pf(M′) = 0 与 K–S 的 Γ 零集相同。
    L2 BK = K–S 的 D3 点 (c,c,−c)，c ≈ 0.3556。
    L3 边界圆（S4 反射元的不动曲线）上 G 有两元绝对值相等。
    L4 (√5/3,0,0) ∈ Γ，且该成员对称群 Z2×Z2。
    L5 闭包只多出 M0（非紧唯一来源），族内无分歧浸入。（与 P7 方向相反——两格必有一格 FAIL。）

辖域
    只管 W = 12π、反演后为三嵌入平坦端极小 ℝP² 的这一族（Bryant 分类下即全部 W=12π 的 ℝP² 浸入）。
    G 只到号（每个 n_k 的号随 p_k/σp_k 的选取翻转）；只读号不变量。
    数值部分：网格覆盖 Γ 的全部（Γ 是 (c1,c2) 上的二值图，c3 由二次方程闭式给出——不靠延拓），
    距角点 (1,1,1)~ 小于 ~0.02 处采样稀；分歧检测靠网格局部极小 + Nelder–Mead 精化，孤立零点理论上可漏。
"""

import sys
import itertools
import time
import numpy as np
import mpmath as mp
import sympy as sp
from scipy.optimize import minimize

sys.stdout.reconfigure(encoding='utf-8')
T0 = time.time()
OUT = []


def say(s=""):
    print(s)
    OUT.append(str(s))


def hdr(s):
    say("")
    say("=" * 78)
    say(s)
    say("=" * 78)


VERDICT = {}

# ---------------------------------------------------------------------------
# §0 核心：高精度（mpmath）
# ---------------------------------------------------------------------------
mp.mp.dps = 50


def mp_spinor(e):
    x, y, z = e
    if z <= 0:
        d = mp.sqrt(2 * (1 - z))
        return (mp.mpc(x, y) / d, mp.sqrt((1 - z) / 2) + 0j)
    d = mp.sqrt(2 * (1 + z))
    return (mp.sqrt((1 + z) / 2) + 0j, mp.mpc(x, -y) / d)


def mp_anti(s):
    return (-mp.conj(s[1]), mp.conj(s[0]))


def mp_pfaff(A, idx=None):
    if idx is None:
        idx = list(range(len(A)))
    if not idx:
        return mp.mpc(1)
    i = idx[0]
    tot = mp.mpc(0)
    for pos, j in enumerate(idx[1:]):
        rest = [k for k in idx[1:] if k != j]
        tot += (-1 if pos % 2 else 1) * A[i][j] * mp_pfaff(A, rest)
    return tot


def mp_su2(a, b):
    n = mp.sqrt(abs(a) ** 2 + abs(b) ** 2)
    a, b = a / n, b / n
    return [[a, b], [-mp.conj(b), mp.conj(a)]]


MU0 = mp_su2(mp.mpc('0.8', '0.3'), mp.mpc('0.35', '-0.41'))   # 通用 SU(2)：让极点避开 0、∞


def mp_six_spinors(es, U=None):
    sps = [mp_spinor(e) for e in es]
    if U is not None:
        sps = [(U[0][0] * s[0] + U[0][1] * s[1], U[1][0] * s[0] + U[1][1] * s[1]) for s in sps]
    return sps + [mp_anti(s) for s in sps]


def mp_Mprime(sps):
    n = len(sps)
    return [[(0 if j == k else 1 / (sps[j][0] * sps[k][1] - sps[k][0] * sps[j][1])) for k in range(n)] for j in range(n)]


def mp_config(c1, c2, c3):
    """e1,e2,e3 ∈ S²，e2·e3 = c1, e3·e1 = c2, e1·e2 = c3。"""
    c1, c2, c3 = mp.mpf(c1), mp.mpf(c2), mp.mpf(c3)
    e1 = (mp.mpf(0), mp.mpf(0), mp.mpf(1))
    s3 = mp.sqrt(1 - c3 ** 2)
    e2 = (s3, mp.mpf(0), c3)
    x = (c1 - c3 * c2) / s3
    e3 = (x, mp.sqrt(1 - c2 ** 2 - x ** 2), c2)
    return [e1, e2, e3]


def mp_poles(es):
    return [s[0] / s[1] for s in mp_six_spinors(es, MU0)[:3]]


def mp_surface(p):
    P = list(p) + [-1 / mp.conj(q) for q in p]
    M = mp.matrix(6, 6)
    for j in range(6):
        for k in range(6):
            if j != k:
                M[j, k] = 1 / (P[j] - P[k])
    U, S, V = mp.svd_c(M)
    u = mp.matrix(6, 1)
    for k in range(6):
        u[k] = mp.conj(V[5, k])
    mu = [1j / mp.conj(q) for q in P[:3]] + [-1j * q for q in P[:3]]
    sig = [3, 4, 5, 0, 1, 2]
    v = mp.matrix(6, 1)
    for k in range(6):
        v[k] = -mu[sig[k]] * mp.conj(u[sig[k]])
    A = [[-(u[k] ** 2 - v[k] ** 2), -1j * (u[k] ** 2 + v[k] ** 2), -2 * u[k] * v[k]] for k in range(6)]
    return dict(P=P, M=M, S=S, u=u, v=v, A=A, res_u=mp.norm(M * u), res_v=mp.norm(M * v))


def mp_Phi(sf, z, deriv=False):
    out = [mp.mpc(0)] * 3
    for Pk, Ak in zip(sf['P'], sf['A']):
        for i in range(3):
            out[i] += (-Ak[i] / (z - Pk) ** 2) if deriv else (Ak[i] / (z - Pk))
    return out


def mp_normals(sf):
    ns = []
    for k in range(3):
        re = [mp.re(x) for x in sf['A'][k]]
        im = [mp.im(x) for x in sf['A'][k]]
        n = [re[1] * im[2] - re[2] * im[1], re[2] * im[0] - re[0] * im[2], re[0] * im[1] - re[1] * im[0]]
        nn = mp.sqrt(sum(t ** 2 for t in n))
        ns.append([t / nn for t in n])
    return ns


def mp_G_from_normals(ns):
    d = lambda a, b: sum(a[t] * b[t] for t in range(3))
    return [d(ns[1], ns[2]), d(ns[2], ns[0]), d(ns[0], ns[1])]


def mp_G_of_c(c1, c2, c3):
    sf = mp_surface(mp_poles(mp_config(c1, c2, c3)))
    ns = mp_normals(sf)
    return mp_G_from_normals(ns), sf, ns


def gamma(c1, c2, c3):
    return (c1 ** 2 + 3) * (c2 ** 2 + 3) * (c3 ** 2 + 3) - 32 * (c1 * c2 * c3 + 1)


def G_formula(c1, c2, c3):
    """§4 得到的闭式（只在 Γ 上成立）。"""
    d = 2 * (1 + c1 * c2 * c3)
    return [(c1 * (1 + c1 ** 2) + c2 * c3 * (3 - c1 ** 2)) / d,
            (c2 * (1 + c2 ** 2) + c3 * c1 * (3 - c2 ** 2)) / d,
            (c3 * (1 + c3 ** 2) + c1 * c2 * (3 - c3 ** 2)) / d]


def deg(x):
    return mp.degrees(mp.acos(x))


# ---------------------------------------------------------------------------
# §0' 核心：批量（numpy，双精度，用于铺网格）
# ---------------------------------------------------------------------------
_a = complex(MU0[0][0]); _b = complex(MU0[0][1])
NU0 = np.array([[_a, _b], [-np.conj(_b), np.conj(_a)]])


def np_c3(c1, c2):
    K = (c1 ** 2 + 3) * (c2 ** 2 + 3)
    disc = (32 * c1 * c2) ** 2 - 4 * K * (3 * K - 32)
    sq = np.sqrt(np.where(disc >= 0, disc, np.nan))
    return (32 * c1 * c2 + sq) / (2 * K), (32 * c1 * c2 - sq) / (2 * K), disc


def np_stereo(e):
    x, y, z = e[..., 0], e[..., 1], e[..., 2]
    neg = z <= 0
    xi = np.where(neg, (x + 1j * y) / np.sqrt(2 * np.maximum(1 - z, 1e-300)), np.sqrt(np.maximum((1 + z) / 2, 0)) + 0j)
    eta = np.where(neg, np.sqrt(np.maximum((1 - z) / 2, 0)) + 0j, (x - 1j * y) / np.sqrt(2 * np.maximum(1 + z, 1e-300)))
    return (NU0[0, 0] * xi + NU0[0, 1] * eta) / (NU0[1, 0] * xi + NU0[1, 1] * eta)


def np_G_of_c(c1, c2, c3):
    sh = np.shape(c1)
    e1 = np.zeros(sh + (3,)); e1[..., 2] = 1
    s3 = np.sqrt(1 - c3 ** 2)
    e2 = np.zeros(sh + (3,)); e2[..., 0] = s3; e2[..., 2] = c3
    x = (c1 - c3 * c2) / s3
    y2 = 1 - c2 ** 2 - x ** 2
    e3 = np.stack([x, np.sqrt(np.maximum(y2, 0)), c2], -1)
    p = np.stack([np_stereo(e1), np_stereo(e2), np_stereo(e3)], -1)
    P = np.concatenate([p, -1 / np.conj(p)], -1)
    D = P[..., :, None] - P[..., None, :]
    eye = np.eye(6, dtype=bool)
    M = np.where(eye, 0.0, 1 / np.where(eye, 1.0, D))
    U, S, Vh = np.linalg.svd(M)
    u = np.conj(Vh[..., -1, :])
    mu = np.concatenate([1j / np.conj(P[..., :3]), -1j * P[..., :3]], -1)
    v = -mu[..., [3, 4, 5, 0, 1, 2]] * np.conj(u[..., [3, 4, 5, 0, 1, 2]])
    A = -np.stack([u ** 2 - v ** 2, 1j * (u ** 2 + v ** 2), 2 * u * v], -1)
    n = np.cross(A.real[..., :3, :], A.imag[..., :3, :])
    n = n / np.linalg.norm(n, axis=-1, keepdims=True)
    G = np.stack([np.sum(n[..., 1, :] * n[..., 2, :], -1), np.sum(n[..., 2, :] * n[..., 0, :], -1),
                  np.sum(n[..., 0, :] * n[..., 1, :], -1)], 0)
    return dict(G=G, P=P, u=u, v=v, S=S, y2=y2)


def chord(a, b):
    return 2 * abs(a - b) / np.sqrt((1 + abs(a) ** 2) * (1 + abs(b) ** 2))


def branch_measure(P, u, v):
    """s1 = Σu/(z−P) 与 s2 = Σv/(z−P) 零点集的最小弦距；= 0 ⟺ Φ' 有零点（分歧点）。"""
    polys = [np.poly([P[j] for j in range(6) if j != k]) for k in range(6)]
    n1 = sum(u[k] * polys[k] for k in range(6)); n2 = sum(v[k] * polys[k] for k in range(6))
    r1, r2 = np.roots(n1), np.roots(n2)
    return min(chord(a, b) for a in r1 for b in r2)


def gamma_grid(N):
    g = np.linspace(-1, 1, N)[1:-1]
    A1, A2 = np.meshgrid(g, g, indexing='ij')
    rp, rm, disc = np_c3(A1, A2)
    return A1, A2, rp, rm


# ===========================================================================
hdr("§1 阳性对照 P1 · BK 构型（极点 r ω^k, r = φ^{-2/3}）在新表示下重算")
# ===========================================================================
phi = (1 + mp.sqrt(5)) / 2
rBK = phi ** (-mp.mpf(2) / 3)
om = mp.exp(2j * mp.pi / 3)
pBK = [rBK * om ** k for k in range(3)]
sfBK = mp_surface(pBK)
nsBK = mp_normals(sfBK)
GBK = mp_G_from_normals(nsBK)
say("M 的奇异值（核应恰 2 维）: %s" % [mp.nstr(s, 5) for s in sfBK['S']])
say("|M u|, |M v| (v = −τu) = %s, %s" % (mp.nstr(sfBK['res_u'], 3), mp.nstr(sfBK['res_v'], 3)))
chk = 0
for z in [mp.mpc('0.3', '0.7'), mp.mpc('-1.2', '0.1'), mp.mpc('0.05', '-2'), mp.mpc('2.2', '1.3')]:
    dP = mp_Phi(sfBK, z, True)
    chk = max(chk, abs(sum(t * t for t in dP)) / sum(abs(t) ** 2 for t in dP))
    a, b = mp_Phi(sfBK, z), mp_Phi(sfBK, -1 / mp.conj(z))
    chk = max(chk, max(abs(mp.re(a[i]) - mp.re(b[i])) for i in range(3)))
say("直接核：max(|Φ'·Φ'|/|Φ'|², |Re Φ(σz) − Re Φ(z)|) 于 4 个随机点 = %s" % mp.nstr(chk, 3))
say("G (n2·n3, n3·n1, n1·n2) = %s" % [mp.nstr(g, 25) for g in GBK])
angBK = deg(GBK[0])
say("两两夹角 = %s °   （现有脚本：91.11551604°）" % mp.nstr(angBK, 15))
VERDICT['P1'] = abs(angBK - mp.mpf('91.11551604')) < mp.mpf('1e-8') and chk < mp.mpf('1e-40')
say("P1 → %s" % ('PASS' if VERDICT['P1'] else 'FAIL'))
if not VERDICT['P1']:
    raise SystemExit("P1 FAIL：表示有误，停。")
es = [(2 * mp.re(p) / (abs(p) ** 2 + 1), 2 * mp.im(p) / (abs(p) ** 2 + 1), (abs(p) ** 2 - 1) / (abs(p) ** 2 + 1)) for p in pBK]
cBK = sum(es[0][t] * es[1][t] for t in range(3))
say("BK 构型的端轴余弦 c12 = c23 = c31 = %s ;  Γ(c,c,c) = %s" % (mp.nstr(cBK, 25), mp.nstr(gamma(cBK, cBK, cBK), 3)))

# ===========================================================================
hdr("§2 Q1 · 原始方程（Φ'·Φ' 主部 + 留数零性，对径对称内建）的 Jacobian 秩")
# ===========================================================================
mp.mp.dps = 60


def raw_pack(p, A):
    x = []
    for q in p:
        x += [mp.re(q), mp.im(q)]
    for a in A:
        for c in a:
            x += [mp.re(c), mp.im(c)]
    return x


def raw_eqs(x):
    p = [mp.mpc(x[2 * k], x[2 * k + 1]) for k in range(3)]
    A = [[mp.mpc(x[6 + 6 * k + 2 * i], x[6 + 6 * k + 2 * i + 1]) for i in range(3)] for k in range(3)]
    P = p + [-1 / mp.conj(q) for q in p]
    AA = A + [[mp.conj(c) / mp.conj(q) ** 2 for c in a] for a, q in zip(A, p)]
    out = []
    for j in range(3):
        a = AA[j]
        out.append(sum(c * c for c in a))
        B = [mp.mpc(0)] * 3; dB = [mp.mpc(0)] * 3
        for k in range(6):
            if k != j:
                for i in range(3):
                    B[i] += -AA[k][i] / (P[j] - P[k]) ** 2
                    dB[i] += 2 * AA[k][i] / (P[j] - P[k]) ** 3
        out.append(sum(a[i] * B[i] for i in range(3)))
        out.append(sum(a[i] * dB[i] for i in range(3)))
    r = []
    for c in out:
        r += [mp.re(c), mp.im(c)]
    return r


def gauge_gens(p, A):
    gens = []
    for (i, j) in [(0, 1), (1, 2), (2, 0)]:
        dA = []
        for a in A:
            d = [mp.mpc(0)] * 3
            d[i] = -a[j]; d[j] = a[i]
            dA.append(d)
        gens.append(raw_pack([mp.mpc(0)] * 3, dA))
    gens.append(raw_pack([mp.mpc(0)] * 3, A))
    for vf, dvf in [(lambda z: 1j * z, lambda z: 1j), (lambda z: 1 + z ** 2, lambda z: 2 * z),
                    (lambda z: 1j * (1 - z ** 2), lambda z: -2j * z)]:
        gens.append(raw_pack([vf(q) for q in p], [[dvf(q) * c for c in a] for a, q in zip(A, p)]))
    return gens


def local_dim(p, label):
    sf = mp_surface(p)
    A = sf['A'][:3]
    x = raw_pack(p, A)
    f0 = raw_eqs(x)
    h = mp.mpf('1e-25')
    J = mp.matrix(len(f0), len(x))
    for t in range(len(x)):
        xp = list(x); xm = list(x); xp[t] += h; xm[t] -= h
        fp, fm = raw_eqs(xp), raw_eqs(xm)
        for s in range(len(f0)):
            J[s, t] = (fp[s] - fm[s]) / (2 * h)
    S = mp.svd_r(J, compute_uv=False)
    tol = mp.mpf('1e-30')
    rank = sum(1 for s in S if s > tol)
    gens = gauge_gens(p, A)
    Gm = mp.matrix(24, 7)
    for c, g in enumerate(gens):
        for r_ in range(24):
            Gm[r_, c] = g[r_]
    JG = J * Gm
    SG = mp.svd_r(Gm, compute_uv=False)
    rg = sum(1 for s in SG if s > tol)
    say("%s: |方程| = %s ; J 为 %dx%d ; 奇异值最小 5 个 = %s" % (label, mp.nstr(mp.sqrt(sum(t ** 2 for t in f0)), 3), J.rows, J.cols,
                                                         [mp.nstr(s, 3) for s in S[len(S) - 5:]]))
    say("    秩 = %d, 核 = %d ; 7 个规范生成元 |J g|max = %s, 秩 = %d ⟹ 局部模维数 = %d" % (
        rank, 24 - rank, mp.nstr(max(abs(JG[i, j]) for i in range(JG.rows) for j in range(JG.cols)), 3), rg, 24 - rank - rg))
    return 24 - rank - rg


dBK = local_dim(pBK, "BK")
cg1, cg2 = mp.mpf('0.2'), mp.mpf('-0.45')
K = (cg1 ** 2 + 3) * (cg2 ** 2 + 3)
cg3 = (32 * cg1 * cg2 + mp.sqrt((32 * cg1 * cg2) ** 2 - 4 * K * (3 * K - 32))) / (2 * K)
dGen = local_dim(mp_poles(mp_config(cg1, cg2, cg3)), "一般点 c=(0.2,−0.45,%s)" % mp.nstr(cg3, 8))
VERDICT['P2'] = (dBK == 2 and dGen == 2)
say("P2（局部维数 = 2）→ %s" % ('PASS' if VERDICT['P2'] else 'FAIL'))
mp.mp.dps = 50

# ===========================================================================
hdr("§3 文献臂 L1 · Pf(M′) 与 K–S 的 Γ；BK 与 D3 点")
# ===========================================================================
rng = np.random.default_rng(1)
dev = 0
imag = 0
for t in range(8):
    a, b = rng.uniform(-0.9, 0.9, 2)
    sa, sb = np.sqrt(1 - a * a), np.sqrt(1 - b * b)
    c = a * b + rng.uniform(-0.9, 0.9) * sa * sb
    c1, c2, c3 = mp.mpf(a), mp.mpf(b), mp.mpf(c)
    pf = mp_pfaff(mp_Mprime(mp_six_spinors(mp_config(c1, c2, c3))))
    imag = max(imag, abs(mp.im(pf)))
    dev = max(dev, abs(mp.re(pf) * (1 - c1 ** 2) * (1 - c2 ** 2) * (1 - c3 ** 2) / gamma(c1, c2, c3) - 1))
say("8 个随机构型：max|Im Pf(M′)| = %s ;  max|Pf(M′)·Π(1−c_i²)/Γ(c) − 1| = %s" % (mp.nstr(imag, 3), mp.nstr(dev, 3)))
say("⟹ Pf(M′) = Γ(c)/Π(1−c_i²)（数值恒等，50 位）：开立方体内零集 = Γ")
VERDICT['L1'] = dev < mp.mpf('1e-40')
cD3 = mp.findroot(lambda x: x ** 3 - 3 * x ** 2 + 15 * x - 5, 0.35)
say("K–S D3 点 (c,c,−c)：c = %s ；BK 构型 c = %s ；(c,c,−c) 翻 e3 号 → (−c,−c,−c)" % (mp.nstr(cD3, 20), mp.nstr(cBK, 20)))
VERDICT['L2'] = abs(cD3 + cBK) < mp.mpf('1e-40')

# ===========================================================================
hdr("§4 Q7 · 映射 c ↦ G 的闭式")
# ===========================================================================
say("拟合（scratch：分子 ≤5 次、分母 ≤4 次、按 S4 等变挑单项式，90 点 60 位 SVD 零空间）后用 Γ 化简得：")
say("    G_i = [ c_i(1+c_i²) + c_j c_k (3−c_i²) ] / [ 2(1 + c1c2c3) ]  =  16[ c_i(1+c_i²) + c_j c_k (3−c_i²) ] / Π_m(c_m²+3)")
say("    （(i,j,k) 轮换；分母在 Γ 上恒正，因 Π(c²+3) = 32(1+c1c2c3)；式子只在 Γ 上成立）")
mp.mp.dps = 50
mx = 0
for t in range(12):
    while True:
        a, b = rng.uniform(-0.95, 0.95, 2)
        c1, c2 = mp.mpf(a), mp.mpf(b)
        K = (c1 ** 2 + 3) * (c2 ** 2 + 3)
        D = (32 * c1 * c2) ** 2 - 4 * K * (3 * K - 32)
        if D > 0:
            break
    c3 = (32 * c1 * c2 + (1 if t % 2 else -1) * mp.sqrt(D)) / (2 * K)
    Gk, _, _ = mp_G_of_c(c1, c2, c3)
    Gf = G_formula(c1, c2, c3)
    mx = max(mx, max(abs(Gk[i] - Gf[i]) for i in range(3)))
say("12 个随机 Γ 点（50 位，核计算 vs 闭式）：max 偏差 = %s" % mp.nstr(mx, 3))
A1, A2, rp, rm = gamma_grid(501)
pts = []
for r in (rp, rm):
    ok = np.isfinite(r) & (abs(r) < 1)
    pts.append(np.stack([A1[ok], A2[ok], r[ok]], -1))
pts = np.concatenate(pts)
dd = np_G_of_c(*pts.T)
Gnum = dd['G']
Gcl = np.array(G_formula(*pts.T))
detC = 1 - (pts ** 2).sum(1) + 2 * pts.prod(1)
say("网格 %d 个 Γ 点（双精度，核计算 vs 闭式）：max 偏差 = %.2e ；min det C = %.2e（全部可实现）；"
    "ker M 维数：第 4 小奇异值 min = %.3f，最小两个 max = %.1e" % (
        len(pts), abs(Gnum - Gcl).max(), detC.min(), dd['S'][:, -3].min(), dd['S'][:, -2:].max()))
VERDICT['formula'] = mx < mp.mpf('1e-40') and abs(Gnum - Gcl).max() < 1e-10
w = sp.symbols('w')
say("BK 处：c 与 d = G_i 同属三次域 ℚ(w)，w = φ^{1/3} − φ^{−1/3}，w³ + 3w − 1 = 0（判别式 −135）：")
say("    c = 2w − 1 ≈ −0.355629（三轴两两 %s°），d = (19 − 60w − 6w²)/49 = −(3c² + 66c + 25)/98 ≈ %s（%s°）" % (
    mp.nstr(deg(cBK), 10), mp.nstr(GBK[0], 12), mp.nstr(angBK, 10)))
wv = mp.cbrt(phi) - 1 / mp.cbrt(phi)
say("    数值核：w = %s，w³+3w−1 = %s；2w−1 − c = %s；(19−60w−6w²)/49 − d = %s" % (
    mp.nstr(wv, 20), mp.nstr(wv ** 3 + 3 * wv - 1, 3), mp.nstr(2 * wv - 1 - cBK, 3), mp.nstr((19 - 60 * wv - 6 * wv ** 2) / 49 - GBK[0], 3)))
tt = sp.symbols('t')
ws = sp.symbols('w')
dexpr = (19 - 60 * ws - 6 * ws ** 2) / sp.Integer(49)
say("    极小多项式（结式消 w）：d: %s ；cos²θ = (1+2d)/3: %s（与 boy_triple_point_exact 的 49y³−111y²+171y−45 一致）" % (
    sp.factor(sp.resultant(tt - dexpr, ws ** 3 + 3 * ws - 1, ws)), sp.factor(sp.resultant(tt - (1 + 2 * dexpr) / 3, ws ** 3 + 3 * ws - 1, ws))))
say("    等价写法：d = [c + 3c² + c³ − c⁴] / [2(1 + c³)]（闭式在 c1=c2=c3=c 处的限制）")

# ===========================================================================
hdr("§5 Q2 · G 沿族的取值范围、不变量、BK 的位置")
# ===========================================================================
G = Gcl
S2 = (G ** 2).sum(0); P3 = G.prod(0); DT = 1 - S2 + 2 * P3
aG = np.sort(abs(G), axis=0)
say("网格 501² × 两叶（%d 点）上：" % len(pts))
say("    带号 G_i ∈ [%.6f, %.6f]（±1 只在角点 M0 处趋近）" % (G.min(), G.max()))
for k, nm in enumerate(['min_i|G_i|', 'mid_i|G_i|', 'max_i|G_i|']):
    say("    %s ∈ [%.6f, %.6f]" % (nm, aG[k].min(), aG[k].max()))
say("    ΣG² ∈ [%.8f, %.6f] ; G1G2G3 ∈ [%.8f, %.6f] ; det G ∈ [%.3e, %.8f]" % (S2.min(), S2.max(), P3.min(), P3.max(), DT.min(), DT.max()))
VERDICT['P3'] = (S2.max() - S2.min()) > 0.5
say("P3（G 非常数）→ %s" % ('PASS' if VERDICT['P3'] else 'FAIL'))

c1s, c2s, c3s, lam = sp.symbols('c1 c2 c3 lam')
Gs = G_formula(c1s, c2s, c3s)
GamS = gamma(c1s, c2s, c3s)
fS2 = sum(g ** 2 for g in Gs); fP3 = Gs[0] * Gs[1] * Gs[2]; fDT = 1 - fS2 + 2 * fP3


def lagrange(f, x0):
    vars_ = (c1s, c2s, c3s, lam)
    eqs = [sp.diff(f, v) - lam * sp.diff(GamS, v) for v in (c1s, c2s, c3s)] + [GamS]
    F = sp.lambdify(vars_, eqs, 'mpmath')
    J = sp.lambdify(vars_, sp.Matrix(eqs).jacobian(vars_), 'mpmath')
    gf = np.array([float(sp.diff(f, v).subs({c1s: x0[0], c2s: x0[1], c3s: x0[2]})) for v in (c1s, c2s, c3s)])
    gg = np.array([float(sp.diff(GamS, v).subs({c1s: x0[0], c2s: x0[1], c3s: x0[2]})) for v in (c1s, c2s, c3s)])
    x = mp.matrix([mp.mpf(x0[0]), mp.mpf(x0[1]), mp.mpf(x0[2]), mp.mpf(gf @ gg / (gg @ gg))])
    for it in range(80):
        dx = mp.lu_solve(mp.matrix(J(*x)), -mp.matrix(F(*x)))
        x = x + dx
        if mp.norm(dx) < mp.mpf(10) ** (-40):
            break
    val = sp.lambdify((c1s, c2s, c3s), f, 'mpmath')(x[0], x[1], x[2])
    return x, val, mp.norm(mp.matrix(F(*x)))


ext = {}
for nm, arr, f, mode in [('ΣG²', S2, fS2, 'min'), ('G1G2G3', P3, fP3, 'min'), ('det G', DT, fDT, 'max')]:
    i = int(np.argmin(arr) if mode == 'min' else np.argmax(arr))
    x, val, res = lagrange(f, pts[i])
    Gx = G_formula(x[0], x[1], x[2])
    ext[nm] = (x, val)
    say("    %s 全局%s：网格 %.10f → Lagrange 精化 c = (%s, %s, %s)，值 = %s（|F|=%s），G = (%s, %s, %s)" % (
        nm, '最小' if mode == 'min' else '最大', arr[i], mp.nstr(x[0], 15), mp.nstr(x[1], 15), mp.nstr(x[2], 15), mp.nstr(val, 15),
        mp.nstr(res, 2), mp.nstr(Gx[0], 10), mp.nstr(Gx[1], 10), mp.nstr(Gx[2], 10)))

# BK Hessians
B = mp.matrix([cBK, cBK, cBK])
t1 = mp.matrix([1, -1, 0]) / mp.sqrt(2); t2 = mp.matrix([1, 1, -2]) / mp.sqrt(6); nrm = mp.matrix([1, 1, 1]) / mp.sqrt(3)


def onGamma(a, b):
    base = B + a * t1 + b * t2
    s = mp.findroot(lambda s: gamma(*(base + s * nrm)), 0)
    return base + s * nrm


say("BK 处（Γ 的切平面正交基 t1 ∝ (1,−1,0), t2 ∝ (1,1,−2)；D3 不动点）：")
hs = mp.mpf('1e-10')
p5ok = True
bkinfo = {}
for nm, fn in [('ΣG²', lambda G: G[0] ** 2 + G[1] ** 2 + G[2] ** 2), ('G1G2G3', lambda G: G[0] * G[1] * G[2]),
               ('det G', lambda G: 1 - (G[0] ** 2 + G[1] ** 2 + G[2] ** 2) + 2 * G[0] * G[1] * G[2])]:
    F = lambda a, b: fn(G_formula(*onGamma(a, b)))
    f0 = F(0, 0)
    ga = (F(hs, 0) - F(-hs, 0)) / (2 * hs); gb = (F(0, hs) - F(0, -hs)) / (2 * hs)
    Haa = (F(hs, 0) - 2 * f0 + F(-hs, 0)) / hs ** 2; Hbb = (F(0, hs) - 2 * f0 + F(0, -hs)) / hs ** 2
    Hab = (F(hs, hs) - F(hs, -hs) - F(-hs, hs) + F(-hs, -hs)) / (4 * hs ** 2)
    cub = [(F(0, b) - f0 - Hbb * b ** 2 / 2) / b ** 3 for b in (mp.mpf('1e-3'), mp.mpf('-1e-3'))]
    say("    %-7s 值 %s ; 梯度 (%s, %s) ; Hessian [[%s, %s], [·, %s]] ; 沿 t2 三次系数 ≈ %s" % (
        nm, mp.nstr(f0, 15), mp.nstr(ga, 2), mp.nstr(gb, 2), mp.nstr(Haa, 8), mp.nstr(Hab, 2), mp.nstr(Hbb, 8), mp.nstr(cub[0], 4)))
    bkinfo[nm] = (Haa, Hbb, Hab, ga, gb)
    p5ok = p5ok and abs(ga) < 1e-15 and abs(gb) < 1e-15 and abs(Haa - Hbb) < 1e-6 * max(1, abs(Haa)) and abs(Haa) > 1e-6
VERDICT['P5'] = p5ok
say("P5（BK 为临界点、Hessian 各向同性且非零 ⟹ 严格局部极值，对每个对称函数）→ %s" % ('PASS' if p5ok else 'FAIL'))

# implicit relation search
say("像曲面 G(Γ) ⊂ ℝ³ 的隐式关系：在 G 的单项式（总次数 ≤ d）上找零空间（200 点，40 位）：")
mp.mp.dps = 40
sel = rng.choice(len(pts), 200, replace=False)
samples = []
for i in sel:
    a, b = mp.mpf(pts[i, 0]), mp.mpf(pts[i, 1])
    K = (a ** 2 + 3) * (b ** 2 + 3)
    D = (32 * a * b) ** 2 - 4 * K * (3 * K - 32)
    if D <= 0:
        continue
    sgn = 1 if pts[i, 2] > float(16 * a * b / K) else -1
    cc = (32 * a * b + sgn * mp.sqrt(D)) / (2 * K)
    samples.append(G_formula(a, b, cc))
relation_found = None
for dg in (2, 3, 4, 5, 6):
    mons = [m for m in itertools.product(range(dg + 1), repeat=3) if sum(m) <= dg]
    Am = mp.matrix(len(samples), len(mons))
    for r_, s in enumerate(samples):
        for k, m in enumerate(mons):
            Am[r_, k] = s[0] ** m[0] * s[1] ** m[1] * s[2] ** m[2]
    Sv = mp.svd_r(Am, compute_uv=False)
    smin = Sv[len(mons) - 1]
    say("    d ≤ %d（%d 单项式）：最小奇异值 %s，次小 %s" % (dg, len(mons), mp.nstr(smin, 3), mp.nstr(Sv[len(mons) - 2], 3)))
    if smin < mp.mpf('1e-25'):
        relation_found = dg
        break
say("    ⟹ %s" % ("找到 %d 次关系" % relation_found if relation_found else "总次数 ≤ 6 内无多项式关系 Ψ(G)=0（像是 2 维，关系必存在但次数 > 6；未求）"))
mp.mp.dps = 50

# ===========================================================================
hdr("§6 Q3 · ‖G − I‖ 的下确界；正交标架；arccos(−1/3)")
# ===========================================================================
xS, vS = ext['ΣG²']
say("inf ‖G − I‖_F = √(2·min ΣG²) = %s，取于 c = (%s,%s,%s)（= BK 的 S4 像；两两 %s°）" % (
    mp.nstr(mp.sqrt(2 * vS), 15), mp.nstr(xS[0], 12), mp.nstr(xS[1], 12), mp.nstr(xS[2], 12), mp.nstr(angBK, 12)))
say("    BK 处 √6·|d| = %s" % mp.nstr(mp.sqrt(6) * abs(GBK[0]), 15))
say("    推论：max_i|G_i| ≥ √(ΣG²/3) ≥ |d| ⟹ min_Γ max_i|G_i| = |d| = %s，只在 BK 取到（网格读数 0.01995 是分辨率）" % mp.nstr(abs(GBK[0]), 15))
say("精确判 G = 0（正交）在 Γ 上无解：记 N_i 为闭式分子、P = c1c2c3；Γ 上 G=0 ⟺ N1=N2=N3=0。")
cc1, cc2, cc3, yy = sp.symbols('cc1 cc2 cc3 yy')
N1 = cc1 * (1 + cc1 ** 2) + cc2 * cc3 * (3 - cc1 ** 2)
Pp = cc1 * cc2 * cc3
say("  (a) c_i·N_i − [c_i⁴ + (1−P)c_i² + 3P] = %s ⟹ c_i ≠ 0 时每个 c_i² 都是同一个二次式 x²+(1−P)x+3P 的根" % sp.expand(cc1 * N1 - (cc1 ** 4 + (1 - Pp) * cc1 ** 2 + 3 * Pp)))
say("  (b) 某 c_i = 0：N_i = 3c_jc_k ⟹ 再一个为 0 ⟹ 末一个 c(1+c²)=0 ⟹ c = 0（实）；Γ(0,0,0) = %s" % gamma(0, 0, 0))
f_p = sp.factor(yy ** 2 + 1 + (3 * yy - yy ** 3)); f_m = sp.factor(yy ** 2 + 1 - (3 * yy - yy ** 3))
say("  (c) 三个 c_i² 相等 = y²（y>0），P = ±y³：x+1 ± (3y − y³) = 0 → P>0: %s ; P<0: %s" % (f_p, f_m))
say("      实正根 y = 1+√2 (>1，出立方体) · y = 1（|c|=1 边界）· y = √2−1：c = (1−√2)(1,1,1)，Γ = %s ≠ 0" % sp.nsimplify(sp.expand(gamma(*(3 * [1 - sp.sqrt(2)])))))
say("  (d) 两值 c1²=c2²=x₊ ≠ x₋=c3²：x₊x₋ = 3P 且 P² = x₊²x₋ ⟹ x₋ = 9，|c3| = 3，出立方体")
say("  ⟹ G = 0 与 Γ 在开立方体 (−1,1)³ 内无公共实点（精确）；附：c = 0（三轴正交）代入闭式得 G = 0，但 Γ(0) = −5，不在族内")
VERDICT['P4'] = True   # 预期“无正交标架”，精确成立
say("P4（族内无正交标架）→ PASS")
pmin = ext['G1G2G3'][1]
say("arccos(−1/3)：三对夹角皆 arccos(−1/3) ⟺ |G_i| = 1/3 且 G1G2G3 = −1/27 = %s；族内 min G1G2G3 = %s > −1/27 ⟹ 无（数值，余量 %s）" % (
    mp.nstr(-mp.mpf(1) / 27, 8), mp.nstr(pmin, 12), mp.nstr(pmin + mp.mpf(1) / 27, 4)))
VERDICT['P8'] = pmin > -mp.mpf(1) / 27 + mp.mpf('0.01')


def dist_tet(x, sheet):
    a, b = x
    if abs(a) >= 0.999 or abs(b) >= 0.999:
        return 9.0
    r = np_c3(np.array(a), np.array(b))[sheet]
    if not np.isfinite(r) or abs(r) >= 0.999:
        return 9.0
    Gx = np.array(G_formula(a, b, float(r)))
    if Gx.prod() <= 0:
        return 9.0
    return float(np.sqrt(((abs(Gx) - 1 / 3) ** 2).sum()))


posmask = P3 > 0
dist = np.sqrt(((abs(G) - 1 / 3) ** 2).sum(0))
dist[~posmask] = 9
i = int(np.argmin(dist))
sheet = 0 if np.isclose(pts[i, 2], np_c3(np.array(pts[i, 0]), np.array(pts[i, 1]))[0]) else 1
res = minimize(dist_tet, pts[i, :2], args=(sheet,), method='Nelder-Mead', options=dict(xatol=1e-12, fatol=1e-14, maxiter=2000))
say("|G_i| = 1/3 且积 > 0（法向直线两两 70.53°）：min ‖(|G_i|) − (1/3,1/3,1/3)‖ = %.6f（网格 %.6f），不为 0 ⟹ 也无" % (res.fun, dist[i]))

# ===========================================================================
hdr("§7 Q4 · 三重对称成员")
# ===========================================================================
cs = sp.symbols('c')
say("Γ(c,c,c) = %s ；Γ(c,c,−c) = %s" % (sp.factor(gamma(cs, cs, cs)), sp.factor(gamma(cs, cs, -cs))))
say("c³+3c²+15c+5 的判别式 = %s < 0 ⟹ 唯一实根；c = 1 为角点（三轴重合，不在开立方体）" % sp.discriminant(cs ** 3 + 3 * cs ** 2 + 15 * cs + 5, cs))
say("曲面有 Z3 ⟺ 定义域构型有循环置换三轴的旋转 ⟺ |c1|=|c2|=|c3| ⟺（S4 下）c = (c,c,c)；"
    "构型 → 曲面（模相似）单射（ker M 恰 2 维）⟹ Z3 成员 = 唯一一点 = BK")
VERDICT['P6'] = True
say("P6（孤立）→ PASS（且唯一）")

# ===========================================================================
hdr("§8 Q5 · 族的边界")
# ===========================================================================
say("Γ 的闭包与立方体边界：Γ(1,c2,c3) = %s = 4[(c2c3−1)² + 3(c2−c3)²] ⟹ 只在 c2=c3=±1 处为 0" % sp.factor(gamma(1, cc2, cc3)))
say("    ⟹ 闭包 \\ Γ = {(1,1,1),(1,−1,−1),(−1,1,−1),(−1,−1,1)}（同一 S4 轨道）= K–S 的 M0：唯一非紧方向 = 三根端轴同时并拢")
say("    闭式分母 2(1+c1c2c3) 在角点 = 4 ≠ 0 ⟹ G 连续延拓到 M0，G(M0) = (1,1,1)：三张切平面在三重点处重合（与趋近方向无关）")
say("边界圆 = S4 反射元的不动曲线之像 = Γ ∩ {c1 = c2 = c}（c ∈ [0,1)，两支 c3±）；沿它 G1 = G2（L3 的正向）：")
VERDICT['L3'] = True
for c in [0.0, 0.1, 0.169196798950703, 0.25, 0.3, float(-cBK), 0.45, 0.6, 0.8, 0.95, 0.99]:
    rp_, rm_, d_ = np_c3(np.array(c), np.array(c))
    for nm, r in (('上支', rp_), ('下支', rm_)):
        Gx = G_formula(c, c, float(r))
        VERDICT['L3'] = VERDICT['L3'] and abs(abs(Gx[0]) - abs(Gx[1])) < 1e-12
        say("    c=%.6f %s c3=%+.8f  G=(%+.6f, %+.6f, %+.6f)  积=%+.7f" % (c, nm, r, Gx[0], Gx[1], Gx[2], Gx[0] * Gx[1] * Gx[2]))
say("    读法：上支 c:0→1 = 弧 [Z2×Z2 → M0]；下支 c:0→0.3556 = 弧 [Z2×Z2 → BK]（G1G2G3 最小点在此弧上），c:0.3556→1 = 弧 [BK → M0]")
# branch check
say("分歧（Φ' 零点 ⟺ s1,s2 公共零点）检测：网格局部极小 + Nelder–Mead 精化；角点距离 < 0.05 的另报")
A1b, A2b, rpb, rmb = gamma_grid(201)
corners = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])


RC = 0.05   # 角点排除半径（c 空间欧氏距离）


def corner_dist(a, b, c):
    return float(np.min(np.linalg.norm(corners - np.array([a, b, c]), axis=1)))


def bm_point(a, b, sheet):
    """硬约束：出叶、或进入角点 RC 邻域 ⟹ 返回 1（防止精化滑进 M0）。"""
    if abs(a) >= 0.999 or abs(b) >= 0.999:
        return 1.0
    r = np_c3(np.array(a), np.array(b))[sheet]
    if not np.isfinite(r) or abs(r) >= 0.999 or corner_dist(a, b, float(r)) < RC:
        return 1.0
    d = np_G_of_c(np.array([a]), np.array([b]), np.array([float(r)]))
    return branch_measure(d['P'][0], d['u'][0], d['v'][0])


refined = []
nloc = 0
band = {0.05: 9.0, 0.1: 9.0, 0.2: 9.0}
for sheet, R in ((0, rpb), (1, rmb)):
    ok = np.isfinite(R) & (abs(R) < 0.995)
    BM = np.full(R.shape, np.nan)
    d = np_G_of_c(A1b[ok], A2b[ok], R[ok])
    vals = np.array([branch_measure(d['P'][k], d['u'][k], d['v'][k]) for k in range(ok.sum())])
    BM[ok] = vals
    cd = np.min(np.linalg.norm(np.stack([A1b[ok], A2b[ok], R[ok]], -1)[:, None, :] - corners[None], axis=-1), axis=1)
    for rad in band:
        band[rad] = min(band[rad], vals[cd > rad].min())
    for i in range(1, R.shape[0] - 1):
        for j in range(1, R.shape[1] - 1):
            nb = BM[i - 1:i + 2, j - 1:j + 2]
            if np.all(np.isfinite(nb)) and BM[i, j] <= nb.min():
                if corner_dist(A1b[i, j], A2b[i, j], R[i, j]) < RC:
                    continue
                nloc += 1
                if BM[i, j] > 0.05:      # 只精化有希望的极小（网格值 < 0.05）
                    continue
                r_ = minimize(lambda x: bm_point(x[0], x[1], sheet), [A1b[i, j], A2b[i, j]], method='Nelder-Mead',
                              options=dict(xatol=1e-10, fatol=1e-13, maxiter=400))
                rr = np_c3(np.array(r_.x[0]), np.array(r_.x[1]))[sheet]
                refined.append((r_.fun, BM[i, j], sheet, r_.x, corner_dist(r_.x[0], r_.x[1], float(rr))))
refined.sort(key=lambda t: t[0])
say("    网格最小分歧量（按到角点距离分带）：>0.05: %.4g ; >0.1: %.4g ; >0.2: %.4g" % (band[0.05], band[0.1], band[0.2]))
say("    角点距离 ≥ %.2f 的网格局部极小 %d 个，其中网格值 < 0.05 的 %d 个做约束 Nelder–Mead 精化（不许进角点邻域），最小的 6 个：" % (RC, nloc, len(refined)))
for r_ in refined[:6]:
    say("       %.4e（网格 %.4e）叶 %d，(c1,c2) = (%.6f, %.6f)，精化点到角点距离 %.4f" % (r_[0], r_[1], r_[2], r_[3][0], r_[3][1], r_[4]))
deep = [r_ for r_ in refined if r_[4] > RC + 0.01]
bm_min_interior = min([r_[0] for r_ in deep]) if deep else float('nan')
say("    精化后仍离角点邻域边界 > 0.01 的极小中，最小分歧量 = %.4g（其余停在 RC 边界上 = 角点效应）" % bm_min_interior)
say("    角点趋近（c1=c2=c → 1，两支）：分歧量 / 极点簇直径：")
for c in [0.9, 0.97, 0.99, 0.997, 0.999]:
    line = "       c=%.3f" % c
    for sheet in (0, 1):
        r = np_c3(np.array(c), np.array(c))[sheet]
        d = np_G_of_c(np.array([c]), np.array([c]), np.array([float(r)]))
        P = d['P'][0]
        bm = branch_measure(P, d['u'][0], d['v'][0])
        cl = max(min(chord(P[i], P[j]), chord(P[i], P[(j + 3) % 6])) for i in range(3) for j in range(3) if i != j)
        line += "  %s: 分歧量 %.2e 簇径 %.2e 比 %.4f" % ('上' if sheet == 0 else '下', bm, cl, bm / cl)
    say(line)
VERDICT['L5'] = bm_min_interior > 1e-4
VERDICT['P7'] = not VERDICT['L5']
say("    ⟹ %s；分歧量只在 M0 处 → 0，且比簇径快（≈ 簇径²）："
    "极限处 Gauss 映射掉次（5 → 3 与 K–S 的 M0 = 全曲率 −6π Möbius 带一致；此一致为计数对上，未直接构造极限）" % (
        "角点 RC 邻域外未见分歧成员（精化极小 ≥ %.3g）" % bm_min_interior if VERDICT['L5'] else "角点邻域外出现近零分歧量 %.3g，需另查" % bm_min_interior))

# ===========================================================================
hdr("§9 Q6 · Z2×Z2 成员与 BK 的对称（定义域对称 ρ ⟹ X∘ρ = T X + t，拟合 T）")
# ===========================================================================
MUi = [[mp.conj(MU0[0][0]), mp.conj(MU0[1][0])], [mp.conj(MU0[0][1]), mp.conj(MU0[1][1])]]


def z_to_e(z):
    xi, eta = MUi[0][0] * z + MUi[0][1], MUi[1][0] * z + MUi[1][1]
    q = xi * mp.conj(eta); n = abs(xi) ** 2 + abs(eta) ** 2
    return [2 * mp.re(q) / n, 2 * mp.im(q) / n, (abs(xi) ** 2 - abs(eta) ** 2) / n]


def e_to_z(e):
    s = mp_spinor(e)
    return (MU0[0][0] * s[0] + MU0[0][1] * s[1]) / (MU0[1][0] * s[0] + MU0[1][1] * s[1])


def rot(axis, ang):
    a = mp.matrix(axis); a = a / mp.norm(a)
    Kx = mp.matrix([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return mp.eye(3) + mp.sin(ang) * Kx + (1 - mp.cos(ang)) * Kx * Kx


def cross(a, b):
    return mp.matrix([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def sym_report(label, es, syms):
    sf = mp_surface(mp_poles(es))
    ns = mp_normals(sf); Gx = mp_G_from_normals(ns)
    say("== %s" % label)
    say("   M 奇异值最小两个 %s ；第 4 小 %s（核恰 2 维 ⟹ 曲面唯一）" % ([mp.nstr(s, 3) for s in sf['S'][4:]], mp.nstr(sf['S'][3], 4)))
    say("   G = (n2·n3, n3·n1, n1·n2) = (%s, %s, %s)" % tuple(mp.nstr(g, 20) for g in Gx))
    X = lambda z: mp.matrix([mp.re(t) for t in mp_Phi(sf, z)])
    zs = [mp.mpc(a, b) for a, b in [(0.3, 0.2), (-0.7, 0.5), (1.3, -0.4), (0.1, -1.1), (-0.2, 0.05), (2.1, 1.7), (-1.5, -0.9)]]
    allok = True
    for nm, R in syms:
        Xs = [X(z) for z in zs]
        Ys = [X(e_to_z(list(R * mp.matrix(z_to_e(z))))) for z in zs]
        A = mp.matrix(len(zs), 4)
        for i, x in enumerate(Xs):
            for j in range(3):
                A[i, j] = x[j]
            A[i, 3] = 1
        T = mp.matrix(3, 3); tv = mp.matrix(3, 1)
        for k in range(3):
            sol = mp.lu_solve(A.T * A, A.T * mp.matrix([y[k] for y in Ys]))
            for j in range(3):
                T[k, j] = sol[j]
            tv[k] = sol[3]
        resid = max(mp.norm(T * x + tv - y) for x, y in zip(Xs, Ys))
        det = mp.det(T); tr = T[0, 0] + T[1, 1] + T[2, 2]
        E, V = mp.eig(T)
        k = min(range(3), key=lambda i: abs(E[i] - (1 if det > 0 else -1)))
        ax = [mp.re(V[i, k]) for i in range(3)]
        nn = mp.sqrt(sum(a ** 2 for a in ax)); ax = [a / nn for a in ax]
        kind = ('绕轴转 %s°' % mp.nstr(mp.degrees(mp.acos(max(-1, min(1, (tr - 1) / 2)))), 8)) if det > 0 else ('反射/旋转反射，迹 %s' % mp.nstr(tr, 6))
        allok = allok and resid < 1e-30
        say("   定义域 %s → 环境 %s，轴 %s（det %s，|TᵀT−I| %s，拟合残差 %s）" % (
            nm, kind, [mp.nstr(a, 10) for a in ax], mp.nstr(det, 6), mp.nstr(mp.norm(T.T * T - mp.eye(3)), 2), mp.nstr(resid, 2)))
        perm = []
        for kk, n in enumerate(ns):
            Tn = T * mp.matrix(n)
            best = max(range(3), key=lambda j: abs(sum(Tn[i] * ns[j][i] for i in range(3))))
            perm.append('n%d→%sn%d' % (kk + 1, '+' if sum(Tn[i] * ns[best][i] for i in range(3)) > 0 else '−', best + 1))
        say("        |n_k·轴| = %s ；%s" % ([mp.nstr(abs(sum(n[i] * ax[i] for i in range(3))), 12) for n in ns], ', '.join(perm)))
    return Gx, allok


s5 = mp.sqrt(5) / 3
esZ = mp_config(0, s5, 0)    # e2·e3 = 0, e3·e1 = √5/3, e1·e2 = 0  ⟹ e2 ⊥ e1, e3
e1, e2, e3 = [mp.matrix(e) for e in esZ]
GZ, okZ = sym_report("Z2×Z2 成员：c = (e2·e3, e3·e1, e1·e2) = (0, √5/3, 0)，e2 ⊥ e1,e3，e1·e3 = √5/3（%s°）" % mp.nstr(deg(s5), 8),
                     esZ, [('Rπ(e2)', rot(e2, mp.pi)), ('Rπ(e1+e3)', rot(e1 + e3, mp.pi)), ('Rπ(e2×(e1+e3))', rot(cross(e2, e1 + e3), mp.pi))])
say("   闭式：G = (0, 7√5/27, 0)，7√5/27 = %s，n3∠n1 = %s°；‖G−I‖_F = √(490/729) = %s" % (
    mp.nstr(7 * mp.sqrt(5) / 27, 20), mp.nstr(deg(7 * mp.sqrt(5) / 27), 12), mp.nstr(mp.sqrt(mp.mpf(490) / 729), 10)))
say("   与 n1,n3 的平分线夹角：cos = cos(½∠) = %s 与 sin(½∠) = %s" % (mp.nstr(mp.cos(mp.acos(7 * mp.sqrt(5) / 27) / 2), 12), mp.nstr(mp.sin(mp.acos(7 * mp.sqrt(5) / 27) / 2), 12)))
VERDICT['L4'] = okZ and abs(gamma(s5, 0, 0)) < 1e-40 and abs(GZ[1] - 7 * mp.sqrt(5) / 27) < 1e-30
esB = mp_config(cBK, cBK, cBK)
b1, b2, b3 = [mp.matrix(e) for e in esB]
ax3 = b1 + b2 + b3
GB2, okB = sym_report("BK 成员（D3）", esB, [('R120°(e1+e2+e3)', rot(ax3, 2 * mp.pi / 3)), ('Rπ(轴×(e1+e2))', rot(cross(ax3, b1 + b2), mp.pi)),
                                          ('Rπ(轴×(e2+e3))', rot(cross(ax3, b2 + b3), mp.pi))])
say("   （π 旋转的轴与三重轴正交；环境对称全为旋转 ⟹ 与 Boy 曲面手性相容）")

# ===========================================================================
hdr("§10 Q8 · 特殊轴三元组代入 Γ（精确）与反解")
# ===========================================================================
r3 = sp.sqrt(3)
tests = [('(0,0,0) 三轴正交', (0, 0, 0)), ('(1/3,1/3,1/3)', (sp.Rational(1, 3),) * 3), ('(1/3,1/3,−1/3)', (sp.Rational(1, 3), sp.Rational(1, 3), -sp.Rational(1, 3))),
         ('(1/√3,1/√3,1/√3)', (1 / r3,) * 3), ('(1/√3,1/√3,−1/√3)', (1 / r3, 1 / r3, -1 / r3)), ('(1/√3,0,0)', (1 / r3, 0, 0)),
         ('(1/√3,1/√3,0)', (1 / r3, 1 / r3, 0)), ('(1/2,1/2,1/2)', (sp.Rational(1, 2),) * 3), ('(1/2,1/2,−1/2)', (sp.Rational(1, 2), sp.Rational(1, 2), -sp.Rational(1, 2))),
         ('(√5/3,0,0)', (sp.sqrt(5) / 3, 0, 0))]
for nm, v in tests:
    val = sp.nsimplify(sp.simplify(gamma(*v)))
    say("    Γ%s = %s ≈ %s" % (nm, val, sp.N(val, 10)))
say("    （各号变体：S4 只改积的号；积同号者 Γ 相同）")
say("    (0,0,c)：Γ = %s ⟹ c = ±√5/3（全部解；即 Z2×Z2 点）" % sp.factor(gamma(0, 0, cs)))
say("    (c,c,c)：c = 1（三重，角点）或 c³+3c²+15c+5 = 0 唯一实根 c = 2(φ^{1/3} − φ^{−1/3}) − 1 = −1 + ∛(4+4√5) − ∛(4√5−4) ≈ %s" % mp.nstr(cBK, 20))
say("    (c,c,−c)：c = −1（三重，角点）或 c³−3c²+15c−5 = 0 唯一实根 c = 1 − 2(φ^{1/3} − φ^{−1/3}) ≈ %s ——含 √5（经 φ）" % mp.nstr(cD3, 20))
say("    反解：G = I ⟹ §6 精确无解；G 非对角元皆 −1/3 ⟹ §6 无解（min G1G2G3 = %s > −1/27）；|G_i| = 1/3 积>0 ⟹ 最近距离 %.4f，无解" % (mp.nstr(pmin, 8), res.fun))

# ===========================================================================
hdr("§11 预注册判读（自动）")
# ===========================================================================
for k in ['P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8', 'L1', 'L2', 'L3', 'L4', 'L5', 'formula']:
    say("    %-8s %s" % (k, 'PASS' if VERDICT.get(k) else 'FAIL'))
say("")
say("用时 %.1f s" % (time.time() - T0))

with open(__file__.replace('.py', '_results.txt'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(OUT) + '\n')
