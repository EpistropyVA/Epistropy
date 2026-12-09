# -*- coding: utf-8 -*-
"""
does_the_bounce_fiber_split_one_plus_one_across_the_two_blocks.py

反弹纤维（im P_a，秩 2）是不是「1 + 1 分住 A 的两个中心块」？
推导三步：
  (S1) Gamma B_a Gamma = B_a 且 Gamma E_1 Gamma = E_2
  (S2) ==> rank(E_1 P_a) = rank(E_2 P_a) = 1
  (S3) P_a w P_a = sum_k (E_k P_a) w (E_k P_a)，每项是秩 1 投影夹出的标量倍

------------------------------------------------------------------------------
预注册预言（先写后跑，FAIL 照报，不改预言）
------------------------------------------------------------------------------
P1：rank(E_1 P_a) = rank(E_2 P_a) = 1，对三轴 a 与 P、P' 两族（12 格）。
P2：对七字母全部长 <=5 的词 w（19607 个），压缩 C_a(w) := P_a w P_a 落在
    span{P_a, Z P_a}（2 维）里。逐轴报：落在外面的词数。
P3：k(w)（w 中轴字母个数）偶 ==> C_a(w) = c * P_a；k 奇 ==> C_a(w) = alpha * Z P_a。
    逐轴报违例数，并各给 3 个 (w, c 或 alpha) 样例。
P4：P_a T_0 P_a = 2 P_a。
P5（对照，预期「对称性」在此 FAIL）：取 Q = 到 E_1·im(P_x) + E_1·im(P_y) 的正交投影
    （两维都在同一块里），数长 <=4 的词里 Q w Q 非对称的个数。预期 > 0。
    若 = 0，说明 P2 的对称性不是由「1+1 分住两块」造成的，照报。
P6（值域开放，不预设）：对全部 36 个有序对 (a,b)，T_a T_b T_a 与 T_a 的关系：
    等于 c*T_a（报 c）、为零、还是不成比例。列 6x6 表。
P7：A_0（只用六个轴字母生成，dim 73）按 Gamma 的偶/奇部维数；
    并报 F_l(A_0)（长 <=l 的词张成）在 l=0..4 的维数。

构造取自同目录现成脚本（不自行重建标号）：
  T_a, T_0 : ref.build_T_matrices()（经 bcc_diagonal_channel_composition）
  Z, E_1,E_2 : identify_z_the_central_involution.py 的 make_Z（GF(p) 构造 + 有理重构，
               随后在 Q 上精确复核 Z^2=I 与和七生成元对易）
  Gamma : is_parity_the_S0_that_swaps_the_two_blocks.py（面指标 0..9 为 +1，10..19 为 -1）
  B_x = T_x T_X，P_x = B_x/9；P'_x = T_X T_x / 9（= T_x^T T_x/9）
哨兵（先于一切）：T_a^2=0 · T_a T_a^T T_a = 9 T_a · Z^2=I 且与七生成元对易。

辖域 / 等级：
  * 词上的算术全是整数 / Fraction 精确。
  * Z 的构造经 GF(p)（p=1000003）取得，再有理重构并在 Q 上精确复核两条性质；
    「Z 属于 A」「dim A = 200」是 GF(p) 级读数（构造所限），不是 Q 上精确证明。
  * P2/P3 用「纤维 2x2 表示」：P w P = V G^{-1}(V^T w V) G^{-1} V^T 是单射表示
    （V = im B_a 的整数基，G = V^T V），故在 2x2 上判等价于在 20x20 上判；
    另在长 <=3 的词上用 20x20 直接复核一次。
  * Z 的符号（E_1 与 E_2 谁是谁）是任意的；alpha 的符号随之而定，不具内禀意义。
"""

import importlib.util
import io
import sys
from fractions import Fraction
from itertools import product

import numpy as np
from sympy import Matrix
from sympy.polys.domains import ZZ
from sympy.polys.galoistools import gf_factor

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE_DIR = ("D:/AI thoery/.agent/scripts/"
            "有趣的拓扑和几何的互洽/角亏格与边界微扰")
PREV_PATH = BASE_DIR + "/bcc_diagonal_channel_composition.py"
OUT_PATH = BASE_DIR + "/does_the_bounce_fiber_split_one_plus_one_across_the_two_blocks_results.txt"

_LOG = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


def flush_out():
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(_LOG) + "\n")


_spec = importlib.util.spec_from_file_location("bcc_diagonal_channel_composition", PREV_PATH)
prevmod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prevmod)
ref = prevmod.ref
_Td = ref.build_T_matrices()
_tei = prevmod.to_exact_int
T = {
    'x': _tei(_Td[(1, 0, 0)]), 'X': _tei(_Td[(-1, 0, 0)]),
    'y': _tei(_Td[(0, 1, 0)]), 'Y': _tei(_Td[(0, -1, 0)]),
    'z': _tei(_Td[(0, 0, 1)]), 'Z': _tei(_Td[(0, 0, -1)]),
    '0': _tei(_Td[(0, 0, 0)]),
}
T = {k: np.asarray(v, dtype=np.int64) for k, v in T.items()}
SIX = ['x', 'X', 'y', 'Y', 'z', 'Z']
SEVEN = SIX + ['0']
N = 20
P0 = 1000003
NEG = dict(zip('xyzXYZ', 'XYZxyz'))
AXES = ['x', 'y', 'z']


# ---------------------------------------------------------------------------
# Z 的构造（照抄 identify_z_the_central_involution.py 的 make_Z）
# ---------------------------------------------------------------------------
class Span:
    def __init__(self, p):
        self.p, self.rows, self.piv = p, [], []

    def reduce(self, v):
        v = v % self.p
        for r, c in zip(self.rows, self.piv):
            if v[c]:
                v = (v - v[c] * r) % self.p
        return v

    def add(self, M):
        v = self.reduce(np.asarray(M, dtype=object).reshape(-1) % self.p)
        nz = np.nonzero(v)[0]
        if len(nz) == 0:
            return False
        c = int(nz[0])
        v = (v * pow(int(v[c]), self.p - 2, self.p)) % self.p
        for i in range(len(self.rows)):
            if self.rows[i][c]:
                self.rows[i] = (self.rows[i] - self.rows[i][c] * v) % self.p
        self.rows.append(v)
        self.piv.append(c)
        return True


def make_Z(p):
    Tobj = {k: v.astype(object) for k, v in T.items()}

    def mm(A, B):
        return (np.asarray(A, dtype=object) @ np.asarray(B, dtype=object)) % p

    def nullspace(A):
        A = np.asarray(A, dtype=object) % p
        m, n = A.shape
        piv, r = [], 0
        for c in range(n):
            pr = next((i for i in range(r, m) if A[i, c] % p), None)
            if pr is None:
                continue
            A[[r, pr]] = A[[pr, r]]
            A[r] = (A[r] * pow(int(A[r, c]), p - 2, p)) % p
            for i in range(m):
                if i != r and A[i, c] % p:
                    A[i] = (A[i] - A[i, c] * A[r]) % p
            piv.append(c)
            r += 1
            if r == m:
                break
        out = []
        for fc in [c for c in range(n) if c not in piv]:
            v = [0] * n
            v[fc] = 1
            for ri, pc in enumerate(piv):
                v[pc] = int((-A[ri, fc]) % p)
            out.append(v)
        return out

    I = np.eye(N, dtype=object)
    s, basis, frontier = Span(p), [I % p], [I % p]
    s.add(I)
    for _ in range(12):
        new = []
        for B in frontier:
            for g in SEVEN:
                M = mm(B, Tobj[g] % p)
                if s.add(M):
                    basis.append(M)
                    new.append(M)
        if not new:
            break
        frontier = new
    blocks = []
    for g in SEVEN:
        G = Tobj[g] % p
        blocks.append(np.array([(mm(B, G) - mm(G, B)).reshape(-1) % p for B in basis],
                               dtype=object).T)
    zmats = []
    for col in nullspace(np.vstack(blocks)):
        M = np.zeros((N, N), dtype=object)
        for ci, B in zip(col, basis):
            if ci:
                M = (M + int(ci) * B) % p
        zmats.append(M % p)
    rng = np.random.default_rng(11)
    Zc = np.zeros((N, N), dtype=object)
    for c, M in zip([int(v) for v in rng.integers(1, p, size=len(zmats))], zmats):
        Zc = (Zc + c * M) % p
    pows, sp2, coef = [I % p], Span(p), None
    sp2.add(I)
    for d in range(1, 5):
        nxt = mm(pows[-1], Zc)
        if not sp2.add(nxt):
            rows = np.array([np.asarray(Q, dtype=object).reshape(-1) % p for Q in pows],
                            dtype=object).T
            aug = np.hstack([rows, np.asarray(nxt, dtype=object).reshape(-1, 1) % p])
            for v in nullspace(aug):
                if v[-1] % p:
                    sc = pow(int((-v[-1]) % p), p - 2, p)
                    coef = [int((ci * sc) % p) for ci in v[:-1]]
                    break
            break
        pows.append(nxt)
    d = len(coef)
    _lc, facs = gf_factor([1] + [int((-coef[d - 1 - i]) % p) for i in range(d)], p, ZZ)
    roots = [int((-f[-1]) % p) for f, m in facs for _ in range(m)]
    E = []
    for i, li in enumerate(roots):
        M = I % p
        for j, lj in enumerate(roots):
            if i == j:
                continue
            M = mm(M, (Zc - lj * I) % p)
            M = (M * pow(int((li - lj) % p), p - 2, p)) % p
        E.append(M % p)
    return (E[0] - E[1]) % p, len(basis), len(roots)


def ratrec(v, p, bound=707):
    r0, r1 = p, int(v) % p
    s0, s1 = 0, 1
    while r1 > bound:
        q = r0 // r1
        r0, r1 = r1, r0 - q * r1
        s0, s1 = s1, s0 - q * s1
    if abs(s1) > bound or s1 == 0:
        return None
    return Fraction(r1 if s1 > 0 else -r1, abs(s1))


def imul(A, B):
    """精确整数矩阵乘（python int，object）。"""
    return np.asarray(A, dtype=object) @ np.asarray(B, dtype=object)


# ---------------------------------------------------------------------------
log("=" * 78)
log("does_the_bounce_fiber_split_one_plus_one_across_the_two_blocks")
log("=" * 78)

# --- 构造 Z ---
Zmod, dimA, nroots = make_Z(P0)
log(f"[构造] GF({P0}): dim A = {dimA} (预期 200) · 中心一般元的特征根数 = {nroots} (预期 2)")
bad = 0
Zq = np.zeros((N, N), dtype=object)
for i in range(N):
    for j in range(N):
        f = ratrec(int(Zmod[i, j]), P0)
        if f is None:
            bad += 1
            f = Fraction(0)
        Zq[i, j] = f
Z2 = np.zeros((N, N), dtype=object)       # 2Z（整数）
for i in range(N):
    for j in range(N):
        v = Zq[i, j] * 2
        if v.denominator != 1:
            bad += 1
        Z2[i, j] = int(v)
Zi = Z2                                    # 别名：整数矩阵 2Z
Iobj = np.eye(N, dtype=object)

# Gamma
GAM = np.zeros((N, N), dtype=object)
for i in range(N):
    GAM[i, i] = 1 if i < 10 else -1

# --- 哨兵 ---
log("\n哨兵")
Tobj = {k: v.astype(object) for k, v in T.items()}
s_nil = all(not imul(Tobj[a], Tobj[a]).any() for a in SIX)
log(f"  H1 T_a^2 = 0 (六轴字母): {s_nil}")
s_tr = all(np.array_equal(Tobj[NEG[a]], Tobj[a].T) for a in SIX)
log(f"  H1' T_{{-a}} = T_a^T (六轴字母): {s_tr}")
s_9 = all(np.array_equal(imul(imul(Tobj[a], Tobj[a].T), Tobj[a]), 9 * Tobj[a]) for a in SIX)
log(f"  H2 T_a T_a^T T_a = 9 T_a (六轴字母): {s_9}")
Z2sq = imul(Z2, Z2)
s_inv = np.array_equal(Z2sq, 4 * Iobj)
s_com = all(np.array_equal(imul(Z2, Tobj[g]), imul(Tobj[g], Z2)) for g in SEVEN)
log(f"  H3 Z^2 = I (Q 精确, 用 (2Z)^2=4I): {s_inv} · Z 与七生成元对易 (Q 精确): {s_com} · 有理重构失败/非半整数条目 = {bad}")
s_nonscalar = not (np.array_equal(Z2, 2 * Iobj) or np.array_equal(Z2, -2 * Iobj))
log(f"  H3' Z 非标量: {s_nonscalar} · Z 对称: {np.array_equal(Z2, Z2.T)} · tr Z = {Fraction(int(sum(Z2[i, i] for i in range(N))), 2)}")
s_gam = all(np.array_equal(imul(imul(GAM, Tobj[a]), GAM), -Tobj[a]) for a in SIX) and \
    np.array_equal(imul(imul(GAM, Tobj['0']), GAM), Tobj['0'])
log(f"  H4 Gamma T_a Gamma = -T_a (六), Gamma T_0 Gamma = T_0: {s_gam}")
s_gz = np.array_equal(imul(imul(GAM, Z2), GAM), -Z2)
log(f"  H5 Gamma Z Gamma = -Z: {s_gz}")
sent_ok = (s_nil and s_tr and s_9 and s_inv and s_com and s_nonscalar and s_gam and s_gz
           and bad == 0 and dimA == 200)
log(f"  哨兵总判: {'PASS' if sent_ok else 'FAIL -- 拿错对象，停'}")
if not sent_ok:
    flush_out()
    sys.exit(1)

# 整数 E_1' = 2I + 2Z = 4E_1 ... 用 (2I + Z2) = 4 E_1 ; (2I - Z2) = 4 E_2
E1i = 2 * Iobj + Z2
E2i = 2 * Iobj - Z2

B = {a: imul(Tobj[a], Tobj[NEG[a]]) for a in AXES}          # B_a = T_a T_{-a}
Bp = {a: imul(Tobj[NEG[a]], Tobj[a]) for a in AXES}         # B'_a = T_{-a} T_a
for a in AXES:
    assert np.array_equal(imul(B[a], B[a]), 9 * B[a]) and np.array_equal(imul(Bp[a], Bp[a]), 9 * Bp[a])


def rank_exact(M):
    return Matrix(20, 20, lambda r, c: int(M[r, c])).rank()


def trace_exact(M):
    return int(sum(M[i, i] for i in range(N)))


# ===========================================================================
# P1
# ===========================================================================
log("\n" + "=" * 78)
log("[P1] rank(E_k P) = 1 ?   (E_k P 是投影: 秩 = 迹; E_k = (2I ± 2Z)/4 ... 用整数 4E_k)")
p1_cells = {}
step1_report = []
for fam, BB in (("P", B), ("P'", Bp)):
    for a in AXES:
        r1 = rank_exact(imul(E1i, BB[a]))
        r2 = rank_exact(imul(E2i, BB[a]))
        t1 = Fraction(trace_exact(imul(E1i, BB[a])), 4 * 9)
        t2 = Fraction(trace_exact(imul(E2i, BB[a])), 4 * 9)
        rP = rank_exact(BB[a])
        gB = np.array_equal(imul(imul(GAM, BB[a]), GAM), BB[a])
        gE = np.array_equal(imul(imul(GAM, E1i), GAM), E2i)
        p1_cells[(fam, a)] = (r1, r2, rP)
        step1_report.append((fam, a, gB, gE))
        log(f"  {fam}_{a}: rank(P)={rP} · rank(E1 P)={r1} (tr={t1}) · rank(E2 P)={r2} (tr={t2})"
            f" · [S1] Gamma B Gamma = B: {gB} · Gamma E1 Gamma = E2: {gE}"
            f" -> {'PASS' if (r1 == 1 and r2 == 1) else 'FAIL'}")
p1_pass = 2 * sum(1 for v in p1_cells.values() if v[0] == 1 and v[1] == 1)   # 12 格 = 6 (族,轴) x {E1,E2}
p1_fail_cells = [(k, v) for k, v in p1_cells.items() if not (v[0] == 1 and v[1] == 1)]
log(f"  P1 合计: {p1_pass}/12 格 PASS (6 个 (族,轴) × {{E1,E2}})")

# ===========================================================================
# 词的枚举（整数 int64，带 k 与字符串）
# ===========================================================================
MAXLEN = 5
words = []      # (str, k, matrix int64)


def gen(prefix_str, prefix_M, k, depth):
    for l in SEVEN:
        M = prefix_M @ T[l]
        s = prefix_str + l
        kk = k + (0 if l == '0' else 1)
        words.append((s, kk, M))
        if depth + 1 < MAXLEN:
            gen(s, M, kk, depth + 1)


gen("", np.eye(N, dtype=np.int64), 0, 0)
nwords = len(words)
mx = max(int(np.abs(w[2]).max()) for w in words)
log(f"\n[词] 长 1..{MAXLEN} 的七字母词数 = {nwords} (预期 19607) · 条目最大绝对值 = {mx} (int64 安全: {mx < 10**15})")
assert nwords == 19607 and mx < 10**15

# 纤维基：整数基 V_a（im B_a 的两列，Gram 行列式 >0），G = V^T V
fib = {}
for a in AXES:
    cols = []
    for j in range(N):
        c = [int(v) for v in B[a][:, j]]
        cand = cols + [c]
        G = [[sum(p * q for p, q in zip(u, w)) for w in cand] for u in cand]
        det = G[0][0] if len(cand) == 1 else G[0][0] * G[1][1] - G[0][1] * G[1][0]
        if det > 0:
            cols.append(c)
        if len(cols) == 2:
            break
    V = np.array(cols, dtype=np.int64).T   # 20x2
    Vo = V.astype(object)
    Gm = Vo.T @ Vo
    Hm = Vo.T @ Z2 @ Vo        # V^T (2Z) V
    # P_a = V G^{-1} V^T 须等于 B/9：验证 9 V G^{-1} V^T = B <=> 9 V adj(G) V^T = det * B
    det = Gm[0, 0] * Gm[1, 1] - Gm[0, 1] * Gm[1, 0]
    adj = np.array([[Gm[1, 1], -Gm[0, 1]], [-Gm[1, 0], Gm[0, 0]]], dtype=object)
    okP = np.array_equal(9 * (Vo @ adj @ Vo.T), det * B[a])
    fib[a] = (V, Vo, Gm, Hm, okP)
    log(f"  纤维 {a}: P_a = V G^-1 V^T 复核: {okP} · Gram={Gm.tolist()} · V^T(2Z)V={Hm.tolist()}")
    assert okP


def solve_span(N2, Gm, Hm):
    """N2 = c*G + a*H (2x2 整数矩阵)。返回 (c, a) Fraction，或 None（不在张成里）。
    先在 4 个方程里取 G,H 的 2x2 非零子式解，再验证全部四个方程。"""
    g = [Gm[0, 0], Gm[0, 1], Gm[1, 0], Gm[1, 1]]
    h = [Hm[0, 0], Hm[0, 1], Hm[1, 0], Hm[1, 1]]
    n = [N2[0, 0], N2[0, 1], N2[1, 0], N2[1, 1]]
    for i in range(4):
        for j in range(i + 1, 4):
            D = g[i] * h[j] - g[j] * h[i]
            if D != 0:
                c = Fraction(n[i] * h[j] - n[j] * h[i], D)
                al = Fraction(g[i] * n[j] - g[j] * n[i], D)
                if all(c * g[t] + al * h[t] == n[t] for t in range(4)):
                    return (c, al)
                return None
    raise RuntimeError("G 与 H 线性相关")


# 先确认 G,H 线性无关（P_a 与 Z P_a 无关）
for a in AXES:
    _, _, Gm, Hm, _ = fib[a]
    solve_span(Gm, Gm, Hm)   # 不抛即无关

# ===========================================================================
# P2, P3, P4
# ===========================================================================
log("\n" + "=" * 78)
log("[P2/P3] C_a(w) = P_a w P_a 在 span{P_a, Z P_a} 里？k 偶 => c P；k 奇 => alpha Z P")
res = {a: {'out': [], 'p3viol': [], 'ex_even': [], 'ex_odd': [], 'n_even': 0, 'n_odd': 0,
           'even_alpha_nz': 0, 'odd_c_nz': 0, 'nz_even': 0, 'z_even': 0, 'nz_odd': 0, 'z_odd': 0} for a in AXES}
Vt = {a: fib[a][0] for a in AXES}
for (s, k, W) in words:
    for a in AXES:
        V, Vo, Gm, Hm, _ = fib[a]
        N2 = (V.T @ W @ V).astype(object)
        r = res[a]
        sol = solve_span(N2, Gm, Hm)
        if k % 2 == 0:
            r['n_even'] += 1
        else:
            r['n_odd'] += 1
        if sol is None:
            r['out'].append(s)
            r['p3viol'].append(s)
            continue
        c, al = sol
        alpha = al * 2           # N2 = c G + al' (V^T 2Z V) => C = c P + (2 al') Z P
        if k % 2 == 0:
            if alpha != 0:
                r['p3viol'].append(s)
                r['even_alpha_nz'] += 1
            elif c != 0:
                r['nz_even'] += 1
                if len(r['ex_even']) < 3:
                    r['ex_even'].append((s, c))
            else:
                r['z_even'] += 1
        else:
            if c != 0:
                r['p3viol'].append(s)
                r['odd_c_nz'] += 1
            elif alpha != 0:
                r['nz_odd'] += 1
                if len(r['ex_odd']) < 3:
                    r['ex_odd'].append((s, alpha))
            else:
                r['z_odd'] += 1

for a in AXES:
    r = res[a]
    log(f"  轴 {a}: 词 {nwords} (k 偶 {r['n_even']}, k 奇 {r['n_odd']})"
        f" · P2 落在 span 外的词数 = {len(r['out'])}"
        f" · P3 违例数 = {len(r['p3viol'])} (span 外 {len(r['out'])} · 偶词含 ZP 分量 {r['even_alpha_nz']} · 奇词含 P 分量 {r['odd_c_nz']})")
    log(f"     k 偶词: c≠0 共 {r['nz_even']}, c=0 共 {r['z_even']} · k 奇词: alpha≠0 共 {r['nz_odd']}, alpha=0 共 {r['z_odd']}")
    log(f"     k 偶样例 (w, c≠0): {[(s, str(c)) for s, c in r['ex_even']]}")
    log(f"     k 奇样例 (w, alpha≠0): {[(s, str(al)) for s, al in r['ex_odd']]}")
    if r['out']:
        log(f"     span 外样例: {r['out'][:5]}")

# 20x20 直接复核（长 <=3）：B w B ∈ span{B, 2Z B} ？
log("\n  [20x20 直接复核, 长<=3 的词, 三轴]: 81 C = B w B 是否 = c1*B + c2*(2Z)B")
chk_bad = 0
chk_n = 0
for (s, k, W) in words:
    if len(s) > 3:
        continue
    Wo = W.astype(object)
    for a in AXES:
        M = imul(imul(B[a], Wo), B[a])
        b1 = B[a].reshape(-1)
        b2 = imul(Z2, B[a]).reshape(-1)
        mv = M.reshape(-1)
        found = False
        for i in range(400):
            for j in range(i + 1, 400):
                D = b1[i] * b2[j] - b1[j] * b2[i]
                if D != 0:
                    c1 = Fraction(mv[i] * b2[j] - mv[j] * b2[i], D)
                    c2 = Fraction(b1[i] * mv[j] - b1[j] * mv[i], D)
                    found = all(c1 * b1[t] + c2 * b2[t] == mv[t] for t in range(400))
                    break
            if D != 0:
                break
        chk_n += 1
        if not found:
            chk_bad += 1
log(f"    复核 {chk_n} 例, 与 2x2 表示判定不一致/落在外面: {chk_bad}")

# Step3 诊断：交叉项 E1 P w P E2 = 0 与分解 P w P = sum_k (E_k P) w (E_k P)（长<=3 词，三轴）
step3_bad = 0
step3_n = 0
rank1_scalar_bad = 0
for (s, k, W) in words:
    if len(s) > 3:
        continue
    Wo = W.astype(object)
    for a in AXES:
        e1P = imul(E1i, B[a])      # = 4*9 * (E1 P)
        e2P = imul(E2i, B[a])
        lhs = imul(imul(B[a], Wo), B[a]) * 16   # 16 * 81 * P w P
        rhs = imul(imul(e1P, Wo), e1P) + imul(imul(e2P, Wo), e2P)   # 16*81 * sum
        step3_n += 1
        if not np.array_equal(lhs, rhs):
            step3_bad += 1
        # 每项是否秩<=1 （秩 1 投影夹出标量倍）
        for eP in (e1P, e2P):
            if rank_exact(imul(imul(eP, Wo), eP)) > 1:
                rank1_scalar_bad += 1
log(f"  [S3 步骤诊断, 长<=3 词 × 三轴 = {step3_n} 例]: P w P = Σ_k (E_k P) w (E_k P) 不成立的例数 = {step3_bad}"
    f" · (E_k P) w (E_k P) 秩>1 的项数 = {rank1_scalar_bad}")

# P4
log("\n" + "=" * 78)
log("[P4] P_a T_0 P_a = 2 P_a  <=>  B T_0 B = 18 B")
p4 = {}
for a in AXES:
    M = imul(imul(B[a], Tobj['0']), B[a])
    ok = np.array_equal(M, 18 * B[a])
    # 若不等，报比例
    ratio = None
    nzr = np.nonzero(B[a].reshape(-1))[0]
    c = Fraction(int(M.reshape(-1)[nzr[0]]), int(B[a].reshape(-1)[nzr[0]]))
    prop = all(Fraction(int(M.reshape(-1)[t])) == c * int(B[a].reshape(-1)[t]) for t in range(400))
    tr = Fraction(trace_exact(M), 81)
    p4[a] = (ok, c / 9, prop, tr)
    log(f"  轴 {a}: B T0 B == 18 B: {ok} · P T0 P = c P, c = {c / 9} (成比例: {prop}) · Tr(P T0 P) = {tr}")

# ===========================================================================
# P5
# ===========================================================================
log("\n" + "=" * 78)
log("[P5] Q = 正交投影到 E_1·im(P_x) + E_1·im(P_y)；长 1..4 词里 Q w Q 非对称个数（预期 >0）")


def pick_col(M):
    for j in range(N):
        if any(M[i, j] != 0 for i in range(N)):
            return np.array([int(M[i, j]) for i in range(N)], dtype=object)
    raise RuntimeError


def img_vec(E, Bm):
    EB = imul(E, Bm)
    assert rank_exact(EB) == 1
    return pick_col(EB)


def nonsym_count(u, v, maxlen):
    Vq = np.array([u, v], dtype=object).T
    Gq = Vq.T @ Vq
    det = Gq[0, 0] * Gq[1, 1] - Gq[0, 1] * Gq[1, 0]
    cnt = 0
    tot = 0
    ex = []
    for (s, k, W) in words:
        if len(s) > maxlen:
            continue
        Nn = Vq.T @ W.astype(object) @ Vq
        tot += 1
        if Nn[0, 1] != Nn[1, 0]:
            cnt += 1
            if len(ex) < 3:
                ex.append(s)
    return cnt, tot, det, Gq, ex


ux1 = img_vec(E1i, B['x'])
uy1 = img_vec(E1i, B['y'])
ux2 = img_vec(E2i, B['x'])
uy2 = img_vec(E2i, B['y'])
cnt, tot, det, Gq, ex = nonsym_count(ux1, uy1, 4)
log(f"  Gram(E1 imP_x, E1 imP_y) = {Gq.tolist()} (det {det}; 非奇异 => Q 是二维正交投影)")
log(f"  同块 E1·x ⊕ E1·y : 词 {tot} 个中 Q w Q 非对称 = {cnt}  样例 {ex}")
P5_main = cnt
# 对照 1：Rule IV 同轴两块 E1·x ⊕ E2·x（= im P_x）
cnt2, _, det2, Gq2, ex2 = nonsym_count(ux1, ux2, 4)
log(f"  对照A 异块同轴 E1·x ⊕ E2·x (= im P_x, Gram {Gq2.tolist()}) : 非对称 = {cnt2}  样例 {ex2}")
# 对照 2：异块异轴 E1·x ⊕ E2·y
cnt3, _, det3, Gq3, ex3 = nonsym_count(ux1, uy2, 4)
log(f"  对照B 异块异轴 E1·x ⊕ E2·y (Gram {Gq3.tolist()}) : 非对称 = {cnt3}  样例 {ex3}")
# 对照 3：同块同轴不可能(1 维)；E2·x ⊕ E2·y
cnt4, _, det4, Gq4, ex4 = nonsym_count(ux2, uy2, 4)
log(f"  对照C 同块 E2·x ⊕ E2·y (Gram {Gq4.tolist()}) : 非对称 = {cnt4}  样例 {ex4}")

# ===========================================================================
# P6
# ===========================================================================
log("\n" + "=" * 78)
log("[P6] T_a T_b T_a vs T_a, 36 个有序对 (a 行, b 列)；格内: '0' 为零，'c=..' 为 c*T_a，'?' 不成比例")
P6 = {}
for a in SIX:
    for b in SIX:
        M = imul(imul(Tobj[a], Tobj[b]), Tobj[a])
        if not M.any():
            P6[(a, b)] = '0'
            continue
        ta = Tobj[a].reshape(-1)
        mv = M.reshape(-1)
        nz = [t for t in range(400) if ta[t] != 0]
        c = Fraction(int(mv[nz[0]]), int(ta[nz[0]]))
        if all(Fraction(int(mv[t])) == c * int(ta[t]) for t in range(400)):
            P6[(a, b)] = f"c={c}"
        else:
            P6[(a, b)] = '?'
log("      " + "".join(f"{b:>7}" for b in SIX))
for a in SIX:
    log(f"  {a:>4}" + "".join(f"{P6[(a, b)]:>7}" for b in SIX))
from collections import Counter
cnt6 = Counter(P6.values())
log(f"  分布: {dict(cnt6)}")
# 关系到 b = -a, b 与 a 同轴/正交
log("  按关系: b=-a: " + str({a: P6[(a, NEG[a])] for a in SIX})
    + " ; b=a: " + str({a: P6[(a, a)] for a in SIX}))
orth = Counter(P6[(a, b)] for a in SIX for b in SIX if b not in (a, NEG[a]))
log(f"  b 在另两轴(24 对): {dict(orth)}")

# ===========================================================================
# P7
# ===========================================================================
log("\n" + "=" * 78)
log("[P7] A_0 = <六个轴字母>：Gamma 偶/奇部维数；F_l(A_0) 维数 l=0..4")


class QSpan:
    """精确 Q 上的行阶梯（Fraction，400 维）。"""

    def __init__(self):
        self.rows = []   # (pivot, vec list of Fraction, 已归一)

    def reduce(self, v):
        v = list(v)
        for pv, r in self.rows:
            if v[pv] != 0:
                f = v[pv]
                v = [x - f * y for x, y in zip(v, r)]
        return v

    def add(self, vec):
        v = self.reduce([Fraction(int(x)) for x in vec])
        pv = next((i for i, x in enumerate(v) if x != 0), None)
        if pv is None:
            return False
        f = v[pv]
        v = [x / f for x in v]
        self.rows.append((pv, v))
        return True

    @property
    def dim(self):
        return len(self.rows)


def flat(M):
    return [int(x) for x in np.asarray(M, dtype=object).reshape(-1)]


# F_l: 层级 BFS
Fsp = QSpan()
I_ = np.eye(N, dtype=object)
Fsp.add(flat(I_))
level_basis = [I_]
allbasis = [I_]
Fdims = [1]
for l in range(1, 7):
    newb = []
    for Bm in list(allbasis):
        pass
    # F_l = F_{l-1} + letters * F_{l-1}: 用 F_{l-1} 的基（allbasis）左乘
    cur = list(allbasis)
    for Bm in cur:
        for g in SIX:
            M = imul(Tobj[g], Bm)
            if Fsp.add(flat(M)):
                newb.append(M)
    allbasis.extend(newb)
    Fdims.append(Fsp.dim)
    if not newb:
        break
log(f"  F_l(A_0) 维数, l=0..{len(Fdims) - 1}: {Fdims}")
fl04 = Fdims[:5]
dimA0 = Fdims[-1]
log(f"  稳定后 dim A_0 = {dimA0} (预期 73)")

# 偶/奇部：同一批基，按字长奇偶标记
Esp, Osp = QSpan(), QSpan()
Esp.add(flat(I_))
ebas, obas = [I_], []
changed = True
while changed:
    changed = False
    for Bm in list(ebas):
        for g in SIX:
            M = imul(Tobj[g], Bm)
            if Osp.add(flat(M)):
                obas.append(M)
                changed = True
    for Bm in list(obas):
        for g in SIX:
            M = imul(Tobj[g], Bm)
            if Esp.add(flat(M)):
                ebas.append(M)
                changed = True
de, do = Esp.dim, Osp.dim
log(f"  A_0 偶部 (Gamma = +1, 偶长度词张成) dim = {de} · 奇部 (Gamma = -1) dim = {do} · 和 = {de + do}")
# 复核偶部确实被 Gamma 固定、奇部被反转
okE = all(np.array_equal(imul(imul(GAM, M), GAM), M) for M in ebas)
okO = all(np.array_equal(imul(imul(GAM, M), GAM), -M) for M in obas)
log(f"  复核: 偶部基 Gamma 不动: {okE} · 奇部基 Gamma 反号: {okO}")
# 偶 ∩ 奇 = 0 （直和）：合并后秩 = 和
Jsp = QSpan()
for M in ebas + obas:
    Jsp.add(flat(M))
log(f"  偶∪奇 合并张成维数 = {Jsp.dim} (= 和 => 直和)")

# ===========================================================================
# 总表
# ===========================================================================
p2_total_out = {a: len(res[a]['out']) for a in AXES}
p3_total = {a: len(res[a]['p3viol']) for a in AXES}
P1_ok = (p1_pass == 12)
P2_ok = all(v == 0 for v in p2_total_out.values())
P3_ok = all(v == 0 for v in p3_total.values())
P4_ok = all(v[0] for v in p4.values())
P5_ok = P5_main > 0
P7_ok = (dimA0 == 73 and de + do == 73)

summary = []
summary.append("=" * 78)
summary.append("总表（P1-P7）")
summary.append("=" * 78)
summary.append(f"P1 | rank(E1 P)=rank(E2 P)=1, 3 轴 x {{P,P'}} = 12 格 | {p1_pass}/12 格满足 (见 [P1] 明细) | {'PASS' if P1_ok else 'FAIL'}")
summary.append(f"P2 | 长<=5 七字母词 {nwords} 个, P w P 落 span{{P,ZP}} 外的词数 | x:{p2_total_out['x']} y:{p2_total_out['y']} z:{p2_total_out['z']} | {'PASS' if P2_ok else 'FAIL'}")
summary.append(f"P3 | k 偶 => cP, k 奇 => alpha ZP, 违例数 | x:{p3_total['x']} y:{p3_total['y']} z:{p3_total['z']} | {'PASS' if P3_ok else 'FAIL'}")
summary.append(f"P4 | P_a T0 P_a = 2 P_a | " + " ".join(f"{a}:{'=' if p4[a][0] else 'c=' + str(p4[a][1])}" for a in AXES) + f" | {'PASS' if P4_ok else 'FAIL'}")
summary.append(f"P5 | 同块 E1x⊕E1y 上 QwQ 非对称数 (长1..4, {tot} 词), 预期>0 | {P5_main}; 对照 E1x⊕E2x:{cnt2} E1x⊕E2y:{cnt3} E2x⊕E2y:{cnt4} | {'PASS(预期>0 兑现)' if P5_ok else 'FAIL(=0)'}")
summary.append(f"P6 | T_a T_b T_a vs T_a, 36 对 | 分布 {dict(cnt6)}; b=-a: {sorted(set(P6[(a, NEG[a])] for a in SIX))}; b=a: {sorted(set(P6[(a, a)] for a in SIX))}; 正交轴: {dict(orth)} | 无预言(值域开放)")
summary.append(f"P7 | A_0 dim, Gamma 偶/奇; F_l l=0..4 | dim {dimA0}, 偶 {de} 奇 {do}; F_l = {fl04} | {'PASS' if P7_ok else 'FAIL'}(dim 73 与偶+奇=73)")
log("\n")
for ln in summary:
    log(ln)

# 塌在哪一步
log("\n塌点诊断（三步推导）")
s1_ok = all(g1 and g2 for (_, _, g1, g2) in step1_report)
log(f"  S1 前提 Gamma B_a Gamma = B_a 且 Gamma E_1 Gamma = E_2 (12 格全部): {s1_ok}")
log(f"  S2 秩: {p1_pass}/12 格 rank(E1P)=rank(E2P)=1" + ("" if not p1_fail_cells else f" · 失败格 {p1_fail_cells}"))
log(f"  S3 分解 P w P = Σ (E_k P) w (E_k P)（长<=3, {step3_n} 例）不成立 {step3_bad} 例; 秩>1 项 {rank1_scalar_bad}")
if P1_ok and P2_ok and P3_ok and P4_ok:
    log("  => P1-P4 无塌点（推导三步前提在数值上均成立）。")
_LOG[:] = summary + ["", "(以下为明细)", ""] + _LOG   # 结果文件第一屏 = 总表
flush_out()
log(f"\n[WRITTEN] {OUT_PATH}")
