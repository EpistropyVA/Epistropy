# -*- coding: utf-8 -*-
"""
127 维余空间的 Peirce 分解表 —— 它由什么砖砌成，不由读者选。

对象（`Fano-SC协边流形与边界层析.md` ⟦锚:A0与A含不含T0⟧）：
  A_0 = 六字母生成的含幺子代数, dim 73, 中心 3 维
  A   = 六字母 + T_0 生成, dim 200, 已判 ~= Mat(10,k) (+) Mat(10,k)
  W   = A 中相对迹型与 A_0 正交的补, dim 应为 127

前置读数（`codim127_ternary_shell_and_A0_block_type_results.txt`，双素数）：
  Z(A_0) 的一般元极小多项式分裂为三个不同线性因子
  ==> Z(A_0) ~= k x k x k ==> A_0 有三个本原中心幂等元 e_1,e_2,e_3
  ==> A_0 ~= Mat(6,k) (+) Mat(6,k) (+) k  （73 = 36+36+1）

因 e_i 属于 A_0 属于 A，A 与 W 都是 A_0-双模 ==> 两者均按 Peirce 格分解：
  A = (+)_{i,j} e_i A e_j ,  W = (+)_{i,j} e_i W e_j
本脚本把这两张 3x3 表整张算出来。

------------------------------------------------------------------------------
预注册（先写后跑，FAIL 照报不改）
------------------------------------------------------------------------------
Q1  rank(e_1), rank(e_2), rank(e_3) = 6, 6, 8      （与 20 = 6+6+8 相容）
Q2  A_0 的 Peirce 表 = diag(36, 36, 1)，非对角全 0    （半单块结构的定义性后果）
Q3  A 的 Peirce 表 =
        [[36,  0, 24],
         [ 0, 36, 24],
         [24, 24, 32]]      行列和 = 200
    推理（非实测，待本脚本判）：A = Mat(10)+Mat(10) 且 e_i 属于 A ==>
    e_1 秩 6 必整块落入某一个 Mat(10)（否则 e_1 A e_1 的维数 r1^2+r2^2 < 36，
    装不下 A_0 的 36 维块）；e_2 同理落入另一块；e_3 秩 8 只能 4+4 分居两块。
    ==> e_3 A e_3 = Mat(4)+Mat(4) = 32，跨角 = 6*4 = 24 各四处。
Q4  W 的 Peirce 表 = A 表 - A_0 表 =
        [[ 0,  0, 24],
         [ 0,  0, 24],
         [24, 24, 31]]      和 = 127 = 31 + 96
    即 127 = (2*4^2 - 1) + 4*(6*4)

**预注册的失败面**：Q3 的非对角零（e_1 A e_2 = 0）是上面那条推理最容易塌的一格；
若它非零，则 e_1,e_2 并非分居两块，整条推理连同 Q4 一起作废。照报。

辖域：
  * 全部读数在 GF(p) 上，两素数；不是 char-0 的解析证明。
  * Peirce 表的行列和必须分别复现 73 / 200 / 127，任一不合则表本身不可信。
"""

import importlib.util
import io
import sys

import numpy as np
import sympy as sp
from sympy.polys.domains import ZZ
from sympy.polys.galoistools import gf_factor

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE_DIR = ("D:/AI thoery/.agent/scripts/"
            "有趣的拓扑和几何的互洽/角亏格与边界微扰")
PREV_PATH = BASE_DIR + "/bcc_diagonal_channel_composition.py"
OUT_PATH = BASE_DIR + "/codim127_peirce_table_results.txt"

_LOG = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


def flush():
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(_LOG) + "\n")


_spec = importlib.util.spec_from_file_location("bcc_diagonal_channel_composition", PREV_PATH)
prevmod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prevmod)
_Td = prevmod.ref.build_T_matrices()
_tei = prevmod.to_exact_int
T = {
    'x': _tei(_Td[(1, 0, 0)]), 'X': _tei(_Td[(-1, 0, 0)]),
    'y': _tei(_Td[(0, 1, 0)]), 'Y': _tei(_Td[(0, -1, 0)]),
    'z': _tei(_Td[(0, 0, 1)]), 'Z': _tei(_Td[(0, 0, -1)]),
    '0': _tei(_Td[(0, 0, 0)]),
}
SIX = ['x', 'X', 'y', 'Y', 'z', 'Z']
SEVEN = SIX + ['0']
N = 20
PRIMES = (1000003, 1000033)


class Span:
    def __init__(self, p, ncols=N * N):
        self.p, self.ncols, self.rows, self.piv = p, ncols, [], []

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

    @property
    def dim(self):
        return len(self.rows)


def mm(A, B, p):
    return (np.asarray(A, dtype=object) @ np.asarray(B, dtype=object)) % p


def build_algebra(gens, p, max_round=12):
    I = np.eye(N, dtype=object)
    s, basis, frontier = Span(p), [], [I % p]
    s.add(I)
    basis.append(I % p)
    for _ in range(max_round):
        new = []
        for B in frontier:
            for g in gens:
                M = mm(B, T[g] % p, p)
                if s.add(M):
                    basis.append(M)
                    new.append(M)
        if not new:
            break
        frontier = new
    return s, basis


def nullspace_mod(A, p):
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
    free = [c for c in range(n) if c not in piv]
    out = []
    for fc in free:
        v = [0] * n
        v[fc] = 1
        for ri, pc in enumerate(piv):
            v[pc] = int((-A[ri, fc]) % p)
        out.append(v)
    return out


def centre(basis, gens, p):
    blocks = []
    for g in gens:
        G = T[g] % p
        blocks.append(np.array([(mm(B, G, p) - mm(G, B, p)).reshape(-1) % p
                                for B in basis], dtype=object).T)
    ns = nullspace_mod(np.vstack(blocks), p)
    out = []
    for col in ns:
        M = np.zeros((N, N), dtype=object)
        for ci, B in zip(col, basis):
            if ci:
                M = (M + int(ci) * B) % p
        out.append(M % p)
    return out


def rank_mod(M, p):
    s = Span(p, ncols=N)
    M = np.asarray(M, dtype=object) % p
    r = 0
    for row in M:
        s2 = s
        v = s2.reduce(row % p)
        if v.any():
            c = int(np.nonzero(v)[0][0])
            v = (v * pow(int(v[c]), p - 2, p)) % p
            for i in range(len(s.rows)):
                if s.rows[i][c]:
                    s.rows[i] = (s.rows[i] - s.rows[i][c] * v) % p
            s.rows.append(v)
            s.piv.append(c)
            r += 1
    return r


log("=" * 78)
log("codim127_peirce_table : 127 维余空间的 Peirce 3x3 分解表")
log("=" * 78)

for p in PRIMES:
    log()
    log("#" * 78)
    log(f"# p = {p}")
    log("#" * 78)

    A0s, A0b = build_algebra(SIX, p)
    As, Ab = build_algebra(SEVEN, p)
    log(f"复现闸: dim A_0 = {A0s.dim} (73) · dim A = {As.dim} (200) · codim = {As.dim - A0s.dim} (127)")

    zm = centre(A0b, SIX, p)
    log(f"复现闸: dim Z(A_0) = {len(zm)} (3)")
    if not (A0s.dim == 73 and As.dim == 200 and len(zm) == 3):
        log("!! 复现闸未过，后续作废")
        flush()
        sys.exit(1)

    # --- 本原中心幂等元：取一般中心元 z，由其三个不同本征值做 Lagrange 插值 ---
    rng = np.random.default_rng(6 * 7)
    x = sp.symbols('x')
    Z = np.zeros((N, N), dtype=object)
    for c, M in zip([int(v) for v in rng.integers(1, p, size=3)], zm):
        Z = (Z + c * M) % p
    # 极小多项式
    I = np.eye(N, dtype=object)
    pows, s = [I % p], Span(p)
    s.add(I)
    coef = None
    for d in range(1, 6):
        nxt = mm(pows[-1], Z, p)
        if not s.add(nxt):
            rows = np.array([np.asarray(Q, dtype=object).reshape(-1) % p for Q in pows],
                            dtype=object).T
            aug = np.hstack([rows, np.asarray(nxt, dtype=object).reshape(-1, 1) % p])
            for v in nullspace_mod(aug, p):
                if v[-1] % p:
                    sc = pow(int((-v[-1]) % p), p - 2, p)
                    coef = [int((ci * sc) % p) for ci in v[:-1]]
                    break
            break
        pows.append(nxt)
    if coef is None or len(coef) != 3:
        log(f"!! 极小多项式次数 != 3（得 {len(coef) if coef else None}），照报并停")
        flush()
        sys.exit(1)
    dense = [1, int((-coef[2]) % p), int((-coef[1]) % p), int((-coef[0]) % p)]
    _lc, facs = gf_factor(dense, p, ZZ)
    degs = sorted(len(f) - 1 for f, m in facs for _ in range(m))
    log(f"极小多项式因子次数 = {degs}  (期望 [1,1,1])")
    if degs != [1, 1, 1]:
        log("!! 中心不分裂成 k^3，Peirce 三分前提不成立，照报并停")
        flush()
        sys.exit(1)
    roots = sorted(int((-f[-1]) % p) for f, m in facs for _ in range(m))

    E = []
    for i, li in enumerate(roots):
        M = I % p
        for j, lj in enumerate(roots):
            if i == j:
                continue
            M = mm(M, (Z - lj * I) % p, p)
            M = (M * pow(int((li - lj) % p), p - 2, p)) % p
        E.append(M % p)
    ranks = [rank_mod(e, p) for e in E]
    log(f"Q1 · rank(e_i) = {ranks}  (期望 [6,6,8]，和应为 20：{sum(ranks)})")
    idem_ok = all(np.array_equal(mm(e, e, p) % p, e % p) for e in E)
    sum_ok = np.array_equal(((E[0] + E[1] + E[2]) % p), I % p)
    log(f"     e_i^2 = e_i ? {idem_ok}   ·   sum e_i = I ? {sum_ok}")

    def peirce(basis, tag):
        tab = [[0] * 3 for _ in range(3)]
        for i in range(3):
            for j in range(3):
                sp_ = Span(p)
                for B in basis:
                    sp_.add(mm(mm(E[i], B, p), E[j], p))
                tab[i][j] = sp_.dim
        tot = sum(sum(r) for r in tab)
        log(f"{tag} Peirce 表（行 i = e_i · , 列 j = · e_j）:")
        for r in tab:
            log("     " + "  ".join(f"{v:4d}" for v in r))
        log(f"     总和 = {tot}")
        return tab, tot

    tab0, tot0 = peirce(A0b, "Q2 · A_0 的")
    tabA, totA = peirce(Ab, "Q3 · A   的")

    # W = A 中迹型正交于 A_0 的补，直接算，不由减法得出
    G = np.array([[int(sum(np.asarray(a, dtype=object).reshape(-1) *
                           np.asarray(b, dtype=object).T.reshape(-1)) % p)
                   for b in A0b] for a in Ab], dtype=object)   # Tr(a b)
    ns = nullspace_mod(G.T, p)
    Wb = []
    for col in ns:
        M = np.zeros((N, N), dtype=object)
        for ci, B in zip(col, Ab):
            if ci:
                M = (M + int(ci) * B) % p
        Wb.append(M % p)
    Ws = Span(p)
    for M in Wb:
        Ws.add(M)
    log(f"Q4 · dim W (迹型正交补, 直接算非减法) = {Ws.dim}  (期望 127)")
    tabW, totW = peirce(Wb, "Q4 · W   的")

    log()
    log("对照 A 表 - A_0 表:")
    for i in range(3):
        log("     " + "  ".join(f"{tabA[i][j]-tab0[i][j]:4d}" for j in range(3)))
    same = all(tabW[i][j] == tabA[i][j] - tab0[i][j] for i in range(3) for j in range(3))
    log(f"     W 表 == A 表 - A_0 表 ? {same}")

    pred_A = [[36, 0, 24], [0, 36, 24], [24, 24, 32]]
    pred_W = [[0, 0, 24], [0, 0, 24], [24, 24, 31]]
    log()
    log(f"预注册 Q1 rank=[6,6,8]: {'PASS' if sorted(ranks) == [6, 6, 8] else 'FAIL'}")
    log(f"预注册 Q2 A_0 表 = diag(36,36,1): "
        f"{'PASS' if sorted([tab0[i][i] for i in range(3)]) == [1, 36, 36] and all(tab0[i][j] == 0 for i in range(3) for j in range(3) if i != j) else 'FAIL'}")
    log(f"预注册 Q3 A 表 = {pred_A}: "
        f"{'PASS' if sorted(map(sorted, tabA)) == sorted(map(sorted, pred_A)) else 'FAIL'}")
    log(f"预注册 Q4 W 表 = {pred_W}, 和 127: "
        f"{'PASS' if (sorted(map(sorted, tabW)) == sorted(map(sorted, pred_W)) and totW == 127) else 'FAIL'}")

flush()
log(f"\n结果已写入 {OUT_PATH}")
