# -*- coding: utf-8 -*-
"""
宇称对合 Gamma 是不是那个「劈开 D、对调两块」的 S^0。

上游读数（同目录，双素数）：
  `codim127_peirce_table_results.txt`        A_0 ~= Mat(6)+Mat(6)+k，本原幂等元秩 6,6,8
  `T0_recouples_three_blocks_into_two_results.txt`
        E_1 = e_S + E_1 e_D E_1 逐元素精确；e_D 秩 8 劈成 4+4
  `why_two_blocks_parity_superselection_results.txt`
        六字母块反对角（每跳翻宇称）· T_0 块对角 ==> 存在 Z/2 分级
  `does_j_swap_the_two_central_idempotents_results.txt`
        J **fix** e_1（不 swap）· 10+10 不是 20 个面的坐标分划

Gamma := P_even - P_odd（面指标 0..9 为偶四面体，10..19 为奇四面体）。
由分级：Gamma w Gamma = (-1)^{|w|} w  ==> X -> Gamma X Gamma 是 A 的自同构。
它必保 D（T_a -> -T_a 核不变）==> 固定 e_D ==> 只能在 {e_S, e_M} 上作置换。

------------------------------------------------------------------------------
预注册（先写后跑，FAIL 照报不改）
------------------------------------------------------------------------------
S1  Gamma 是对合且与 T_0 对易、与六字母反对易（分级的定义性核验）
S2  Gamma e_D Gamma = e_D                      （D 的 Gamma-不变性）
S3  Gamma e_S Gamma = e_M 且 Gamma e_M Gamma = e_S   ——**swap**
S4  Gamma E_1 Gamma = E_2 且 Gamma E_2 Gamma = E_1   ——**swap**
    （S3 与 S4 由 E_1 = e_S + E_1 e_D E_1 互相蕴含，两条都报以防其中一条塌）
S5  D 的两个 4 维半：按 A-块切（im E_1 ∩ D）与按宇称切（D ∩ ker(Gamma-1)）
    是不是同一个子空间。报交维数：4 = 同一个；<4 = 两种切法不同。

**预注册的失败面**：S3/S4 最可能塌成 **fix**（与 J 同型）。若 fix，则宇称不是那个 S^0，
「一个 S^0 劈 8」需另找载体，本脚本的 S5 仍照报（两种 4+4 是否同一件事，独立于 S3）。

辖域：
  * 本脚本判的是「Gamma 换不换」，不判「两块的物理指认」（`:415` 三个候选待判）。
  * GF(p) 两素数；幂等元由中心一般元的 Lagrange 插值取得，标号任意 ==> S3/S4 的
    「swap」判据写成集合相等，不依赖标号次序。
"""

import importlib.util
import io
import sys

import numpy as np
from sympy.polys.domains import ZZ
from sympy.polys.galoistools import gf_factor

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE_DIR = ("D:/AI thoery/.agent/scripts/"
            "有趣的拓扑和几何的互洽/角亏格与边界微扰")
PREV_PATH = BASE_DIR + "/bcc_diagonal_channel_composition.py"
OUT_PATH = BASE_DIR + "/is_parity_the_S0_that_swaps_the_two_blocks_results.txt"

_LOG = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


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
    s, basis, frontier = Span(p), [I % p], [I % p]
    s.add(I)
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
    for row in (np.asarray(M, dtype=object) % p):
        s.add(row.reshape(1, -1)[0] if False else row)
    return len(s.rows)


def rank_rows(vs, p):
    s = Span(p, ncols=N)
    for v in vs:
        s.add(np.asarray(v, dtype=object))
    return len(s.rows)


def primitive_idempotents(zmats, p):
    k = len(zmats)
    rng = np.random.default_rng(808)
    I = np.eye(N, dtype=object)
    Z = np.zeros((N, N), dtype=object)
    for c, M in zip([int(v) for v in rng.integers(1, p, size=k)], zmats):
        Z = (Z + c * M) % p
    pows, s, coef = [I % p], Span(p), None
    s.add(I)
    for d in range(1, k + 3):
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
    d = len(coef)
    dense = [1] + [int((-coef[d - 1 - i]) % p) for i in range(d)]
    _lc, facs = gf_factor(dense, p, ZZ)
    roots = [int((-f[-1]) % p) for f, m in facs for _ in range(m)]
    if len(roots) != d:
        return None
    E = []
    for i, li in enumerate(roots):
        M = I % p
        for j, lj in enumerate(roots):
            if i == j:
                continue
            M = mm(M, (Z - lj * I) % p, p)
            M = (M * pow(int((li - lj) % p), p - 2, p)) % p
        E.append(M % p)
    return E


log("=" * 78)
log("is_parity_the_S0_that_swaps_the_two_blocks")
log("=" * 78)

GAM = np.zeros((N, N), dtype=object)
for i in range(N):
    GAM[i, i] = 1 if i < 10 else -1

for p in PRIMES:
    log()
    log("#" * 78)
    log(f"# p = {p}")
    log("#" * 78)
    G = GAM % p

    _, A0b = build_algebra(SIX, p)
    _, Ab = build_algebra(SEVEN, p)
    E0 = primitive_idempotents(centre(A0b, SIX, p), p)
    EA = primitive_idempotents(centre(Ab, SEVEN, p), p)
    if E0 is None or EA is None or len(E0) != 3 or len(EA) != 2:
        log("!! 幂等元提取失败，照报并停")
        break

    # S1
    inv_ok = np.array_equal(mm(G, G, p), np.eye(N, dtype=object) % p)
    anti = {g: bool(np.array_equal(mm(G, T[g] % p, p), (-mm(T[g] % p, G, p)) % p)) for g in SIX}
    com0 = bool(np.array_equal(mm(G, T['0'] % p, p), mm(T['0'] % p, G, p)))
    log(f"S1 · Gamma^2=I? {inv_ok} · 与六字母反对易? {all(anti.values())} · 与 T_0 对易? {com0}")
    log(f"S1: {'PASS' if (inv_ok and all(anti.values()) and com0) else 'FAIL'}")

    def conj(X):
        return mm(mm(G, X, p), G, p)

    def same(X, Y):
        return bool(np.array_equal(np.asarray(X, dtype=object) % p,
                                   np.asarray(Y, dtype=object) % p))

    eD = next(e for e in E0 if rank_mod(e, p) == 8)
    e6 = [e for e in E0 if rank_mod(e, p) == 6]

    log(f"S2 · Gamma e_D Gamma == e_D ? {same(conj(eD), eD)}")

    cS = conj(e6[0])
    verdict3 = ("swap" if same(cS, e6[1]) else ("fix" if same(cS, e6[0]) else "neither"))
    log(f"S3 · Gamma e_S Gamma 落在: {verdict3}")
    if verdict3 == "neither":
        log(f"     （既非 e_S 亦非 e_M，秩 = {rank_mod(cS, p)}，照报）")

    cE = conj(EA[0])
    verdict4 = ("swap" if same(cE, EA[1]) else ("fix" if same(cE, EA[0]) else "neither"))
    log(f"S4 · Gamma E_1 Gamma 落在: {verdict4}")
    if verdict4 == "neither":
        log(f"     （秩 = {rank_mod(cE, p)}，照报）")

    # S5 · D 的两种 4+4 切法是不是同一件事
    rows = np.vstack([np.asarray(T[g], dtype=object) for g in SIX]) % p
    Dv = nullspace_mod(rows, p)
    log(f"S5 · dim D = {len(Dv)} (8)")
    # 按 A-块切：E_1 作用在 D 上的像
    dblk = [list((np.asarray(EA[0], dtype=object) @ np.array(v, dtype=object)) % p) for v in Dv]
    r_blk = rank_rows(dblk, p)
    # 按宇称切：Gamma 的 +1 本征部分在 D 上
    half = pow(2, p - 2, p)
    dpar = [list(((np.array(v, dtype=object) + (np.asarray(G, dtype=object) @ np.array(v, dtype=object))) * half) % p)
            for v in Dv]
    r_par = rank_rows(dpar, p)
    both = rank_rows(dblk + dpar, p)
    inter = r_blk + r_par - both
    log(f"     D 按 A-块切的一半: 秩 {r_blk}  ·  按宇称切的一半: 秩 {r_par}")
    log(f"     两者张成 {both} ⟹ 交维数 = {inter}   (=4 则两种切法同一个子空间)")
    log(f"S5: {'两种 4+4 是同一件事' if inter == 4 and r_blk == 4 and r_par == 4 else '两种 4+4 不是同一件事'}")

    log()
    log(f"  >>> 本素数小结: S3={verdict3} · S4={verdict4} · D 两切法交={inter}")

with open(OUT_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(_LOG) + "\n")
log(f"\n结果已写入 {OUT_PATH}")
