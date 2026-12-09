# -*- coding: utf-8 -*-
"""
T_0 进来之后，A_0 的三个块与 A 的两个块是什么关系。

问句原形（v531）：
  「加入 T_0 后中心从 3 维降到 2 维，少掉的是哪个方向」

本脚本**先测这个问句的前提**。「少掉一个方向」预设 Z(A) 属于 Z(A_0)，
而两者是两个不同代数的中心，包含关系不自动成立：
  Z(A_0) 的本原幂等元秩 = 6,6,8（`codim127_peirce_table_results.txt`，双素数）
  Z(A)   = span(e^A_1, e^A_2)，其幂等元秩只能取 0/10/10/20
==> 秩对不上 ==> 前提很可能假 ==> 3-2=1 是**净值**不是**损失**。

判据（可数，不靠算术读数）：
  z 属于 Z(A_0) 且 [z, T_0] = 0  <=>  z 与全部七个生成元对易  <=>  z 属于 Z(A)
  故 Z(A_0) ∩ Z(A) = ker( [·,T_0] 限制在 Z(A_0) 上 )。

------------------------------------------------------------------------------
预注册（先写后跑，FAIL 照报不改）
------------------------------------------------------------------------------
P1  复现闸：dim Z(A_0)=3 · dim Z(A)=2 · A_0 本原幂等元秩 = {6,6,8} · A 的 = {10,10}
P2  dim( Z(A_0) ∩ Z(A) ) = 1（只剩标量）
    ==> 问句前提假：不是「丢一维」，是**丢两维、得一维**，净 -1。
    若得 2，则前提真，问句成立，按原样回答「少掉的那一维是什么」。
P3  融合图景：e_S 整块落入 A 的某一块，e_M 落入另一块，e_D（秩 8）4+4 劈开分居两块。
    可数形式：存在 A 的块投影 E1 使
        E1 e_S = e_S ·  E1 e_M = 0 ·  rank(E1 e_D E1) = 4
P4  证伪臂：若 P3 真，则 E1 = e_S + E1 e_D E1 **精确成立**（矩阵逐元素相等）。
    这一条是 P3 的强化版；P3 过而 P4 不过 ==> 融合图景只在秩层面成立、在元素层面不成立，照报。

预期会 FAIL 的那一格：P2 若给 2，则本脚本开头那段「前提很可能假」的推理整条作废。

辖域：
  * GF(p) 两素数；非 char-0 解析证明。
  * 「块」指本原中心幂等元切出的 isotypic 分量，不是 §2.4 的 im S / im M / D
    —— 两套都是 6+6+8，但 D 同物、两个 6 不同物（im S 非 A_0-不变）。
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
OUT_PATH = BASE_DIR + "/T0_recouples_three_blocks_into_two_results.txt"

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
        s.add_row = None
        v = s.reduce(row % p)
        if v.any():
            c = int(np.nonzero(v)[0][0])
            v = (v * pow(int(v[c]), p - 2, p)) % p
            for i in range(len(s.rows)):
                if s.rows[i][c]:
                    s.rows[i] = (s.rows[i] - s.rows[i][c] * v) % p
            s.rows.append(v)
            s.piv.append(c)
    return len(s.rows)


def primitive_idempotents(zmats, p):
    """由中心的一般元，经极小多项式的不同根做 Lagrange 插值得本原幂等元。"""
    k = len(zmats)
    rng = np.random.default_rng(1127)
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
    if coef is None:
        return None, None
    d = len(coef)
    dense = [1] + [int((-coef[d - 1 - i]) % p) for i in range(d)]
    _lc, facs = gf_factor(dense, p, ZZ)
    degs = sorted(len(f) - 1 for f, m in facs for _ in range(m))
    if degs != [1] * d:
        return None, degs
    roots = [int((-f[-1]) % p) for f, m in facs for _ in range(m)]
    E = []
    for i, li in enumerate(roots):
        M = I % p
        for j, lj in enumerate(roots):
            if i == j:
                continue
            M = mm(M, (Z - lj * I) % p, p)
            M = (M * pow(int((li - lj) % p), p - 2, p)) % p
        E.append(M % p)
    return E, degs


log("=" * 78)
log("T0_recouples_three_blocks_into_two")
log("  先测问句前提：Z(A) 是不是 Z(A_0) 的子空间")
log("=" * 78)

for p in PRIMES:
    log()
    log("#" * 78)
    log(f"# p = {p}")
    log("#" * 78)

    A0s, A0b = build_algebra(SIX, p)
    As, Ab = build_algebra(SEVEN, p)
    z0 = centre(A0b, SIX, p)
    zA = centre(Ab, SEVEN, p)
    log(f"P1 · dim A_0={A0s.dim}(73) dim A={As.dim}(200) "
        f"dim Z(A_0)={len(z0)}(3) dim Z(A)={len(zA)}(2)")

    E0, d0 = primitive_idempotents(z0, p)
    EA, dA = primitive_idempotents(zA, p)
    if E0 is None or EA is None:
        log(f"!! 中心不分裂（因子次数 A_0:{d0} A:{dA}），照报并停")
        flush()
        sys.exit(1)
    r0 = sorted(rank_mod(e, p) for e in E0)
    rA = sorted(rank_mod(e, p) for e in EA)
    log(f"P1 · A_0 本原幂等元秩 = {r0} (期望 [6,6,8])")
    log(f"P1 · A   本原幂等元秩 = {rA} (期望 [10,10])")
    ok1 = (A0s.dim == 73 and As.dim == 200 and len(z0) == 3 and len(zA) == 2
           and r0 == [6, 6, 8] and rA == [10, 10])
    log(f"P1 复现闸: {'PASS' if ok1 else 'FAIL'}")
    if not ok1:
        flush()
        sys.exit(1)

    # ---- P2 · Z(A_0) ∩ Z(A) = ker([·,T_0]|_{Z(A_0)}) ----
    log()
    log("-" * 60)
    log("P2 · 两个中心的交 = Z(A_0) 中与 T_0 对易的部分")
    log("-" * 60)
    T0 = T['0'] % p
    rows = np.array([(mm(Zi, T0, p) - mm(T0, Zi, p)).reshape(-1) % p for Zi in z0],
                    dtype=object).T
    ker = nullspace_mod(rows, p)
    log(f"  dim( Z(A_0) ∩ Z(A) ) = {len(ker)}")
    for v in ker:
        M = np.zeros((N, N), dtype=object)
        for ci, Zi in zip(v, z0):
            if ci:
                M = (M + int(ci) * Zi) % p
        rk = rank_mod(M, p)
        scalar = all(np.array_equal(mm(M, X, p), mm(X, M, p))
                     for X in [T[g] % p for g in SEVEN])
        # 是不是标量：与任意矩阵对易
        R = np.asarray(M, dtype=object) % p
        is_scalar = bool(np.array_equal(R, (int(R[0, 0]) * np.eye(N, dtype=object)) % p))
        log(f"    交里的一个元素: rank={rk}  是标量? {is_scalar}  (与七生成元对易? {scalar})")
    if len(ker) == 1:
        log("  >>> 交只剩标量 ⟹ Z(A) 不含于 Z(A_0) ⟹ **问句前提假**")
        log("  >>> 3 → 2 不是丢一维：丢掉 2 维、换回 1 维，净 −1")
    elif len(ker) == 2:
        log("  >>> 交为 2 维 ⟹ Z(A) 含于 Z(A_0) ⟹ 问句前提真，可问「少掉哪一维」")
    else:
        log(f"  >>> 交为 {len(ker)} 维，两种预注册都没命中，照报")
    log(f"P2 预注册(=1): {'PASS' if len(ker) == 1 else 'FAIL'}")

    # ---- P3/P4 · 融合图景 ----
    log()
    log("-" * 60)
    log("P3/P4 · 三块怎么并成两块")
    log("-" * 60)
    eD = next(e for e in E0 if rank_mod(e, p) == 8)
    e6 = [e for e in E0 if rank_mod(e, p) == 6]
    log("  按 A 的块投影 E1/E2 报 A_0 三块的落点（rank(Ei · e · Ei)）:")
    tab = []
    for ai, EA_i in enumerate(EA):
        row = []
        for lbl, e in [('e6a', e6[0]), ('e6b', e6[1]), ('eD', eD)]:
            row.append(rank_mod(mm(mm(EA_i, e, p), EA_i, p), p))
        tab.append(row)
        log(f"    E{ai+1}:  e6a={row[0]}  e6b={row[1]}  eD={row[2]}   (行和={sum(row)}, 应=10)")
    # P3 判据：每个 6 块整块落入恰一个 A-块；eD 在两块各 4
    p3a = sorted([tab[0][0], tab[1][0]]) == [0, 6] and sorted([tab[0][1], tab[1][1]]) == [0, 6]
    p3b = (tab[0][2] == 4 and tab[1][2] == 4)
    log(f"P3 · 两个 6 块各自整块落入一块: {'PASS' if p3a else 'FAIL'}")
    log(f"P3 · eD 秩 8 劈成 4+4: {'PASS' if p3b else 'FAIL'}")

    log()
    log("  P4 证伪臂：E_i = (落在该块的那个 6 块) + E_i·eD·E_i  逐元素是否精确成立")
    for ai, EA_i in enumerate(EA):
        which = e6[0] if tab[ai][0] == 6 else e6[1]
        lhs = np.asarray(EA_i, dtype=object) % p
        rhs = (np.asarray(which, dtype=object) + mm(mm(EA_i, eD, p), EA_i, p)) % p
        eq = bool(np.array_equal(lhs, rhs))
        log(f"    E{ai+1}: 精确相等? {eq}")
        if not eq:
            diff = rank_mod((lhs - rhs) % p, p)
            log(f"      差的秩 = {diff}（非零 ⟹ 融合只在秩层面，不在元素层面）")

flush()
log(f"\n结果已写入 {OUT_PATH}")
