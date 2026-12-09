# -*- coding: utf-8 -*-
"""
两件事，一份脚本。

对象（出处 `Fano-SC协边流形与边界层析.md` ⟦锚:A0与A含不含T0⟧）：
  A_0 := 六字母 {T_a : a in +-x,+-y,+-z} 在 Mat(20,R) 里生成的**含单位元**子代数，dim = 73，中心 3 维
  A   := 六字母**加** T_0 生成，dim = 200，中心 2 维，已判 ~= Mat(10,R) (+) Mat(10,R)
  余维 codim(A_0 in A) = 200 - 73 = 127

------------------------------------------------------------------------------
测 1 · A_0 的实 Wedderburn 块型（ℂ 型 还是 ℝ(+)ℝ 型）
------------------------------------------------------------------------------
两个候选的实维数完全相同（72 = 2*6^2 = 36+36），且下列三个量**对两者读数相同**：
    dim Z(A_0) = 3 · dim 中心化子 = 66 · dim(A_0|_{imS+imM}) = 72
==> 这三个量任何一个都是**恒真闸**，不具鉴别力（R5 空闸第三型：闸真在测，而测的不是主张）。

唯一分得开的是中心的**代数结构**：
    Mat(6,R)+Mat(6,R)+R  ==> Z(A_0) ~= k x k x k      （三个本原幂等元）
    Mat(6,C)+R           ==> Z(A_0) ~= k x k[i]       （两个本原幂等元，一个是二次域）
在 GF(p) 上，p = 3 mod 4 时 k[i] = GF(p^2) 不分裂 ==> 一般中心元的极小多项式
出现**不可约二次因子**；p = 1 mod 4 时它分裂，读数退化 ==> p=1 mod 4 那格不具鉴别力，
本脚本照跑并显式标注它不算数。

------------------------------------------------------------------------------
测 2 · 127 的三元（a^3-b^3）读法
------------------------------------------------------------------------------
127 为素数 ==> a^3-b^3=(a-b)(a^2+ab+b^2) 强制 a-b=1，3b^2+3b+1=127 ==> b=6,a=7 唯一解。
而 A_0 的生成元恰 6 个、A 的生成元恰 7 个（多出来的就是 T_0），且树里 `:428`
逐字有「L=3 全 216 词穷举」（216 = 6^3 = 六字母的三字母词数）。
==> 可数问句：codim = 127 是不是「恰含至少一个 T_0 的三字母词」那一壳？
    7^3 - 6^3 = 343 - 216 = 127（词数），与余维数 127 **数值相等**。

------------------------------------------------------------------------------
预注册（先写后跑，FAIL 照报不改）
------------------------------------------------------------------------------
P1  dim A_0 = 73、dim A = 200、dim Z(A_0) = 3          —— 复现闸，任一不过则后续全部作废
P2  p=1000003（=3 mod 4）上，Z(A_0) 一般元的极小多项式**分裂为三个不同的线性因子**
    ==> A_0 ~= Mat(6,R)+Mat(6,R)+R，此前的 Mat(6,C) 判定被推翻
P3  **预注册为「预期 FAIL」的一条**：含 T_0 的 141 个词（长度<=3：1+13+127）张成维数 = 127，
    且 A_0 (+) 该张成 = A。理由：127 个 20x20 矩阵几乎不可能线性无关，且它们与 A_0 必有重叠。
    真正要读的是**它到底塌到多少**，以及塌掉的那部分是不是落回 A_0 里。
    ==> 若 P3 FAIL，则「127 = 7^3-6^3 的三元壳」是词数与维数的**撞脸**，不是机制。

辖域：
  * 迹型（Dickson）根判据只在 char 0 / 大素数下成立；本脚本两个素数都 >> 200。
  * GF(p) 读数不是 char-0 的解析证明；两素数一致只代表两个大素数读出同一秩。
  * 词数 != 维数：这正是 P3 要测的那一格，不得预设。
"""

import importlib.util
import io
import itertools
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
OUT_PATH = BASE_DIR + "/codim127_ternary_shell_and_A0_block_type_results.txt"

_LOG = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


def flush():
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(_LOG) + "\n")


# ---------------------------------------------------------------------------
# 生成元：逐字复用既有构造，不重新发明
# ---------------------------------------------------------------------------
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

P_DISCR = 1000003    # = 3 mod 4  -> 有鉴别力
P_DEGEN = 1000033    # = 1 mod 4  -> 对 P2 无鉴别力，照跑并标注

assert sp.isprime(P_DISCR) and P_DISCR % 4 == 3
assert sp.isprime(P_DEGEN) and P_DEGEN % 4 == 1


class Span:
    """GF(p) 上的增量 RREF。行 = 展平的 20x20 矩阵。"""

    def __init__(self, p, ncols=N * N):
        self.p = p
        self.ncols = ncols
        self.rows = []
        self.piv = []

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
        inv = pow(int(v[c]), self.p - 2, self.p)
        v = (v * inv) % self.p
        for i in range(len(self.rows)):
            if self.rows[i][c]:
                self.rows[i] = (self.rows[i] - self.rows[i][c] * v) % self.p
        self.rows.append(v)
        self.piv.append(c)
        return True

    def contains(self, M):
        v = self.reduce(np.asarray(M, dtype=object).reshape(-1) % self.p)
        return not v.any()

    @property
    def dim(self):
        return len(self.rows)


def mm(A, B, p):
    return (np.asarray(A, dtype=object) @ np.asarray(B, dtype=object)) % p


def build_algebra(gens, p, max_round=10):
    """含单位元的生成子代数，返回 (Span, 基矩阵列表)。"""
    I = np.eye(N, dtype=object)
    sp_ = Span(p)
    basis = []
    if sp_.add(I):
        basis.append(I % p)
    frontier = [I % p]
    for _ in range(max_round):
        new = []
        for B in frontier:
            for g in gens:
                M = mm(B, T[g] % p, p)
                if sp_.add(M):
                    basis.append(M)
                    new.append(M)
        if not new:
            break
        frontier = new
    return sp_, basis


def centre(basis, gens, p):
    """中心：{sum c_i B_i : 与全部生成元对易}，返回维数与一组中心矩阵。"""
    n = len(basis)
    blocks = []
    for g in gens:
        G = T[g] % p
        rows = []
        for B in basis:
            C = (mm(B, G, p) - mm(G, B, p)) % p
            rows.append(C.reshape(-1))
        blocks.append(np.array(rows, dtype=object).T)   # (400, n)
    SYS = np.vstack(blocks)                              # (400*|gens|, n)
    ns = nullspace_mod(SYS, p)
    cmats = []
    for col in ns:
        M = np.zeros((N, N), dtype=object)
        for ci, B in zip(col, basis):
            if ci:
                M = (M + int(ci) * B) % p
        cmats.append(M % p)
    return len(ns), cmats


def nullspace_mod(A, p):
    """A: (m,n) object 数组，返回零空间基（list of length-n vectors）。"""
    A = np.asarray(A, dtype=object) % p
    m, n = A.shape
    piv = []
    r = 0
    for c in range(n):
        pr = None
        for i in range(r, m):
            if A[i, c] % p:
                pr = i
                break
        if pr is None:
            continue
        A[[r, pr]] = A[[pr, r]]
        inv = pow(int(A[r, c]), p - 2, p)
        A[r] = (A[r] * inv) % p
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


def minpoly_mod(M, p, maxdeg=8):
    """M 的极小多项式（mod p），返回 sympy Poly。"""
    x = sp.symbols('x')
    I = np.eye(N, dtype=object)
    pows = [I % p]
    sp_ = Span(p)
    sp_.add(I)
    for d in range(1, maxdeg + 1):
        nxt = mm(pows[-1], M, p)
        if not sp_.add(nxt):
            # M^d 落在低次幂张成里 -> 解系数
            rows = np.array([np.asarray(Q, dtype=object).reshape(-1) % p for Q in pows],
                            dtype=object).T
            tgt = np.asarray(nxt, dtype=object).reshape(-1) % p
            aug = np.hstack([rows, tgt.reshape(-1, 1)])
            ns = nullspace_mod(aug, p)
            coef = None
            for v in ns:
                if v[-1] % p:
                    s = pow(int((-v[-1]) % p), p - 2, p)
                    coef = [int((ci * s) % p) for ci in v[:-1]]
                    break
            if coef is None:
                return None
            poly = x ** d - sum(sp.Integer(coef[i]) * x ** i for i in range(d))
            return sp.Poly(poly, x, modulus=p)
        pows.append(nxt)
    return None


# ===========================================================================
log("=" * 78)
log("codim127_ternary_shell_and_A0_block_type")
log("  测1: A_0 的实 Wedderburn 块型（ℂ 型 vs ℝ⊕ℝ 型）")
log("  测2: 127 = 7^3-6^3 —— 含 T_0 的三字母词壳，是维数还是只是词数")
log("=" * 78)

results = {}

for p, tag in ((P_DISCR, "有鉴别力 (p ≡ 3 mod 4)"), (P_DEGEN, "⚠ 无鉴别力 (p ≡ 1 mod 4)")):
    log()
    log("#" * 78)
    log(f"# p = {p}   {tag}")
    log("#" * 78)

    A0span, A0basis = build_algebra(SIX, p)
    Aspan, Abasis = build_algebra(SEVEN, p)
    log(f"P1 · dim A_0 = {A0span.dim}  (expect 73)")
    log(f"P1 · dim A   = {Aspan.dim}  (expect 200)")
    log(f"P1 · codim   = {Aspan.dim - A0span.dim}  (expect 127)")

    zdim, zmats = centre(A0basis, SIX, p)
    log(f"P1 · dim Z(A_0) = {zdim}  (expect 3)")
    ok_P1 = (A0span.dim == 73 and Aspan.dim == 200 and zdim == 3)
    log(f"P1 复现闸: {'PASS' if ok_P1 else 'FAIL'}")
    if not ok_P1:
        log("  !! P1 未过，后续读数作废")
        flush()
        sys.exit(1)

    # ---- 测 1 ----
    log()
    log("-" * 60)
    log("测1 · 中心的代数结构（唯一有鉴别力的量）")
    log("-" * 60)
    rng = np.random.default_rng(20260922)
    verdicts = []
    for trial in range(5):
        co = [int(c) for c in rng.integers(1, p, size=zdim)]
        Z = np.zeros((N, N), dtype=object)
        for c, M in zip(co, zmats):
            Z = (Z + c * M) % p
        mp = minpoly_mod(Z, p)
        if mp is None:
            log(f"  trial {trial}: 极小多项式未求出（度 > 8），跳过")
            continue
        # sympy 的 factor_list 在 flint 后端上会因 nmod 不可排序而抛错 ==> 走 galoistools 底层
        dense = [int(c) % p for c in sp.Poly(mp.as_expr(), mp.gens[0]).all_coeffs()]
        _lc, _facs = gf_factor(dense, p, ZZ)
        degs = sorted(len(f) - 1 for f, _m in _facs for _ in range(_m))
        log(f"  trial {trial}: deg(minpoly) = {mp.degree()}  因子次数 = {degs}")
        verdicts.append(tuple(degs))
    log(f"  因子型（5 次）: {verdicts}")
    if (1, 1, 1) in verdicts:
        log("  >>> 中心含三个本原幂等元 ⟹ Z(A_0) ≅ k×k×k ⟹ A_0 ≅ Mat(6,k)⊕Mat(6,k)⊕k")
        results[p] = "R+R"
    elif any(2 in v for v in verdicts):
        log("  >>> 中心含不可约二次因子 ⟹ Z(A_0) ≅ k×k[i] ⟹ A_0 ≅ Mat(6,k[i])⊕k（ℂ 型）")
        results[p] = "C"
    else:
        log("  >>> 读不出（照报，不猜）")
        results[p] = "?"

    # ---- 测 2 ----
    log()
    log("-" * 60)
    log("测2 · 含 T_0 的词壳：词数 vs 维数")
    log("-" * 60)
    for L in (1, 2, 3):
        allw = list(itertools.product(SEVEN, repeat=L))
        w0 = [w for w in allw if '0' in w]
        log(f"  L={L}: 全词 {len(allw)} = 7^{L}  ·  不含 T_0 {len(allw)-len(w0)} = 6^{L}"
            f"  ·  含 T_0 {len(w0)} = 7^{L}-6^{L}")

    words0 = []
    for L in (1, 2, 3):
        for w in itertools.product(SEVEN, repeat=L):
            if '0' in w:
                words0.append(w)
    log(f"  含 T_0 且 L<=3 的词共 {len(words0)} 个 (= 1 + 13 + 127)")

    shell = Span(p)
    for w in words0:
        M = np.eye(N, dtype=object)
        for g in w:
            M = mm(M, T[g] % p, p)
        shell.add(M)
    log(f"  >>> 这 {len(words0)} 个词张成维数 = {shell.dim}")

    both = Span(p)
    for B in A0basis:
        both.add(B)
    d_after_A0 = both.dim
    for w in words0:
        M = np.eye(N, dtype=object)
        for g in w:
            M = mm(M, T[g] % p, p)
        both.add(M)
    log(f"  >>> dim(A_0 + 词壳) = {both.dim}   (A_0 单独 = {d_after_A0}, A = {Aspan.dim})")
    log(f"  >>> 词壳在 A_0 之外贡献的新维数 = {both.dim - d_after_A0}  (若 =127 则恰好补满)")

    ok_P3 = (shell.dim == 127 and both.dim == 200 and both.dim - d_after_A0 == 127)
    log(f"P3 预注册（预期 FAIL）: {'PASS' if ok_P3 else 'FAIL'}")
    log(f"   实际塌到: 词数 {len(words0)} → 张成 {shell.dim} → 补进 A_0 的新维 {both.dim - d_after_A0}")

log()
log("=" * 78)
log("双素数对照")
log("=" * 78)
log(f"  p={P_DISCR} (3 mod 4, 有鉴别力): 块型读数 = {results.get(P_DISCR)}")
log(f"  p={P_DEGEN} (1 mod 4, ⚠ 无鉴别力): 块型读数 = {results.get(P_DEGEN)}"
    "   —— 此格对 ℂ/ℝ⊕ℝ 结构性不可分辨，不作证据")
log()
log("判定按 p ≡ 3 mod 4 那一格读。")
flush()
log(f"\n结果已写入 {OUT_PATH}")
