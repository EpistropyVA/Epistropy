# -*- coding: utf-8 -*-
"""
指认 z —— 那个让 A 劈成两块的非标量交换元。

问题（`Fano-SC协边流形与边界层析.md:364` 逐字「200=400/2观察由此祛魅升格为结构定理」，
但块的来源未指认；`:415` 逐字「块的物理指认待判」）：
  A = <T_x..T_Z, T_0> 是 200 维而非 400 维，等价于 A 的交换子含一个非标量元。
  该元记 Z := e_1 - e_2（文档 z 的一半，`:426` δ(w) = tr(Z Q_w)）。
  **Z 是什么？**

今晚已得的约束（同目录读数）：
  * Gamma Z Gamma = -Z（`is_parity_the_S0_that_swaps_the_two_blocks_results.txt`，双素数）
    ==> Z 是四面体分次下的**奇**元 ==> 对四面体劈分**块反对角** ==> 对角块恒零。
  * J Z J = Z（`does_j_swap_the_two_central_idempotents_results.txt` 判 J **fix** e_1）。
  * 旧读数：z(=2Z) 的相异条目 {-1,0,1,2}、44 个非零、对称、迹 0。

面的标号取自 `ref.REF_FACES`（正典构造），**不自行重建**
  —— `:151` 逐字「标号陷阱(实测翻车一次): 四面体标号不是平移不变的」。

顶点坐标用加倍整数保持精确：corner (a,b,c) -> (2a,2b,2c) · bc (a,b,c) -> (2a+1,2b+1,2c+1)。

------------------------------------------------------------------------------
预注册（先写后跑，FAIL 照报不改）
------------------------------------------------------------------------------
Y1  复现闸：Z 由两素数经有理重构后，**精确**满足 Z^2 = I 且与七个生成元全部对易；
    条目分母属于 {1,2}。
Y2  Z 对四面体劈分块反对角（两个对角块恒零）。——上面那条奇性的直接后果。
Y3  **预期 FAIL**：Z_{ij} 只由 |F_i ∩ F_j| 决定。
    先验理由：两个四面体的角点集不交 ==> 跨块面对最多共享 bc ==> |F_i∩F_j| 只有
    {0,1} 两类；而 Z 有 44 个非零（每个跨块 22 个），22 既不是 6*6=36、
    也不是 4*4=16 或 6*4=24 ==> 两类分不出 22。
    ==> 同时算更细的分类：按「两张面的 9 个顶点对的平方距离多重集」分类，
    报 Z_{ij} 在该分类下是否为常数，并给出**最小充分分类**。
Y4  Z 的最短词表达长度为**奇数**（由 Gamma Z Gamma = -Z 推出）。报实际值。
    ⚠ 「最短」指使 Z 落入 span{长度<=L 的词} 的最小 L，不是单个词。

辖域：
  * 有理重构的界 |a|,|b| <= 707（p=1000003）；重构后**在 Q 上精确复核**，
    复核不过即报，不采信重构值。
  * Y3 的几何分类只用平方距离多重集，**不含定向**；若 Z 需要定向信息区分，
    本分类必不充分，那也是一条读数。
"""

import importlib.util
import io
import sys
from fractions import Fraction
from itertools import product

import numpy as np
from sympy.polys.domains import ZZ
from sympy.polys.galoistools import gf_factor

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE_DIR = ("D:/AI thoery/.agent/scripts/"
            "有趣的拓扑和几何的互洽/角亏格与边界微扰")
PREV_PATH = BASE_DIR + "/bcc_diagonal_channel_composition.py"
OUT_PATH = BASE_DIR + "/identify_z_the_central_involution_results.txt"
_LOG = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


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
SEVEN = ['x', 'X', 'y', 'Y', 'z', 'Z', '0']
N = 20
PRIMES = (1000003, 1000033)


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

    def contains(self, M):
        return not self.reduce(np.asarray(M, dtype=object).reshape(-1) % self.p).any()


def make_Z(p):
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
                M = mm(B, T[g] % p)
                if s.add(M):
                    basis.append(M)
                    new.append(M)
        if not new:
            break
        frontier = new
    blocks = []
    for g in SEVEN:
        G = T[g] % p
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
    return (E[0] - E[1]) % p, basis, s


def ratrec(v, p, bound=707):
    """把 v mod p 还原成 a/b，|a|,|b| <= bound；失败返回 None。"""
    r0, r1 = p, int(v) % p
    s0, s1 = 0, 1
    while r1 > bound:
        q = r0 // r1
        r0, r1 = r1, r0 - q * r1
        s0, s1 = s1, s0 - q * s1
    if abs(s1) > bound or s1 == 0:
        return None
    return Fraction(r1 if s1 > 0 else -r1, abs(s1))


log("=" * 78)
log("identify_z_the_central_involution")
log("=" * 78)

Zp = {}
for p in PRIMES:
    Zm, basis, spanA = make_Z(p)
    Zp[p] = (Zm, basis, spanA)
    log(f"  p={p}: dim A = {len(basis)} (200)")

# 有理重构（用第一个素数），再用第二个素数与 Q 上精确复核
p0 = PRIMES[0]
Zq = [[None] * N for _ in range(N)]
bad = 0
for i in range(N):
    for j in range(N):
        f = ratrec(int(Zp[p0][0][i, j]), p0)
        if f is None:
            bad += 1
            f = Fraction(0)
        Zq[i][j] = f
log(f"  有理重构失败条目数 = {bad} (应为 0)")

# --- Y1 · Q 上精确复核 ---
def qmul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(N)) for j in range(N)] for i in range(N)]


Iq = [[Fraction(1 if i == j else 0) for j in range(N)] for i in range(N)]
Z2 = qmul(Zq, Zq)
ok_sq = all(Z2[i][j] == Iq[i][j] for i in range(N) for j in range(N))
ok_com = True
for g in SEVEN:
    G = [[Fraction(int(x)) for x in row] for row in np.asarray(T[g], dtype=object)]
    A1, A2 = qmul(Zq, G), qmul(G, Zq)
    if any(A1[i][j] != A2[i][j] for i in range(N) for j in range(N)):
        ok_com = False
dens = sorted({f.denominator for row in Zq for f in row})
nums = sorted({f for row in Zq for f in row})
log()
log(f"Y1 · Z^2 = I (精确 Q): {ok_sq}")
log(f"Y1 · 与七个生成元全部对易 (精确 Q): {ok_com}")
log(f"Y1 · 分母集合 = {dens}  ·  相异条目 = {[str(x) for x in nums]}")
log(f"Y1 · 非零条目数 = {sum(1 for row in Zq for f in row if f != 0)}"
    f"  ·  迹 = {sum(Zq[i][i] for i in range(N))}")
log(f"Y1: {'PASS' if (ok_sq and ok_com and bad == 0) else 'FAIL'}")

# --- Y2 · 四面体块结构 ---
B0, B1 = list(range(10)), list(range(10, 20))
d00 = sum(1 for i in B0 for j in B0 if Zq[i][j] != 0)
d11 = sum(1 for i in B1 for j in B1 if Zq[i][j] != 0)
d01 = sum(1 for i in B0 for j in B1 if Zq[i][j] != 0)
d10 = sum(1 for i in B1 for j in B0 if Zq[i][j] != 0)
log()
log(f"Y2 · 四角块非零数: tet0-tet0={d00} tet1-tet1={d11} tet0-tet1={d01} tet1-tet0={d10}")
log(f"Y2 · 块反对角（对角块全零）: {'PASS' if (d00 == 0 and d11 == 0) else 'FAIL'}")

# --- Y3 · 几何分类 ---
FACES = ref.REF_FACES


def coords(v):
    if v[0] == 'bc':
        return (2 * v[1] + 1, 2 * v[2] + 1, 2 * v[3] + 1)
    return (2 * v[1], 2 * v[2], 2 * v[3])


def d2(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


log()
log("Y3 · 几何分类：Z_{ij} 是不是几何不变量的函数")
cls_int, cls_fine = {}, {}
for i in range(N):
    for j in range(N):
        Fi, Fj = list(FACES[i]), list(FACES[j])
        inter = len(set(Fi) & set(Fj))
        key_i = inter
        dm = tuple(sorted(d2(coords(a), coords(b)) for a in Fi for b in Fj))
        key_f = (inter, dm)
        cls_int.setdefault(key_i, set()).add(Zq[i][j])
        cls_fine.setdefault(key_f, set()).add(Zq[i][j])
ok_int = all(len(v) == 1 for v in cls_int.values())
ok_fine = all(len(v) == 1 for v in cls_fine.values())
log(f"  只按 |F_i ∩ F_j| 分类: {len(cls_int)} 类, 每类 Z 值唯一? {ok_int}")
for k in sorted(cls_int):
    log(f"     |交|={k}: Z 取值 {sorted(str(x) for x in cls_int[k])}")
log(f"Y3 预注册（预期 FAIL）: {'PASS' if ok_int else 'FAIL'}")
log()
log(f"  细分类（|交| ＋ 9 个顶点对平方距离的多重集）: {len(cls_fine)} 类, "
    f"每类 Z 值唯一? **{ok_fine}**")
if ok_fine:
    log("  >>> Z 是一个**纯组合/度量关联算子**：只看两张面的顶点距离谱。")
    nz = {k: list(v)[0] for k, v in cls_fine.items() if list(v)[0] != 0}
    log(f"  >>> 非零类共 {len(nz)} 个，取值 {sorted({str(x) for x in nz.values()})}")
    for k in sorted(nz, key=lambda t: (t[0], t[1])):
        log(f"     |交|={k[0]}  距离谱={k[1]}  ->  Z = {nz[k]}")
else:
    bads = [(k, sorted(str(x) for x in v)) for k, v in cls_fine.items() if len(v) > 1]
    log(f"  >>> 不唯一的类 {len(bads)} 个，样本: {bads[:3]}")
    log("  >>> ==> Z 需要比距离谱更细的信息（候选：定向）。照报。")

# --- Y4 · 最短词长 ---
log()
log("Y4 · 最短词表达长度")
p = PRIMES[0]
Zm = Zp[p][0]


def mmp(A, B):
    return (np.asarray(A, dtype=object) @ np.asarray(B, dtype=object)) % p


I = np.eye(N, dtype=object)
sp_ = Span(p)
sp_.add(I)
frontier = [I % p]
found = None
for L in range(1, 8):
    new = []
    for B in frontier:
        for g in SEVEN:
            M = mmp(B, T[g] % p)
            if sp_.add(M):
                new.append(M)
            else:
                new.append(M)
    frontier = new
    if sp_.contains(Zm):
        found = L
        break
log(f"  Z 落入 span{{长度<=L 的词}} 的最小 L = {found}")
log(f"Y4 · 该值为奇数: {'PASS' if (found is not None and found % 2 == 1) else 'FAIL'}")

with open(OUT_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(_LOG) + "\n")
log(f"\n结果已写入 {OUT_PATH}")
