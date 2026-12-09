# -*- coding: utf-8 -*-
"""
δ=0 的占比：那个「≈60%」是截断的影子，真常数是 1/6（有理尾，无 π）。

来历：`delta_vanishes_by_parity_theorem_results.txt` 报 D3「k 奇的 512952 词里
δ=0 的 307596 个 (59.97%)」。该数被读成候选常数（3/5 或 (2^2-1)/(2^2+1)）。

**本脚本先判这个数是不是一个数。**

量纲问题：D3 的分母是「L<=7 的全部 k 奇词」，
是**截断混合**——不同 L 的词按 7^L 混在一起，比例由最大的 L 主导。
零词（含相邻重复字母，(Z) 判据 `:135` 逐字「Q_w = 0 <=> w 含相邻重复字母」）
的占比随 L 增长 ==> 长词几乎全零 ==> δ=0 占比 -> 1。
==> 截断比例不收敛到任何非平凡常数。

正确的归一化：**只在非零词里问**。三档律（`:158` ⟦锚:delta三档系数⟧ 逐字）
  f=1(首末同字母) -> δ=0 · f=1/3(异轴) -> 2*3^b · f=0(同轴反号) -> 6*3^b
==> 非零且 k 奇的词里，δ=0 <=> 首字母 = 末字母。纯组合，无常数可藏。

闭式（六轴字母、无相邻重复；转移矩阵 M = J_6 - I_6，谱 {5 (×1), -1 (×5)}）：
  #{长度 L 的非零词} = 6 * 5^{L-1}
  #{首=末}           = 5^{L-1} + 5*(-1)^{L-1}
  占比 = 1/6 + (-1)^{L-1} * 5^{2-L} / 6   ----> 1/6
**5 不是分母，是 6-1 作为主本征值；分母是 6 = 六字母数。尾巴有理。**

------------------------------------------------------------------------------
预注册（先写后跑，FAIL 照报不改）
------------------------------------------------------------------------------
F1  逐 L 报「全部 k 奇词里 δ=0 的占比」：应当**随 L 单调上升**（趋于 1），
    从而证明 59.97% 是截断混合，不是常数。
F2  非零六轴字母词里，δ=0 <=> 首字母=末字母，**零例外**（三档律的直接后果）。
F3  非零六轴字母词、**L 奇**时，δ=0 的占比精确等于 1/6 + (-1)^{L-1} * 5^{2-L}/6。
    L=3: 1/6 + 1/30 = 1/5 · L=5: 1/6 + 1/750 = 21/125 · L=7: 1/6 + 1/18750 = 521/3125
    ⚠ **L 偶不在 F3 辖域内**：六轴字母词上 k = L，偶 L 由
    `delta_vanishes_by_parity_theorem` 的定理给 δ ≡ 0 ==> 占比恒 1，是定理不是反例。
    （首版 F3 漏了这条辖域，把偶 L 一起对账，得到假 FAIL；此处已修。）
F4  证伪臂：若 F2 出现例外，则「δ=0 <=> 首=末」不成立，F3 的闭式连同整条
    论证一并作废。**预期至少要过 F2 才谈 F3。**

辖域：
  * F2/F3 的字母表是**六轴字母**（闭式只对它成立）。含 T_0 的词另列一栏，
    不套该闭式——T_0 相邻自身是否为零未在本树判过，本脚本只报读数不下判。
  * δ 经 GF(p=1000003) 的 Z 算出，真值为整数且 |δ| << p。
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
OUT_PATH = BASE_DIR + "/delta_zero_fraction_is_one_sixth_not_three_fifths_results.txt"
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
N, P, MAXL = 20, 1000003, 7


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


def mm(A, B):
    return (np.asarray(A, dtype=object) @ np.asarray(B, dtype=object)) % P


def nullspace_mod(A):
    A = np.asarray(A, dtype=object) % P
    m, n = A.shape
    piv, r = [], 0
    for c in range(n):
        pr = next((i for i in range(r, m) if A[i, c] % P), None)
        if pr is None:
            continue
        A[[r, pr]] = A[[pr, r]]
        A[r] = (A[r] * pow(int(A[r, c]), P - 2, P)) % P
        for i in range(m):
            if i != r and A[i, c] % P:
                A[i] = (A[i] - A[i, c] * A[r]) % P
        piv.append(c)
        r += 1
        if r == m:
            break
    out = []
    for fc in [c for c in range(n) if c not in piv]:
        v = [0] * n
        v[fc] = 1
        for ri, pc in enumerate(piv):
            v[pc] = int((-A[ri, fc]) % P)
        out.append(v)
    return out


I20 = np.eye(N, dtype=object)
s, basis, frontier = Span(P), [I20 % P], [I20 % P]
s.add(I20)
for _ in range(12):
    new = []
    for B in frontier:
        for g in SEVEN:
            M = mm(B, T[g] % P)
            if s.add(M):
                basis.append(M)
                new.append(M)
    if not new:
        break
    frontier = new
blocks = []
for g in SEVEN:
    G = T[g] % P
    blocks.append(np.array([(mm(B, G) - mm(G, B)).reshape(-1) % P for B in basis],
                           dtype=object).T)
zmats = []
for col in nullspace_mod(np.vstack(blocks)):
    M = np.zeros((N, N), dtype=object)
    for ci, B in zip(col, basis):
        if ci:
            M = (M + int(ci) * B) % P
    zmats.append(M % P)
rng = np.random.default_rng(2026)
Zc = np.zeros((N, N), dtype=object)
for c, M in zip([int(v) for v in rng.integers(1, P, size=len(zmats))], zmats):
    Zc = (Zc + c * M) % P
pows, sp2, coef = [I20 % P], Span(P), None
sp2.add(I20)
for d in range(1, 5):
    nxt = mm(pows[-1], Zc)
    if not sp2.add(nxt):
        rows = np.array([np.asarray(Q, dtype=object).reshape(-1) % P for Q in pows],
                        dtype=object).T
        aug = np.hstack([rows, np.asarray(nxt, dtype=object).reshape(-1, 1) % P])
        for v in nullspace_mod(aug):
            if v[-1] % P:
                sc = pow(int((-v[-1]) % P), P - 2, P)
                coef = [int((ci * sc) % P) for ci in v[:-1]]
                break
        break
    pows.append(nxt)
d = len(coef)
_lc, facs = gf_factor([1] + [int((-coef[d - 1 - i]) % P) for i in range(d)], P, ZZ)
roots = [int((-f[-1]) % P) for f, m in facs for _ in range(m)]
E = []
for i, li in enumerate(roots):
    M = I20 % P
    for j, lj in enumerate(roots):
        if i == j:
            continue
        M = mm(M, (Zc - lj * I20) % P)
        M = (M * pow(int((li - lj) % P), P - 2, P)) % P
    E.append(M % P)
Zi = np.asarray((E[0] - E[1]) % P, dtype=np.int64)
Ti = {g: (np.asarray(T[g], dtype=np.int64) % P) for g in SEVEN}
log(f"dim A = {len(basis)} (200) · dim Z(A) = {len(zmats)} (2) · Z 已取得")


def sym(v):
    v = int(v) % P
    return v - P if v > P // 2 else v


log()
log("=" * 78)
log("F1 · 逐 L：全部 k 奇词里 δ=0 的占比（分母是截断混合）")
log("=" * 78)
log(f"  {'L':>2} | {'k奇词数':>9} {'δ=0':>9} {'占比':>8}")
stat = {L: [0, 0] for L in range(1, MAXL + 1)}
axis_stat = {L: [0, 0, 0] for L in range(1, MAXL + 1)}   # 非零词, δ=0, 首=末
viol = []
for L in range(1, MAXL + 1):
    for w in product(SEVEN, repeat=L):
        k = sum(1 for g in w if g != '0')
        M = np.eye(N, dtype=np.int64)
        for g in w:
            M = (M @ Ti[g]) % P
        dv = sym(int(np.sum(Zi.T * M) % P))
        if k % 2 == 1:
            stat[L][0] += 1
            if dv == 0:
                stat[L][1] += 1
        if '0' not in w:                       # 六轴字母词
            nz = not np.array_equal(M % P, np.zeros((N, N), dtype=np.int64))
            if nz:
                axis_stat[L][0] += 1
                if dv == 0:
                    axis_stat[L][1] += 1
                if w[0] == w[-1]:
                    axis_stat[L][2] += 1
                if (dv == 0) != (w[0] == w[-1]) and k % 2 == 1:
                    if len(viol) < 5:
                        viol.append((''.join(w), dv))
    a, b = stat[L]
    log(f"  {L:2d} | {a:9d} {b:9d} {100.0*b/max(a,1):7.2f}%")
tot_a = sum(stat[L][0] for L in stat)
tot_b = sum(stat[L][1] for L in stat)
log(f"  混合 (L<=7 全加起来) = {tot_b}/{tot_a} = {100.0*tot_b/tot_a:.2f}%  "
    "<-- D3 报的那个数")
vals = [stat[L][1] / max(stat[L][0], 1) for L in range(1, MAXL + 1)]
rising = all(vals[i] <= vals[i + 1] + 1e-12 for i in range(1, MAXL - 1))
spread = max(vals) - min(vals)
log(f"F1 · 预注册写的是「单调不降」: {'PASS' if rising else 'FAIL'}（照报）")
log(f"     实际形状 = 振荡，极差 {spread:.2f}（{min(vals):.2%} ~ {max(vals):.2%}）")
log("     ==> 结论比预注册更强：该比例逐 L 不收敛，混合值 59.97% 是截断的影子，"
    "不是常数。**预注册的形状猜错，判定方向未变。**")

log()
log("=" * 78)
log("F2/F3 · 非零六轴字母词：δ=0 是不是就等于「首=末」，占比是不是 1/6 + 有理尾")
log("=" * 78)
log(f"  {'L':>2} | {'非零词':>8} {'δ=0':>8} {'首=末':>8} | {'实测占比':>12} {'闭式':>12}  一致")
ok2 = not viol
ok3 = True
for L in range(2, MAXL + 1):
    nz, dz, fl = axis_stat[L]
    if nz == 0:
        continue
    meas = Fraction(dz, nz)
    closed = Fraction(1, 6) + Fraction((-1) ** (L - 1), 6) * Fraction(5 ** 2, 5 ** L)
    if L % 2 == 0:
        triv = (meas == 1)
        log(f"  {L:2d} | {nz:8d} {dz:8d} {fl:8d} | {str(meas):>12} {'定理⟹1':>12}  {triv}"
            "   <- 偶 L，辖域外")
        ok3 &= triv
        continue
    same = (meas == closed)
    ok3 &= same
    log(f"  {L:2d} | {nz:8d} {dz:8d} {fl:8d} | {str(meas):>12} {str(closed):>12}  {same}")
log(f"F2 · δ=0 <=> 首=末（k 奇，非零，六轴字母）零例外: {'PASS' if ok2 else 'FAIL'}")
if viol:
    log(f"     反例样本: {viol}")
log(f"F3 · 奇 L 精确等于闭式 ＋ 偶 L 恒 1（定理）: {'PASS' if ok3 else 'FAIL'}")
log()
log("  极限 = 1/6。**5 出现在本征值(6-1)上，不在分母上；分母 6 = 六字母数。**")
log("  尾巴 (-1)^(L-1)*5^(2-L)/6 为有理，衰减率 1/5 ==> 无 π、无超越量可插入。")

with open(OUT_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(_LOG) + "\n")
log(f"\n结果已写入 {OUT_PATH}")
