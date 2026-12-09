# -*- coding: utf-8 -*-
"""
δ 在偶长恒零：从抽样规律升格为定理，并测它的推广面。

δ 的定义（`Fano-SC协边流形与边界层析.md:426` 逐字 ＋
`does_delta_read_the_middle_value_of_the_three_valued_law.py` docstring line 24 逐字）：
    delta(w) := tr(e1 w e1) - tr(e2 w e2) = (1/2) tr(z w),  e_i = A 的中心本原幂等元
本脚本用 Z := e1 - e2（即文档 z 的一半），delta(w) = tr(Z Q_w)。

树里的现状（两处）：
  `:158` ⟦锚:delta三档系数⟧ —— 三档规则「L 偶恒 0」在 L<=7 上拟出，验证走 L=9,11
         各 4000 词，该条**自注「抽样非穷举，非证明」**。
  `:426` ⟦锚:块读数二周期⟧ —— 「严格二周期: L=2,4,6 δ 恒零(零例外)」，穷举只到 L<=6。
  两处的辖域都是**六轴字母词**。

本脚本主张的证明（一行，全长度，不依赖枚举）：
  Gamma := P_tet0 - P_tet1（四面体分次算子，文档 `:148` 的 g）。
  已测：六轴字母与 Gamma 反对易、T_0 与 Gamma 对易（`why_two_blocks_parity_superselection_results.txt`，
        亦即 `:147` 逐字「轴字母奇、T_0 偶」）。
  已测：Gamma E_1 Gamma = E_2（`is_parity_the_S0_that_swaps_the_two_blocks_results.txt`，双素数）
        ==> Gamma Z Gamma = -Z。
  于是对任意词 w，记 k(w) := w 中**轴字母的个数**：
        tr(Z Q_w) = tr( (Gamma Z Gamma)(Gamma Q_w Gamma) ) = (-1)*(-1)^{k} tr(Z Q_w)
  ==> k 偶 ==> tr(Z Q_w) = 0。∎（char 0）

**注意指数是 k（轴字母数），不是词长 L。** 六轴字母词上 k = L，故复现树里那条；
含 T_0 的词上 k < L，**树未测过这一格**，本脚本测它。

第二条独立证据（非本脚本产出，取自树）：若 Gamma **固定** E_1,E_2，同一推导给出
「k 奇恒零」，与 `:426` 实测 L=3 时 δ 取到 2 和 6 矛盾 ==> Gamma 必 swap。
==> 「Gamma swap」有两个不同源的来源：本目录的 GF(p) 直算 · 树里的 δ(L=3) 旧读数。

------------------------------------------------------------------------------
预注册（先写后跑，FAIL 照报不改）
------------------------------------------------------------------------------
D1  **主张**：全部七字母词，L<=MAXL(=7)，k(w) 偶 ==> delta(w) = 0，**零例外**。
    （这是上面那条证明的推论；有例外 ==> 证明错，照报。）
D2  复现闸：限制到六轴字母词时，L=3 的 delta 取值集合 = {0,2,6}，
    L=5 = {0,2,6,18,54}（`:426` 逐字）。
D3  **读数（非主张）**：k 奇的词里 delta=0 的占比。三档律预言 f=1 那档也给 0，
    所以这里**不该**是 0%，报实际值。
D4  证伪臂：把 Gamma 换成 3 组随机的 10+10 劈分算子，D1 应当**失败**（即出现
    k 偶而 delta != 0 的词）。若随机劈分也让 D1 通过，则 D1 与 Gamma 无关，
    本脚本的机制归因作废。照报。
    ⚠ 此臂测的是「Gamma 特殊不特殊」，不是「delta 零不零」——delta 的零点集合
    不随 Gamma 的选择改变；本臂实际检验的是**随机劈分给出的 k' 奇偶分类**
    能不能同样预测 delta 的零点。

辖域：
  * Z 取 GF(p) 表示，p = 1000003；delta 的真值为整数且 |delta| <= 6*3^3 = 162 << p，
    故 mod p 的对称代表即真值。
  * 穷举到 L<=7（七字母共 960799 个非空词）。L 更大由上面的证明覆盖，非本脚本。
    ⚠ 首版守卫写成 `L > MAXL` 实际多走一层（标称 6 实扫 7）；已改为 `L >= MAXL`
    并把 MAXL 设为 7，使标签与数据一致。覆盖面只增不减，首版读数不作废。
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
OUT_PATH = BASE_DIR + "/delta_vanishes_by_parity_theorem_results.txt"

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
P = 1000003
MAXL = 7


# ---- 复用同目录做法取 Z = e1 - e2 ----
class Span:
    def __init__(self, p, ncols=N * N):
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


def mm(A, B, p=P):
    return (np.asarray(A, dtype=object) @ np.asarray(B, dtype=object)) % p


def nullspace_mod(A, p=P):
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
log(f"dim A = {len(basis)} (200)")

blocks = []
for g in SEVEN:
    G = T[g] % P
    blocks.append(np.array([(mm(B, G) - mm(G, B)).reshape(-1) % P for B in basis],
                           dtype=object).T)
ns = nullspace_mod(np.vstack(blocks))
zmats = []
for col in ns:
    M = np.zeros((N, N), dtype=object)
    for ci, B in zip(col, basis):
        if ci:
            M = (M + int(ci) * B) % P
    zmats.append(M % P)
log(f"dim Z(A) = {len(zmats)} (2)")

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
dense = [1] + [int((-coef[d - 1 - i]) % P) for i in range(d)]
_lc, facs = gf_factor(dense, P, ZZ)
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
Zblk = (E[0] - E[1]) % P
log("Z := e1 - e2 已取得（δ(w) = tr(Z Q_w)，文档 z 的一半）")

# int64 快路：所有量 mod P，20x20，乘积 < 20*P^2 ~ 2e13，安全
Ti = {g: (np.asarray(T[g], dtype=np.int64) % P) for g in SEVEN}
Zi = np.asarray(Zblk, dtype=np.int64) % P


def sym(v):
    v = int(v) % P
    return v - P if v > P // 2 else v


def delta_of(M):
    return sym(int(np.sum(Zi.T * (M % P)) % P))   # tr(Z M) = sum(Z^T * M)


log()
log("=" * 78)
log(f"穷举全部七字母非空词，L <= {MAXL}")
log("=" * 78)

viol, nzero_even, cnt_even, cnt_odd, zero_odd = [], 0, 0, 0, 0
vals_axis = {3: set(), 5: set()}
tot = 0


def walk(M, k, L):
    global tot, cnt_even, cnt_odd, nzero_even, zero_odd
    if L >= MAXL:
        return
    for g in SEVEN:
        M2 = (M @ Ti[g]) % P
        k2 = k + (0 if g == '0' else 1)
        L2 = L + 1
        tot += 1
        dv = delta_of(M2)
        if k2 % 2 == 0:
            cnt_even += 1
            if dv != 0:
                nzero_even += 1
                if len(viol) < 5:
                    viol.append((L2, k2, dv))
        else:
            cnt_odd += 1
            if dv == 0:
                zero_odd += 1
        if k2 == L2 and L2 in vals_axis:
            vals_axis[L2].add(abs(dv))
        walk(M2, k2, L2)


walk(I20.astype(np.int64) % P, 0, 0)

log(f"  扫过词数 = {tot}  (期望 sum_{{L=1..{MAXL}}} 7^L = {sum(7**L for L in range(1, MAXL+1))})")
log()
log(f"D1 · k(轴字母数) 偶的词: {cnt_even} 个,  其中 delta != 0 的有 **{nzero_even}** 个")
log(f"D1 预注册（零例外）: {'PASS' if nzero_even == 0 else 'FAIL'}")
if viol:
    log(f"     反例样本 (L,k,delta): {viol}")
log()
log(f"D2 · 六轴字母词 L=3 的 |delta| 取值集合 = {sorted(vals_axis[3])}  (期望 {{0,2,6}})")
log(f"D2 · 六轴字母词 L=5 的 |delta| 取值集合 = {sorted(vals_axis[5])}  (期望 {{0,2,6,18,54}})")
ok2 = (sorted(vals_axis[3]) == [0, 2, 6] and sorted(vals_axis[5]) == [0, 2, 6, 18, 54])
log(f"D2 复现闸: {'PASS' if ok2 else 'FAIL'}")
log()
log(f"D3 · k 奇的词 {cnt_odd} 个,  其中 delta = 0 的 {zero_odd} 个 "
    f"({100.0*zero_odd/max(cnt_odd,1):.1f}%) —— 读数，非主张")

# ---- D4 证伪臂 ----
log()
log("-" * 60)
log("D4 · 证伪臂：换成随机 10+10 劈分，同一判据还成立吗")
log("-" * 60)
rng2 = np.random.default_rng(7)
for trial in range(3):
    perm = rng2.permutation(N)
    grp = set(int(i) for i in perm[:10])
    bad = 0
    seen = 0

    def walk2(M, k, L):
        global bad, seen
        if L > 4:
            return
        for g in SEVEN:
            M2 = (M @ Ti[g]) % P
            # 随机劈分下该字母的「奇偶」：看它是不是跨该劈分
            kk = k + (1 if CROSS[g] else 0)
            seen_local = delta_of(M2)
            if kk % 2 == 0 and seen_local != 0:
                bad += 1
            seen += 1
            walk2(M2, kk, L + 1)

    CROSS = {}
    for g in SEVEN:
        Mg = np.asarray(T[g], dtype=object)
        idx_in = sorted(grp)
        idx_out = [i for i in range(N) if i not in grp]
        same = int(np.count_nonzero(Mg[np.ix_(idx_in, idx_in)])) + \
            int(np.count_nonzero(Mg[np.ix_(idx_out, idx_out)]))
        cross = int(np.count_nonzero(Mg[np.ix_(idx_in, idx_out)])) + \
            int(np.count_nonzero(Mg[np.ix_(idx_out, idx_in)]))
        CROSS[g] = cross > same
    walk2(I20.astype(np.int64) % P, 0, 0)
    log(f"  随机劈分 {trial}: 「跨劈分」字母 = "
        f"{[g for g in SEVEN if CROSS[g]]} · k 偶而 delta!=0 的词数 = {bad} / {seen}")
log("  （bad = 0 表示该随机劈分也能预测零点 ⟹ 机制归因于 Gamma 不成立）")

with open(OUT_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(_LOG) + "\n")
log(f"\n结果已写入 {OUT_PATH}")
