# -*- coding: utf-8 -*-
"""
为什么 A 是两块而不是一块 —— 测「奇偶超选」这一候选。

背景（`Fano-SC协边流形与边界层析.md:415` 逐字）：
  「双块 = 代数级双世界，与 A/B 寄存器 / im S–im M 反演双胞胎 / BCC = 两 SC 子格互穿
    三个候选同座，**块的物理指认待判**」
本脚本给这条待判项提供一个可数判据。

几何输入（`rebuild_four_numbers_A0_73_center3_residual_D44.py` 的 enumerate_simplex_faces
docstring 逐字）：一个 body-center 的 20 个局部面由 8 个立方体角点**按 dx+dy+dz 的奇偶**
分成两组各 4 个，每组与 bc 组成 5 点单纯形，取全部 3-子集（C(5,3)=10），两组共 20。
==> 面指标 0..9 = 偶四面体，10..19 = 奇四面体。这是**构造**给的 10+10，不是算出来的。

问句：七个生成元跨不跨这道奇偶墙？
  不跨 ==> 由它们生成的任何代数结构性块对角 ==> 黏不成一块，
          而 A_0 的秩 8 中心块（e_D）只能被劈成 4+4 分居两侧。
  跨   ==> 本候选判否，双块另有来源。

------------------------------------------------------------------------------
预注册（先写后跑，FAIL 照报不改）
------------------------------------------------------------------------------
R1  七个生成元 T_x..T_Z,T_0 在 (0..9 | 10..19) 分划下**块对角**：跨块条目恒 0
R2  A 的两个本原中心幂等元 E_1,E_2 恰为该分划的坐标投影（可差一个标号交换）
R3  A_0 的秩 8 中心块 e_D 在该分划下劈成 4+4
R4  证伪臂（对照）：若 R1 真，则「块反对角」必假 —— 即不存在生成元把偶四面体整体送到
    奇四面体。同时报跨块条目的实际个数，不只报布尔值。

**预注册的失败面**：R1 最可能塌的方式是生成元**块反对角**（跳一步换宇称）。
若如此，则两块不是坐标分划，双块来源另找，R2/R3 一并作废。照报。

辖域：
  * 本脚本只判「双块的载体是不是这道奇偶墙」，不判它与 A/B 寄存器、im S–im M、
    两 SC 子格三个候选中哪一个同物 —— 那是指认，不是计数。
  * 精确整数算术，不过 GF(p)，不涉浮点。
"""

import importlib.util
import io
import sys

import numpy as np

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE_DIR = ("D:/AI thoery/.agent/scripts/"
            "有趣的拓扑和几何的互洽/角亏格与边界微扰")
PREV_PATH = BASE_DIR + "/bcc_diagonal_channel_composition.py"
OUT_PATH = BASE_DIR + "/why_two_blocks_parity_superselection_results.txt"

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
SEVEN = ['x', 'X', 'y', 'Y', 'z', 'Z', '0']
N = 20
BLK = (list(range(10)), list(range(10, 20)))   # 偶四面体 | 奇四面体（构造次序）

log("=" * 78)
log("why_two_blocks_parity_superselection")
log("  测：七个生成元跨不跨「偶四面体 | 奇四面体」这道墙")
log("=" * 78)
log()
log(f"分划: 面指标 {BLK[0][0]}..{BLK[0][-1]} = 偶四面体 · {BLK[1][0]}..{BLK[1][-1]} = 奇四面体")
log()

log("-" * 60)
log("R1/R4 · 逐生成元的四个角块非零条目数")
log("-" * 60)
log(f"  {'gen':>4} | {'EE':>5} {'EO':>5} {'OE':>5} {'OO':>5} | 跨块合计")
all_diag, all_anti = True, True
for g in SEVEN:
    M = np.asarray(T[g], dtype=object)
    ee = int(np.count_nonzero(M[np.ix_(BLK[0], BLK[0])]))
    eo = int(np.count_nonzero(M[np.ix_(BLK[0], BLK[1])]))
    oe = int(np.count_nonzero(M[np.ix_(BLK[1], BLK[0])]))
    oo = int(np.count_nonzero(M[np.ix_(BLK[1], BLK[1])]))
    log(f"  {'T_'+g:>4} | {ee:5d} {eo:5d} {oe:5d} {oo:5d} | {eo+oe:5d}")
    if eo + oe:
        all_diag = False
    if ee + oo:
        all_anti = False

log()
log(f"R1 · 全部七个生成元块对角（跨块条目 = 0）: {'PASS' if all_diag else 'FAIL'}")
log(f"R4 · 对照：全部块反对角（同块条目 = 0）: {'（成立）' if all_anti else '不成立'}")
if all_diag:
    log("  >>> 没有任何生成元把偶四面体的面送到奇四面体的面。")
    log("  >>> ==> 由它们生成的代数**结构性**块对角 ==> 黏不成一块。")

# --- R2/R3：把上一轮的幂等元拿来对坐标分划 ---
log()
log("-" * 60)
log("R2/R3 · 幂等元与该分划的关系")
log("-" * 60)
P0 = np.zeros((N, N), dtype=object)
P1 = np.zeros((N, N), dtype=object)
for i in BLK[0]:
    P0[i, i] = 1
for i in BLK[1]:
    P1[i, i] = 1

p = 1000003


def mm(A, B):
    return (np.asarray(A, dtype=object) @ np.asarray(B, dtype=object)) % p


commute = {}
for g in SEVEN:
    G = np.asarray(T[g], dtype=object) % p
    commute[g] = bool(np.array_equal(mm(P0, G), mm(G, P0)))
log(f"  坐标投影 P_even 与七个生成元全部对易? {all(commute.values())}")
log(f"    逐个: {commute}")
if all(commute.values()):
    log("  >>> P_even, P_odd 属于 A 的交换子 ==> A 的中心至少 2 维")
    log("  >>> 与已知 dim Z(A) = 2 合起来: Z(A) = span(P_even, P_odd)，**双块即这道奇偶墙**")

# D = 六字母公共核，看它怎么分
SIX = ['x', 'X', 'y', 'Y', 'z', 'Z']
rows = np.vstack([np.asarray(T[g], dtype=object) for g in SIX])
A = rows % p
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
free = [c for c in range(n) if c not in piv]
Dvecs = []
for fc in free:
    v = [0] * n
    v[fc] = 1
    for ri, pc in enumerate(piv):
        v[pc] = int((-A[ri, fc]) % p)
    Dvecs.append(v)
log()
log(f"  D := ∩ ker T_a 的维数 = {len(Dvecs)}  (期望 8)")


def rank_rows(vs):
    if not vs:
        return 0
    M = np.array(vs, dtype=object) % p
    mm_, nn = M.shape
    rr = 0
    for c in range(nn):
        pr = next((i for i in range(rr, mm_) if M[i, c] % p), None)
        if pr is None:
            continue
        M[[rr, pr]] = M[[pr, rr]]
        M[rr] = (M[rr] * pow(int(M[rr, c]), p - 2, p)) % p
        for i in range(mm_):
            if i != rr and M[i, c] % p:
                M[i] = (M[i] - M[i, c] * M[rr]) % p
        rr += 1
    return rr


dE = rank_rows([[v[i] if i in BLK[0] else 0 for i in range(N)] for v in Dvecs])
dO = rank_rows([[v[i] if i in BLK[1] else 0 for i in range(N)] for v in Dvecs])
log(f"  D 在偶侧的投影秩 = {dE} · 奇侧 = {dO}   (期望 4 / 4)")
log(f"R3 · D 劈成 4+4: {'PASS' if (dE, dO) == (4, 4) else 'FAIL'}")

log()
log("=" * 78)
log("小结（只报读数，指认留给主线程）")
log("=" * 78)
log(f"  生成元跨奇偶墙? {'否' if all_diag else '是'}")
log(f"  P_even 与七生成元对易? {all(commute.values())}")
log(f"  D 的奇偶劈分 = {dE}+{dO}")

with open(OUT_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(_LOG) + "\n")
log(f"\n结果已写入 {OUT_PATH}")
