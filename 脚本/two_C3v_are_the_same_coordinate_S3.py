# -*- coding: utf-8 -*-
"""
两个 C_3v 是不是同一个 —— 给 `Fano—SC协边流形 W³.md §1.6` 末条 ⚠ 的未证格补判据。

树里的登记（`W³ §1.6` 末条 CAUTION 逐字）：
  「『C₃v ＝ 卦限稳定子』这个锁是**两个都是阶 6 的 C₃v**——一个是 W² 的残留对称，
    一个是 O_h 的子群。**同型同阶，等变嵌入未证。** 引这条锁时不得当作已证。」

两端的原文：
  W² 侧（`W² §4.5a` 逐字）：「e₇ 锚定为桥点，GL(3,F₂) 传递性破缺，残留 C₃v（阶 6）」，
      并给出 S²(R=1) 上的刚性坐标表（e₇ 在北极，三基底方位角 90/330/210，
      三中点 30/150/270）。
  O_h 侧（`W³ §1.6` 表逐字）：「卦限在 O_h 的稳定子，48/6 = 8」。

可数化：
  * 七个 Fano 点 = F₂³ 的非零向量（七方向字典，`边界层析:348`）。
  * O_h 在 F₂³ 标号上的作用**因子分解经坐标置换**：符号翻转在 F₂ 上平凡
    （`边界层析:348` 逐字「F₂ 无负号 ... 结构性盲于定向」）
    ==> O_h 诱导的标号群 = 坐标置换 S₃（阶 6），且与选哪个卦限无关。
  * W² 侧的等距群 = **保 Gram 矩阵的标号置换群**（Gram 定点集到 O(3) 共轭）。
    7! = 5040 穷举即可，不需构造正交矩阵。
  ==> (A) 归结为：W² 七点构形的 Gram-自同构群，是不是坐标置换 S₃。

------------------------------------------------------------------------------
预注册（先写后跑，FAIL 照报不改）
------------------------------------------------------------------------------
L1  W² 七点的 Gram-自同构群阶 = 6。
    ⚠ 预期可能 FAIL 的那一格：构形可能有**偶然多余**的等距（阶 > 6）。照报。
L2  该群作为 Sym(7) 的子群，**等于**坐标置换 S₃（由 F₂³ 上的坐标置换诱导）。
    ==> 这就是「等变嵌入」的可数形式：两个 C₃v 在七点上诱导同一个置换群。
L3  该群保 Fano 线结构（含于 Aut(Fano)，阶 168）。
L4  证伪臂：把 W² 坐标表里**中点那三行**替换成随机的等模长点（保持基底与 e₇ 不动），
    L2 应当失败。若照样通过，则 L2 与中点坐标无关，判据无鉴别力。
L5  读数（非主张）：O_h 在 F₂³ 标号上的像是不是与卦限选择无关（八个卦限逐个报）。

辖域：
  * 本脚本判的是「两个 C₃v 在**七个 Fano 点**上诱导同一个置换群」。
    **不判**它们在 W³ 的 14 位置／8 卦限的完整结构上是否等变 —— 那是更强的陈述，
    仍开。本脚本只把 ⚠ 里「同型同阶」升到「同一个置换群」。
  * 坐标取自 `W² §4.5a` 表，sympy 精确（含 √2,√3,√6）。
"""

import io
import sys
from itertools import permutations, product

import sympy as sp

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

OUT_PATH = ("D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/"
            "two_C3v_are_the_same_coordinate_S3_results.txt")
_LOG = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


s2, s3, s6 = sp.sqrt(2), sp.sqrt(3), sp.sqrt(6)
# `W² §4.5a` 刚性坐标表，逐行照录
PTS = {
    'e7': (sp.Integer(0), sp.Integer(0), sp.Integer(1)),
    'e1': (sp.Integer(0), 2 * s2 / 3, -sp.Rational(1, 3)),
    'e2': (s6 / 3, -s2 / 3, -sp.Rational(1, 3)),
    'e4': (-s6 / 3, -s2 / 3, -sp.Rational(1, 3)),
    'e3': (s2 / 2, s6 / 6, -1 / s3),
    'e5': (-s2 / 2, s6 / 6, -1 / s3),
    'e6': (sp.Integer(0), -s6 / 3, -1 / s3),
}
F2 = {'e1': (1, 0, 0), 'e2': (0, 1, 0), 'e4': (0, 0, 1),
      'e3': (1, 1, 0), 'e5': (1, 0, 1), 'e6': (0, 1, 1), 'e7': (1, 1, 1)}
LBL = ['e1', 'e2', 'e3', 'e4', 'e5', 'e6', 'e7']
IDX = {l: i for i, l in enumerate(LBL)}

log("=" * 78)
log("two_C3v_are_the_same_coordinate_S3")
log("=" * 78)


def gram(pts):
    return [[sp.simplify(sum(a * b for a, b in zip(pts[i], pts[j]))) for j in LBL]
            for i in LBL]


def gram_auts(G):
    out = []
    for perm in permutations(range(7)):
        if all(G[perm[i]][perm[j]] == G[i][j] for i in range(7) for j in range(7)):
            out.append(perm)
    return out


G = gram(PTS)
log()
log("W² 七点 Gram 矩阵（对账 `W² §4.5a` 的内积行）:")
log(f"  基底两两 = {G[IDX['e1']][IDX['e2']]} (应 -1/3)")
log(f"  中点两两 = {G[IDX['e3']][IDX['e5']]} (应 0)")
log(f"  e7↔基底 = {G[IDX['e7']][IDX['e1']]} (应 -1/3)")
log(f"  e7↔中点 = {sp.simplify(G[IDX['e7']][IDX['e3']])} (应 -1/√3)")
log(f"  基底↔中点 = {sp.simplify(G[IDX['e1']][IDX['e3']])} (应 ±√3/3)")
log(f"  全部模长 = {sorted({sp.simplify(G[i][i]) for i in range(7)})} (应 {{1}})")

A = gram_auts(G)
log()
log(f"L1 · Gram-自同构群的阶 = {len(A)}  (期望 6)")
log(f"L1: {'PASS' if len(A) == 6 else 'FAIL'}")
if len(A) != 6:
    log(f"     群元素（标号置换）: {[tuple(LBL[p[i]] for i in range(7)) for p in A][:10]}")

# 坐标置换 S3 在 F₂³ 标号上诱导的置换
inv_F2 = {v: k for k, v in F2.items()}
S3 = []
for sigma in permutations(range(3)):
    perm = [0] * 7
    for l in LBL:
        v = F2[l]
        w = tuple(v[sigma[k]] for k in range(3))
        perm[IDX[l]] = IDX[inv_F2[w]]
    S3.append(tuple(perm))
S3 = sorted(set(S3))
log()
log(f"  坐标置换 S₃ 在七点上诱导的置换群，阶 = {len(S3)}")
eq = sorted(A) == sorted(S3)
log(f"L2 · Gram-自同构群 == 坐标置换 S₃ (作为 Sym(7) 子群): {'PASS' if eq else 'FAIL'}")
if not eq:
    log(f"     Gram 侧: {sorted(A)}")
    log(f"     S₃  侧: {sorted(S3)}")
log("     两群元素（以标号写出）:")
for p in sorted(A):
    log(f"       {' '.join(LBL[p[IDX[l]]] for l in LBL)}   <- 像, 原序 {' '.join(LBL)}")

# L3 · 保 Fano 线
LINES = []
for a, b in [(i, j) for i in range(7) for j in range(i + 1, 7)]:
    va, vb = F2[LBL[a]], F2[LBL[b]]
    vc = tuple((x ^ y) for x, y in zip(va, vb))
    c = IDX[inv_F2[vc]]
    LINES.append(frozenset((a, b, c)))
LINES = sorted(set(LINES), key=lambda s: sorted(s))
log()
log(f"L3 · Fano 线数 = {len(LINES)} (应 7)")
ok3 = all(frozenset(p[i] for i in L) in LINES for p in A for L in LINES)
log(f"L3 · Gram-自同构全部保 Fano 线: {'PASS' if ok3 else 'FAIL'}")

# L4 · 证伪臂：替换中点坐标
log()
log("L4 · 证伪臂：把三个中点换成别的等模长点，L2 应当失败")
import random
random.seed(5)
for t in range(3):
    P2 = dict(PTS)
    for l in ['e3', 'e5', 'e6']:
        v = sp.Matrix([sp.Rational(random.randint(-9, 9), 7) for _ in range(3)])
        n = sp.sqrt((v.T * v)[0, 0])
        if n == 0:
            n = 1
        P2[l] = tuple(sp.simplify(x / n) for x in v)
    A2 = gram_auts(gram(P2))
    log(f"  随机中点 {t}: Gram-自同构阶 = {len(A2)} · 等于 S₃? {sorted(A2) == sorted(S3)}")

# L5 · O_h 侧与卦限无关
log()
log("L5 · O_h 在 F₂³ 标号上的像与卦限的关系（读数）")
imgs = {}
for oct_ in product((1, -1), repeat=3):
    perms = set()
    for sigma in permutations(range(3)):
        for signs in product((1, -1), repeat=3):
            # 该元素是否固定该卦限（作为集合）
            img = tuple(signs[k] * oct_[sigma[k]] for k in range(3))
            if img != oct_:
                continue
            perm = [0] * 7
            for l in LBL:
                v = F2[l]
                w = tuple(v[sigma[k]] for k in range(3))   # 符号在 F₂ 上平凡
                perm[IDX[l]] = IDX[inv_F2[w]]
            perms.add(tuple(perm))
    imgs[oct_] = sorted(perms)
sizes = {o: len(v) for o, v in imgs.items()}
allsame = len({tuple(v) for v in imgs.values()}) == 1
log(f"  八个卦限的稳定子在七点上的像，阶 = {sorted(set(sizes.values()))}")
log(f"  八个像是否全同 = {allsame}   （全同 ⟹ 标号层对卦限选择盲，"
    "与 `边界层析:348`「F₂ 无负号 ⟹ 盲于定向」同向）")
log(f"  该像 == 坐标置换 S₃ ? {sorted(list(imgs.values())[0]) == sorted(S3)}")

log()
log("=" * 78)
log("判定")
log("=" * 78)
log(f"  L1 阶 6: {len(A) == 6} · L2 两群相等: {eq} · L3 保线: {ok3}")
if len(A) == 6 and eq and ok3:
    log("  ⟹ 两个 C₃v 在七个 Fano 点上**诱导同一个置换群**（坐标置换 S₃，C₃ 轴 = e₇）。")
    log("  ⟹ `W³ §1.6` 末条 ⚠ 的「同型同阶，等变嵌入未证」可在**七点层**收窄为已证；")
    log("     14 位置／8 卦限的完整等变性**仍开**，本脚本不判。")

with open(OUT_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(_LOG) + "\n")
log(f"\n结果已写入 {OUT_PATH}")
