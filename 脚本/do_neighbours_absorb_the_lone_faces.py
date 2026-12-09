# -*- coding: utf-8 -*-
"""
把胞铺开：邻居吃不吃得掉那 8 张孤面。

问句的来历（`Fano—SC协边鞍形流形 W².md:433` 逐字）：
  「⚠ 本节的两个读法分属两侧：『无穷平铺』＝ 同维 · 『多片合成 W³』＝ 跨维。
    两者是不同机制，不得当一件事说。**缺的判断：补上缺陷的是邻居还是上一层。**」

本目录今日已得：
  `full_8factorial_scan_3cell_closure_results.txt`：全 8! 重标号里
      3-胞层闭合 **0/40320** ==> 「让胞自己换标号补上」这一支死掉。
  ==> 上面那条二选一回到真正的二选一，本脚本测**同维（邻居）**那一支。

几何线索（读 loc_B 的输出得到，非事后）：
  位置全是整数向量：8 个 (±1,±1,±1)（立方体顶点）＋ 6 个 (±1,0,0) 型（面心）。
  相邻体心相距 (2,0,0) ==> **面心位恰是两个相邻体心的中点 = 胞与胞的交界**。
  而 `W³ §1.6` 逐字：8 张独属面「顶点是三个面轴」==> **孤面全部坐在交界上**。

铺法：体心取 2Z³ 的一个 L×L×L 块，每个体心放一份完整的 8-拷贝刚性壳，
      位置按体心平移成**绝对整数坐标**，面 = 绝对位置的三元组，跨胞同面自动合并。

------------------------------------------------------------------------------
预注册（先写后跑，FAIL 照报不改）
------------------------------------------------------------------------------
W0  复现闸（L=1，单胞）：FANO 面集 32 张互异 · 2-胞层奇棱 48 ·
    T 面集 88 张互异 · 3-胞层奇面 64。
W1  **孤面定位**：单胞里重数为 1 的 FANO 面恰 8 张，且它们的三个顶点**全是面心位**
    （即交界位）。预期 PASS —— 这是 `W³ §1.6` 那句的独立复现。
W2  **主问**：L=2,3 铺开后，**内部**体心贡献的孤面还在不在？
    可数形式：报每个 L 的「全部奇重数面数」与「奇面数 / 体心数」。
    * 若邻居能吃掉 ==> 奇面数应当**不随体积线性增长**，比值随 L 下降（趋于面效应）。
    * 若吃不掉 ==> 比值稳定在 8（每胞 8 张），线性增长。
    **预注册：预期比值稳定在 8（吃不掉）**，理由：相邻体心的面心位虽共享，
      但两胞的面各自还有两个顶点落在**各自的**顶点位上，三元组不可能相同。
    若比值下降，则邻居确实吃掉了，预注册被推翻，照报——那将是本条线的答案。
W3  读数：跨胞**共享的位置**数与共享的**面**数（L=2），以及 2-胞层奇棱的同款比值。
W4  证伪臂：把邻居体心的壳整体绕自身转一个 A₃ 元素（不改变单胞读数），
    W2 的比值若改变，则「铺开」的读数依赖相邻胞的相对取向，须同句写明取向约定。

辖域：
  * 「孤面／奇面」取树的可数形式：跨拷贝（现在含跨胞）重数为奇的互异面。
  * 本脚本只测**同维平铺**那一支；跨维（∂₃ 吸收／χ=2 协边壳）不在本脚本。
  * 边界效应未扣除，故按「比值随 L 的走向」读，不按单个 L 的绝对值读。
"""

import io
import itertools
import sys
from collections import Counter

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
SRC = BASE + "/why_the_rigid_shell_cannot_close_orbit_reading.py"
OUT_PATH = BASE + "/do_neighbours_absorb_the_lone_faces_results.txt"
_LOG = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


src = io.open(SRC, encoding="utf-8").read()
ns = {"itertools": itertools, "Counter": Counter}
exec(compile(src[src.index("def f8mul("):src.index("print(\"\\n[G1]")], SRC, "exec"), ns)
loc_B, FANO_S, T = ns["loc_B"], ns["FANO_S"], ns["T"]

LOC = [[loc_B(b, x) for x in range(8)] for b in range(8)]
FANO_L = [sorted(L) for L in FANO_S]
T_L = [sorted(L) for L in T]


def absolute(center, L):
    """位置 ('d'/'a', v) ＋ 体心 -> 绝对整数坐标。"""
    return tuple(c + t for c, t in zip(center, L[1:]))


def build(Lsize, faceset, rot=None):
    """Lsize^3 个体心（间距 2），返回 面->重数 的 Counter 与 位置->出现胞数。"""
    fc = Counter()
    pos_cells = {}
    centers = [(2 * i, 2 * j, 2 * k)
               for i in range(Lsize) for j in range(Lsize) for k in range(Lsize)]
    for ci, ctr in enumerate(centers):
        ph = rot(ctr) if rot else list(range(8))
        for b in range(8):
            lb = LOC[b]
            for ln in faceset:
                f = frozenset(absolute(ctr, lb[ph[i]]) for i in ln)
                fc[f] += 1
        for b in range(8):
            for x in range(8):
                pos_cells.setdefault(absolute(ctr, LOC[b][x]), set()).add(ci)
    return fc, pos_cells, len(centers)


def edges_odd(fc):
    ec = Counter()
    for f in fc:
        a, b_, c = sorted(f)
        ec[(a, b_)] += 1
        ec[(a, c)] += 1
        ec[(b_, c)] += 1
    return sum(1 for v in ec.values() if v & 1)


log("=" * 78)
log("do_neighbours_absorb_the_lone_faces")
log("=" * 78)

fc1, pc1, n1 = build(1, FANO_L)
ft1, _, _ = build(1, T_L)
oddE1 = edges_odd(fc1)
oddF1 = sum(1 for v in ft1.values() if v & 1)
log(f"W0 · 单胞: FANO 互异 {len(fc1)} (32) · 2-胞层奇棱 {oddE1} (48) · "
    f"T 互异 {len(ft1)} (88) · 3-胞层奇面 {oddF1} (64)")
log(f"W0: {'PASS' if (len(fc1), oddE1, len(ft1), oddF1) == (32, 48, 88, 64) else 'FAIL'}")

lone = [f for f, v in fc1.items() if v == 1]
allface = all(all(sum(1 for c in p if c != 0) == 1 for p in f) for f in lone)
log()
log(f"W1 · 单胞里重数 1 的 FANO 面 = {len(lone)} 张 (期望 8)")
log(f"     它们的顶点是否全为面心位（恰一个坐标非零）: {allface}")
log(f"W1: {'PASS' if len(lone) == 8 and allface else 'FAIL'}")
if lone:
    log(f"     样本: {sorted(sorted(f) for f in lone)[0]}")

log()
log("=" * 78)
log("W2 · 铺开：奇面数随体心数怎么走")
log("=" * 78)
log(f"  {'L':>2} {'体心数':>6} | {'FANO 互异':>10} {'奇重数面':>9} {'每胞':>7} |"
    f" {'2胞层奇棱':>10} {'每胞':>7}")
ratios = []
for Lsize in (1, 2, 3):
    fc, pc, nc = build(Lsize, FANO_L)
    odd = sum(1 for v in fc.values() if v & 1)
    oe = edges_odd(fc)
    ratios.append(odd / nc)
    log(f"  {Lsize:2d} {nc:6d} | {len(fc):10d} {odd:9d} {odd/nc:7.2f} |"
        f" {oe:10d} {oe/nc:7.2f}")
log(f"  每胞奇面比值序列 = {[round(r,3) for r in ratios]}")
flat = all(abs(r - ratios[0]) < 1e-9 for r in ratios)
log(f"W2 预注册（比值稳定在 8，即吃不掉）: {'PASS' if flat and abs(ratios[0]-8) < 1e-9 else 'FAIL（照报）'}")
if not flat:
    log("  >>> 比值随 L 变化 ⟹ 邻居**确实**改变了缺陷账，预注册被推翻。")

log()
log("W3 · 跨胞共享（L=2）")
fc2, pc2, nc2 = build(2, FANO_L)
shared_pos = sum(1 for p, s in pc2.items() if len(s) > 1)
log(f"  位置总数 {len(pc2)} · 被 >1 个胞占用的位置 {shared_pos}")
mult = Counter(len(s) for s in pc2.values())
log(f"  位置被占用胞数的分布 = {dict(sorted(mult.items()))}")
fmul = Counter(fc2.values())
log(f"  面重数分布 = {dict(sorted(fmul.items()))}")

log()
log("W4 · 证伪臂：把每个体心的壳按 A₃ 元素各自旋转")
A3 = [(0, 1, 2), (1, 2, 0), (2, 0, 1)]
lab = ns["lab"]
inv_lab = {v: k for k, v in lab.items()}


def rot_of(ctr):
    sg = A3[(ctr[0] // 2 + ctr[1] // 2 + ctr[2] // 2) % 3]
    return [inv_lab[tuple(lab[x][sg[k]] for k in range(3))] for x in range(8)]


for Lsize in (1, 2):
    fc, _, nc = build(Lsize, FANO_L, rot=rot_of)
    odd = sum(1 for v in fc.values() if v & 1)
    log(f"  L={Lsize}: 奇面 {odd} · 每胞 {odd/nc:.2f}")
log("  （与 W2 同列比较：变了 ⟹ 读数依赖相邻胞取向，须写明约定）")

with io.open(OUT_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(_LOG) + "\n")
log(f"\n结果已写入 {OUT_PATH}")
