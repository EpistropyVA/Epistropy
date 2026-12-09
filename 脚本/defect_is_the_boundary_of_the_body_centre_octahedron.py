# -*- coding: utf-8 -*-
"""
缺陷 = 以体心为心的正八面体的边界 —— 「体心不可达」在面复形上的可数形式。

来历（校正：「不是推出 4D，而是通过借用邻居来在 3D 组装 4D」）：
  `Fano—SC协边鞍形流形 W².md` ⟦锚:体对角虚关系 | S⁰常驻判据⟧ 逐字：
    「四条体对角线 = 四个虚关系（S⁰ 借用，不常驻）... 对径对是**虚关系**：
      **读一次征用一位 S⁰，读完归还**。判据：S⁰ 常驻 ⟺ 有一条 1D 线正交穿过该界面。
      体对角要常驻，须有一根实际的第四轴使三轴合一，即 4D；而 4D 核方向已被商掉
      ==> 『体对角只能是虚关系』与『核方向被商掉』是同一判定的两个说法。」
  ==> 第四轴不在场 ==> 体对角只能借 ==> 借的对象是邻居。**4D 不是终点，是被商掉的方向。**

本目录今日已得：
  `what_shape_is_the_defect_seen_from_infinity_results.txt`：
      缺陷 = 每个体心一个闭曲面，χ=2，8 张面，每棱恰 2 面（L=1,2,3 全过）。
      8 张孤面的顶点全为面心位。

待测：那个 χ=2 曲面是不是**恰好**是以体心为心、六个面心位为顶点的正八面体的边界。
若是，则「缺陷是边界（零调）」，填它要的正是**体心那个 3-胞**——而框架逐字写着
「体心不可达 ➔ 强迫推出 4D」（`互洽矩阵 ∂-级联汇流谱`）。

------------------------------------------------------------------------------
预注册（先写后跑，FAIL 照报不改）
------------------------------------------------------------------------------
Y1  孤面集 **逐面相等** 于正八面体 {(±1,0,0),(0,±1,0),(0,0,±1)} 的 8 张面。
Y2  该八面体六顶点的重心 = (0,0,0) = 体心。
Y3  8 张孤面与 8 个卦限一一对应（用顶点和的符号读），且对径配成 **4 对**
    = 四条体对角 = 四个虚关系。
Y4  取每对里「偶数个负号」的四个代表，向量和 = (0,0,0) —— 即 ℤ⁴ 投影定理的
    **核关系**「四体对角和 = 0」（`边界层析 §3.2 v421`）。
Y5  证伪臂：把孤面换成任意 8 张（同一面集里抽），Y1/Y3 应当失败。

辖域：
  * 仅 L=1（单体心）；铺开后的分支结构已在上游脚本测过（每胞一个 χ=2 分支）。
  * 本脚本判「缺陷 = 某个八面体的边界」，**不判**「填这个八面体是否合法」——
    那一格是「体心可不可达」，住框架，不在本脚本。
  * mod 2 记账：`边界层析:348` 逐字「F₂ 无负号 ⟹ 一切 O_h-等变格点记账结构性盲于定向」
    ==> 本脚本同样看不见带号对消，读数只对「集合相等」这一层有效。
"""

import io
import itertools
import random
import sys
from collections import Counter

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
SRC = BASE + "/why_the_rigid_shell_cannot_close_orbit_reading.py"
OUT_PATH = BASE + "/defect_is_the_boundary_of_the_body_centre_octahedron_results.txt"
_LOG = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


src = io.open(SRC, encoding="utf-8").read()
MARK = "print(" + chr(34) + chr(92) + "n[G1]"
ns = {"itertools": itertools, "Counter": Counter}
exec(compile(src[src.index("def f8mul("):src.index(MARK)], SRC, "exec"), ns)
loc_B, FANO_S = ns["loc_B"], ns["FANO_S"]

LOC = [[loc_B(b, x) for x in range(8)] for b in range(8)]
fc = Counter()
for b in range(8):
    for ln in [sorted(L) for L in FANO_S]:
        fc[frozenset(tuple(LOC[b][x][1:]) for x in ln)] += 1
lone = {f for f, v in fc.items() if v == 1}

OCT_V = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
oct_faces = {frozenset([(s1, 0, 0), (0, s2, 0), (0, 0, s3)])
             for s1 in (1, -1) for s2 in (1, -1) for s3 in (1, -1)}

log("=" * 78)
log("defect_is_the_boundary_of_the_body_centre_octahedron")
log("=" * 78)
log(f"Y1 · 孤面数 = {len(lone)} · 正八面体面数 = {len(oct_faces)}")
log(f"Y1 · 孤面集 == 体心八面体的边界 ? **{lone == oct_faces}**")
log(f"Y1 · 八面体顶点集 == 六个面心位 ? "
    f"{set(OCT_V) == set(v for f in oct_faces for v in f)}")

ctr = tuple(sum(v[i] for v in OCT_V) for i in range(3))
log(f"Y2 · 六顶点重心 = {ctr}  (体心 = (0,0,0))  "
    f"{'PASS' if ctr == (0, 0, 0) else 'FAIL'}")

sig = {f: tuple(sum(v[i] for v in f) for i in range(3)) for f in lone}
octs = set(sig.values())
ok3 = len(octs) == 8 and all(all(c in (1, -1) for c in s) for s in octs)
log()
log(f"Y3 · 每张孤面的顶点和 = {sorted(sig.values())}")
log(f"Y3 · 落在 8 个卦限上且互异 ? {ok3}")
pairs = {frozenset((s, tuple(-c for c in s))) for s in octs}
log(f"Y3 · 对径配成 {len(pairs)} 对  (= 四条体对角 = 四个虚关系)  "
    f"{'PASS' if len(pairs) == 4 else 'FAIL'}")

rep = sorted(s for s in octs if sum(1 for c in s if c < 0) % 2 == 0)
ssum = tuple(sum(s[i] for s in rep) for i in range(3))
log()
log(f"Y4 · 偶数个负号的四个代表 = {rep}")
log(f"Y4 · 向量和 = {ssum}   (ℤ⁴ 投影定理的核关系「四体对角和 = 0」)  "
    f"{'PASS' if ssum == (0, 0, 0) else 'FAIL'}")

log()
log("Y5 · 证伪臂：从同一面集里随机抽 8 张")
random.seed(8)
allf = list(fc)
for t in range(3):
    rf = set(random.sample(allf, 8))
    s2 = {tuple(sum(v[i] for v in f) for i in range(3)) for f in rf}
    log(f"  随机 {t}: == 八面体边界? {rf == oct_faces} · "
        f"顶点和落在 8 个互异卦限? {len(s2) == 8 and all(all(c in (1,-1) for c in s) for s in s2)}")

log()
log("=" * 78)
log("判定")
log("=" * 78)
if lone == oct_faces and ctr == (0, 0, 0) and len(pairs) == 4 and ssum == (0, 0, 0):
    log("  ⟹ **缺陷 = ∂(体心八面体)**，即缺陷是一个**边界**（零调）。")
    log("  ⟹ 填它所需的 3-胞就是那个八面体，其心 = 体心。")
    log("  ⟹ 八面体的六个顶点是面心位，各与一个面邻居共享 ==> 该 3-胞横跨六个界面。")
    log("  ⟹ 与 `W²` ⟦锚:体对角虚关系⟧「四条体对角 = 四个虚关系，借一位再归还」逐格对上：")
    log("     8 张面 = 4 对对径 = 四条体对角 = 四次借用，且四代表之和 = 0（核关系）。")

with io.open(OUT_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(_LOG) + "\n")
log(f"\n结果已写入 {OUT_PATH}")
