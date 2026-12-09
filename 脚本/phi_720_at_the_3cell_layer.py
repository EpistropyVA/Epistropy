# -*- coding: utf-8 -*-
"""
3-胞层的 720-φ 全扫：闭合必须发生的那一层，此前只有单点读数。

树里的现状（`Fano—SC协边流形 W³.md §1.6` 逐字）：
  * 「**本摆法下**加入乘法孪生仍不闭合（64 张奇重数面）」—— **单点读数，只测了典范 φ**。
  * 「闭合**必须**来自 3-胞，而这现在有读数支持 ... 缺口可数 —— 48 条重数 1 的边 ＋ 8 个孤面」
  * 两层对照表：刚性 · T 那一行 = 3-胞层，互异面 88、3-胞层奇面 64。
  ==> 2-胞层已有全扫（0/720，本目录 `phi_720_stabiliser_by_odd_edge_bucket_results.txt`
      复现其取值谱 {12:216, 36:288, 48:144, 60:72}），**3-胞层没有**。

今日已得（本目录）：
  `face_set_stabiliser_drops_by_two_at_the_3cell_layer_results.txt`
      典范摆法下 Stab_{O_h}(T 面集) = **24** = {±1}³ ⋊ A₃，
      而 Stab_{O_h}(FANO 面集) = 48。掉的一半是 sgn（定向）。
  `phi_720_stabiliser_by_odd_edge_bucket_results.txt`
      全部 |Stab| 都是 8 的倍数（符号翻转恒在）
      ==> |Stab| = 8·|Stab ∩ S₃|，|Stab ∩ S₃| ∈ {1,2,3,6}
      ==> 3-胞层的「满锁」是 **24**（A₃），不是 48。

------------------------------------------------------------------------------
预注册（先写后跑，FAIL 照报不改）
------------------------------------------------------------------------------
R0  复现闸：恒等 φ 在 3-胞层给 互异面 88 · 奇面 64 · |Stab(T 面集)| = 24。
R1  **主问**：720 个合锁 φ 里，奇面 = 0 的有几个？
    预注册**预期 0 个**（即全扫后判死仍成立）。若出现非零个，则
    `W³ §1.6`「不闭合」的辖域须从「全部摆法」收窄到「典范摆法」，照报。
R2  交叉表：3-胞层奇面档 × |Stab_{O_h}(T 面集)|。
R3  过 C₃ 锁（|Stab| >= 24）的 φ 里，奇面的**最小值**是多少。
    ⚠ 这一格是 2-胞层那张表的同位：那里 12 档的上限 16 < 24 ==> 最优档全被锁挡掉。
    本层是否同构，**不预设**。
R4  联合读数（非主张）：同一个 φ 的 (2-胞层奇棱, 3-胞层奇面) 二维分布。
    两层互不蕴含已由 `W³ §1.6` 在 mod2/刚性对照上测过；本行给刚性层内的形式。
R5  证伪臂：720 个随机**不合锁** φ 的奇面分布。若不合锁里出现奇面 0 而合锁里没有，
    则「角度锁」与「3-胞层闭合」方向相反，那是一条强读数，照报。

辖域：
  * 「闭合」在本脚本取树自己的可数形式：**跨拷贝重数为奇的互异面数 = 0**。
    不重新论证该定义（`W³ §1.6` 表头逐字「3-胞层奇面」）。
  * O_h 在 14 位上 = 带符号坐标置换，48 元穷举，精确整数。
"""

import io
import itertools
import random
import sys
from collections import Counter, defaultdict

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
SRC = BASE + "/why_the_rigid_shell_cannot_close_orbit_reading.py"
OUT_PATH = BASE + "/phi_720_at_the_3cell_layer_results.txt"
_LOG = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


src = io.open(SRC, encoding="utf-8").read()
ns = {"itertools": itertools, "Counter": Counter}
exec(compile(src[src.index("def f8mul("):src.index("print(\"\\n[G1]")], SRC, "exec"), ns)
loc_B, FANO_S, T, wt = ns["loc_B"], ns["FANO_S"], ns["T"], ns["wt"]
faces_of, edge_incidence = ns["faces_of"], ns["edge_incidence"]

MID = [x for x in range(8) if wt(x) == 2]
REST = [x for x in range(8) if wt(x) != 2]
PERMS = list(itertools.permutations(range(3)))
OH = [(s, p) for s in itertools.product((1, -1), repeat=3) for p in PERMS]


def act(g, L):
    s, p = g
    return (L[0],) + tuple(s[k] * L[1 + p[k]] for k in range(3))


def stab_of(S):
    return sum(1 for g in OH if {frozenset(act(g, L) for L in f) for f in S} == S)


def analyse(phi):
    FcT = Counter(f for b in range(8) for f in faces_of(b, loc_B, phi=phi, faceset=T))
    oddF = sum(1 for v in FcT.values() if v % 2)
    stT = stab_of(set(FcT))
    Fc = Counter(f for b in range(8) for f in faces_of(b, loc_B, phi=phi))
    oddE = sum(1 for v in edge_incidence(list(Fc)).values() if v % 2)
    return len(FcT), oddF, stT, oddE


PHIS = []
for mp in itertools.permutations(MID):
    for rp in itertools.permutations(REST):
        phi = [0] * 8
        for a, b in zip(MID, mp):
            phi[a] = b
        for a, b in zip(REST, rp):
            phi[a] = b
        PHIS.append(phi)

log("=" * 78)
log("phi_720_at_the_3cell_layer")
log("=" * 78)
log(f"合锁 φ 个数 = {len(PHIS)} (720)")

n0, o0, s0, e0 = analyse(list(range(8)))
log()
log(f"R0 · 恒等 φ: 互异面 {n0} (88) · 奇面 {o0} (64) · |Stab(T)| {s0} (24) · 2-胞层奇棱 {e0} (48)")
log(f"R0: {'PASS' if (n0, o0, s0) == (88, 64, 24) else 'FAIL'}")

table = defaultdict(Counter)
oddF_dist = Counter()
joint = Counter()
nfaces = Counter()
for phi in PHIS:
    nF, oF, st, oE = analyse(phi)
    oddF_dist[oF] += 1
    table[oF][st] += 1
    joint[(oE, oF)] += 1
    nfaces[nF] += 1

log()
log(f"R1 · 3-胞层奇面分布 = {dict(sorted(oddF_dist.items()))}")
log(f"     互异面数分布 = {dict(sorted(nfaces.items()))}")
zero = oddF_dist.get(0, 0)
log(f"R1 · 奇面 = 0 的 φ 个数 = **{zero}**  (预注册预期 0)")
log(f"R1: {'PASS' if zero == 0 else 'FAIL（照报——判死的辖域须收窄到典范摆法）'}")

log()
log("=" * 78)
log("R2 · 交叉表：3-胞层奇面 × |Stab_{O_h}(T 面集)|")
log("=" * 78)
allst = sorted({s for c in table.values() for s in c})
log("  奇面 |  " + "  ".join(f"St={s:<3d}" for s in allst) + " |  合计")
for oF in sorted(table):
    row = table[oF]
    log(f"  {oF:4d} |  " + "  ".join(f"{row.get(s,0):5d} " for s in allst) +
        f" |  {sum(row.values()):5d}")

passing = {oF: sum(c for s, c in table[oF].items() if s >= 24) for oF in sorted(table)}
passing = {k: v for k, v in passing.items() if v}
log()
log(f"R3 · 过 C₃ 锁（|Stab| >= 24）的 φ，按奇面档分: {passing}")
if passing:
    log(f"R3 · 过锁者的最小奇面 = **{min(passing)}**  ·  全体最小奇面 = {min(oddF_dist)}")
    log(f"     锁是否挡掉了最优档: {'是' if min(passing) > min(oddF_dist) else '否'}"
        "   （2-胞层那张表里是「是」）")

log()
log("R4 · 联合分布 (2-胞层奇棱, 3-胞层奇面) —— 读数，非主张")
for k in sorted(joint):
    log(f"     {k} : {joint[k]}")

log()
log("=" * 78)
log("R5 · 证伪臂：720 个随机不合锁 φ")
log("=" * 78)
random.seed(3720)
rf = Counter()
tries = 0
while sum(rf.values()) < 720 and tries < 6000:
    tries += 1
    phi = list(range(8))
    random.shuffle(phi)
    if set(phi[m] for m in MID) == set(MID):
        continue
    _n, oF, _s, _e = analyse(phi)
    rf[oF] += 1
log(f"  不合锁 φ {sum(rf.values())} 个 · 奇面分布 = {dict(sorted(rf.items()))}")
log(f"  不合锁里奇面 = 0 的个数 = {rf.get(0,0)}")
log(f"R5 · 合锁与不合锁在「能否闭合」上方向一致: "
    f"{'是（两边都无 0）' if rf.get(0,0) == 0 and zero == 0 else '否——照报，这是强读数'}")

with io.open(OUT_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(_LOG) + "\n")
log(f"\n结果已写入 {OUT_PATH}")
