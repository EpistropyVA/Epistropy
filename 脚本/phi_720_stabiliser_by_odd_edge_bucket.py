# -*- coding: utf-8 -*-
"""
720 个合锁 φ：奇棱档位 × O_h 稳定子阶的交叉表。

背景与它要替掉的东西：
  v531 逐字：「那 216 个给 12 条奇棱的 φ 过不过 W³ 的对称锁 ——
    缺的判断：我把对称锁操作化成『面集在 C₃v 下不变』，实测那 216 个稳定子只 1 或 2、
    一个都不过，过满锁的只有 36 档与 48 档各 24 个；但该操作化与 W³ 原锁未证等价」
  本目录 `face_set_stabiliser_drops_by_two_at_the_3cell_layer_results.txt`（今日）：
    **典范摆法**的 FANO 面集（32 张）在 O_h 里的稳定子 = **48，即整个 O_h**；
    随机 32 张面集的稳定子阶实测为 1（5/5）。
  ==> 「C₃v(阶 6) 下不变」这把尺子**比典范摆法实际满足的条件弱**（6 << 48）。
      用比对象本身弱的条件去筛，筛出的「过/不过」不承载原锁的意思。

本脚本不再选尺子，**把尺子变成读数**：全部 720 个合锁 φ，逐个算
  (2-胞层奇棱数, |Stab_{O_h}(互异面集)|) 的交叉表。锁定在哪一档，看完表再判。

φ 的定义（`W³ §1.6` 逐字「角度锁要求三个中点标号去面轴，合锁的 φ 恰 3!·5! = 720 个」）：
  φ 是 8 个 F₂³ 标号上的置换，且保持三个 wt=2 点（中点）的集合 ==> 3!·5! = 720。
构造逐字复用 `why_the_rigid_shell_cannot_close_orbit_reading.py`（标号陷阱，不自建）。

------------------------------------------------------------------------------
预注册（先写后跑，FAIL 照报不改）
------------------------------------------------------------------------------
Q0  复现闸：720 个 φ 的奇棱分布 = {12:216, 36:288, 48:144, 60:72}
    （v531 逐字；亦即 `W³ §1.6` 的 0/720 那一格的取值谱）。
Q1  复现闸：恒等 φ 给奇棱 48，且 |Stab| = 48。
Q2  **主产出**：奇棱档 × |Stab| 的完整交叉表。**不预设锁**。
Q3  预注册（复现上一会话）：12 档的 216 个里，|Stab| 的最大值 <= 2。
Q4  预注册：|Stab| 取到 48 的 φ 个数，以及它们落在哪些档。
    上一会话报「过满锁的只有 36 档与 48 档各 24 个」，**那把尺子是 C₃v(6)**；
    本脚本用的是 |Stab| 本身，两者不是同一个量 —— 若数字撞上 24，
    **不得当作复现**，须同句写明尺子不同。
Q5  证伪臂：随机取 720 个**不合锁**的 φ（不保中点集），其 |Stab| 分布应当更差
    （最大值更小、48 的个数为 0）。若不差，则「合锁」这一条件对稳定子无贡献。

辖域：
  * 面集取 FANO（7 线/份，2-胞层），与奇棱读数同层 —— 3-胞层的 T 面集不在本脚本。
  * O_h 在 14 位上 = 带符号坐标置换，48 元穷举，精确整数。
  * 本脚本产枚举，不产锁的定义。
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
OUT_PATH = BASE + "/phi_720_stabiliser_by_odd_edge_bucket_results.txt"
_LOG = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


src = io.open(SRC, encoding="utf-8").read()
ns = {"itertools": itertools, "Counter": Counter}
exec(compile(src[src.index("def f8mul("):src.index("print(\"\\n[G1]")], SRC, "exec"), ns)
loc_B, FANO_S, wt = ns["loc_B"], ns["FANO_S"], ns["wt"]
faces_of, edge_incidence = ns["faces_of"], ns["edge_incidence"]

MID = [x for x in range(8) if wt(x) == 2]
REST = [x for x in range(8) if wt(x) != 2]
log("=" * 78)
log("phi_720_stabiliser_by_odd_edge_bucket")
log("=" * 78)
log(f"中点（wt=2）标号 = {MID} (3 个) · 其余 = {REST} (5 个)")

PERMS = list(itertools.permutations(range(3)))
OH = [(s, p) for s in itertools.product((1, -1), repeat=3) for p in PERMS]


def act(g, L):
    s, p = g
    return (L[0],) + tuple(s[k] * L[1 + p[k]] for k in range(3))


def analyse(phi):
    Fc = Counter(f for b in range(8) for f in faces_of(b, loc_B, phi=phi))
    S = set(Fc)
    Ec = edge_incidence(list(Fc))
    odd = sum(1 for v in Ec.values() if v % 2)
    st = sum(1 for g in OH
             if {frozenset(act(g, L) for L in f) for f in S} == S)
    return odd, st, len(S)


# 合锁 φ：保中点集
PHIS = []
for mp in itertools.permutations(MID):
    for rp in itertools.permutations(REST):
        phi = [0] * 8
        for a, b in zip(MID, mp):
            phi[a] = b
        for a, b in zip(REST, rp):
            phi[a] = b
        PHIS.append(phi)
log(f"合锁 φ 个数 = {len(PHIS)}  (期望 3!·5! = 720)")

ident = list(range(8))
o0, s0, n0 = analyse(ident)
log()
log(f"Q1 · 恒等 φ: 奇棱 = {o0} (期望 48) · |Stab| = {s0} (期望 48) · 互异面 = {n0} (期望 32)")
log(f"Q1: {'PASS' if (o0, s0) == (48, 48) else 'FAIL'}")

table = defaultdict(Counter)
bucket = Counter()
for phi in PHIS:
    odd, st, _ = analyse(phi)
    bucket[odd] += 1
    table[odd][st] += 1

log()
log(f"Q0 · 奇棱分布 = {dict(sorted(bucket.items()))}")
exp = {12: 216, 36: 288, 48: 144, 60: 72}
log(f"Q0: {'PASS' if dict(bucket) == exp else 'FAIL'}   (期望 {exp})")

log()
log("=" * 78)
log("Q2 · 交叉表：奇棱档 × |Stab_{O_h}(面集)|")
log("=" * 78)
allst = sorted({s for c in table.values() for s in c})
log("  奇棱 |  " + "  ".join(f"St={s:<3d}" for s in allst) + " |  合计")
for odd in sorted(table):
    row = table[odd]
    log(f"  {odd:4d} |  " + "  ".join(f"{row.get(s,0):5d} " for s in allst) +
        f" |  {sum(row.values()):5d}")

mx12 = max(table[12]) if 12 in table else None
log()
log(f"Q3 · 12 档（{bucket[12]} 个）的 |Stab| 最大值 = {mx12}  (上一会话报「只 1 或 2」)")
log(f"Q3: {'PASS' if mx12 is not None and mx12 <= 2 else 'FAIL（照报）'}")

n48 = {odd: table[odd].get(48, 0) for odd in sorted(table)}
log()
log(f"Q4 · |Stab| = 48（满 O_h）的 φ，按档分: {n48}  合计 {sum(n48.values())}")
log("     ⚠ 上一会话的「各 24 个」用的尺子是『C₃v(6) 下不变』，与本表的 |Stab|"
    " **不是同一个量**；数字若撞上 24 不得当复现。")
# 同时按「含 C₃v」这把旧尺子算一遍，好让两把尺子并排
C3V = [g for g in OH if g[0] == (1, 1, 1)]          # 纯坐标置换，即卦限 (+,+,+) 的稳定子
log(f"     旧尺子对照（稳定子 ⊇ 卦限稳定子 C₃v，|C₃v| = {len(C3V)}）:")
old = Counter()
for phi in PHIS:
    Fc = Counter(f for b in range(8) for f in faces_of(b, loc_B, phi=phi))
    S = set(Fc)
    if all({frozenset(act(g, L) for L in f) for f in S} == S for g in C3V):
        odd = sum(1 for v in edge_incidence(list(Fc)).values() if v % 2)
        old[odd] += 1
log(f"     过旧尺子的 φ，按档分: {dict(sorted(old.items()))}")

log()
log("=" * 78)
log("Q5 · 证伪臂：720 个随机不合锁 φ")
log("=" * 78)
random.seed(720)
rb, rs = Counter(), Counter()
tries = 0
while sum(rb.values()) < 720 and tries < 5000:
    tries += 1
    phi = list(range(8))
    random.shuffle(phi)
    if set(phi[m] for m in MID) == set(MID):
        continue                      # 跳过恰好合锁的
    odd, st, _ = analyse(phi)
    rb[odd] += 1
    rs[st] += 1
log(f"  不合锁 φ {sum(rb.values())} 个 · 奇棱分布 = {dict(sorted(rb.items()))}")
log(f"  |Stab| 分布 = {dict(sorted(rs.items()))} · 最大值 = {max(rs)}"
    f" · 取到 48 的个数 = {rs.get(48,0)}")
log(f"Q5 · 合锁条件对稳定子有贡献: "
    f"{'PASS' if rs.get(48,0) < sum(n48.values()) or max(rs) < 48 else 'FAIL（照报）'}")

with io.open(OUT_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(_LOG) + "\n")
log(f"\n结果已写入 {OUT_PATH}")
