# -*- coding: utf-8 -*-
"""
「闭合」的两个口径：按拷贝求和的链 vs 按互异面的复形。

起因（「一个 e₇ 能用两种不同的握手方式黏合」＋ `W² §4.5c` 整节读）：
  `W² §4.5c`(1) 逐字：立方体八顶点 = §4.5a 八点，层结构 **1–3–3–1**；
      「**中点层 e₃,e₅,e₆ 系统性不在顶点集：这不是遗漏，是中点层与顶点层
        分属不同的 F₂³ 角色**」
  `W² §4.5c`(3) 逐字：双 Fano 握手 = K₇ 的环面嵌入 = **T²**（14 面、每棱恰 2 面、
      可定向、H_* = (Z, Z², Z)）==> 闭合但 χ=0。
  `W² §4.5c`(4) 逐字：单 Fano 的 H₂ = 0，χ = −7 ==> 单份不闭合。
  `W³ §1.6` 逐字：8 张独属面「全都是同一条 Fano 线 {110,101,011}（三个中点）」
      ==> **孤面属中点层那一种握手**。

口径问题：
  `why_the_rigid_shell_cannot_close_orbit_reading.py` 的 edge_incidence docstring 逐字：
      「W³ §1.6 的『边重数』＝ 含该边的**互异面**数（32 张面 × 3 = 96 个关联）」
  ==> W³ 的「48 条奇棱」数的是**互异面**的关联。
  而**按拷贝求和的 mod-2 2-链**里，24 张共用面各出现 2 次自动抵消，
  剩下的恰是 8 张孤面；本目录 `what_shape_is_the_defect_seen_from_infinity_results.txt`
  已实测那 8 张面**每棱恰属 2 面、χ=2** ==> 其 ∂ = 0。
  ==> **两个口径对「闭不闭合」给相反的答案。**

------------------------------------------------------------------------------
预注册（先写后跑，FAIL 照报不改）
------------------------------------------------------------------------------
Z1  按拷贝求和：8 份 × 7 张 Fano 面，面的重数分布 = {1:8, 2:24}（复现 W³）。
Z2  该 mod-2 链的支集 = 8 张孤面，且 **∂(该链) = 0**（每棱在其中恰属偶数张面）。
Z3  按互异面（32 张各计一次）：∂ 的支集 = **48 条棱**（复现 W³ 的「边重数 {1:48,2:24}」）。
Z4  **差额归属**：∂(24 张共用面) 应当也 = 那 48 条棱（因 ∂(8 张孤面)=0）。
    ==> 48 条奇棱**全部来自共用面**，与孤面无关。
Z5  三个面集的 χ 并排：8 张孤面（八面体）· 24 张共用面 · 32 张全体。
    预注册：孤面 χ=2（S²）。其余两个不预设。
Z6  证伪臂：把「拷贝」打乱（每份随机换一条 Fano 线集），Z2 应当失败
    ——即 ∂ 不再为 0，从而「链闭合」不是任何摆法都有的平凡性质。

辖域：
  * 全部 mod 2；`边界层析:348` 逐字「F₂ 无负号 ⟹ 结构性盲于定向」。
  * 本脚本**不判**哪个口径「才对」——两个口径回答两个不同的问句，
    判定哪个承重是框架判断，不是计算。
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
OUT_PATH = BASE + "/two_accountings_of_closure_chain_vs_complex_results.txt"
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
FANO_L = [sorted(L) for L in FANO_S]


def faces_by_copy(linesets=None):
    fc = Counter()
    for b in range(8):
        lb = LOC[b]
        for ln in (linesets[b] if linesets else FANO_L):
            fc[frozenset(tuple(lb[x][1:]) for x in ln)] += 1
    return fc


def boundary(faces):
    """faces: 可迭代的面（各计一次）。返回 棱->该棱被多少张面含 的 Counter。"""
    ec = Counter()
    for f in faces:
        a, b_, c = sorted(f)
        ec[(a, b_)] += 1
        ec[(a, c)] += 1
        ec[(b_, c)] += 1
    return ec


def chi(faces):
    vs = set()
    for f in faces:
        vs |= set(f)
    ec = boundary(faces)
    return len(vs) - len(ec) + len(faces), len(vs), len(ec)


log("=" * 78)
log("two_accountings_of_closure_chain_vs_complex")
log("=" * 78)

fc = faces_by_copy()
mult = Counter(fc.values())
log(f"Z1 · 按拷贝求和的面重数分布 = {dict(sorted(mult.items()))}  (期望 {{1:8, 2:24}})")
log(f"Z1: {'PASS' if dict(mult) == {1: 8, 2: 24} else 'FAIL'}")

lone = [f for f, v in fc.items() if v % 2]
shared = [f for f, v in fc.items() if v % 2 == 0]
log()
log(f"Z2 · mod-2 链的支集 = {len(lone)} 张面")
eb = boundary(lone)
odd_in_lone = [e for e, v in eb.items() if v % 2]
log(f"Z2 · 该链的 ∂（在其中属奇数张面的棱）= {len(odd_in_lone)} 条  "
    f"· 棱重数分布 = {dict(sorted(Counter(eb.values()).items()))}")
log(f"Z2 · **∂(按拷贝求和的链) = 0** ? {'是' if not odd_in_lone else '否'}   "
    f"{'PASS' if not odd_in_lone else 'FAIL'}")

log()
ea = boundary(list(fc))
odd_all = [e for e, v in ea.items() if v % 2]
log(f"Z3 · 按互异面（{len(fc)} 张各计一次）：奇棱 = {len(odd_all)} 条  "
    f"· 边重数分布 = {dict(sorted(Counter(ea.values()).items()))}  (W³: {{1:48, 2:24}})")
log(f"Z3: {'PASS' if len(odd_all) == 48 else 'FAIL'}")

es = boundary(shared)
odd_sh = [e for e, v in es.items() if v % 2]
log()
log(f"Z4 · ∂(24 张共用面) 的奇棱 = {len(odd_sh)} 条 · 与 Z3 的 48 条**逐条相同** ? "
    f"{set(odd_sh) == set(odd_all)}")
log(f"Z4: {'PASS —— 48 条奇棱全部来自共用面，与孤面无关' if set(odd_sh) == set(odd_all) else 'FAIL'}")

log()
log("Z5 · 三个面集的 χ")
for name, fs in (("8 张孤面（中点层握手）", lone),
                 ("24 张共用面（顶点层握手）", shared),
                 ("32 张全体", list(fc))):
    c, v, e = chi(fs)
    log(f"  {name:<26} F={len(fs):3d} V={v:3d} E={e:3d} χ={c:4d}")

log()
log("Z6 · 证伪臂：每份拷贝换一组随机七线")
random.seed(45)
allline = [sorted(t) for t in itertools.combinations(range(1, 8), 3)]
for t in range(3):
    ls = [random.sample(allline, 7) for _ in range(8)]
    fc2 = faces_by_copy(ls)
    lone2 = [f for f, v in fc2.items() if v % 2]
    e2 = boundary(lone2)
    od2 = sum(1 for v in e2.values() if v % 2)
    log(f"  随机 {t}: mod-2 支集 {len(lone2):3d} 张 · ∂ 的奇棱 {od2:3d} 条 · "
        f"∂=0 ? {od2 == 0}")
log("  （∂≠0 ⟹ Z2 的 ∂=0 不是任何摆法都有的平凡性质）")

with io.open(OUT_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(_LOG) + "\n")
log(f"\n结果已写入 {OUT_PATH}")
