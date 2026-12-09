# -*- coding: utf-8 -*-
"""
3-胞层的全 8! 扫描：有没有任何重标号使它闭合。

为什么要做：
  `Fano—SC协边流形 W³.md §1.6` 逐字对 **2-胞层**做过全扫——
    「全部 8! 个 φ 直算，**1344 个**使 2-胞层闭合（奇棱 0）；但角度锁要求三个中点标号
      去面轴，那 1344 个中保权类的为 0 ... ⟹ 判死成立，分母改写为 720。」
  对 **3-胞层**则只有单点读数：「本摆法下加入乘法孪生仍不闭合（64 张奇重数面）」。
  本目录 `phi_720_at_the_3cell_layer_results.txt`（今日）把它扩到 720 个合锁 φ（0/720），
  且证伪臂里**不合锁**的随机 720 个抽到奇面最小 32 —— **抽样非穷举**。
  ==> 缺的就是这一次全扫。

------------------------------------------------------------------------------
预注册（先写后跑，FAIL 照报不改）
------------------------------------------------------------------------------
U0  复现闸：恒等 φ 给 3-胞层奇面 64；2-胞层奇棱 48。
U1  复现闸（取自 `W³ §1.6` 逐字）：全 8! 里 **2-胞层奇棱 = 0** 的 φ 恰 **1344** 个。
    —— 这一格是本脚本与树的对账口；不过则本脚本的 φ 枚举与树的不是同一个对象。
U2  **主问**：全 8! 里 3-胞层奇面 = 0 的 φ 有几个？
    预注册**预期 0**。若非零，则 `W³` 的「3-胞层不闭合」判定须整条重写，照报。
U3  读数：3-胞层奇面的全局最小值与达成个数；并报这些 φ 里有几个合锁（保中点集）。
U4  读数：2-胞层闭合的那 1344 个 φ，它们的 3-胞层奇面分布。
    ⚠ 这一栏回答「一层闭合会不会带动另一层」——`W³` 逐字「两层互不蕴含」
      是在 mod2/刚性对照上测的，**刚性层内的形式没测过**。

辖域：
  * φ = 8 个 F₂³ 标号上的任意置换（8! = 40320），不加角度锁；合锁与否单列。
  * 「闭合」取树自己的可数形式：跨拷贝重数为奇的互异面数 = 0。
  * 本脚本不算 O_h 稳定子（那一栏住 `phi_720_at_the_3cell_layer`），只算两层读数。
"""

import io
import itertools
import sys
import time
from collections import Counter

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
SRC = BASE + "/why_the_rigid_shell_cannot_close_orbit_reading.py"
OUT_PATH = BASE + "/full_8factorial_scan_3cell_closure_results.txt"
_LOG = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


src = io.open(SRC, encoding="utf-8").read()
ns = {"itertools": itertools, "Counter": Counter}
exec(compile(src[src.index("def f8mul("):src.index("print(\"\\n[G1]")], SRC, "exec"), ns)
loc_B, FANO_S, T, wt = ns["loc_B"], ns["FANO_S"], ns["T"], ns["wt"]

MID = frozenset(x for x in range(8) if wt(x) == 2)

# 预计算：loc_B(b, x) 对全部 (b,x)，以及线的成员表
LOC = [[loc_B(b, x) for x in range(8)] for b in range(8)]
FANO_L = [sorted(L) for L in FANO_S]
T_L = [sorted(L) for L in T]


def scan(phi):
    """返回 (2-胞层奇棱数, 3-胞层奇面数)。"""
    fc = Counter()
    for b in range(8):
        lb = LOC[b]
        for L in FANO_L:
            fc[frozenset((lb[phi[L[0]]], lb[phi[L[1]]], lb[phi[L[2]]]))] += 1
    ec = Counter()
    for f in fc:
        a, b_, c = sorted(f)
        ec[(a, b_)] += 1
        ec[(a, c)] += 1
        ec[(b_, c)] += 1
    oddE = sum(1 for v in ec.values() if v & 1)

    ft = Counter()
    for b in range(8):
        lb = LOC[b]
        for L in T_L:
            ft[frozenset((lb[phi[L[0]]], lb[phi[L[1]]], lb[phi[L[2]]]))] += 1
    oddF = sum(1 for v in ft.values() if v & 1)
    return oddE, oddF


log("=" * 78)
log("full_8factorial_scan_3cell_closure")
log("=" * 78)
e0, f0 = scan(list(range(8)))
log(f"U0 · 恒等 φ: 2-胞层奇棱 {e0} (48) · 3-胞层奇面 {f0} (64)")
log(f"U0: {'PASS' if (e0, f0) == (48, 64) else 'FAIL'}")

t0 = time.time()
distE, distF = Counter(), Counter()
closeE = []            # 2-胞层闭合的 φ
zeroF = []             # 3-胞层闭合的 φ
minF, minF_list = None, []
joint_closeE = Counter()
for phi in itertools.permutations(range(8)):
    oddE, oddF = scan(phi)
    distE[oddE] += 1
    distF[oddF] += 1
    if oddE == 0:
        closeE.append(phi)
        joint_closeE[oddF] += 1
    if oddF == 0:
        zeroF.append(phi)
    if minF is None or oddF < minF:
        minF, minF_list = oddF, [phi]
    elif oddF == minF:
        minF_list.append(phi)
log(f"  扫完 {sum(distE.values())} 个 φ，用时 {time.time()-t0:.1f}s")

log()
log(f"U1 · 2-胞层奇棱 = 0 的 φ 个数 = **{len(closeE)}**  (W³ 逐字: 1344)")
log(f"U1: {'PASS' if len(closeE) == 1344 else 'FAIL'}")
log(f"     2-胞层奇棱分布（前几档）= "
    f"{dict(sorted(distE.items())[:8])} ...")

log()
log(f"U2 · 3-胞层奇面 = 0 的 φ 个数 = **{len(zeroF)}**  (预注册预期 0)")
log(f"U2: {'PASS' if len(zeroF) == 0 else 'FAIL（照报——判定须整条重写）'}")

nlock = sum(1 for p in minF_list if frozenset(p[m] for m in MID) == MID)
log()
log(f"U3 · 3-胞层奇面全局最小 = **{minF}** · 达成 {len(minF_list)} 个 φ · "
    f"其中合锁（保中点集）{nlock} 个")
log(f"     3-胞层奇面分布 = {dict(sorted(distF.items()))}")

log()
log(f"U4 · 2-胞层闭合的那 {len(closeE)} 个 φ，其 3-胞层奇面分布:")
for k in sorted(joint_closeE):
    log(f"       奇面 {k:4d} : {joint_closeE[k]:5d}")
log(f"     其中 3-胞层也闭合的 = {joint_closeE.get(0,0)}   "
    "（0 ⟹ 刚性层内两层同样互不蕴含）")

with io.open(OUT_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(_LOG) + "\n")
log(f"\n结果已写入 {OUT_PATH}")
