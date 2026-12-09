# -*- coding: utf-8 -*-
"""
面集的对称锁在 3-胞层掉一半 —— 而掉的那一半恰是定向。

上游（本目录，双向已测）：
  `does_the_S3_identity_transfer_to_the_14_locations_results.txt`
      摆法 loc 对整个坐标置换 S₃ 等变（6×64 全过，体对角栏与面轴栏都满分）；
      FANO 线集被 6 个 σ 全保；**TWIN 线集只被 3 个保**，且那 3 个恰是
      「是 Frobenius 幂」的那三个 = A₃（偶置换）。
  `two_C3v_are_the_same_coordinate_S3_results.txt`
      W² 七点的 Gram 自同构群 = 坐标置换 S₃ = O_h 卦限稳定子在七点上的像。

树里的分层（`Fano—SC协边流形 W³.md §1.6` 两层对照表逐字）：
  刚性 · FANO 那一行给的是 **2-胞层**读数（奇棱 48）；
  刚性 · T   那一行给的是 **3-胞层**读数（奇面 64）。
  同节逐字：「闭合必须来自 3-胞」。

待测的陈述：面集不是自由选的，是**按胞层定的**；而升到 3-胞层要引入乘法孪生，
乘法只被 A₃ = Gal(F₈/F₂) 保住 ==> 对称锁在那一层掉一半，掉的是 sgn（定向）。

------------------------------------------------------------------------------
预注册（先写后跑，FAIL 照报不改）
------------------------------------------------------------------------------
N0  复现闸：FANO 面集互异 32 张 · T 面集互异 88 张（`W³ §1.6` 表逐字）。
N1  Stab_{O_h}(FANO 面集) 的阶 = **48**（全 O_h）。
N2  Stab_{O_h}(T 面集) 的阶 = **24**，指数 2。
N3  N2 的稳定子 = {符号翻转} ⋊ A₃，即商 S₃/C₃ = Z/2 由 **sgn** 给出；
    可数形式：该稳定子里坐标置换部分恰为 3 个偶置换，3 个对换全部不在。
N4  证伪臂：若 N1 与 N2 同为 48，则「胞层强制面集、锁随之掉一半」整条作废。
    另设一格：随机取 32 张位置三元组作面集，其 O_h-稳定子应当远小于 48。

辖域：
  * O_h 在 14 位上的作用 = 带符号坐标置换（|O_h| = 48），逐元素枚举，精确整数。
  * 本脚本判面集的稳定子，**不判**闭合本身（闭合读数住 `W³ §1.6`）。
  * 「2-胞层用 FANO、3-胞层用 T」是本树的记账约定（该表逐字），本脚本按它取面集，
    不重新论证该约定。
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
OUT_PATH = BASE + "/face_set_stabiliser_drops_by_two_at_the_3cell_layer_results.txt"
_LOG = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


src = io.open(SRC, encoding="utf-8").read()
ns = {"itertools": itertools}
exec(compile(src[src.index("def f8mul("):src.index("def edge_incidence(")], SRC, "exec"), ns)
loc_B, FANO_S, T = ns["loc_B"], ns["FANO_S"], ns["T"]
faces_of = ns["faces_of"]

F_FANO = Counter(f for b in range(8) for f in faces_of(b, loc_B, faceset=FANO_S))
F_T = Counter(f for b in range(8) for f in faces_of(b, loc_B, faceset=T))
S_FANO, S_T = set(F_FANO), set(F_T)
log("=" * 78)
log("face_set_stabiliser_drops_by_two_at_the_3cell_layer")
log("=" * 78)
log(f"N0 · 互异面数: FANO(2-胞层) = {len(S_FANO)} (期望 32) · "
    f"T(3-胞层) = {len(S_T)} (期望 88)")
log(f"N0: {'PASS' if (len(S_FANO), len(S_T)) == (32, 88) else 'FAIL'}")

# O_h 在 14 位上的作用
PERMS = list(itertools.permutations(range(3)))
OH = [(s, p) for s in itertools.product((1, -1), repeat=3) for p in PERMS]
log(f"  |O_h| = {len(OH)} (48)")


def act(g, L):
    s, p = g
    return (L[0],) + tuple(s[k] * L[1 + p[k]] for k in range(3))


def act_face(g, f):
    return frozenset(act(g, L) for L in f)


def stab(faceset):
    return [g for g in OH if {act_face(g, f) for f in faceset} == faceset]


st_F, st_T = stab(S_FANO), stab(S_T)
log()
log(f"N1 · |Stab_O_h(FANO 面集)| = {len(st_F)}  (期望 48)")
log(f"N1: {'PASS' if len(st_F) == 48 else 'FAIL'}")
log(f"N2 · |Stab_O_h(T 面集)|    = {len(st_T)}  (期望 24，指数 2)")
log(f"N2: {'PASS' if len(st_T) == 24 else 'FAIL'}")


def sgn(p):
    return 1 if p in [(0, 1, 2), (1, 2, 0), (2, 0, 1)] else -1


perm_part = sorted({p for _s, p in st_T})
even = [p for p in perm_part if sgn(p) == 1]
odd = [p for p in perm_part if sgn(p) == -1]
signs_in = sorted({s for s, _p in st_T})
log()
log(f"N3 · Stab(T) 里出现的坐标置换 = {perm_part}")
log(f"     其中偶置换 {len(even)} 个 · 奇置换 {len(odd)} 个  (期望 3 / 0)")
log(f"     出现的符号翻转 {len(signs_in)} 个 (期望 8 = 全部)")
ok3 = (len(even) == 3 and len(odd) == 0 and len(signs_in) == 8)
log(f"N3 · Stab(T) = {{符号翻转 8}} × A₃，商由 sgn 给出: {'PASS' if ok3 else 'FAIL'}")
log(f"     ⟹ 掉掉的那一半 = 奇置换 = 翻定向的那三个 "
    f"（`边界层析:348`「S₃ 符号表示 = 定向载体」）")

log()
log("N4 · 证伪臂")
log(f"  两个稳定子是否同阶（同阶 ⟹ 本条作废）: {len(st_F) == len(st_T)}")
random.seed(3)
LOCS = sorted({loc_B(b, x) for b in range(8) for x in range(8)})
sizes = []
for t in range(5):
    rnd = set()
    while len(rnd) < 32:
        rnd.add(frozenset(random.sample(LOCS, 3)))
    sizes.append(len(stab(rnd)))
log(f"  随机 32 张面集的 O_h-稳定子阶（5 次）= {sizes}  "
    f"（远小于 48 ⟹ N1 的 48 不是平凡的）")

log()
log("=" * 78)
log("判定")
log("=" * 78)
log(f"  FANO(2-胞层) 锁 = {len(st_F)}  ·  T(3-胞层) 锁 = {len(st_T)}  ·  "
    f"比 = {len(st_F)/max(len(st_T),1):g}")
if len(st_F) == 48 and len(st_T) == 24 and ok3:
    log("  ⟹ **面集由胞层强制，而升到 3-胞层时对称锁精确掉一半，掉的是 sgn（定向）。**")
    log("  ⟹ 闭合必须发生的那一层，恰是锁最弱的那一层。")

with io.open(OUT_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(_LOG) + "\n")
log(f"\n结果已写入 {OUT_PATH}")
