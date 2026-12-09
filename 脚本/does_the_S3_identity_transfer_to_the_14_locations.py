# -*- coding: utf-8 -*-
"""
坐标置换 S₃ 的同一性，从七点层往 14 位层传不传 —— 以及传多少。

上游：
  `two_C3v_are_the_same_coordinate_S3_results.txt`（本目录）：
      W² 七点刚性构形的 Gram 自同构群 = 坐标置换 S₃ = O_h 卦限稳定子在七点上的像，
      阶 6，保 Fano 线，证伪臂（随机中点 ⟹ 阶 1）开火。
  `Fano—SC协边流形 W³.md §1.6` 末条 CAUTION 逐字：
      「两个都是阶 6 的 C₃v ... 同型同阶，**等变嵌入未证**」。
  同节逐字：摆法 loc(b,x) = σ_b · loc(0,x)，σ_b 为坐标变号；
      F₂³ 在 14 位上非自由 —— 8 条体对角为一条自由轨道，
      6 根面轴分 3 条大小 2 的轨道（|Stab| = 4）。

化简（先写下来，再测）：S₃ 正规化变号群，g σ_b g^{-1} = σ_{g·b}
  ==> 14 位层的等变性 ⟺ 基座映射 loc(0,·) 的 S₃-等变性。
  本脚本不取这个捷径，直接把 6×64 格全测，并按位置类型分栏报。

loc_B / lab / FANO / TWIN 逐字复用 `why_the_rigid_shell_cannot_close_orbit_reading.py`，
**不自行重建**（`W³ §1.6` 逐字「标号陷阱(实测翻车一次)」）。

机制预言（读 lab 的构造得到，非事后）：
  lab 用 F₈ 的正规基 β, β², β⁴。坐标置换里的 **C₃ 那一半就是 Frobenius**（平方），保乘法；
  **三个对换不是域自同构** ==> 加法（Fano 线 = XOR）照保，
  乘法孪生线（TWIN，用 f8inv）可能保不住。
  ==> 同一性在加法层全传、在乘法层只传一半。

------------------------------------------------------------------------------
预注册（先写后跑，FAIL 照报不改）
------------------------------------------------------------------------------
M1  loc_B 对全部 6 个 σ、全部 (b,x) ∈ 8×8 等变，**分两栏报**：
    体对角位（'d'，自由轨道）· 面轴位（'a'，|Stab|=4）。
    有稳定子的那一栏是「部分传递」最可能显形的地方。
M2  6 个 σ 全部保 FANO 线集（7 条）。—— 加法层。
M3  **预期部分 FAIL**：只有 C₃ 那 3 个（含恒等）保 TWIN 线集，3 个对换 FAIL。
    ——乘法层。若 6 个全过，则 lab 的正规基选择使对换也碰巧保乘法，照报。
M4  证伪臂：换 3 个随机的 Sym(7) 置换（不来自坐标置换），M1 应当失败。

辖域：
  * 本脚本判「S₃ 作用与摆法相容」，**不判** W² 侧的 C₃v 与 O_h 侧在 14 位上是同一个
    ——后者还需 W² 的几何嵌入，仍开。本脚本把 ⚠ 收窄到「摆法对 S₃ 等变」这一格。
  * 精确整数，无浮点。
"""

import importlib.util
import io
import itertools
import random
import sys

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
SRC = BASE + "/why_the_rigid_shell_cannot_close_orbit_reading.py"
OUT_PATH = BASE + "/does_the_S3_identity_transfer_to_the_14_locations_results.txt"
_LOG = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


# 逐字复用上游构造（该脚本无 __main__ 守卫，改为手工重放它的构造段）
src = io.open(SRC, encoding="utf-8").read()
start = src.index("def f8mul(")
end = src.index("def faces_of(")
ns = {"itertools": itertools}
exec(compile(src[start:end], SRC, "exec"), ns)
f8mul, f8inv, lab, wt = ns["f8mul"], ns["f8inv"], ns["lab"], ns["wt"]
FANO, TWIN, T, loc_B, sgn = ns["FANO"], ns["TWIN"], ns["T"], ns["loc_B"], ns["sgn"]
log(f"复用上游构造: |FANO| = {len(FANO)} (7) · |TWIN| = {len(TWIN)} (7) · |T| = {len(T)} (14)")

inv_lab = {v: k for k, v in lab.items()}
LOCS = sorted({loc_B(b, x) for b in range(8) for x in range(8)})
log(f"位置总数 = {len(LOCS)} (14) · 体对角 'd' = {sum(1 for L in LOCS if L[0]=='d')} (8)"
    f" · 面轴 'a' = {sum(1 for L in LOCS if L[0]=='a')} (6)")

S3 = list(itertools.permutations(range(3)))


def act_pt(sigma, x):
    return inv_lab[tuple(lab[x][sigma[k]] for k in range(3))]


def act_loc(sigma, L):
    return (L[0],) + tuple(L[1 + sigma[k]] for k in range(3))


log()
log("=" * 78)
log("M1 · loc_B 的 S₃-等变性（6 × 64 格，按位置类型分栏）")
log("=" * 78)
log(f"  {'σ':>12} | {'d 格 通过/总':>14} | {'a 格 通过/总':>14}")
m1_all = True
for sigma in S3:
    okd = totd = oka = tota = 0
    for b in range(8):
        for x in range(8):
            lhs = loc_B(act_pt(sigma, b), act_pt(sigma, x))
            rhs = act_loc(sigma, loc_B(b, x))
            tgt = loc_B(b, x)[0]
            if tgt == 'd':
                totd += 1
                okd += (lhs == rhs)
            else:
                tota += 1
                oka += (lhs == rhs)
    ok = (okd == totd and oka == tota)
    m1_all &= ok
    log(f"  {str(sigma):>12} | {okd:6d}/{totd:<7d} | {oka:6d}/{tota:<7d}  {'PASS' if ok else 'FAIL'}")
log(f"M1: {'PASS' if m1_all else 'FAIL'}   —— 全过 ⟹ 同一性在两栏都完整传递")

log()
log("=" * 78)
log("M2/M3 · σ 保不保线集：加法层 (FANO) vs 乘法层 (TWIN)")
log("=" * 78)
log(f"  {'σ':>12} | {'是 Frobenius 幂?':>16} | {'保 FANO':>8} | {'保 TWIN':>8}")
m2_all, m3_cnt = True, 0
for sigma in S3:
    F2_ = {frozenset(act_pt(sigma, y) for y in L) for L in FANO}
    T2_ = {frozenset(act_pt(sigma, y) for y in L) for L in TWIN}
    kf, kt = (F2_ == FANO), (T2_ == TWIN)
    m2_all &= kf
    m3_cnt += kt
    # 是不是域自同构：检查是否保乘法
    ismul = all(act_pt(sigma, f8mul(a, b)) == f8mul(act_pt(sigma, a), act_pt(sigma, b))
                for a in range(1, 8) for b in range(1, 8))
    log(f"  {str(sigma):>12} | {str(ismul):>16} | {str(kf):>8} | {str(kt):>8}")
log(f"M2 · 6 个 σ 全保 FANO: {'PASS' if m2_all else 'FAIL'}")
log(f"M3 · 保 TWIN 的 σ 个数 = {m3_cnt}  (预注册: 3，即 C₃ 那一半)")
log(f"M3: {'PASS' if m3_cnt == 3 else 'FAIL（照报）'}")

log()
log("=" * 78)
log("M4 · 证伪臂：换成不来自坐标置换的随机置换")
log("=" * 78)
random.seed(14)
for t in range(3):
    pts = list(range(1, 8))
    perm = pts[:]
    random.shuffle(perm)
    pm = dict(zip(pts, perm))
    pm[0] = 0

    def act_pt_r(_s, x, _pm=pm):
        return _pm[x]

    bad = 0
    for b in range(8):
        for x in range(8):
            lhs = loc_B(pm[b], pm[x])
            # 随机置换在位置上无自然作用 ⟹ 用恒等，只测「摆法是否被打乱」
            if lhs != loc_B(b, x):
                bad += 1
    keepF = {frozenset(pm[y] for y in L) for L in FANO} == FANO
    log(f"  随机置换 {t}: 与原摆法不同的格数 = {bad}/64 · 保 FANO? {keepF}")
log("  （bad 大且不保 FANO ⟹ M1/M2 的通过不是平凡的）")

log()
log("=" * 78)
log("判定")
log("=" * 78)
log(f"  M1 等变（d 栏与 a 栏）: {m1_all}")
log(f"  M2 加法层全传: {m2_all}  ·  M3 乘法层传 {m3_cnt}/6")
if m1_all and m2_all and m3_cnt < 6:
    log("  ⟹ **同一性部分传递**：摆法与加法层对整个 S₃ 等变，"
        f"乘法孪生层只对 {m3_cnt} 个元素（Frobenius 那一半）等变。")
elif m1_all and m2_all and m3_cnt == 6:
    log("  ⟹ 同一性完整传递，乘法层也全保，机制预言被推翻，照报。")

with io.open(OUT_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(_LOG) + "\n")
log(f"\n结果已写入 {OUT_PATH}")
