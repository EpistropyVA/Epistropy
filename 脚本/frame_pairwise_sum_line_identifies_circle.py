# -*- coding: utf-8 -*-
"""
标架 -> 反旗 的典范双射在两个具名标架上的读数。

结论候选（待本脚本判）：
  SC 三轴标架 {e1,e2,e4} 的两两和线 == W2 的 circle {e3,e5,e6}
  标架 {e1,e3,e5} 的两两和线       == L_infty {e2,e4,e6}

独立性说明（两条来源，非同源自证）：
  臂 A = 本脚本对 F_2^3 的直接枚举。
  臂 B = 文档侧的独立刻画：circle 定义为「与 star(e7) 顶点集不交的唯一 Fano 线」
         （W2 §3.3），L_infty 定义为选定的 Base 线 (2,4,6)（W2 §4.6 规范固定）。
  臂 B 的定义不经过「两两和」，故两臂不共上游。
"""
import sys
from itertools import combinations
sys.stdout.reconfigure(encoding='utf-8')

# e_k 的编号约定与 product/math 全树一致：e_k 的二进制标签就是 k
V = list(range(1, 8))                      # 7 个非零向量，用整数 1..7 表示
name = {k: f"e{k}" for k in V}

def line_of(a, b):
    """q=2: 点对定出线（第三点 = a^b）"""
    return frozenset({a, b, a ^ b})

LINES = {line_of(a, b) for a, b in combinations(V, 2)}
assert len(LINES) == 7, len(LINES)

FRAMES = [frozenset(t) for t in combinations(V, 3) if t[0] ^ t[1] ^ t[2] != 0]
assert len(FRAMES) == 28, len(FRAMES)

def antiflag_of(frame):
    a, b, c = sorted(frame)
    hub = a ^ b ^ c
    sums = frozenset({a ^ b, b ^ c, a ^ c})
    return hub, sums

# ---- 全局检查：28 个标架的两两和恒成线，且 hub 恰是该线漏掉的点 ----
bad_line = bad_hub = 0
for f in FRAMES:
    hub, sums = antiflag_of(f)
    if sums not in LINES:
        bad_line += 1
    if hub in sums:
        bad_hub += 1
print(f"[全局] 标架数 = {len(FRAMES)}；两两和非线的例外 = {bad_line}；hub 落在该线上的例外 = {bad_hub}")

# ---- 臂 B：两条具名线的独立刻画 ----
star_vertices = {1, 2, 4, 7}                      # star(e7) 的顶点集（W2 §3.3）
circle_B = [L for L in LINES if not (L & star_vertices)]
assert len(circle_B) == 1, circle_B
circle_B = circle_B[0]
L_inf_B = frozenset({2, 4, 6})                    # 规范固定选定的 Base 线（W2 §4.6）
assert L_inf_B in LINES

# ---- 臂 A：两个具名标架的两两和线 ----
targets = {
    "SC 三轴 {e1,e2,e4}": frozenset({1, 2, 4}),
    "标架 {e1,e3,e5}":    frozenset({1, 3, 5}),
}
print()
for label, f in targets.items():
    hub, sums = antiflag_of(f)
    s = "{" + ", ".join(name[x] for x in sorted(sums)) + "}"
    print(f"[臂A] {label:22s} -> hub = {name[hub]}, 两两和线 = {s}")

hubA, sumsA = antiflag_of(targets["SC 三轴 {e1,e2,e4}"])
hubB, sumsB = antiflag_of(targets["标架 {e1,e3,e5}"])
print()
print(f"[对账] SC 三轴的两两和线 == circle(与 star(e7) 不交的唯一线)? {sumsA == circle_B}")
print(f"[对账] {{e1,e3,e5}} 的两两和线 == L_infty(2,4,6)?              {sumsB == L_inf_B}")
print(f"[对账] 两者 hub 皆为 e7?                                      {hubA == 7 and hubB == 7}")

# ---- 辖域读数：hub = e7 的标架有几个 ----
hub7 = [f for f in FRAMES if antiflag_of(f)[0] == 7]
print()
print(f"[辖域] hub = e7 的标架共 {len(hub7)} 个（反旗 (e7, L) 中 L 跑遍不过 e7 的 4 条线，故应为 4）")
for f in sorted(hub7, key=sorted):
    hub, sums = antiflag_of(f)
    fs = "{" + ",".join(name[x] for x in sorted(f)) + "}"
    ls = "{" + ",".join(name[x] for x in sorted(sums)) + "}"
    tag = ""
    if sums == circle_B: tag = "  <- circle"
    if sums == L_inf_B:  tag = "  <- L_infty"
    print(f"        {fs:14s} -> {ls}{tag}")
