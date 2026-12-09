# -*- coding: utf-8 -*-
"""Steiner 梯子 S(t , t+1 , t+c) 沿「一点延拓」能走到第几级。

问：谱序列 §3.1.7 的三级单位 S(1,2,6) · S(2,3,7) · S(3,4,8)（1D · 2D · 3D，逐级为上一级在一点处的导出）
    能不能再延拓一级到 S(4,5,9)。

算什么：Steiner 系 S(t,k,v) 存在的必要条件（整除性）——对 i = 0..t-1，
        C(v-i , t-i) / C(k-i , t-i) 须为整数（i = 0 即块数）。逐级列出哪一个 i 失败。
辖域：这是必要条件；「不满足 ⟹ 不存在」是证明，「满足 ⟹ 存在」不是。
      各级的存在性不由本脚本给：S(1,2,6) · S(2,3,7) · S(3,4,8) 住 `⟦锚:成对闭合三级⟧`（全量枚举），
      S(2,3,9) · S(3,4,10) · S(4,5,11) · S(5,6,12) 为文献值（小 Witt 设计及其逐次导出）。
对照格（判据有没有分辨力）：换一把梯子 c = 7（过 9 点仿射平面 AG(2,3) = S(2,3,9)），
      若整除性在 t = 4 同样失败 ⟹ 该判据只是在数 t，不是在读 c = 5；预期：c = 7 放行到 t = 5、在 t = 6 失败。
预注册：c = 5 ：t = 0,1,2,3 全过，t = 4 在 i = 0 失败（126/5）。
        c = 7 ：t = 1..5 全过，t = 6 失败。
        第二路（加位）不在本脚本：𝔽₂ⁿ 上 (k+1)-点子集重数恒 1 ⟺ k ≤ 2，证明与实测住 `⟦锚:干净台阶恰两级⟧`。
运行：python does_the_steiner_ladder_through_the_fano_plane_stop_at_three.py
"""
from math import comb
from fractions import Fraction
import io
import os


def conditions(t, k, v):
    out = []
    for i in range(t):
        q = Fraction(comb(v - i, t - i), comb(k - i, t - i))
        out.append((i, q))
    return out


def ladder(c, tmax):
    rows = []
    for t in range(0, tmax + 1):
        k, v = t + 1, t + c
        cs = conditions(t, k, v)
        bad = [(i, q) for i, q in cs if q.denominator != 1]
        blocks = Fraction(comb(v, t), comb(k, t))
        rows.append((t, k, v, blocks, bad))
    return rows


def main():
    lines = []
    for c, tmax, label in ((5, 6, "c = 5 : 过 Fano 平面 S(2,3,7)"), (7, 7, "c = 7 : 过 AG(2,3) = S(2,3,9)（对照）")):
        lines.append("== S(t , t+1 , t+%d)   %s" % (c, label))
        first_fail = None
        for t, k, v, blocks, bad in ladder(c, tmax):
            if bad:
                why = " ; ".join("i=%d: %d/%d" % (i, q.numerator, q.denominator) for i, q in bad)
                lines.append("  t=%d  S(%d,%d,%d)  块数 %s   整除性 FAIL  %s" % (t, t, k, v, blocks, why))
                if first_fail is None:
                    first_fail = t
            else:
                lines.append("  t=%d  S(%d,%d,%d)  块数 %s   整除性 过" % (t, t, k, v, blocks))
        lines.append("  首次失败 t = %s" % first_fail)
        lines.append("")
    r5 = ladder(5, 6)
    r7 = ladder(7, 7)
    p1 = all(not bad for t, k, v, b, bad in r5 if t <= 3) and r5[4][4] and r5[4][4][0] == (0, Fraction(126, 5))
    p2 = all(not bad for t, k, v, b, bad in r7 if 1 <= t <= 5) and bool(r7[6][4])
    lines.append("预注册 P1（c=5 : t≤3 过 , t=4 于 i=0 失败 126/5） → %s" % ("PASS" if p1 else "FAIL"))
    lines.append("预注册 P2（对照 c=7 : t=1..5 过 , t=6 失败） → %s" % ("PASS" if p2 else "FAIL"))
    lines.append("判据分辨力 : 两把梯子首次失败的 t 不同（%s 对 %s）⟹ 整除性读的是 c , 不只是 t"
                 % (next(t for t, k, v, b, bad in r5 if bad), next(t for t, k, v, b, bad in r7 if bad)))
    text = "\n".join(lines) + "\n"
    print(text)
    here = os.path.dirname(os.path.abspath(__file__))
    with io.open(os.path.join(here, "does_the_steiner_ladder_through_the_fano_plane_stop_at_three_results.txt"),
                 "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


if __name__ == "__main__":
    main()
