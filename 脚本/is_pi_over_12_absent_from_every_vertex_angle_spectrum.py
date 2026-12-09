# -*- coding: utf-8 -*-
"""
算什么
------
维度树 §2D「不可通约性」卡：枚举 W² 全部 7 个顶点的顶点角谱（正文只列 e₇ 型、e₃ 型两张表），
核「最大公度量 π/12 不在 … 顶点角谱的任何一个中」，并逐格核两张表。

辖域
----
坐标逐字取自 `W²`「S²刚性坐标（R=1）」表（实现 B）。sympy 精确算术。
顶点角 ∠(v→a, v→b) 取 S² 上 v 处的球面角：切向量 t_a := a − ⟨a,v⟩v，cos = ⟨t_a,t_b⟩/(|t_a||t_b|)
（判据：此读法复现正文 e₇ 表 odd-odd cos = −1/2；弦向量 a − v 的读法给 +1/2，不复现，另报一行）。
「排除同 Fano 线退化对」：{v,a,b} 为 Fano 线的对不计（每顶点 C(6,2) − 3 = 12 对）。π/12 判定：cos 与 cos(π/12) = (√6+√2)/4 精确比较。

预注册（正文原句 · 期望值）
------
V1  正文「(π/3)/(π/4) = 4/3 ∉ Z」与「记: 不可通约（本卡）:= 两角量子互不整除」· 期望：4/3 与 3/4 皆非整数
V2  正文「最大公度量 π/12」「π/3 = 4·π/12 , π/4 = 3·π/12」· 期望：gcd(1/3, 1/4) = 1/12，倍数 4、3
V3  e₇ 表三行（逐字）：
      「| e₁-e₂, e₁-e₄, e₂-e₄ | odd-odd | -1/2 | 2π/3 |」
      「| e₁-e₃, e₁-e₅, e₂-e₃, e₂-e₆, e₄-e₅, e₄-e₆ | odd-even | 1/2 | π/3 |」
      「| e₃-e₅, e₃-e₆, e₅-e₆ | even-even | -1/2 | 2π/3 |」· 期望：12 对逐对 cos 如表；排除对恰为 e₁e₆ e₂e₅ e₃e₄
V4  e₃ 表五行（逐字）：
      「| e₁-e₄, e₂-e₄ | odd-odd | 0 | π/2 |」
      「| e₁-e₅, e₂-e₆, e₄-e₅, e₄-e₆ | odd-even | √2/2 | π/4 |」
      「| e₁-e₆, e₂-e₅ | odd-even(远端) | -√2/2 | 3π/4 |」
      「| e₁-e₇, e₂-e₇ | odd-e₇ | 0 | π/2 |」
      「| e₅-e₇, e₆-e₇ | even-e₇ | -√2/2 | 3π/4 |」· 期望：12 对逐对 cos 如表
V5  正文「e₇（T_odd/e₇型） : 角量子 = π/3」「e₃（T_even型） : 角量子 = π/4」· 期望：e₇ 谱 {π/3, 2π/3}，e₃ 谱 {π/4, π/2, 3π/4}
V6  正文「最大公度量 π/12 不在 e₇ 型 · e₃ 型顶点角谱的任何一个中」· 期望：7 个顶点（不只两型）逐一，π/12 皆不在谱中
V7  （正文未列，本脚本报）7 顶点按谱分几型、e₁ 型有没有「角量子」
    V7a 谱作集合：期望 2 型（{e₁,e₂,e₄,e₇} · {e₃,e₅,e₆}）· V7b 谱带重数：期望 3 型（＝ C₃ᵥ 三条轨道）
    沿革：首版只设一格「3 型」（按 C₃ᵥ 轨道猜，未分集合／重数），实测在集合读法下 FAIL（e₁ e₂ e₄ 与 e₇ 同集），
    带重数读法下成立 ⟹ 拆成 V7a／V7b 两格。该格是本脚本自猜，不涉正文。

对照臂（应 FAIL）
------
C1  在 e₇ 的邻点集里加一个非 W² 点 q（z = −1/√3，方位角 105°，与 e₁ 的 90° 差 15°）⟹ e₇ 谱应含 π/12，「π/12 不在谱中」应 FAIL
"""
import itertools
import os
from fractions import Fraction
from math import gcd

import sympy as sp

OUT = []


def say(s=""):
    print(s)
    OUT.append(s)


TALLY = {"PASS": 0, "FAIL": 0}
CTRL = {"FAIL": 0, "PASS": 0}


def check(tag, got, want, note=""):
    ok = got == want
    TALLY["PASS" if ok else "FAIL"] += 1
    say(f"[{'PASS' if ok else 'FAIL'}] {tag}: got={got} want={want} {note}")
    return ok


def control(tag, claim_holds, note=""):
    CTRL["PASS" if claim_holds else "FAIL"] += 1
    say(f"[对照臂 {'PASS（判据恒真？异常）' if claim_holds else 'FAIL（预期）'}] {tag} {note}")


s2, s3, s6 = sp.sqrt(2), sp.sqrt(3), sp.sqrt(6)
R = sp.Rational
S = sp.simplify
E = {
    "e7": sp.Matrix([0, 0, 1]),
    "e1": sp.Matrix([0, 2 * s2 / 3, R(-1, 3)]),
    "e2": sp.Matrix([s6 / 3, -s2 / 3, R(-1, 3)]),
    "e4": sp.Matrix([-s6 / 3, -s2 / 3, R(-1, 3)]),
    "e3": sp.Matrix([s2 / 2, s6 / 6, -1 / s3]),
    "e5": sp.Matrix([-s2 / 2, s6 / 6, -1 / s3]),
    "e6": sp.Matrix([0, -s6 / 3, -1 / s3]),
}
NAMES = ["e1", "e2", "e3", "e4", "e5", "e6", "e7"]
LINES = [{"e1", "e2", "e3"}, {"e1", "e4", "e5"}, {"e2", "e4", "e6"},
         {"e1", "e6", "e7"}, {"e2", "e5", "e7"}, {"e3", "e4", "e7"}, {"e3", "e5", "e6"}]
COS_PI12 = (s6 + s2) / 4


def is_line(a, b, cc):
    return {a, b, cc} in LINES


def vertex_cos(v, a, b, pts):
    V, A, B = pts[v], pts[a], pts[b]
    ta = A - A.dot(V) * V
    tb = B - B.dot(V) * V
    return sp.nsimplify(S(ta.dot(tb) / sp.sqrt(ta.dot(ta) * tb.dot(tb))))


def chord_cos(v, a, b, pts):
    V, A, B = pts[v], pts[a], pts[b]
    ta, tb = A - V, B - V
    return sp.nsimplify(S(ta.dot(tb) / sp.sqrt(ta.dot(ta) * tb.dot(tb))))


def spectrum(v, pts, names):
    out, excl = {}, []
    for a, b in itertools.combinations([n for n in names if n != v], 2):
        if is_line(v, a, b):
            excl.append(f"{a}{b}")
            continue
        out[(a, b)] = vertex_cos(v, a, b, pts)
    return out, excl


def ang(cv):
    return S(sp.acos(cv))


def is_rational_pi(t):
    q = S(t / sp.pi)
    return q.is_Rational


say("== V1/V2 角量子算术")
q1, q2 = Fraction(1, 3), Fraction(1, 4)
check("V1 (π/3)/(π/4) 与 (π/4)/(π/3)", (str(q1 / q2), (q1 / q2).denominator != 1, (q2 / q1).denominator != 1),
      ("4/3", True, True))
g = Fraction(gcd(q1.numerator, q2.numerator), q1.denominator * q2.denominator // gcd(q1.denominator, q2.denominator))
check("V2 最大公度量 gcd(1/3,1/4)·π 与倍数", (str(g), q1 / g, q2 / g), ("1/12", 4, 3))

say()
say("== V3 e₇ 表")
sp7, ex7 = spectrum("e7", E, NAMES)
check("V3 e₇ 排除对", sorted(ex7), sorted(["e1e6", "e2e5", "e3e4"]))
tab7 = {("e1", "e2"): R(-1, 2), ("e1", "e4"): R(-1, 2), ("e2", "e4"): R(-1, 2),
        ("e1", "e3"): R(1, 2), ("e1", "e5"): R(1, 2), ("e2", "e3"): R(1, 2), ("e2", "e6"): R(1, 2),
        ("e4", "e5"): R(1, 2), ("e4", "e6"): R(1, 2),
        ("e3", "e5"): R(-1, 2), ("e3", "e6"): R(-1, 2), ("e5", "e6"): R(-1, 2)}
bad7 = [k for k in tab7 if S(sp7.get(k, sp.nan) - tab7[k]) != 0]
check("V3 e₇ 表 12 对逐对 cos 不符数", (len(sp7), len(bad7)), (12, 0))
cc = chord_cos("e7", "e1", "e2", E)
say(f"  读法判据：弦向量读法下 e₇ 处 e₁-e₂ 的 cos = {cc}（正文 −1/2 ⟹ 正文是球面角读法）")

say()
say("== V4 e₃ 表")
sp3, ex3 = spectrum("e3", E, NAMES)
check("V4 e₃ 排除对", sorted(ex3), sorted(["e1e2", "e4e7", "e5e6"]))
h = s2 / 2
tab3 = {("e1", "e4"): 0, ("e2", "e4"): 0,
        ("e1", "e5"): h, ("e2", "e6"): h, ("e4", "e5"): h, ("e4", "e6"): h,
        ("e1", "e6"): -h, ("e2", "e5"): -h,
        ("e1", "e7"): 0, ("e2", "e7"): 0,
        ("e5", "e7"): -h, ("e6", "e7"): -h}
bad3 = [k for k in tab3 if S(sp3.get(k, sp.nan) - tab3[k]) != 0]
check("V4 e₃ 表 12 对逐对 cos 不符数", (len(sp3), len(bad3)), (12, 0))

say()
say("== V5/V6/V7 全部 7 个顶点")
spectra = {}
for v in NAMES:
    spv, exv = spectrum(v, E, NAMES)
    angles = sorted({ang(cv) for cv in spv.values()}, key=lambda t: float(t))
    has12_sym = any(S(cv - COS_PI12) == 0 for cv in spv.values())
    has12_num = any(abs(float(cv) - float(COS_PI12)) < 1e-12 for cv in spv.values())
    assert has12_sym == has12_num, "符号与数值判 π/12 不一致"
    has12 = has12_sym
    mult = {}
    for cv in spv.values():
        mult[str(ang(cv))] = mult.get(str(ang(cv)), 0) + 1
    spectra[v] = (angles, has12, tuple(sorted(mult.items())))
    rat = all(is_rational_pi(t) for t in angles)
    say(f"  {v}：排除 {sorted(exv)} · 谱 {[str(t) for t in angles]} · 重数 {mult} · 全为 π 的有理倍 {rat} · 含 π/12 {has12}（符号／数值两判一致）")
check("V5 e₇ 谱", [str(t) for t in spectra["e7"][0]], ["pi/3", "2*pi/3"])
check("V5 e₃ 谱", [str(t) for t in spectra["e3"][0]], ["pi/4", "pi/2", "3*pi/4"])
check("V6 7 个顶点中谱含 π/12 的个数", sum(1 for v in NAMES if spectra[v][1]), 0)
types_set, types_mult = {}, {}
for v in NAMES:
    types_set.setdefault(tuple(str(t) for t in spectra[v][0]), []).append(v)
    types_mult.setdefault(spectra[v][2], []).append(v)
say(f"  V7a 按谱（集合）分型：{types_set}")
say(f"  V7b 按谱（带重数）分型：{types_mult}")
check("V7a 集合谱的型与顶点", sorted(sorted(v) for v in types_set.values()), [["e1", "e2", "e4", "e7"], ["e3", "e5", "e6"]])
check("V7b 带重数谱的型与顶点", sorted(sorted(v) for v in types_mult.values()), [["e1", "e2", "e4"], ["e3", "e5", "e6"], ["e7"]])
e1_angles = spectra["e1"][0]
say(f"  V7 e₁ 型谱非 π 有理倍的角：{[str(t) for t in e1_angles if not is_rational_pi(t)]}")

say()
say("== C1 对照臂：加非 W² 点 q（方位角 105°）")
phi = sp.pi * R(105, 180)
rho = sp.sqrt(1 - R(1, 3))
q = sp.Matrix([rho * sp.cos(phi), rho * sp.sin(phi), -1 / s3])
EQ = dict(E)
EQ["q"] = q
cq = vertex_cos("e7", "e1", "q", EQ)
has = S(cq - COS_PI12) == 0
say(f"  e₇ 处 ∠(e₁, q) 的 cos = {S(cq)}（cos π/12 = {COS_PI12}）")
control("C1 加 q 后「π/12 不在 e₇ 谱中」", not has)

say()
say(f"总计：PASS {TALLY['PASS']} · FAIL {TALLY['FAIL']} · 对照臂 FAIL {CTRL['FAIL']}/{CTRL['FAIL'] + CTRL['PASS']}")
res = os.path.splitext(os.path.abspath(__file__))[0] + "_results.txt"
with open(res, "w", encoding="utf-8") as fh:
    fh.write("\n".join(OUT) + "\n")
