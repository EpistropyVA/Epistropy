# -*- coding: utf-8 -*-
"""
算什么
------
维度树 §2D 三张卡「-1/3 系」「1/√3 系」「(000)缺陷」的表内读数，一份 sympy 精确脚本核完：
弦² · 弧长 · z 坐标 · 测地线 det · 球面三角面积 · 重心 · 正交对计数。

辖域
----
坐标逐字取自 `W²`「S²刚性坐标（R=1）」表（实现 B；(000) 几何位 = 南极 (0,0,−1) 同表末行）。sympy 精确，无浮点
（弧长度数只作 3 位小数对照）。「测地线 det」：det[a,b,c]，行序按维度树 §0 Fano 线表的点序；det = 0 ⟺ 三点与原点共面 ⟺ 共大圆。
球面三角面积用 Van Oosterom–Strackee：tan(E/2) = |det[a,b,c]| / (1 + a·b + b·c + c·a)，另以三内角和 − π 复算。
「角量子」「非退化角」两行与 `is_pi_over_12_absent_from_every_vertex_angle_spectrum.py` 的 e₇／e₃ 顶点角谱同读法（球面角，排除同 Fano 线对），此处独立重算。
「完整正八面体」取 {±e₃, ±e₅, ±e₆}（T_even 三点两两正交 ⟹ 它们及对径点即一个正八面体）。

预注册（正文原句 · 期望值）
------
-1/3 系
T1  「正四面体 {e₇,e₁,e₂,e₄} : 任意两点 ⟨eᵢ,eⱼ⟩ = -1/3」· 期望：6 对全 −1/3
T2  「| 顶点 | 4（T_odd） |」「| 边 | 6，弦² = 8/3 |」· 期望：4 点，6 对弦² 全 8/3
T3  「| 弧长 | arccos(-1/3) ≈ 109.5° |」· 期望：arccos(−1/3)，度数 109.471 → 109.5
T4  「| z坐标 | -1/d = -1/3（拓扑透镜） |」· 期望：e₁ e₂ e₄ 的 z ＝ ⟨eₖ,e₇⟩ ＝ −1/3
T5  「| 角量子 | π/3 |」「| 非退化角 | π/3(60°), 2π/3(120°) |」· 期望：e₇ 顶点角谱 ＝ {π/3, 2π/3}
T6  「| 测地线 | Base(L₁-L₃) + Hub(L₄-L₆)，6大圆，det = 0 |」· 期望：L₁..L₆ 各 det = 0
1/√3 系
U1  「半八面体 {e₃,e₅,e₆} : 任意两点 ⟨eᵢ,eⱼ⟩ = 0（正交）」· 期望：3 对全 0
U2  「| 顶点 | 3（T_even） |」「| 边 | 3，弦² = 2 |」· 期望：3 点，3 对弦² 全 2
U3  「| 弧长 | π/2 = 90° |」· 期望：π/2
U4  「| z坐标 | -1/√d = -1/√3 ≈ -0.577（几何透镜） |」· 期望：e₃ e₅ e₆ 的 z ＝ −1/√3，数值 −0.577
U5  「| 角量子 | π/4 |」「| 非退化角 | π/4(45°), π/2(90°), 3π/4(135°) |」· 期望：e₃ 顶点角谱 ＝ {π/4, π/2, 3π/4}
U6  「| 测地线 | Circle(L₇)，det = -1，非大圆 |」· 期望：det[e₃,e₅,e₆] = −1（≠ 0 ⟹ 非大圆）
U7  「| 球面三角 | 面积 = π/2 = S²/8 |」· 期望：E = π/2，且 4π/8 = π/2
U8  「| 重心 | (e₃+e₅+e₆)/‖·‖ = (0,0,-1) = (000)几何位 |」· 期望：(0,0,−1)，与 W² 表 (000) 行坐标相等
(000)缺陷
D1  「完整正八面体 6 点 → 正交对 12      -- 每点与对径点外 4 点正交」· 期望：12；每点正交邻 4
D2  「T_even 仅 3 点 → 正交对 3」· 期望：3

对照臂（应 FAIL）
------
C1  T6 的「det = 0（共大圆）」判据喂 L₇ ⟹ 应 FAIL（L₇ 恰是 U6 的非大圆）
C2  D2 的正交对计数喂 T_odd 四点（同一函数）⟹「正交对 3」应 FAIL（T_odd 两两 −1/3，正交对 0）
"""
import itertools
import os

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
ORIGIN_GEO = sp.Matrix([0, 0, -1])       # W² 表 (000) 行
NAMES = ["e1", "e2", "e3", "e4", "e5", "e6", "e7"]
# 维度树 §0 Fano 线表，点序逐字
LINES = {"L1": ("e1", "e2", "e3"), "L2": ("e1", "e4", "e5"), "L3": ("e2", "e4", "e6"),
         "L4": ("e1", "e6", "e7"), "L5": ("e2", "e5", "e7"), "L6": ("e3", "e4", "e7"), "L7": ("e3", "e5", "e6")}
T_ODD = ["e7", "e1", "e2", "e4"]
T_EVEN = ["e3", "e5", "e6"]


def ip(a, b):
    return S(E[a].dot(E[b]))


def chord2(a, b):
    d = E[a] - E[b]
    return S(d.dot(d))


def det3(pts):
    return S(sp.Matrix.hstack(*(pts[k] for k in range(3))).T.det())


def vertex_spectrum(v):
    out = set()
    for a, b in itertools.combinations([n for n in NAMES if n != v], 2):
        if set((v, a, b)) in [set(t) for t in LINES.values()]:
            continue
        V, A, B = E[v], E[a], E[b]
        ta, tb = A - A.dot(V) * V, B - B.dot(V) * V
        out.add(S(sp.acos(S(ta.dot(tb) / sp.sqrt(ta.dot(ta) * tb.dot(tb))))))
    return sorted(out, key=float)


def orth_pairs(vecs):
    return sum(1 for a, b in itertools.combinations(vecs, 2) if S(a.dot(b)) == 0)


say("== -1/3 系")
pairs_odd = list(itertools.combinations(T_ODD, 2))
check("T1 T_odd 6 对内积", sorted({str(ip(a, b)) for a, b in pairs_odd}) + [len(pairs_odd)], ["-1/3", 6])
check("T2 顶点数 · 边数 · 弦²", (len(T_ODD), len(pairs_odd), sorted({str(chord2(a, b)) for a, b in pairs_odd})),
      (4, 6, ["8/3"]))
arc = sp.acos(R(-1, 3))
check("T3 弧长 ＝ arccos(−1/3)，度数（3 位）", (S(sp.acos(ip("e1", "e2")) - arc) == 0, round(float(arc * 180 / sp.pi), 3)),
      (True, 109.471), "（≈109.5°）")
check("T4 e₁ e₂ e₄ 的 z 与 ⟨eₖ,e₇⟩", sorted({str(E[k][2]) for k in ("e1", "e2", "e4")} | {str(ip(k, "e7")) for k in ("e1", "e2", "e4")}),
      ["-1/3"])
check("T5 e₇ 顶点角谱", [str(t) for t in vertex_spectrum("e7")], ["pi/3", "2*pi/3"])
dets = {L: det3([E[p] for p in LINES[L]]) for L in LINES}
say(f"  各线 det（行序按 §0 线表）：{ {k: str(v) for k, v in dets.items()} }")
check("T6 L₁..L₆ det", [dets[L] for L in ("L1", "L2", "L3", "L4", "L5", "L6")], [0] * 6)

say()
say("== 1/√3 系")
pairs_even = list(itertools.combinations(T_EVEN, 2))
check("U1 T_even 3 对内积", sorted({str(ip(a, b)) for a, b in pairs_even}) + [len(pairs_even)], ["0", 3])
check("U2 顶点数 · 边数 · 弦²", (len(T_EVEN), len(pairs_even), sorted({str(chord2(a, b)) for a, b in pairs_even})),
      (3, 3, ["2"]))
check("U3 弧长", {S(sp.acos(ip(a, b))) for a, b in pairs_even}, {sp.pi / 2})
check("U4 e₃ e₅ e₆ 的 z ＝ −1/√3，数值（3 位）",
      ({S(E[k][2] + 1 / s3) for k in T_EVEN}, round(float(-1 / s3), 3)), ({0}, -0.577))
check("U5 e₃ 顶点角谱", [str(t) for t in vertex_spectrum("e3")], ["pi/4", "pi/2", "3*pi/4"])
check("U6 det[e₃,e₅,e₆]", dets["L7"], -1, "（≠0 ⟹ 平面不过原点，非大圆）")
a, b, c = (E[k] for k in T_EVEN)
tanE2 = S(abs(dets["L7"]) / (1 + a.dot(b) + b.dot(c) + c.dot(a)))
Eexc = S(2 * sp.atan(tanE2))


def sph_angle(v, p, q):
    tp, tq = p - p.dot(v) * v, q - q.dot(v) * v
    return S(sp.acos(S(tp.dot(tq) / sp.sqrt(tp.dot(tp) * tq.dot(tq)))))


Eang = S(sph_angle(a, b, c) + sph_angle(b, c, a) + sph_angle(c, a, b) - sp.pi)
check("U7 球面三角面积（Van Oosterom–Strackee · 内角和−π · S²/8）", (Eexc, Eang, S(4 * sp.pi / 8)),
      (sp.pi / 2, sp.pi / 2, sp.pi / 2))
ssum = a + b + c
cen = S(ssum / sp.sqrt(ssum.dot(ssum)))
check("U8 重心归一", (cen == ORIGIN_GEO, list(cen)), (True, [0, 0, -1]))

say()
say("== (000)缺陷")
octa = [E[k] for k in T_EVEN] + [-E[k] for k in T_EVEN]
nbr = [sum(1 for w in octa if w is not u and S(u.dot(w)) == 0) for u in octa]
check("D1 正八面体 {±e₃,±e₅,±e₆}：两两内积只取 {−1,0} · 正交对数 · 每点正交邻数",
      (sorted({str(S(u.dot(w))) for u, w in itertools.combinations(octa, 2)}), orth_pairs(octa), sorted(set(nbr))),
      (["-1", "0"], 12, [4]))
check("D2 T_even 正交对数", orth_pairs([E[k] for k in T_EVEN]), 3)

say()
say("== 对照臂")
control("C1 「L₇ det = 0（共大圆）」", dets["L7"] == 0, f"（读数 det = {dets['L7']}）")
n_odd = orth_pairs([E[k] for k in T_ODD])
control("C2 「T_odd 正交对 = 3」", n_odd == 3, f"（读数 {n_odd}）")

say()
say(f"总计：PASS {TALLY['PASS']} · FAIL {TALLY['FAIL']} · 对照臂 FAIL {CTRL['FAIL']}/{CTRL['FAIL'] + CTRL['PASS']}")
res = os.path.splitext(os.path.abspath(__file__))[0] + "_results.txt"
with open(res, "w", encoding="utf-8") as fh:
    fh.write("\n".join(OUT) + "\n")
