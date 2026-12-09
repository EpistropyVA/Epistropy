# -*- coding: utf-8 -*-
"""
算什么
------
维度树 §2D「横向耦合」卡的「Hub跨层不对易性」块：c(v) := [P , M_v] e₇（P 为 Hub 平面正交投影，M_v := |v⟩⟨v|），
在 e₄（T_odd）与 e₃（T_even）上的范数 √6/9、√6/6，比值 2/3；并对 L₄ · L₅ · L₆ 三条 Hub 线逐一核「比值对所有 Hub 线相同」。

辖域
----
坐标逐字取自 `W²`「S²刚性坐标（R=1）」表（`⟦锚:S2刚性坐标表⟧`，实现 B）。sympy 精确算术，无浮点。
每条 Hub 线 L：P_L := I − n nᵀ（n 为 L 所张平面的单位法向；L₄ 时即正文 P(x,y,z) := (0,y,z)）。
「目标」取 L 之外的全部 T_odd 点（e₇ 除外）与全部 T_even 点：每条线各 2 + 2 个，三条线共 12 格。

预注册（正文原句 · 期望值）
------
H1  正文「记: P(x,y,z) := (0,y,z)      -- Hub 投影」与「取 Hub 线 L₄ = {e₁,e₆,e₇} , 共面于 x=0（yz 平面）」·
    期望：e₁, e₆, e₇ 的 x 坐标全 0；L₄ 平面的 I − n nᵀ ＝ diag(0,1,1)
H2  正文「对易子 : c(v) = −⟨v,e₇⟩·P⊥(v)」· 期望：对一般 v = (x,y,z) 符号恒等
H3  表行「| e₄ | T_odd | -1/3 | √6/3 | √6/9 |」· 期望：⟨e₄,e₇⟩ = −1/3 · |P⊥(e₄)| = √6/3 · |c(e₄)| = √6/9
H4  表行「| e₃ | T_even | -1/√3 | √2/2 | √6/6 |」· 期望：−1/√3 · √2/2 · √6/6
H5  正文「手征比 : |c(e₄)| / |c(e₃)| = (√6/9)/(√6/6) = 2/3」· 期望：2/3
H6  正文「C₃ 对称保护 : 比值对所有 Hub 线相同      -- 三条 Hub 线 L₄ , L₅ , L₆ 通过 120° 旋转相关」·
    期望：(a) 绕 z 轴 120° 旋转把 7 点映到 7 点、把 L₄ → L₅ 或 L₆（三条 Hub 线一个轨道）；
          (b) 每条 Hub 线上：off-line T_odd 两点 |c| 皆 √6/9，off-line T_even 两点 |c| 皆 √6/6，比值皆 2/3
H7  （正文未列，本脚本报）「手征比」的镜面行为 · 期望：L₄ 的镜面 σ: x ↦ −x（∈ C₃ᵥ）把 e₂↔e₄、e₃↔e₅，
    c(v) 的有号 x 分量在 σ 下反号，|c(v)| 不变 ⟹ 比值 |c(e₄)|/|c(e₃)| 是 σ-不变量（不携带左右信息）

对照臂（应 FAIL）
------
C1  换实现：把 T_even 放到实现 A 的位置（`W²` 面心表 f₄ f₂ f₁，z = +1/3；e₃→f₄ · e₅→f₂ · e₆→f₁），其余不动，
    同一流程算 L₄ 的比值 ⟹「比值 = 2/3」应 FAIL（C₃ 对称仍在，故它保护的是「各 Hub 线相同」，不是 2/3 这个值）
C2  把判据「比值 = 2/3」喂给 Base 线 L₁–L₃（平面过原点但不含 e₇）⟹ 应 FAIL（至少一条不为 2/3）
"""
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
# W²「S²刚性坐标（R=1）」表，逐字
E = {
    "e7": sp.Matrix([0, 0, 1]),
    "e1": sp.Matrix([0, 2 * s2 / 3, R(-1, 3)]),
    "e2": sp.Matrix([s6 / 3, -s2 / 3, R(-1, 3)]),
    "e4": sp.Matrix([-s6 / 3, -s2 / 3, R(-1, 3)]),
    "e3": sp.Matrix([s2 / 2, s6 / 6, -1 / s3]),
    "e5": sp.Matrix([-s2 / 2, s6 / 6, -1 / s3]),
    "e6": sp.Matrix([0, -s6 / 3, -1 / s3]),
}
T_ODD = ["e1", "e2", "e4"]       # e₇ 作探针，不列入目标
T_EVEN = ["e3", "e5", "e6"]
LINES = {"L1": ("e1", "e2", "e3"), "L2": ("e1", "e4", "e5"), "L3": ("e2", "e4", "e6"),
         "L4": ("e1", "e6", "e7"), "L5": ("e2", "e5", "e7"), "L6": ("e3", "e4", "e7"), "L7": ("e3", "e5", "e6")}
HUB = ["L4", "L5", "L6"]
BASE = ["L1", "L2", "L3"]
e7 = E["e7"]
S = sp.simplify


def norm(v):
    return S(sp.sqrt(v.dot(v)))


def plane_proj(pts, E_):
    a, b, cc = (E_[x] for x in pts)
    assert S(sp.Matrix.hstack(a, b, cc).det()) == 0, "平面须过原点"
    n = (b - a).cross(cc - a)
    if S(n.dot(n)) == 0:
        n = a.cross(b)
    n = n / norm(n)
    return S(sp.eye(3) - n * n.T)


def cvec(P, v):
    M = v * v.T
    return S((P * M - M * P) * e7)


def eq(a, b):
    return S(a - b) == 0


say("== H1 L₄ 与 P")
check("H1 e₁ e₆ e₇ 的 x 坐标", [E[k][0] for k in ("e1", "e6", "e7")], [0, 0, 0])
P4 = plane_proj(LINES["L4"], E)
check("H1 L₄ 平面投影 ＝ diag(0,1,1)", P4 == sp.diag(0, 1, 1), True)

say()
say("== H2 c(v) = −⟨v,e₇⟩·P⊥(v)（一般 v）")
x, y, z = sp.symbols("x y z", real=True)
v = sp.Matrix([x, y, z])
lhs = cvec(P4, v)
rhs = -(v.dot(e7)) * sp.Matrix([x, 0, 0])
check("H2 恒等式 c(v) − (−⟨v,e₇⟩ P⊥(v))", S(lhs - rhs), sp.zeros(3, 1))

say()
say("== H3/H4/H5 表格两行与比值（L₄）")


def row(P, k):
    vv = E[k]
    ip = S(vv.dot(e7))
    pperp = S(vv - P * vv)
    return ip, norm(pperp), norm(cvec(P, vv))


ip4, pp4, c4 = row(P4, "e4")
ip3, pp3, c3 = row(P4, "e3")
check("H3 e₄：⟨v,e₇⟩ · |P⊥| · |c|", (eq(ip4, R(-1, 3)), eq(pp4, s6 / 3), eq(c4, s6 / 9)), (True, True, True),
      f"（读数 {ip4}, {pp4}, {c4}）")
check("H4 e₃：⟨v,e₇⟩ · |P⊥| · |c|", (eq(ip3, -1 / s3), eq(pp3, s2 / 2), eq(c3, s6 / 6)), (True, True, True),
      f"（读数 {ip3}, {pp3}, {c3}）")
check("H5 |c(e₄)|/|c(e₃)|", S(c4 / c3), R(2, 3))

say()
say("== H6 三条 Hub 线")
th = 2 * sp.pi / 3
Rz = sp.Matrix([[sp.cos(th), -sp.sin(th), 0], [sp.sin(th), sp.cos(th), 0], [0, 0, 1]])


def image_name(vec, E_):
    hits = [k for k, w in E_.items() if S(Rz * vec - w) == sp.zeros(3, 1)]
    return hits[0] if len(hits) == 1 else None


perm = {k: image_name(E[k], E) for k in E}
check("H6a Rz(120°) 把 7 点映到 7 点（置换）", sorted(perm.values()) == sorted(E), True, f"（{perm}）")
L4img = frozenset(perm[p] for p in LINES["L4"])
L4img2 = frozenset(perm[perm[p]] for p in LINES["L4"])
hubsets = {frozenset(LINES[h]): h for h in HUB}
check("H6a L₄ 的 Rz 像与 Rz² 像", sorted([hubsets.get(L4img), hubsets.get(L4img2)]), ["L5", "L6"])


def line_report(lname, E_):
    P = plane_proj(LINES[lname], E_)
    odd = [k for k in T_ODD if k not in LINES[lname]]
    even = [k for k in T_EVEN if k not in LINES[lname]]
    co = {k: norm(cvec(P, E_[k])) for k in odd}
    ce = {k: norm(cvec(P, E_[k])) for k in even}
    return co, ce


all_ratios = {}
for h in HUB:
    co, ce = line_report(h, E)
    say(f"  {h} {LINES[h]}：T_odd |c| {dict((k, str(v)) for k, v in co.items())} · T_even |c| {dict((k, str(v)) for k, v in ce.items())}")
    ok_vals = all(eq(v, s6 / 9) for v in co.values()) and all(eq(v, s6 / 6) for v in ce.values())
    ratios = {S(a / b) for a in co.values() for b in ce.values()}
    all_ratios[h] = ratios
    check(f"H6b {h}：off-line T_odd 皆 √6/9、T_even 皆 √6/6（各 2 点）", (len(co), len(ce), ok_vals), (2, 2, True))
    check(f"H6b {h}：比值集合", ratios, {R(2, 3)})
check("H6b 三条 Hub 线比值相同", len({frozenset(r) for r in all_ratios.values()}), 1)

say()
say("== H7 镜面 σ: x ↦ −x 下的 c(v)")
sig = sp.diag(-1, 1, 1)
sig_perm = {k: [j for j, w in E.items() if S(sig * E[k] - w) == sp.zeros(3, 1)][0] for k in E}
say(f"  σ 置换：{sig_perm}")
signed = {k: S(cvec(P4, E[k])[0]) for k in ("e2", "e4", "e3", "e5")}
say(f"  c(v) 的 x 分量（有号）：{ {k: str(v) for k, v in signed.items()} }")
check("H7 σ 换 e₂↔e₄、e₃↔e₅", (sig_perm["e2"], sig_perm["e3"]), ("e4", "e5"))
check("H7 有号 x 分量在 σ 下反号（e₂/e₄ · e₃/e₅）", (S(signed["e2"] + signed["e4"]), S(signed["e3"] + signed["e5"])), (0, 0))
check("H7 |c| 在全部 7 点上 σ-不变", all(eq(norm(cvec(P4, E[k])), norm(cvec(P4, E[sig_perm[k]]))) for k in E), True)

say()
say("== C1 对照臂：实现 A（T_even 在面心位 z=+1/3）")
EA = dict(E)
EA["e3"] = sp.Matrix([s6 / 3, s2 / 3, R(1, 3)])      # f₄
EA["e5"] = sp.Matrix([-s6 / 3, s2 / 3, R(1, 3)])     # f₂
EA["e6"] = sp.Matrix([0, -2 * s2 / 3, R(1, 3)])      # f₁
ratiosA = {}
for h in HUB:
    co, ce = line_report(h, EA)
    ratiosA[h] = {S(a / b) for a in co.values() for b in ce.values()}
say(f"  实现 A 比值：{ {h: sorted(map(str, r)) for h, r in ratiosA.items()} }")
check("C1 读数：实现 A 下三条 Hub 线比值仍彼此相同（C₃ 仍在）", len({frozenset(r) for r in ratiosA.values()}), 1)
control("C1 实现 A 下「L₄ 比值 = 2/3」", ratiosA["L4"] == {R(2, 3)})

say()
say("== C2 对照臂：Base 线")
ratiosB = {}
for b in BASE:
    P = plane_proj(LINES[b], E)
    odd = [k for k in T_ODD if k not in LINES[b]]
    even = [k for k in T_EVEN if k not in LINES[b]]
    co = [norm(cvec(P, E[k])) for k in odd]
    ce = [norm(cvec(P, E[k])) for k in even]
    ratiosB[b] = sorted({str(S(a / bb)) if not eq(bb, 0) else "∞" for a in co for bb in ce})
    say(f"  {b}：T_odd |c| {[str(t) for t in co]} · T_even |c| {[str(t) for t in ce]} · 比值 {ratiosB[b]}")
control("C2「Base 线 L₁–L₃ 比值皆 = 2/3」", all(r == ["2/3"] for r in ratiosB.values()))

say()
say(f"总计：PASS {TALLY['PASS']} · FAIL {TALLY['FAIL']} · 对照臂 FAIL {CTRL['FAIL']}/{CTRL['FAIL'] + CTRL['PASS']}")
res = os.path.splitext(os.path.abspath(__file__))[0] + "_results.txt"
with open(res, "w", encoding="utf-8") as fh:
    fh.write("\n".join(OUT) + "\n")
