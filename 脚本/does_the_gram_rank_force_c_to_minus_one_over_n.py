# -*- coding: utf-8 -*-
"""
算什么
------
维度树 §2D 头块与 ⚠ᵇ：n+1 个 ℝⁿ 单位向量两两内积同为 c，Gram 秩约束 ⟹ c ∈ {−1/n, 1}；
只用 |Σv|² ≥ 0 得区间 [−1/n, 1)。n = 2..8，符号（sympy 精确）与数值（numpy 特征值）两条独立臂。

辖域
----
ℝⁿ 实内积，n = 2..8。符号臂：c 为符号，Gram 阵 (1−c)I + cJ 的行列式、特征值与重数。
数值臂：c 取网格 k/840（k = −840..840；840 = lcm(1..8) ⟹ 每个 −1/n 恰在网格上），
「可在 ℝⁿ 实现」⟺ Gram 半正定且秩 ≤ n（容差 1e−9）；另以特征分解显式构造 c = −1/n 的 n+1 个向量回读。
两臂共用的只有「Gram 阵 = (1−c)I + cJ」这一输入；判据（行列式因式 vs 特征值数值秩）各自独立。

预注册（正文原句 · 期望值）
------
G1  正文「∴ det = (1−c)ⁿ(1+nc) = 0 ⟹ c ∈ {−1/n, 1} , 两个孤立点」· 期望：n=2..8 各 det ≡ (1−c)ⁿ(1+nc)，根集 {1, −1/n}
G2  正文「n+1 个 Rⁿ 单位向量两两内积 c : Gram 阵 (n+1)×(n+1) 而秩 ≤ n」+ G1 · 期望：网格上可在 ℝⁿ 实现的 c 恰为 {−1/n, 1}（两点）
G3  正文「要求向量互异排除 c=1 ⟹ c = −1/n 唯一」· 期望：c=1 ⟹ |vᵢ−vⱼ|² = 2−2c = 0；c=−1/n 显式构造回读两两内积 −1/n、范数 1
G4  正文「Σv = 0 是推论不是输入」· 期望：|Σv|² = (n+1)(1+nc)，c=−1/n 时 = 0（符号）；显式构造 ‖Σv‖ < 1e−12（数值）
G5  ⚠ᵇ「只用不等式 |Σv|² ≥ 0 会得到区间 [−1/n, 1)，那是漏了秩约束的产物，不是真值域」·
    期望：网格上「|Σv|² ≥ 0 且 c < 1」的集合 ＝ [−1/n, 1) ∩ 网格；其中除 −1/n 外全部不可在 ℝⁿ 实现（例 c = 0）
G6  ⚠ᵇ 辖域「Rⁿ 实内积，n = 2..8 数值＋符号双验」· 期望：符号臂与数值臂在 n=2..8 逐 n 给出同一可实现集

对照臂（应 FAIL）
------
C1  把前提「n+1 个向量在 ℝⁿ」换成「n+1 个向量在 ℝⁿ⁺¹」（秩约束 ≤ n+1，形同无约束）⟹ 可实现集应为整段 [−1/n, 1]，
    「恰两孤立点」判据应 FAIL
"""
import os
from fractions import Fraction

import numpy as np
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
    say(f"[{'PASS' if ok else 'FAIL'}] {tag}: got={got!r} want={want!r} {note}")
    return ok


def control(tag, claim_holds, note=""):
    CTRL["PASS" if claim_holds else "FAIL"] += 1
    say(f"[对照臂 {'PASS（判据恒真？异常）' if claim_holds else 'FAIL（预期）'}] {tag} {note}")


c = sp.symbols("c")
NS = range(2, 9)
DEN = 840
GRID = [Fraction(k, DEN) for k in range(-DEN, DEN + 1)]
TOL = 1e-9


def gram_sym(m):
    return (1 - c) * sp.eye(m) + c * sp.ones(m, m)


def realizable(G, dim):
    w = np.linalg.eigvalsh(G)
    return w.min() > -TOL and int((w > TOL).sum()) <= dim


sym_sets, num_sets = {}, {}
for n in NS:
    say(f"== n = {n}")
    G = gram_sym(n + 1)
    det = sp.factor(G.det())
    check(f"G1 n={n} det − (1−c)ⁿ(1+nc) ≡ 0", sp.expand(G.det() - (1 - c) ** n * (1 + n * c)), 0, f"（det = {det}）")
    roots = set(sp.solve(sp.Eq(G.det(), 0), c))
    check(f"G1 n={n} 根集", roots, {sp.Integer(1), sp.Rational(-1, n)})
    ev = G.eigenvals()
    check(f"G1 n={n} 特征值{{值:重数}}", {sp.simplify(k): v for k, v in ev.items()}, {1 - c: n, n * c + 1: 1})
    # 符号臂的可实现集：半正定 ⟺ 1−c ≥ 0 且 1+nc ≥ 0；秩 ≤ n ⟺ 某特征值为 0
    sym_real = {Fraction(x) for x in (sp.Integer(1), sp.Rational(-1, n))
                if (1 - x) >= 0 and (1 + n * x) >= 0}
    sym_sets[n] = sym_real
    # 数值臂
    num_real = {x for x in GRID if realizable(float(1 - x) * np.eye(n + 1) + float(x) * np.ones((n + 1, n + 1)), n)}
    num_sets[n] = num_real
    check(f"G2 n={n} 网格上可在 ℝⁿ 实现的 c", sorted(num_real), sorted({Fraction(-1, n), Fraction(1)}))
    # G3 c=1 ⟹ 全部重合
    check(f"G3 n={n} c=1 时 |vᵢ−vⱼ|² = 2−2c", (2 - 2 * c).subs(c, 1), 0)
    # 显式构造 c = −1/n
    Gm = (1 + 1 / n) * np.eye(n + 1) - (1 / n) * np.ones((n + 1, n + 1))
    w, U = np.linalg.eigh(Gm)
    keep = w > TOL
    X = U[:, keep] * np.sqrt(w[keep])          # (n+1)×n，X Xᵀ = Gm
    back = X @ X.T
    off = back[~np.eye(n + 1, dtype=bool)]
    ok3 = (X.shape[1] == n and np.allclose(np.diag(back), 1, atol=1e-12)
           and np.allclose(off, -1 / n, atol=1e-12))
    check(f"G3 n={n} 显式构造：维数 n、范数 1、两两内积 −1/n", ok3, True, f"（X 形状 {X.shape}）")
    # G4
    s2 = sp.simplify(sum(G))       # |Σv|² = Gram 全部元素之和
    check(f"G4 n={n} |Σv|² − (n+1)(1+nc) ≡ 0", sp.expand(s2 - (n + 1) * (1 + n * c)), 0)
    check(f"G4 n={n} c=−1/n 时 |Σv|²", s2.subs(c, sp.Rational(-1, n)), 0)
    check(f"G4 n={n} 显式构造 ‖Σv‖ < 1e−12", bool(np.linalg.norm(X.sum(axis=0)) < 1e-12), True)
    # G5 只用不等式
    ineq = {x for x in GRID if (n + 1) * (1 + n * x) >= 0 and x < 1}
    check(f"G5 n={n} 「|Σv|²≥0 且 c<1」网格集 ＝ [−1/n,1)∩网格", ineq == {x for x in GRID if Fraction(-1, n) <= x < 1}, True,
          f"（{len(ineq)} 点）")
    spurious = sorted(ineq - num_real)
    check(f"G5 n={n} 不等式集中不可实现的点数 ＝ 区间点数 − 1", len(spurious), len(ineq) - 1)
    check(f"G5 n={n} 例：c=0 满足不等式而不可在 ℝⁿ 实现", (Fraction(0) in ineq, Fraction(0) in num_real), (True, False))
    # C1 对照臂：放宽到 ℝⁿ⁺¹
    loose = {x for x in GRID if realizable(float(1 - x) * np.eye(n + 1) + float(x) * np.ones((n + 1, n + 1)), n + 1)}
    is_two_points = loose == {Fraction(-1, n), Fraction(1)}
    say(f"  C1 读数 n={n}：ℝⁿ⁺¹ 中可实现网格点 {len(loose)} 个，范围 [{min(loose)}, {max(loose)}]")
    control(f"C1 n={n}「ℝⁿ⁺¹ 中可实现集恰两孤立点」", is_two_points)
    say()

say("== G6 两臂逐 n 一致")
check("G6 符号臂可实现集 ＝ 数值臂可实现集（n=2..8）", all(sym_sets[n] == num_sets[n] for n in NS), True)

say()
say(f"总计：PASS {TALLY['PASS']} · FAIL {TALLY['FAIL']} · 对照臂 FAIL {CTRL['FAIL']}/{CTRL['FAIL'] + CTRL['PASS']}")
res = os.path.splitext(os.path.abspath(__file__))[0] + "_results.txt"
with open(res, "w", encoding="utf-8") as fh:
    fh.write("\n".join(OUT) + "\n")
