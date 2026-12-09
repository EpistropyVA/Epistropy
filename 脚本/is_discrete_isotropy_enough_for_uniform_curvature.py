# -*- coding: utf-8 -*-
"""
is_discrete_isotropy_enough_for_uniform_curvature.py

算什么
  「各向同性 ⟹ K 为常数」在离散层要的是哪一种对称。三个竞争模型：
    M3  只要中心对称（Z₂，对径 σ）就够
    M1  要组合上的顶点传递（凸包图的自同构在顶点上单轨道）
    M2  要几何上的顶点传递（保距对称在顶点上单轨道）
  两种离散曲率读法（维度树「F₂ 侧角亏」表的「除法」行与几何角亏）：
    κ(v) = 1 − deg v/2 + Σ_f∋v 1/n_f      组合曲率，精确有理数，Σκ = χ = 2
    δ(v) = 2π − Σ 面角                     几何角亏，Σδ = 4π（Descartes）
  另算每个构形的球面 t-设计阶数（单项式矩逐阶对球面平均，精确算术，到 6 阶）。

载体
  主张载体（框架定义钉死）：立方体 ＝ 𝔽₂³ 八点 {0,1}³ · Fano 七点 ＝ 𝔽₂³∖{000}
  对照：八面体 · 二十面体（阳性对照：文献值 5-设计）· 菱形十二面体（中心对称而顶点不传递，
        分开 M3 与 M1）· 正四棱台（组合上是立方体、几何上不传递，分开 M1 与 M2）

预注册（写在运行前）
  P1 立方体：κ 全等 1/4 · δ 全等 π/2 · 几何传递 · t = 3
  P2 八面体：κ 全等 1/3 · t = 3
  P3 二十面体：κ 全等 1/6 · t = 5（阳性对照；不中 ⟹ 设计阶判据写错）
  P4 Fano 七点：κ 不全等 · δ 不全等 · 质心 ≠ 立方体心 · 非 1-设计
  P5 菱形十二面体：中心对称 · κ 不全等（{1/4, 0}）⟹ M3 判否
  P6 正四棱台：组合传递 · κ 全等 1/4 · 几何不传递 · δ 不全等 ⟹ κ 看不见几何，M1 ≠ M2
  证伪格：P4 若 κ 全等 ⟹ 对象或凸包合面写错；P5 若 κ 全等 ⟹ M3 活；P6 若 δ 全等 ⟹ 分不开 M1/M2
  存活闸：每个构形 Σκ = 2 且 Σδ = 4π（先于内容闸）

辖域
  凸多面体（凸包），顶点即给定点集；t-设计只查到 6 阶；几何角亏为浮点（容差 1e-9），其余精确。
  本脚本不判「光滑层的常曲率」——那一层要连续 SO(n)，与本脚本无关。
"""
import itertools
import math
import sys
from fractions import Fraction

import networkx as nx
import numpy as np
import sympy as sp
from scipy.spatial import ConvexHull

TOL = 1e-9


def carriers():
    phi = (1 + sp.sqrt(5)) / 2
    cube = [tuple(sp.Integer(c) for c in v) for v in itertools.product((0, 1), repeat=3)]
    fano = [v for v in cube if any(v)]
    octa = [tuple(sp.Integer(s) if i == k else sp.Integer(0) for i in range(3)) for k in range(3) for s in (1, -1)]
    ico = []
    for a, b in itertools.product((1, -1), repeat=2):
        for p in range(3):
            v = [sp.Integer(0), sp.Integer(a), b * phi]
            ico.append(tuple(v[(i - p) % 3] for i in range(3)))
    rhomb = [tuple(sp.Integer(c) for c in v) for v in itertools.product((1, -1), repeat=3)] + \
            [tuple(sp.Integer(2 * s) if i == k else sp.Integer(0) for i in range(3)) for k in range(3) for s in (1, -1)]
    frustum = [(sp.Integer(x), sp.Integer(y), sp.Integer(0)) for x in (-2, 2) for y in (-2, 2)] + \
              [(sp.Integer(x), sp.Integer(y), sp.Integer(2)) for x in (-1, 1) for y in (-1, 1)]
    return {"立方体 F₂³": cube, "Fano 七点": fano, "八面体": octa, "二十面体": ico,
            "菱形十二面体": rhomb, "正四棱台": frustum}


def faces(points):
    """凸包，共面三角形合成多边形面（按平面方程分组）。返回 [顶点下标环]。"""
    P = np.array([[float(c) for c in v] for v in points])
    hull = ConvexHull(P)
    groups = {}
    for simp, eq in zip(hull.simplices, hull.equations):
        key = tuple(np.round(eq, 9))
        groups.setdefault(key, set()).update(simp.tolist())
    out = []
    for key, vs in groups.items():
        n = np.array(key[:3])
        vs = sorted(vs)
        c = P[vs].mean(axis=0)
        u = P[vs[0]] - c
        u /= np.linalg.norm(u)
        w = np.cross(n, u)
        ang = {v: math.atan2(np.dot(P[v] - c, w), np.dot(P[v] - c, u)) for v in vs}
        out.append(sorted(vs, key=lambda v: ang[v]))
    return P, out


def curvatures(P, F):
    n = len(P)
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for f in F:
        for a, b in zip(f, f[1:] + f[:1]):
            G.add_edge(a, b)
    kappa, delta = [], []
    for v in range(n):
        incident = [f for f in F if v in f]
        kappa.append(1 - Fraction(G.degree(v), 2) + sum(Fraction(1, len(f)) for f in incident))
        s = 0.0
        for f in incident:
            i = f.index(v)
            a, b = P[f[i - 1]] - P[v], P[f[(i + 1) % len(f)]] - P[v]
            s += math.acos(max(-1.0, min(1.0, np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b))))
        delta.append(2 * math.pi - s)
    return G, kappa, delta


def orbits(G, P):
    """组合自同构的顶点轨道数 · 保距（几何）自同构的顶点轨道数。"""
    autos = list(nx.algorithms.isomorphism.GraphMatcher(G, G).isomorphisms_iter())
    D = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2)
    geo = [m for m in autos if all(abs(D[i, j] - D[m[i], m[j]]) < TOL for i in G for j in G)]

    def n_orbits(group):
        seen, k = set(), 0
        for v in G:
            if v not in seen:
                k += 1
                seen |= {m[v] for m in group}
        return k
    return len(autos), n_orbits(autos), len(geo), n_orbits(geo)


def sphere_moment(e):
    """S² 上 E[x^a y^b z^c]：有奇指数为 0，否则 (a−1)!!(b−1)!!(c−1)!! / (3·5·…·(2k+1))，k = (a+b+c)/2。"""
    if any(x % 2 for x in e):
        return sp.Integer(0)
    k = sum(e) // 2
    num = sp.prod([sp.factorial2(x - 1) for x in e])
    den = sp.prod([2 * i + 3 for i in range(k)])
    return sp.Rational(1) * num / den


def design_strength(points, tmax=6):
    c = [sum(v[i] for v in points) / len(points) for i in range(3)]
    U = []
    for v in points:
        d = [v[i] - c[i] for i in range(3)]
        r = sp.sqrt(sum(x ** 2 for x in d))
        U.append([x / r for x in d])
    t = 0
    for deg in range(1, tmax + 1):
        ok = True
        for e in itertools.product(range(deg + 1), repeat=3):
            if sum(e) != deg:
                continue
            avg = sp.nsimplify(sp.simplify(sum(u[0] ** e[0] * u[1] ** e[1] * u[2] ** e[2] for u in U) / len(U)))
            if sp.simplify(avg - sphere_moment(e)) != 0:
                ok = False
                break
        if not ok:
            break
        t = deg
    return t, c


def centrally_symmetric(points):
    c = [sum(v[i] for v in points) / len(points) for i in range(3)]
    S = {tuple(sp.nsimplify(x) for x in v) for v in points}
    return all(tuple(sp.nsimplify(2 * c[i] - v[i]) for i in range(3)) in S for v in points)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rows, verdict = {}, []
    for name, pts in carriers().items():
        P, F = faces(pts)
        G, kappa, delta = curvatures(P, F)
        n_aut, orb_c, n_geo, orb_g = orbits(G, P)
        t, c = design_strength(pts)
        live = sum(kappa) == 2 and abs(sum(delta) - 4 * math.pi) < 1e-7
        rows[name] = dict(n=len(pts), faces=len(F), kappa=sorted(set(kappa)), delta=sorted({round(d / math.pi, 9) for d in delta}),
                          aut=n_aut, orb_c=orb_c, geo=n_geo, orb_g=orb_g, t=t, c=c, cs=centrally_symmetric(pts), live=live)
        r = rows[name]
        print(f"{name}: 顶点 {r['n']} · 面 {r['faces']} · 存活 Σκ=2 & Σδ=4π: {live}")
        print(f"   κ 取值 {[str(k) for k in r['kappa']]} · δ/π 取值 {r['delta']}")
        print(f"   组合自同构 {n_aut}（顶点轨道 {orb_c}）· 保距对称 {n_geo}（顶点轨道 {orb_g}）· 中心对称 {r['cs']}")
        print(f"   t-设计阶 {t} · 质心 {tuple(str(x) for x in c)}")

    def gate(tag, cond, text):
        verdict.append((tag, cond))
        print(f"[{'PASS' if cond else 'FAIL'}] {tag} {text}")

    print()
    gate("L0", all(r["live"] for r in rows.values()), "存活闸：每个构形 Σκ = 2 且 Σδ = 4π")
    cu, fa, oc, ic, rh, fr = (rows[k] for k in rows)
    gate("P1", cu["kappa"] == [Fraction(1, 4)] and cu["delta"] == [0.5] and cu["orb_g"] == 1 and cu["t"] == 3,
         "立方体：κ ≡ 1/4 · δ ≡ π/2 · 几何传递 · t = 3")
    gate("P2", oc["kappa"] == [Fraction(1, 3)] and oc["t"] == 3, "八面体：κ ≡ 1/3 · t = 3")
    gate("P3", ic["kappa"] == [Fraction(1, 6)] and ic["t"] == 5, "二十面体（阳性对照）：κ ≡ 1/6 · t = 5")
    gate("P4", len(fa["kappa"]) > 1 and len(fa["delta"]) > 1 and fa["c"] != [sp.Rational(1, 2)] * 3 and fa["t"] == 0,
         "Fano 七点：κ、δ 不全等 · 质心 ≠ 立方体心 · 非 1-设计")
    gate("P5", rh["cs"] and rh["kappa"] == [Fraction(0), Fraction(1, 4)] and rh["orb_c"] > 1,
         "菱形十二面体：中心对称而 κ ∈ {0, 1/4} ⟹ Z₂ 不够（M3 判否）")
    gate("P6", fr["orb_c"] == 1 and fr["kappa"] == [Fraction(1, 4)] and fr["orb_g"] > 1 and len(fr["delta"]) > 1,
         "正四棱台：组合传递 κ ≡ 1/4，几何不传递 δ 不全等 ⟹ κ 看不见几何（M1 ≠ M2）")
    n_fail = sum(1 for _, ok in verdict if not ok)
    print(f"\nOVERALL: {'PASS' if n_fail == 0 else 'FAIL'} ({len(verdict) - n_fail}/{len(verdict)})")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
