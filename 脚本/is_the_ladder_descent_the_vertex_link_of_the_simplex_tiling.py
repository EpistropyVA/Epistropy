"""W³ §2.1 阶梯降一级 x ↦ x/(1+x) 是不是「取顶点 link」？

问句来源：v642 W² §4.3.2a ◇「同值的自下而上读向」——S¹ 三等分（W² §4.3.1）与 S² 4 等分（W³ 胞元）是否同一件事的两个读向。
读法候选：S^{n−1} 上 n+1 点正单形等分（∂Δⁿ）的一个顶点 v，其 link 是 S^{n−2} 上 n 点正单形等分（∂Δⁿ⁻¹）；
  度量上：从 v 指向其余 n 个顶点的切方向，两两余弦 ＝ c/(1+c)（c ＝ −1/n）＝ −1/(n−1)，正是阶梯下一级的边余弦。
算什么：n ＝ 2..8，构造 ℝⁿ 中单位球面 S^{n−1} 上 n+1 个两两余弦 −1/n 的点（正单形顶点），在 v₀ 处取切方向
  tᵢ ＝ (vᵢ − (vᵢ·v₀)v₀)／|·|，算两两余弦；另核 n ＝ 3 的顶点角 ＝ arccos(c/(1+c)) ＝ 120°（等边球面三角形顶角）。
预注册（先写 FAIL 格）：
  [1] 每个 n：切方向两两余弦全等，且 ＝ −1/(n−1)（误差 < 1e−12）
  [2] 每个 n：−1/(n−1) ＝ c/(1+c)，c ＝ −1/n（精确有理）
  [3] n ＝ 3：切方向夹角 120°（S² 4 等分的顶点 link ＝ S¹ 三等分）
  证伪臂 [F]：把 v₁ 绕 v₀ 转 0.1 弧度（非正单形）⟹ 切方向余弦不再全等；若仍全等，[1] 无判别力
  ⚠ [F] 首版沿 v₀v₁ 大圆挪 v₁：沿测地线挪动不改 v₀ 处切方向 ⟹ 臂退化（FAIL 出在臂，不在闸），改为绕 v₀ 转
辖域：正单形顶点构型、欧氏内积、数值（双精度）＋ [2] 有理精确；组合层的 lk(v, ∂Δⁿ) ＝ ∂Δⁿ⁻¹ 是标准事实，本脚本不验
"""
from fractions import Fraction

import numpy as np

fails = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        fails.append(name)


def regular_simplex(n):
    """ℝⁿ 中 n+1 个单位向量，两两内积 −1/n：取 ℝⁿ⁺¹ 标准基去中心化后投到和为 0 的超平面。"""
    E = np.eye(n + 1) - 1.0 / (n + 1)
    Q, _ = np.linalg.qr(E.T)          # 超平面的正交基（前 n 列）
    V = E @ Q[:, :n]
    return V / np.linalg.norm(V, axis=1, keepdims=True)


def tangent_cosines(V):
    v0 = V[0]
    T = []
    for v in V[1:]:
        t = v - (v @ v0) * v0
        T.append(t / np.linalg.norm(t))
    T = np.array(T)
    G = T @ T.T
    iu = np.triu_indices(len(T), 1)
    return G[iu]


for n in range(2, 9):
    V = regular_simplex(n)
    G = V @ V.T
    assert np.allclose(G[np.triu_indices(n + 1, 1)], -1.0 / n)
    cs = tangent_cosines(V)
    target = -1.0 / (n - 1)
    c = Fraction(-1, n)
    print(f"n={n}: 切方向余弦 {cs.min():.15f} .. {cs.max():.15f} · 目标 −1/{n - 1} = {target:.15f} · c/(1+c) = {c / (1 + c)}")
    check(f"[1] n={n} 全等且 = −1/(n−1)", np.allclose(cs, target, atol=1e-12, rtol=0))
    check(f"[2] n={n} c/(1+c) = −1/(n−1)", c / (1 + c) == Fraction(-1, n - 1))

V3 = regular_simplex(3)
ang = np.degrees(np.arccos(tangent_cosines(V3)))
print(f"n=3 切方向夹角 {ang}")
check("[3] n=3 夹角全为 120°", np.allclose(ang, 120.0, atol=1e-10))

print("\n== [F] v₁ 绕 v₀ 转 0.1 弧度 ==")
V = regular_simplex(3).copy()
v0, v1 = V[0], V[1]
# 绕 v₀ 转 0.1 弧度（Rodrigues）：v₁ 在 v₀ 处的切方向随之转动
V[1] = v1 * np.cos(0.1) + np.cross(v0, v1) * np.sin(0.1) + v0 * (v0 @ v1) * (1 - np.cos(0.1))
cs = tangent_cosines(V)
print(f"切方向余弦 {cs}")
check("[F] 闸能开火：非正单形时切方向余弦不全等", not np.allclose(cs, cs[0], atol=1e-6))

print("\n" + ("全部通过" if not fails else f"FAIL {len(fails)} 项：{fails}"))
