# -*- coding: utf-8 -*-
r"""
does_the_first_apex_move_when_a_second_cone_is_added.py

算什么（Q4 · Q5）：立方体阶梯 K₀ ＝ ∂Q（W¹ 几何层，{0,1}³ 约定 a，每个方面沿过极点 000／111 的对角线剖成
  两三角形，12 个三角形）→ K₁ ＝ v₁∗K₀（v₁ ＝ 体心 ½𝟙，`where_can_each_levels_cone_apex_sit_in_its_own_space` A6
  的唯一对称有效点）→ K₂ ＝ v₂∗K₁。
  Q4：v₂ 须放哪（ℝ³ 内／ℝ⁴ 内）；走两步后第一步的顶 v₁ 在三种坐标（绝对 · ℝ³ 投影 · 以 v₂ 为原点）里动没动；
      每一步链层的钩 π(∂cₙ)（cₙ ＝ 第 n 步的顶链，π ＝ 投到上一级复形的链）具体是哪条链、是不是闭链；
      相对同调 Hₙ₊₁(Kₙ, Kₙ₋₁) 与连接映射秩（ℚ 与 𝔽₂）。对照 `Epistropy`「π(∂σₙ) ＝ (−1)ⁿ[0..n−1]」。
  Q5：黏合 f : x ↦ 1 − 2x（逐坐标）与一步锥的关系：f⁻¹(0)、f 的不动点、f 与 Ψ（x ↦ 𝟙 − x）、g ＝ 2x − 1 的分解；
      f、g 把 K₁ 送到的像（无标号／带标号）；f 保哪张平面；两种「衔接」（W³ 坐标原样当下一周期 W² 输入 ／
      先把 W³ 整体 [−1,1]³ 归一回单位立方体）下原点的轨道；W³ 14 位在两种衔接下落在单位立方体的哪里。

辖域：上列坐标 · 直锥 · ℤ／ℚ／𝔽₂ 链 · 精确有理。W³ 14 位取 `does_each_copys_body_centre_land_on_a_neighbours_corner.py`
  G3 行（8 角位 {±1}³ ＋ 6 轴位 ±x, ±y, ±z；𝟘 ＝ 0）。锥嵌入引擎 import 自 Q1 脚本。
  恒真格（锥公式 ∂(v∗c) ＝ c − v∗∂c、锥可缩、Δⁿ 满维故 ℝⁿ 内不可再锥）作校准，不计作读数（§1 表「级」列标「定理」）。

预注册（运行前写；不中照报）：
  Q4 主线程：原点不动；钩是锥顶到上一级基本类的那一项。
     手推：v₂ 在 ℝ³ 内无处可放（K₁ 有满维四面体）；ℝ⁴ 内 v₂ ＝ (c,h) 有效 ⟺ h ≠ 0；平凡特征下对称 v₂ ＝ (½𝟙, h)。
           v₁ 绝对坐标不动、ℝ³ 投影不动（仅当 v₂ 取对称位）、以 v₂ 为原点时 v₁ ＝ (0,0,0,−h)。
           钩₁ ＝ z₀（∂Q 的基本闭链，12 个三角形，∂ ＝ 0）；钩₂ ＝ c₁ ＝ v₁∗z₀（12 个四面体，∂c₁ ＝ z₀ ≠ 0，非闭链）。
           H₃(K₁,K₀) 秩 1、连接映射秩 1；H₄(K₂,K₁) 秩 0。⟹ 钩在第 1 步是同调类（基本类），第 2 步起只在链层。
           顶点放最后的约定下钩带号 (−1)ⁿ（与 Epistropy 同）。
     FAIL 格：钩₁ 非闭链，或 H₃(K₁,K₀) ≠ 1，或存在 ℝ³ 内有效 v₂。
  Q5 主线程：没把握。
     手推：f⁻¹(0) ＝ ½𝟙 ＝ v₁（PASS 格：f 的平移部分即「锥顶注册为原点」）；f 的不动点 ⅓𝟙 ≠ v₁；
           f ＝ 以 ⅓𝟙 为心、比 −2 的位似；f ＝ 2(Ψ − ½𝟙)，g ＝ f∘Ψ；Ψ 保 K₁ ⟹ f(K₁) ＝ g(K₁) 无标号相同、带标号不同；
           f 保平面 x＋y＋z ＝ 1（平面 Fano 所在），在其上为以 e₇ 平面位置为心、比 −2 的位似；
           衔接 α（原样）：原点轨道 0, 1, −1, 3, −5, …（移动）；衔接 β（归一 n ＝ f⁻¹）：周期映射 ＝ id，原点不动；
           β′（归一 x ↦ (x＋1)/2）：周期映射 ＝ −I，原点不动。W³ 14 位：α 下 [0,1]³ 只含 5 位（含空 𝟘）；
           β 下 ＝ 单位立方体 8 角 ＋ 6 面心，体心空。⟹ 两种衔接都不把 W³ 的 14 位还原成 W² 的 8 角标号。
     FAIL 格：f⁻¹(0) ≠ v₁；或 Ψ 不保 K₁。
"""
import io
import itertools
import sys
import time
from collections import Counter
from fractions import Fraction as Fr

import where_can_each_levels_cone_apex_sit_in_its_own_space as A

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT_PATH = BASE + "/does_the_first_apex_move_when_a_second_cone_is_added_results.txt"

_LOG = []
SUMMARY = []
GATES = []


def log(m=""):
    print(m, flush=True)
    _LOG.append(str(m))


def gate(name, ok, detail=""):
    GATES.append((name, bool(ok)))
    log(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))
    return ok


fmt = A.fmt
H = Fr(1, 2)


# ---------------------------------------------------------------- 有序单纯形链（ℤ）
def boundary(chain):
    """chain: {tuple(有序顶点): 系数}。∂[v0..vk] ＝ Σ (−1)^i [.. v̂i ..]。"""
    out = {}
    for s, c in chain.items():
        for i in range(len(s)):
            f = s[:i] + s[i + 1:]
            if not f:
                continue
            out[f] = out.get(f, 0) + (-1) ** i * c
    return canon(out)


def canon(chain):
    """把每个有序单纯形化成排序形，带置换号。"""
    out = {}
    for s, c in chain.items():
        if c == 0:
            continue
        srt = tuple(sorted(s))
        # 置换号
        perm = [srt.index(x) for x in s]
        sgn = 1
        p = perm[:]
        for i in range(len(p)):
            while p[i] != i:
                j = p[i]
                p[i], p[j] = p[j], p[i]
                sgn = -sgn
        out[srt] = out.get(srt, 0) + sgn * c
    return {k: v for k, v in out.items() if v != 0}


def cone_chain(v, chain, apex_first=True):
    out = {}
    for s, c in chain.items():
        t = ((v,) + s) if apex_first else (s + (v,))
        out[t] = out.get(t, 0) + c
    return canon(out)


def rank_mod(rows, p=None):
    M = [[Fr(x) if p is None else (x % p) for x in r] for r in rows]
    if not M:
        return 0
    ncol = len(M[0])
    rk = 0
    for c in range(ncol):
        piv = next((r for r in range(rk, len(M)) if M[r][c] != 0), None)
        if piv is None:
            continue
        M[rk], M[piv] = M[piv], M[rk]
        if p is None:
            pv = M[rk][c]
            for r in range(len(M)):
                if r != rk and M[r][c] != 0:
                    f = M[r][c] / pv
                    M[r] = [M[r][j] - f * M[rk][j] for j in range(ncol)]
        else:
            inv = pow(M[rk][c], p - 2, p)
            M[rk] = [(x * inv) % p for x in M[rk]]
            for r in range(len(M)):
                if r != rk and M[r][c] != 0:
                    f = M[r][c]
                    M[r] = [(M[r][j] - f * M[rk][j]) % p for j in range(ncol)]
        rk += 1
    return rk


def simplices_of(maxs):
    S = set()
    for m in maxs:
        m = tuple(sorted(m))
        for r in range(1, len(m) + 1):
            for sub in itertools.combinations(m, r):
                S.add(sub)
    return S


def bd_matrix(Sk, Skm1):
    idx = {s: i for i, s in enumerate(Skm1)}
    rows = []
    for s in Sk:
        row = [0] * len(Skm1)
        for i in range(len(s)):
            f = s[:i] + s[i + 1:]
            if f in idx:
                row[idx[f]] += (-1) ** i
        rows.append(row)
    return rows


def rel_betti(Smaxs, Ssub, p=None, kmax=5):
    """H_k(X, A) 秩：相对链 C(X)/C(A)。返回 {k: 秩}。"""
    SX = simplices_of(Smaxs)
    SA = simplices_of(Ssub) if Ssub else set()
    rel = {}
    for k in range(0, kmax + 1):
        rel[k] = sorted(s for s in SX if len(s) == k + 1 and s not in SA)
    ranks = {}
    for k in range(1, kmax + 1):
        if rel[k] and rel[k - 1]:
            ranks[k] = rank_mod(bd_matrix(rel[k], rel[k - 1]), p)
        else:
            ranks[k] = 0
    out = {}
    for k in range(0, kmax + 1):
        dimC = len(rel[k])
        rk_out = ranks.get(k, 0) if k >= 1 else 0
        rk_in = ranks.get(k + 1, 0)
        out[k] = dimC - rk_out - rk_in
    return out


def main():
    T0 = time.time()
    log("=" * 78)
    log("does_the_first_apex_move_when_a_second_cone_is_added.py")
    log("=" * 78)

    # ---------------- 复形
    V = {format(i, "03b"): tuple(Fr(int(ch)) for ch in format(i, "03b")) for i in range(8)}
    faces = []
    for ax in range(3):
        for val in "01":
            fv = sorted(k for k in V if k[ax] == val)
            pole = "000" if val == "0" else "111"
            opp = [k for k in fv if sum(a != b for a, b in zip(k, pole)) == 2][0]
            others = [k for k in fv if k not in (pole, opp)]
            faces.append((pole, opp, others[0]))
            faces.append((pole, opp, others[1]))
    K0max = [tuple(sorted(t)) for t in faces]
    log(f"\n[K0] ∂Q：三角形 {len(K0max)}（每方面沿过极点的对角线剖分）")
    S0 = simplices_of(K0max)
    cells0 = [s for s in S0]
    coord = dict(V)
    g0 = A.gate0(coord, cells0)
    log(f"  闸 0 违例 {len(g0)}")

    # 基本闭链 z₀：在 Z₂(K₀;ℤ) 里找（一维），取一组定向
    tri = sorted(s for s in S0 if len(s) == 3)
    edg = sorted(s for s in S0 if len(s) == 2)
    # 解 ∂(Σ aᵢ tᵢ) ＝ 0，aᵢ ∈ {±1}：沿对偶图传播
    orient = {tri[0]: 1}
    changed = True
    while changed:
        changed = False
        for t in tri:
            if t not in orient:
                continue
            bt = boundary({t: orient[t]})
            for u in tri:
                if u in orient:
                    continue
                bu = boundary({u: 1})
                common = set(bt) & set(bu)
                if common:
                    e = next(iter(common))
                    orient[u] = -1 if bu[e] * 1 == bt[e] else 1
                    changed = True
    z0 = canon({t: orient[t] for t in tri})
    bz0 = boundary(z0)
    gate("z₀ 是闭链（∂z₀ ＝ 0）", bz0 == {}, f"项数 {len(z0)}")

    # ---------------- 第 1 步
    v1 = (H, H, H)
    coord1 = dict(coord)
    coord1["v1"] = v1
    K1max = [("v1",) + t for t in K0max]
    viol1 = A.cone_violation(v1, coord, cells0)
    log(f"\n[步 1] v₁ ＝ 体心 {fmt(v1)}：v₁∗K₀ 在 ℝ³ 嵌入 {viol1 is None}")
    c1 = cone_chain("v1", z0, apex_first=True)
    bc1 = boundary(c1)
    hook1 = {s: c for s, c in bc1.items() if "v1" not in s}
    side1 = {s: c for s, c in bc1.items() if "v1" in s}
    log(f"  c₁ ＝ v₁∗z₀：{len(c1)} 个四面体 · ∂c₁ 中落在 K₀ 的部分（钩₁）{len(hook1)} 项 · 含 v₁ 的部分 {len(side1)} 项")
    log(f"  钩₁ ＝ z₀：{hook1 == z0} · 钩₁ 是闭链：{boundary(hook1) == {}}")

    # ---------------- 第 2 步
    log("\n[步 2] v₂")
    S1 = simplices_of(K1max)
    cells1 = sorted(S1)
    full3 = [s for s in cells1 if len(s) == 4]
    all_full = all(A.affine_dim([coord1[x] for x in s]) == 3 for s in full3)
    log(f"  K₁ 的 3-单形 {len(full3)} 个，仿射维全 ＝ 3（满维）：{all_full} ⟹ ℝ³ 内任何 v₂ 使 v₂∗σ 退化（定理）")
    # 对照臂：ℝ³ 里几个代表点确认引擎判无效
    probes3 = [(H, H, H), (Fr(1, 3),) * 3, (Fr(2), Fr(2), Fr(2)), (Fr(1, 7), Fr(2, 11), Fr(3, 13))]
    inv3 = [A.cone_violation(p, coord1, cells1) is not None for p in probes3]
    gate("ℝ³ 探针 4 个全判无效（K₁ 满维）", all(inv3))
    # ℝ⁴
    coord14 = {k: v + (Fr(0),) for k, v in coord1.items()}
    probes4 = {"(½𝟙, 1)": (H, H, H, Fr(1)), "(½𝟙, −1)": (H, H, H, Fr(-1)), "(0,0,0, 1/5)": (Fr(0),) * 3 + (Fr(1, 5),),
               "(5,−3,2, 1)": (Fr(5), Fr(-3), Fr(2), Fr(1)), "(½𝟙, 0)": (H, H, H, Fr(0))}
    res4 = {k: A.cone_violation(p, coord14, cells1) is None for k, p in probes4.items()}
    log(f"  ℝ⁴ 探针（K₁ 放在 h＝0）：{res4}")
    segs = A.scan_line(coord14, cells1, (H, H, H, Fr(0)), (Fr(0), Fr(0), Fr(0), Fr(1)), 4)
    log(f"  对称轴 (½𝟙, t) 上一维排列：{' '.join(('✓' if ok else '·') + str(t) for t, ok in segs)}")
    h2 = Fr(1)
    v2 = (H, H, H, h2)
    v1_abs = v1 + (Fr(0),)
    v1_rel = tuple(a - b for a, b in zip(v1_abs, v2))
    log(f"  取 v₂ ＝ {fmt(v2)}：v₁ 绝对坐标 {fmt(v1_abs)}（不动）· ℝ³ 投影 v₂ ↦ {fmt(v2[:3])} ＝ v₁：{v2[:3] == v1}")
    log(f"  以 v₂ 为原点：v₁ ＝ {fmt(v1_rel)}（落在新轴上，离新原点 −h）")
    # 非对称 v₂ 的投影
    v2b = (Fr(1, 3), Fr(1, 3), Fr(1, 3), Fr(1))
    log(f"  对照：v₂′ ＝ {fmt(v2b)}（有效 {A.cone_violation(v2b, coord14, cells1) is None}）的 ℝ³ 投影 ≠ v₁：{v2b[:3] != v1}")

    c2 = cone_chain("v2", c1, apex_first=True)
    bc2 = boundary(c2)
    hook2 = {s: c for s, c in bc2.items() if "v2" not in s}
    log(f"  c₂ ＝ v₂∗c₁：{len(c2)} 个 4-单形 · 钩₂（∂c₂ 落在 K₁ 的部分）{len(hook2)} 项 · ＝ c₁：{hook2 == c1} · 钩₂ 是闭链：{boundary(hook2) == {}}")
    # 顶点放最后的约定
    c1L = cone_chain("v1", z0, apex_first=False)
    hook1L = {s: c for s, c in boundary(c1L).items() if "v1" not in s}
    c2L = cone_chain("v2", c1L, apex_first=False)
    hook2L = {s: c for s, c in boundary(c2L).items() if "v2" not in s}
    sgn1 = 1 if hook1L == z0 else (-1 if hook1L == {k: -v for k, v in z0.items()} else 0)
    sgn2 = 1 if hook2L == c1L else (-1 if hook2L == {k: -v for k, v in c1L.items()} else 0)
    log(f"  顶点放最后：钩₁ ＝ {sgn1}·z₀（n＝3，(−1)ⁿ ＝ −1）· 钩₂ ＝ {sgn2}·c₁（n＝4，(−1)ⁿ ＝ ＋1）")

    # 相对同调
    K2max = [("v2",) + s for s in K1max]
    rb = {}
    for nm, X, Asub in (("K₀", K0max, None), ("K₁", K1max, None), ("K₂", K2max, None),
                        ("(K₁,K₀)", K1max, K0max), ("(K₂,K₁)", K2max, K1max)):
        rb[nm] = (rel_betti(X, Asub, None, 5), rel_betti(X, Asub, 2, 5))
        log(f"  H_*{nm}：ℚ {rb[nm][0]} · 𝔽₂ {rb[nm][1]}")
    # 约化：绝对的 H₀ 减 1
    h3rel = rb["(K₁,K₀)"][0][3]
    h4rel = rb["(K₂,K₁)"][0][4]
    q4ok = (viol1 is None and hook1 == z0 and boundary(hook1) == {} and hook2 == c1 and boundary(hook2) != {}
            and all(inv3) and res4["(½𝟙, 1)"] and not res4["(½𝟙, 0)"] and h3rel == 1 and h4rel == 0
            and sgn1 == -1 and sgn2 == 1)
    SUMMARY.append(("Q4", "第二个顶与钩", "ℝ³ 无 v₂；ℝ⁴ 有效 ⟺ h≠0；v₁ 不动（投影不动需 v₂ 对称）；钩₁＝z₀ 闭链、钩₂＝c₁ 非闭；H₃(K₁,K₀)＝1，H₄(K₂,K₁)＝0；末位约定号 (−1)ⁿ",
                    f"ℝ³ 探针全无效 {all(inv3)} · ℝ⁴ (½𝟙,±1) 有效 {res4['(½𝟙, 1)']}/{res4['(½𝟙, −1)']}、(½𝟙,0) 有效 {res4['(½𝟙, 0)']} · 钩₁＝z₀ {hook1 == z0}（闭 {boundary(hook1) == {}}，{len(hook1)} 项）· 钩₂＝c₁ {hook2 == c1}（闭 {boundary(hook2) == {}}，{len(hook2)} 项）· H₃(K₁,K₀) {h3rel} · H₄(K₂,K₁) {h4rel} · 末位号 {sgn1}/{sgn2}",
                    "PASS" if q4ok else "FAIL"))

    # ================= Q5
    log("\n[Q5] 黏合 f : x ↦ 1 − 2x 与一步锥")
    f = lambda p: tuple(1 - 2 * x for x in p)
    g = lambda p: tuple(2 * x - 1 for x in p)
    Psi = lambda p: tuple(1 - x for x in p)
    finv0 = tuple(Fr(1 - 0, 2) for _ in range(3))
    log(f"  f⁻¹(0) ＝ {fmt(finv0)} ＝ v₁：{finv0 == v1} · f(v₁) ＝ {fmt(f(v1))}")
    fixf = (Fr(1, 3),) * 3
    log(f"  f 的不动点 ＝ {fmt(fixf)}（f(⅓𝟙) ＝ {fmt(f(fixf))}）· ≠ v₁")
    grid = [tuple(Fr(a, 4) for a in t) for t in itertools.product(range(-3, 6), repeat=3)]
    hom = all(f(p) == tuple(fixf[i] - 2 * (p[i] - fixf[i]) for i in range(3)) for p in grid)
    dec = all(f(p) == tuple(2 * (Psi(p)[i] - v1[i]) for i in range(3)) for p in grid)
    gpsi = all(g(p) == f(Psi(p)) for p in grid)
    log(f"  f ＝ 以 ⅓𝟙 为心、比 −2 的位似：{hom} · f ＝ 2(Ψ − ½𝟙)：{dec} · g ＝ f∘Ψ：{gpsi}（{len(grid)} 个格点逐点）")
    # Ψ 保 K₁
    cellset1 = {frozenset(s) for s in cells1}
    inv1 = {v: k for k, v in coord1.items()}
    psi_map = {k: inv1.get(Psi(v)) for k, v in coord1.items()}
    psi_ok = None not in psi_map.values() and all(frozenset(psi_map[x] for x in s) in cellset1 for s in cellset1)
    log(f"  Ψ 保 K₁（顶点 ＋ 胞集）：{psi_ok} · Ψ(v₁) ＝ v₁：{psi_map['v1'] == 'v1'}")
    # f、g 的像
    fK = {frozenset(f(coord1[x]) for x in s) for s in cells1}
    gK = {frozenset(g(coord1[x]) for x in s) for s in cells1}
    log(f"  f(K₁) 与 g(K₁) 作为几何胞集相同（无标号）：{fK == gK}")
    log(f"  带标号：f(000) ＝ {fmt(f(coord1['000']))} · g(000) ＝ {fmt(g(coord1['000']))}")
    # f 保平面 x+y+z＝1
    plane_pts = [p for p in grid if sum(p) == 1]
    keep = all(sum(f(p)) == 1 for p in plane_pts)
    log(f"  f 保平面 x＋y＋z＝1：{keep}（{len(plane_pts)} 点）；平面 Fano 三角 e₁,e₂,e₄ ↦ {[fmt(f(p)) for p in [(1,0,0),(0,1,0),(0,0,1)]]}")
    # 衔接
    log("  衔接 α（W³ 坐标原样当下一周期 W² 坐标）：周期映射 ＝ f，原点轨道 fⁿ(0)：")
    orb = [Fr(0)]
    for _ in range(9):
        orb.append(1 - 2 * orb[-1])
    log(f"    {[str(x) for x in orb]}")
    n_beta = lambda p: tuple((1 - x) / 2 for x in p)  # f⁻¹ ＝ 约定 b → a（开放问题「x ＝ (1 − x′)/2」）
    n_beta2 = lambda p: tuple((x + 1) / 2 for x in p)
    test = [tuple(Fr(a, 3) for a in t) for t in itertools.product(range(-3, 4), repeat=3)]
    per_beta = all(f(n_beta(p)) == p for p in test)
    per_beta2 = all(f(n_beta2(p)) == tuple(-x for x in p) for p in test)
    log(f"  衔接 β（W³ 整体 [−1,1]³ 先经 n ＝ f⁻¹ 归一）：周期映射 f∘n ＝ id：{per_beta} ⟹ 原点 𝟘 不动")
    log(f"  衔接 β′（n′(x) ＝ (x＋1)/2）：f∘n′ ＝ −I：{per_beta2} ⟹ 原点 𝟘 不动，定向逐周期翻")
    # W³ 14 位
    W3 = {"𝟘": (Fr(0),) * 3}
    for s in itertools.product((1, -1), repeat=3):
        W3["c" + "".join("+" if x > 0 else "-" for x in s)] = tuple(Fr(x) for x in s)
    for ax, nm in enumerate("xyz"):
        for s in (1, -1):
            p = [Fr(0)] * 3
            p[ax] = Fr(s)
            W3[nm + ("+" if s > 0 else "-")] = tuple(p)
    inside_alpha = {k: v for k, v in W3.items() if all(0 <= x <= 1 for x in v)}
    log(f"  α：W³ 15 点（14 位 ＋ 𝟘）落在下一周期单位立方体 [0,1]³ 的：{sorted(inside_alpha)}（{len(inside_alpha)} 个；[0,1]³ 的 8 角中是 W³ 位的 {sum(1 for k in inside_alpha if k != '𝟘')}）")
    img_beta = {k: n_beta(v) for k, v in W3.items()}
    cls = Counter()
    for k, p in img_beta.items():
        half = sum(1 for x in p if x == H)
        cls[{0: "角", 1: "棱中点", 2: "面心", 3: "体心"}[half]] += 1
    log(f"  β：W³ 15 点经 n 落到单位立方体：{dict(cls)}（𝟘 ↦ {fmt(img_beta['𝟘'])}）")
    q5ok = (finv0 == v1 and hom and dec and gpsi and psi_ok and fK == gK and keep and per_beta and per_beta2
            and orb[:6] == [0, 1, -1, 3, -5, 11])
    SUMMARY.append(("Q5", "f 与一步锥", "f⁻¹(0)＝v₁；Fix f＝⅓𝟙；f＝位似(⅓𝟙,−2)＝2(Ψ−½𝟙)；Ψ 保 K₁ ⟹ f(K₁)＝g(K₁)；保平面 Fano；α 轨道移动、β/β′ 原点不动",
                    f"f⁻¹(0)＝v₁ {finv0 == v1} · 位似 {hom} · 分解 {dec} · g＝f∘Ψ {gpsi} · Ψ保K₁ {psi_ok} · f(K₁)＝g(K₁) {fK == gK} · 保平面 {keep} · α 轨道 {[str(x) for x in orb[:6]]} · β id {per_beta} · β′ −I {per_beta2} · α 内 {len(inside_alpha)} 点 · β 像 {dict(cls)}",
                    "PASS" if q5ok else "FAIL"))

    log(f"\n用时 {time.time() - T0:.1f}s")
    write_results()


def write_results():
    lines = ["# does_the_first_apex_move_when_a_second_cone_is_added_results.txt", "",
             "## §1 预注册格读数（首节）", "",
             "| 格 | 问 | 预期（手推） | 读数 | PASS／FAIL |", "|---|---|---|---|---|"]
    for s in SUMMARY:
        lines.append("| " + " | ".join(s) + " |")
    npass = sum(1 for _, ok in GATES if ok)
    lines += ["", f"闸：{npass}/{len(GATES)} PASS",
              "辖域：∂Q 取 {0,1}³（约定 a）过极点对角线剖分 · v₁ ＝ ½𝟙 · v₂ ＝ (½𝟙, 1) · W³ 14 位 ＝ {±1}³ ∪ {±x,±y,±z} · 精确有理／ℤ／𝔽₂",
              "级：本表各格皆为定理级校验，不是新读数——「ℝ³ 内无 v₂」（满维）·「钩 ＝ 上一级顶链」与「钩₁ 闭／钩₂ 非闭」（锥公式 ∂(v∗c) ＝ c − v∗∂c 加 ∂z₀＝0、∂c₁＝z₀）·「H₃(K₁,K₀)＝1，H₄(K₂,K₁)＝0」（锥的相对同调）· f 的分解（仿射代数）· β 用 n ＝ f⁻¹ 时 f∘n ＝ id（同义反复）。产出是辨认：钩在这座阶梯上是哪条链、v₂ 的对称位投影到哪、f 的哪一部分对应锥顶、两种衔接各给什么。",
              "", "## §2 全部输出", ""]
    lines += _LOG
    io.open(OUT_PATH, "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
