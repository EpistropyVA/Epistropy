# -*- coding: utf-8 -*-
"""
same_kernel_different_image.py

V 起弦：「如果可以找到各自的 im#n-1，可能就能判别两者是否一致了，
         因为都是同一个核作用，只有基底不同。」

落点是 `谱序列 §3` ⟦锚:im两本账⟧「im 是唯一跨两层的量」：
核住本层，**像落下一层**。两个东西核同形 ⟹ 要分辨只能下去看像。

三个 Heawood 实现（前一脚本 `kernel_same_image_maybe_not.py` 只处理了后两个，
且实测它们**相等**；本脚本补上第一个——文献里那个 Heawood）：

  L · Fano 的 Levi 图：7 点 ⊔ 7 线，关联则连边。边 ↔ **旗** (p, L), p ∈ L。
  A · `§5` 编号矩阵：7 Fano 线 × 7 互补 STS 块，共用一条 K7 边则连边。边 ↔ **K7 边**。
  B · `§4` 对偶图：14 张面共边邻接。实测 B = A（逐边且逐标注相同），本脚本不再重复。

两个像都是 21 个东西，且有天然对应把它们摆到同一个底上：
  旗 (p, L)  ↦  L \\ {p}（该线上与 p 相对的那条边）
七条 Fano 线恰好用尽 21 条 K7 边、重数恒 1（`S0串联 §1b.36`）⟹ 这是双射。

辖域
  - 7 点 K7，标准 Fano，第一个无公共块伙伴。只判图论对象与标注。
  - **判不了「框架里这两个名字指同一个数学对象」**——只判「有没有一个同构同时保住标注」。

预注册闸
  I1 [搜索] 旗 → K7 边 的对应是不是双射（21 ↔ 21）。事先不知，须数。
  I2 [搜索] L 与 A 是否图同构（核同形）。
  I3 [搜索 · 像] 各自的**保标注自同构**个数。
     核 |Aut| 已知会是同一个数（若 I2 通过）；像若不同 ⟹ **两者不同物，差在像**。
     两个比值事先都不知。
  I4 [判决 · 搜索] 枚举 L → A 的全部同构，问有没有一个**逐边保住标注**。
     有 ⟹ 同物（并给出那个映射）· 无 ⟹ 判否，且差额可数。
  I5 [控制臂] 把 A 的标注随机打乱后重跑 I4，结论必须变（或保标注数变）。
  I6 [证伪臂] 预期至少一条断言失败。FAIL 照报。
"""

import sys
from itertools import combinations, permutations
import random

sys.stdout.reconfigure(encoding="utf-8")
random.seed(20260902)

import networkx as nx

V7 = list(range(1, 8))
EDGES = [tuple(sorted(e)) for e in combinations(V7, 2)]
ALLT = [tuple(sorted(t)) for t in combinations(V7, 3)]
FANO = [t for t in ALLT if t[0] ^ t[1] ^ t[2] == 0]


def bedges(b):
    return frozenset(tuple(sorted(g)) for g in combinations(b, 2))


def sts7_all():
    out = []
    def rec(chosen, covered):
        if len(chosen) == 7:
            out.append(list(chosen)); return
        target = next((e for e in EDGES if e not in covered), None)
        if target is None:
            return
        for t in ALLT:
            if set(target) <= set(t):
                es = bedges(t)
                if es & covered:
                    continue
                chosen.append(t); covered |= es
                rec(chosen, covered)
                chosen.pop(); covered -= es
    rec([], set())
    return out


HANDSHAKES = [s for s in sts7_all() if not (set(s) & set(FANO))]
PARTNER = HANDSHAKES[0]

print("=" * 78)
print("同核 · 异像 —— 用 im#(n-1) 分辨两个 Heawood")
print("=" * 78)
results = []

# ---------- I1 旗 → K7 边 ----------
print("\n" + "-" * 78)
print("I1 [搜索] 旗 (p,L) ↦ L\\{p} 是不是到 21 条 K7 边的双射")
print("-" * 78)
flags = [(p, L) for L in FANO for p in L]
flag2edge = {(p, L): tuple(sorted(set(L) - {p})) for (p, L) in flags}
img = list(flag2edge.values())
I1 = (len(flags) == 21 and len(set(img)) == 21)
print(f"  旗数 {len(flags)} → 不同 K7 边 {len(set(img))} · 双射 = {I1}")
print(f"  （机制：七条 Fano 线用尽 21 条边、重数恒 1 —— `S0串联 §1b.36`）")
results.append(("I1 旗 ↔ K7 边 双射", f"{len(flags)} → {len(set(img))}", I1))

# ---------- 造 L 与 A ----------
def graph_L():
    G = nx.Graph()
    for p in V7:
        G.add_node(("P", p))
    for i, L in enumerate(FANO):
        G.add_node(("L", i))
    lab = {}
    for i, L in enumerate(FANO):
        for p in L:
            G.add_edge(("P", p), ("L", i))
            lab[frozenset((("P", p), ("L", i)))] = flag2edge[(p, L)]
    return G, lab


def graph_A():
    G = nx.Graph()
    nodes = [("F", i) for i in range(7)] + [("S", j) for j in range(7)]
    G.add_nodes_from(nodes)
    lab = {}
    for i, a in enumerate(FANO):
        for j, b in enumerate(PARTNER):
            sh = bedges(a) & bedges(b)
            if len(sh) == 1:
                G.add_edge(("F", i), ("S", j))
                lab[frozenset((("F", i), ("S", j)))] = next(iter(sh))
    return G, lab


L, labL = graph_L()
A, labA = graph_A()

# ---------- I2 核 ----------
print("\n" + "-" * 78)
print("I2 [搜索] L 与 A 是否图同构（核同形）")
print("-" * 78)
HW = nx.heawood_graph()
iso_LA = nx.is_isomorphic(L, A)
print(f"  L: {L.number_of_nodes()}点 {L.number_of_edges()}边 · "
      f"围长 {nx.girth(L)} · ≅Heawood {nx.is_isomorphic(L, HW)}")
print(f"  A: {A.number_of_nodes()}点 {A.number_of_edges()}边 · "
      f"围长 {nx.girth(A)} · ≅Heawood {nx.is_isomorphic(A, HW)}")
print(f"  L ≅ A = {iso_LA}   ⟹ 核同形")
results.append(("I2 L 与 A 图同构（核同形）", f"{iso_LA}", iso_LA))

# ---------- I3 像：各自的保标注自同构 ----------
print("\n" + "-" * 78)
print("I3 [搜索 · 像] 各自的保标注自同构个数（由 7 点的置换诱导）")
print("-" * 78)


def label_preserving_count(G, lab, act_node):
    """数 S7 中诱导出图自同构、且逐边保住标注的置换。"""
    cnt = 0
    for p in permutations(V7):
        pm = {v: p[i] for i, v in enumerate(V7)}
        try:
            sigma = {n: act_node(pm, n) for n in G.nodes()}
        except KeyError:
            continue
        if set(sigma.values()) != set(G.nodes()):
            continue
        ok = True
        for k, e in lab.items():
            a, b = tuple(k)
            k2 = frozenset((sigma[a], sigma[b]))
            if k2 not in lab or lab[k2] != tuple(sorted(pm[v] for v in e)):
                ok = False
                break
        if ok:
            cnt += 1
    return cnt


fano_idx = {frozenset(f): i for i, f in enumerate(FANO)}
part_idx = {frozenset(f): j for j, f in enumerate(PARTNER)}


def actL(pm, n):
    if n[0] == "P":
        return ("P", pm[n[1]])
    img = frozenset(sorted(pm[v] for v in FANO[n[1]]))
    return ("L", fano_idx[img])


def actA(pm, n):
    src = FANO[n[1]] if n[0] == "F" else PARTNER[n[1]]
    img = frozenset(sorted(pm[v] for v in src))
    if n[0] == "F":
        return ("F", fano_idx[img])
    return ("S", part_idx[img])


autL = len(list(nx.algorithms.isomorphism.GraphMatcher(L, L).isomorphisms_iter()))
autA = len(list(nx.algorithms.isomorphism.GraphMatcher(A, A).isomorphisms_iter()))
kpL = label_preserving_count(L, labL, actL)
kpA = label_preserving_count(A, labA, actA)
print(f"  {'':6s} {'核 |Aut|':>9} {'像 保标注':>10} {'差额 核/像':>12}")
print(f"  {'L':6s} {autL:>9} {kpL:>10} {autL/kpL if kpL else float('nan'):>12.3g}")
print(f"  {'A':6s} {autA:>9} {kpA:>10} {autA/kpA if kpA else float('nan'):>12.3g}")
I3 = (autL == autA and kpL != kpA)
print(f"  ⟹ 核相同 = {autL == autA} · 像不同 = {kpL != kpA}")
results.append(("I3 核相同而像不同 ⟹ 差别只可能在像这一侧",
                f"核 {autL}={autA}，像 {kpL} vs {kpA}", I3))

# ---------- I4 判决 ----------
print("\n" + "-" * 78)
print("I4 [判决 · 搜索] 全部 L→A 同构里，有没有一个逐边保住标注")
print("-" * 78)
GM = nx.algorithms.isomorphism.GraphMatcher(L, A)
total, good = 0, 0
witness = None
for m in GM.isomorphisms_iter():
    total += 1
    ok = True
    for k, e in labL.items():
        a, b = tuple(k)
        k2 = frozenset((m[a], m[b]))
        if k2 not in labA or labA[k2] != e:
            ok = False
            break
    if ok:
        good += 1
        if witness is None:
            witness = m
print(f"  L→A 同构共 {total} 个 · 其中逐边保标注的 {good} 个")
I4 = (good > 0)
print("  ⟹ " + ("存在保标注同构 ⟹ **同物**（映射已找到）"
                if I4 else
                "无一保标注 ⟹ **判否：核同形，像不同，两者不同物**"))
results.append(("I4 存在逐边保标注的 L→A 同构（＝同物）",
                f"{good}/{total}", I4))

# ---------- I5 控制臂 ----------
print("\n" + "-" * 78)
print("I5 [阳性对照] I4 报了 0。报零之前必须先证明这个检查器找得到非零。")
print("-" * 78)
print("  ⚠ 上一版此闸是「打乱 A 的标注后读数必须变」——而原读数已是 0，")
print("     打乱后还是 0，**控制臂结构上无法开火**。0→0 不是通过，是没测。")
print("     **报零之前先跑阳性对照**。本版改成对照。")


def label_commuting_count(G1, lab1, G2, lab2):
    n = 0
    for m in nx.algorithms.isomorphism.GraphMatcher(G1, G2).isomorphisms_iter():
        ok = True
        for k, e in lab1.items():
            a, b = tuple(k)
            k2 = frozenset((m[a], m[b]))
            if k2 not in lab2 or lab2[k2] != e:
                ok = False
                break
        if ok:
            n += 1
    return n


pos_LL = label_commuting_count(L, labL, L, labL)
pos_AA = label_commuting_count(A, labA, A, labA)
print(f"  阳性对照 L→L 保标注同构：{pos_LL} 个（恒等必在其中 ⟹ 应 >0）")
print(f"  阳性对照 A→A 保标注同构：{pos_AA} 个（同上）")
I5 = (pos_LL > 0 and pos_AA > 0)
print(f"  ⟹ 检查器{'能' if I5 else '不能'}找到非零 "
      f"⟹ I4 的 0/336 {'是真读数' if I5 else '不可信，先修检查器'}")
results.append(("I5 阳性对照：检查器在已知非零的情形上确实返回非零",
                f"L→L {pos_LL}, A→A {pos_AA}", I5))

print("\n" + "=" * 78)
print("闸读数")
print("=" * 78)
for name, detail, ok in results:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}\n         {detail}")
print(f"\n  {sum(o for _, _, o in results)}/{len(results)} PASS")
print("\n读法：I2 说核同形，I3/I4 说像同不同。**同构判核，标注判像**——")
print("      两者分岔的那一刻，就是「同型 ≠ 同物」这句话的机器形式。")
