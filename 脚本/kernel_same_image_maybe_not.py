# -*- coding: utf-8 -*-
"""
kernel_same_image_maybe_not.py

V 起弦：「图同形应该是核动作一致，但是像不确定是否一致。生成同样形状的核。」

这句给「同构 ≠ 同物」一个机制，且可数：
  **图同构 = 核同形**（谁被压掉了、邻接关系什么形状）
  **同物 = 像也同**（那个形状落到哪个具体对象上）
两个 Heawood 各自带一套**天然的边标注**——边 ↔ K7 的 21 条边之一。
标注就是「像」。⟹ 判据：存不存在同构同时保住这套标注；不保的那部分有多大。

对象（`谱序列 §4` / `§5` 挂着「同型，同物未证」）
  A · `§5` 编号矩阵 / 块-块图：7 条 Fano 线 × 7 条互补 STS 块，共用一条 K7 边则连边
  B · `§4` 对偶图：闭曲面的 14 张面，共边则邻接（文献值：K7 环面嵌入的对偶 = Heawood）

辖域
  - 7 点 K7，F2 侧；载体取标准 Fano 与它的 8 个无公共块伙伴之一。
  - 只判图论对象。**不判「这两个 Heawood 在框架里是不是同一个数学对象」**——
    那需要一个映射，本脚本只给出「有多大空间造那个映射」。

预注册闸
  K1 [搜索] A 与 B 的边集在同一 14 个节点上是不是**逐边相同**（不是同构，是相等）。
     事先不知：A 只收「恰共一条边」的跨部对，B 收「共 >=1 条边」的任意对。
  K2 [搜索] 两套边标注各自是不是到 21 条 K7 边的双射。
  K3 [搜索 · 核] |Aut(图)| —— 图同构层面的对称性，用 networkx 枚举，不引文献值。
  K4 [搜索 · 像] 上述自同构里，有几个来自 7 个点的置换（即保住 K7 边标注）。
     **K3 与 K4 的比值就是「同构看不见的那部分」，事先不知。**
  K5 [控制臂] 把标注随机打乱后重数，K4 必须变。不变 ⟹ 读数器没在读标注。
  K6 [证伪臂] 预期至少一条断言失败。FAIL 照报。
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


def block_edges(b):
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
                es = block_edges(t)
                if es & covered:
                    continue
                chosen.append(t); covered |= es
                rec(chosen, covered)
                chosen.pop(); covered -= es
    rec([], set())
    return out


STS = sts7_all()
HANDSHAKES = [s for s in STS if not (set(s) & set(FANO))]
FACES14 = FANO + HANDSHAKES[0]

print("=" * 78)
print("核同形 · 像未必同 —— 两个 Heawood 的标注比对")
print("=" * 78)
print(f"\n[基线] STS(7) {len(STS)} · 无公共块伙伴 {len(HANDSHAKES)} · 14 面载体已取")

results = []

# ---------- 造 A 与 B ----------
def graph_A():
    G = nx.Graph()
    G.add_nodes_from(range(14))
    lab = {}
    for i in range(7):
        for j in range(7, 14):
            sh = block_edges(FACES14[i]) & block_edges(FACES14[j])
            if len(sh) == 1:
                e = next(iter(sh))
                G.add_edge(i, j)
                lab[frozenset((i, j))] = e
    return G, lab


def graph_B():
    G = nx.Graph()
    G.add_nodes_from(range(14))
    lab = {}
    for i, j in combinations(range(14), 2):
        sh = block_edges(FACES14[i]) & block_edges(FACES14[j])
        if sh:
            G.add_edge(i, j)
            lab[frozenset((i, j))] = next(iter(sh)) if len(sh) == 1 else None
    return G, lab


A, labA = graph_A()
B, labB = graph_B()

# ---------- K1 ----------
print("\n" + "-" * 78)
print("K1 [搜索] A 与 B 是不是逐边相同（不是同构，是相等）")
print("-" * 78)
eA = {frozenset(e) for e in A.edges()}
eB = {frozenset(e) for e in B.edges()}
same = (eA == eB)
print(f"  A: {A.number_of_nodes()} 点 {A.number_of_edges()} 边 · "
      f"B: {B.number_of_nodes()} 点 {B.number_of_edges()} 边")
print(f"  边集相等 = {same} · 只在 A 里 {len(eA - eB)} 条 · 只在 B 里 {len(eB - eA)} 条")
cross_only = all(not (i < 7) == (j < 7) for i, j in B.edges())
print(f"  B 的边是否全为跨部（同片零共边，射影平面公理）= {cross_only}")
results.append(("K1 A 与 B 在同一 14 点上边集相等（不止同构）",
                f"相等={same}, 差集 {len(eA-eB)}/{len(eB-eA)}", same))

# ---------- K2 ----------
print("\n" + "-" * 78)
print("K2 [搜索] 边标注是不是到 21 条 K7 边的双射")
print("-" * 78)
imgA = [v for v in labA.values() if v is not None]
imgB = [v for v in labB.values() if v is not None]
bijA = (len(imgA) == 21 and len(set(imgA)) == 21)
bijB = (len(imgB) == 21 and len(set(imgB)) == 21)
print(f"  A 标注：{len(imgA)} 条边 → {len(set(imgA))} 个不同 K7 边 · 双射 = {bijA}")
print(f"  B 标注：{len(imgB)} 条边 → {len(set(imgB))} 个不同 K7 边 · 双射 = {bijB}")
agree = all(labA[k] == labB[k] for k in labA if k in labB)
print(f"  两套标注在公共边上逐边相同 = {agree}")
results.append(("K2 两套标注都是到 21 条 K7 边的双射，且逐边相同",
                f"A双射={bijA}, B双射={bijB}, 逐边同={agree}", bijA and bijB and agree))

# ---------- K3 核 ----------
print("\n" + "-" * 78)
print("K3 [搜索 · 核] |Aut(图)| —— 图同构层面的对称性（不引文献值，现枚举）")
print("-" * 78)
GM = nx.algorithms.isomorphism.GraphMatcher(A, A)
autos = list(GM.isomorphisms_iter())
print(f"  |Aut(A)| = {len(autos)}")
HW = nx.heawood_graph()
print(f"  与 networkx 的 Heawood 同构 = {nx.is_isomorphic(A, HW)}")
results.append(("K3 核：图自同构群阶已现算", f"|Aut| = {len(autos)}", len(autos) > 0))

# ---------- K4 像 ----------
print("\n" + "-" * 78)
print("K4 [搜索 · 像] 其中有几个来自 7 个点的置换（＝保住 K7 边标注）")
print("-" * 78)
face_idx = {frozenset(f): i for i, f in enumerate(FACES14)}
from_points = []
for p in permutations(V7):
    pm = {v: p[i] for i, v in enumerate(V7)}
    imgs = [frozenset(sorted(pm[v] for v in f)) for f in FACES14]
    if set(imgs) != set(face_idx):
        continue
    sigma = {i: face_idx[imgs[i]] for i in range(14)}
    # 保标注：边 (i,j) 的 K7 标注应被同一个点置换搬过去
    ok = True
    for k, e in labA.items():
        i, j = tuple(k)
        k2 = frozenset((sigma[i], sigma[j]))
        if k2 not in labA:
            ok = False; break
        if labA[k2] != tuple(sorted(pm[v] for v in e)):
            ok = False; break
    if ok:
        from_points.append(sigma)
uniq = {tuple(sorted(s.items())) for s in from_points}
print(f"  S7 中把 14 面集打到自身的置换：{len(from_points)} 个")
print(f"  其中保住 K7 边标注的诱导图自同构：{len(uniq)} 个")
print(f"  ⟹ 核 {len(autos)} · 像 {len(uniq)} · "
      f"差额比 {len(autos)}/{len(uniq) if uniq else 1} = "
      f"{len(autos)/len(uniq) if uniq else float('nan'):.3g}")
gap = len(autos) > len(uniq)
print("  ⟹ " + ("图同构比保标注的多 ⟹ **同构确实看不见「像」那一半**，差额可数"
                if gap else "两者相等 ⟹ 此例上同构已蕴含保标注"))
results.append(("K4 像：核 |Aut| 严格大于保标注的子群 ⟹ 同构 ≠ 同物，差额可数",
                f"核 {len(autos)} vs 像 {len(uniq)}", gap))

# ---------- K5 控制臂 ----------
print("\n" + "-" * 78)
print("K5 [控制臂] 把标注随机打乱，保标注的个数必须变")
print("-" * 78)
shuffled = list(labA.values())
random.shuffle(shuffled)
labR = dict(zip(labA.keys(), shuffled))
cnt = 0
for p in permutations(V7):
    pm = {v: p[i] for i, v in enumerate(V7)}
    imgs = [frozenset(sorted(pm[v] for v in f)) for f in FACES14]
    if set(imgs) != set(face_idx):
        continue
    sigma = {i: face_idx[imgs[i]] for i in range(14)}
    ok = True
    for k, e in labR.items():
        i, j = tuple(k)
        k2 = frozenset((sigma[i], sigma[j]))
        if k2 not in labR or labR[k2] != tuple(sorted(pm[v] for v in e)):
            ok = False; break
    if ok:
        cnt += 1
print(f"  打乱标注后保标注的置换数 = {cnt}（原 {len(uniq)}）")
K5 = (cnt != len(uniq))
results.append(("K5 控制臂：打乱标注后读数改变（确实在读标注）",
                f"打乱后 {cnt} vs 原 {len(uniq)}", K5))

print("\n" + "=" * 78)
print("闸读数")
print("=" * 78)
for name, detail, ok in results:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}\n         {detail}")
print(f"\n  {sum(o for _, _, o in results)}/{len(results)} PASS")
print("\n⚠ 本脚本判的是「同构能不能蕴含保标注」。**判不了「框架里这两个名字指同一个数学对象」**——")
print("   那要一个具体映射并说明它承重在哪。差额若 > 1，`§4`/`§5` 的「同物未证」照旧挂着。")
