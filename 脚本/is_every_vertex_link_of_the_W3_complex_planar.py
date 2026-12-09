# -*- coding: utf-8 -*-
"""
is_every_vertex_link_of_the_W3_complex_planar.py

算什么：W^3_8 复形 K（V=14,E=72,F=88，构造 verbatim 取自
which_two_sets_does_the_new_point_cone.py）每个顶点的 link 图是否平面。
2-复形 PL 嵌入 R^3 的必要条件：每个顶点的 link（图）嵌入 S^2 ⟹ 平面。
任一 link 非平面 ⟹ K 不 PL 嵌入 R^3（必要非充分；全平面不推出可嵌入）。

另报：棱度数（每条棱所在面数）分布、link 的连通分量数。

对照：阳性 K7 环面（7 顶点，每 link 为 6-圈，须全平面）；
阴性 Δ^5 的 2-骨架（每 link 为 K5，须全非平面）。
平面判定：networkx.check_planarity（一条实现）＋ 独立臂：Kuratowski 子图由
networkx 给出的反例证书逐一核验其为 K5 或 K3,3 的细分（度数型核验）。
"""
import io, itertools
from collections import Counter
import networkx as nx

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT = BASE + "/is_every_vertex_link_of_the_W3_complex_planar_results.txt"
LOG = []
def log(s=""):
    print(s); LOG.append(str(s))

def build_W3():
    src = io.open(BASE + "/why_the_rigid_shell_cannot_close_orbit_reading.py", encoding="utf-8").read()
    MARK = "print(" + chr(34) + chr(92) + "n[G1]"
    ns = {"itertools": itertools, "Counter": Counter}
    exec(compile(src[src.index("def f8mul("):src.index(MARK)], "loc_src", "exec"), ns)
    loc_B, T = ns["loc_B"], ns["T"]
    fc = Counter()
    for b in range(8):
        for Lface in T:
            fc[frozenset(loc_B(b, x)[1:] for x in Lface)] += 1
    F = sorted(fc, key=lambda f: sorted(f))
    E = sorted({frozenset(p) for f in F for p in itertools.combinations(sorted(f), 2)}, key=sorted)
    V = sorted({v for f in F for v in f})
    assert len(V) == 14 and len(E) == 72 and len(F) == 88
    return V, E, F

def link_graph(v, F):
    G = nx.Graph()
    for f in F:
        if v in f:
            a, b = [u for u in f if u != v]
            G.add_edge(a, b)
    return G

def certify_kuratowski(K):
    # 证书核验：度 >=3 的分支点，K5 细分恰 5 个度4，K3,3 细分恰 6 个度3，其余度 2
    deg = Counter(d for _, d in K.degree())
    if set(deg) <= {2, 4} and deg[4] == 5:
        return "K5"
    if set(deg) <= {2, 3} and deg[3] == 6:
        return "K33"
    return "BAD"

def analyse(name, V, F, expect=None):
    log(f"== {name} · V={len(V)} F={len(F)}")
    ed = Counter()
    for f in F:
        for p in itertools.combinations(sorted(f), 2):
            ed[frozenset(p)] += 1
    log(f"  棱度数分布 {dict(sorted(Counter(ed.values()).items()))}")
    nonplanar = []
    shapes = Counter()
    for v in V:
        G = link_graph(v, F)
        ok, cert = nx.check_planarity(G, counterexample=True)
        comps = nx.number_connected_components(G)
        shapes[(G.number_of_nodes(), G.number_of_edges(), comps, ok)] += 1
        if not ok:
            sub = all(G.has_edge(*e) for e in cert.edges())
            nonplanar.append((v, certify_kuratowski(cert) if sub else "NOT_SUBGRAPH"))
    log(f"  link 形状 (点,边,分量,平面) → 顶点数: {dict(shapes)}")
    log(f"  非平面 link: {len(nonplanar)}/{len(V)}  证书: {Counter(c for _, c in nonplanar)}")
    for v, c in nonplanar:
        log(f"    {v}: {c}")
    if expect is not None:
        verdict = "PASS" if (len(nonplanar) == expect) else "FAIL"
        log(f"  对照闸 期望非平面数 {expect}: {verdict}")
    return nonplanar

# 阳性对照：K7 环面（A∪B，A={i,i+1,i+3}, B={i,i+2,i+3}）
TV = list(range(7))
TF = [frozenset({i, (i+1) % 7, (i+3) % 7}) for i in range(7)] + [frozenset({i, (i+2) % 7, (i+3) % 7}) for i in range(7)]
analyse("阳性对照 · K7 环面", TV, TF, expect=0)
# 阴性对照：Δ^5 2-骨架
DV = list(range(6))
DF = [frozenset(c) for c in itertools.combinations(DV, 3)]
analyse("阴性对照 · Δ^5 2-骨架", DV, DF, expect=6)

V, E, F = build_W3()
np_ = analyse("W^3_8 复形 K", V, F)
bad = [c for _, c in np_ if c in ("BAD", "NOT_SUBGRAPH")]
log(f"证书核验 BAD 数: {len(bad)}")
log("判定：" + ("存在非平面 link ⟹ K 不 PL 嵌入 R^3" if np_ else "link 全平面 ⟹ 必要条件通过，嵌入性未判"))

io.open(OUT, "w", encoding="utf-8").write("\n".join(LOG) + "\n")
