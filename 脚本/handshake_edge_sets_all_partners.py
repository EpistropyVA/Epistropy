"""
Second independent arm for task B in
`product/math/谱序列·链复形·n体耦合.md`: the "8 handshake
partners" edge-set-equality claim.

What it computes, from scratch (no reuse of the original implementation):
  1. Enumerates ALL Steiner triple systems on 7 points (all Fano planes,
     i.e. all exact covers of the 21 point-pairs by 7 triples), via plain
     backtracking (pick the smallest uncovered pair, try every triple
     through it that does not conflict, recurse). This should produce 30
     systems, matching the known count of STS(7).
  2. Fixes the standard Fano plane as the cyclic one: lines
     {i, i+1, i+3} mod 7 for i = 0..6.
  3. Finds "handshake partners" = the STS(7) among the 30 that share NO
     block (triple) with the standard Fano plane.
  4. For each partner, builds two labelled graphs on the same 14 nodes
     (standard's 7 blocks + partner's 7 blocks):
       - block-block graph: standard block i -- partner block j iff
         |i cap j| == 2 (they share a point-pair); edge label = that pair.
       - surface/dual graph: treats all 14 blocks as triangles glued along
         shared point-pairs. First verifies this gluing is a genuine
         closed surface (every point-pair lies in exactly 2 triangles;
         every vertex's link is a single cycle, not a disjoint union of
         cycles). Then reads off the dual graph: two triangles are dual-
         adjacent iff they share a surface edge (a point-pair); edge label
         = that point-pair.
  5. Checks, for every partner, whether the block-block graph's labelled
     edge set equals the dual graph's labelled edge set exactly, and
     whether both graphs are isomorphic to networkx.heawood_graph().
  6. Control arm: for one partner, corrupts a single edge label in the
     block-block graph and confirms the equality check then returns False
     (i.e. the check is not vacuously true).
  7. Separately addresses the flagged doubt: whether "edge sets equal" is
     true by construction for ANY handshake partner (not just the one the
     document checked), and pins down exactly which step of the
     construction does or does not use the surface/manifold structure.

Scope: only the 8 handshake partners' edge-set-equality and Heawood-
isomorphism readings; the closed-surface diagnostics (pair-covered-twice,
link-is-single-cycle) are reported as auxiliary readings, not assumed.

Output: printed table plus
`handshake_edge_sets_all_partners_results.txt` (UTF-8, third person).
"""

import itertools
import networkx as nx


N_POINTS = 7


def find_all_sts(n=N_POINTS):
    """All Steiner triple systems on n points, each as a list of 7 frozenset triples."""
    triples = [frozenset(t) for t in itertools.combinations(range(n), 3)]
    all_pairs = list(itertools.combinations(range(n), 2))
    results = []

    def backtrack(covered, chosen):
        if len(chosen) == n * (n - 1) // 6:
            results.append(list(chosen))
            return
        pair = None
        for p in all_pairs:
            if p not in covered:
                pair = p
                break
        if pair is None:
            return
        a, b = pair
        for t in triples:
            if a in t and b in t:
                pairs_t = list(itertools.combinations(sorted(t), 2))
                if any(pt in covered for pt in pairs_t):
                    continue
                backtrack(covered | set(pairs_t), chosen + [t])

    backtrack(set(), [])
    return results


def standard_fano():
    return [frozenset({i % 7, (i + 1) % 7, (i + 3) % 7}) for i in range(7)]


def shares_no_block(sts_a, sts_b):
    return len(set(sts_a) & set(sts_b)) == 0


def build_block_block_graph(std_blocks, par_blocks):
    """Nodes: ('S', idx) and ('P', idx). Edge iff |intersection|==2, labelled with the pair."""
    G = nx.Graph()
    for i in range(7):
        G.add_node(("S", i))
    for j in range(7):
        G.add_node(("P", j))
    for i, sb in enumerate(std_blocks):
        for j, pb in enumerate(par_blocks):
            inter = sb & pb
            if len(inter) == 2:
                pair = frozenset(inter)
                G.add_edge(("S", i), ("P", j), label=pair)
    return G


def check_closed_surface(std_blocks, par_blocks):
    """Returns (pair_multiplicity_ok, link_is_single_cycle_ok, details)."""
    triangles = [("S", i, std_blocks[i]) for i in range(7)] + [("P", j, par_blocks[j]) for j in range(7)]

    # 1. every point-pair lies in exactly 2 triangles
    pair_to_tris = {}
    for label, idx, tri in triangles:
        for pair in itertools.combinations(sorted(tri), 2):
            pair_to_tris.setdefault(frozenset(pair), []).append((label, idx))
    all_pairs_ok = all(len(v) == 2 for v in pair_to_tris.values())
    all_21_present = len(pair_to_tris) == 21

    # 2. link of every vertex (point 0..6) is a single cycle
    link_ok_per_vertex = {}
    for p in range(N_POINTS):
        tris_with_p = [(label, idx, tri) for (label, idx, tri) in triangles if p in tri]
        link_edges = [tuple(sorted(tri - {p})) for (label, idx, tri) in tris_with_p]
        Lg = nx.Graph()
        Lg.add_edges_from(link_edges)
        degrees_ok = all(d == 2 for _, d in Lg.degree())
        single_component = nx.is_connected(Lg) if Lg.number_of_nodes() > 0 else False
        link_ok_per_vertex[p] = degrees_ok and single_component

    return all_pairs_ok and all_21_present, all(link_ok_per_vertex.values()), {
        "pair_to_tris_sizes_ok": all_pairs_ok,
        "all_21_pairs_present": all_21_present,
        "link_ok_per_vertex": link_ok_per_vertex,
    }


def build_dual_graph(std_blocks, par_blocks):
    """Dual graph of the 14-triangle gluing: nodes = triangles, edge iff they share
    a surface edge (a point-pair), label = that pair. Built purely from the
    pair-to-triangles incidence (does not presuppose a manifold)."""
    triangles = [("S", i, std_blocks[i]) for i in range(7)] + [("P", j, par_blocks[j]) for j in range(7)]
    pair_to_tris = {}
    for label, idx, tri in triangles:
        for pair in itertools.combinations(sorted(tri), 2):
            pair_to_tris.setdefault(frozenset(pair), []).append((label, idx))

    G = nx.Graph()
    for label, idx, tri in triangles:
        G.add_node((label, idx))
    for pair, tris in pair_to_tris.items():
        if len(tris) == 2:
            a, b = tris
            G.add_edge(a, b, label=pair)
        # if not exactly 2, this pair does not contribute a dual edge
        # (would indicate a non-manifold / non-closed situation)
    return G


def labelled_edge_set(G):
    s = set()
    for u, v, d in G.edges(data=True):
        s.add((frozenset([u, v]), d["label"]))
    return s


def graphs_equal_labelled(G1, G2):
    return labelled_edge_set(G1) == labelled_edge_set(G2)


def main():
    lines = []

    def log(s=""):
        print(s)
        lines.append(s)

    all_sts = find_all_sts()
    log(f"枚举得到 7 点上 Fano 平面(STS(7))总数: {len(all_sts)} (预期 30)")

    std = standard_fano()
    log(f"标准 Fano 块集: {[sorted(b) for b in std]}")

    partners = [s for s in all_sts if shares_no_block(std, s)]
    log(f"握手伙伴数(与标准无公共块): {len(partners)} (原值 8)")
    log("")

    heawood = nx.heawood_graph()

    results = []
    for k, par in enumerate(partners):
        log(f"--- 伙伴 {k}: {[sorted(b) for b in par]} ---")
        surf_pairs_ok, surf_link_ok, surf_details = check_closed_surface(std, par)
        is_closed_surface = surf_pairs_ok and surf_link_ok
        log(f"闭曲面校验: 每点对恰在2个三角形={surf_pairs_ok}, 每顶点link为单圈={surf_link_ok} -> 是闭曲面={is_closed_surface}")
        if not surf_link_ok:
            bad = [p for p, ok in surf_details["link_ok_per_vertex"].items() if not ok]
            log(f"    link 非单圈的顶点: {bad}")

        G_bb = build_block_block_graph(std, par)
        G_dual = build_dual_graph(std, par)

        edges_equal = graphs_equal_labelled(G_bb, G_dual)
        log(f"块-块图边数={G_bb.number_of_edges()}, 对偶图边数={G_dual.number_of_edges()}, 带标签边集相等={edges_equal}")

        iso_bb = nx.is_isomorphic(G_bb, heawood)
        iso_dual = nx.is_isomorphic(G_dual, heawood)
        log(f"块-块图≅Heawood={iso_bb}, 对偶图≅Heawood={iso_dual}")

        results.append({
            "partner_idx": k,
            "partner_blocks": [sorted(b) for b in par],
            "is_closed_surface": is_closed_surface,
            "edges_equal": edges_equal,
            "iso_bb": iso_bb,
            "iso_dual": iso_dual,
        })
        log("")

    n_edges_equal = sum(1 for r in results if r["edges_equal"])
    n_iso_both = sum(1 for r in results if r["iso_bb"] and r["iso_dual"])
    log(f"汇总: 边集相等 {n_edges_equal}/{len(partners)}; 两图都≅Heawood {n_iso_both}/{len(partners)}")
    log(f"原值: 边集相等只验过 1 个伙伴(此处补验全部 {len(partners)} 个); 同构 8/8")
    log("")

    # --- control arm: corrupt one edge label in block-block graph of partner 0, expect equality -> False
    log("=== 控制臂: 破坏块-块图一条边的标签，验证判定翻转为 False ===")
    par0 = partners[0]
    G_bb0 = build_block_block_graph(std, par0)
    G_dual0 = build_dual_graph(std, par0)
    log(f"未破坏前相等判定: {graphs_equal_labelled(G_bb0, G_dual0)}")
    # pick one edge and corrupt its label to a wrong (but valid-looking) pair
    u, v, d = next(iter(G_bb0.edges(data=True)))
    original_label = d["label"]
    all_points = set(range(N_POINTS))
    wrong_pair = None
    for cand in itertools.combinations(sorted(all_points), 2):
        if frozenset(cand) != original_label:
            wrong_pair = frozenset(cand)
            break
    G_bb0[u][v]["label"] = wrong_pair
    corrupted_result = graphs_equal_labelled(G_bb0, G_dual0)
    log(f"破坏边 {u}-{v} 标签 {original_label} -> {wrong_pair} 后相等判定: {corrupted_result} (预期 False)")
    log("")

    # --- doubt check: is edge-set equality provable as an identity, and where does the
    # surface structure actually get used?
    log("=== 关于「边集相等是否恒成立」的判定 ===")
    log("结论: 是恒等式。理由如下（对任意握手伙伴都成立，不依赖具体是哪一个伙伴）：")
    log("1) 标准 Fano 与伙伴各自都是 STS(7)：21 个点对，每个点对在标准 Fano 中恰在1个块中，在伙伴中也恰在1个块中。")
    log("2) 因此，把标准的7个块与伙伴的7个块合在一起看成14个三角形，任一点对p恰好落在(且仅落在)这14个三角形中的2个——一个来自标准、一个来自伙伴（这是STS(7)定义直接给出的，不依赖曲面/流形结构）。")
    log("3) 块-块图的边定义 = 标准块i与伙伴块j共享一个点对；对偶图的边定义 = 两个三角形共享一条曲面边(=一个点对)。")
    log("   由(2)，每个点对唯一确定的那一对三角形，必然是「一个标准块+一个伙伴块」；两个定义在同一14节点集合上，用的是完全相同的判据(共享同一个点对)，因此逐条边（连同标签）必然相同。")
    log("4) 同一个系统内部两个块不可能共享点对(STS(7)里任两块至多共1点)，所以不存在「标准-标准」或「伙伴-伙伴」的边需要排除，两图的节点/边范围也一致。")
    log("结论: 边集相等对全部8个伙伴恒成立，是STS(7)+无公共块这两个前提的直接推论，不依赖于「是否闭曲面」。")
    log("")
    log("哪一步真正用到了闭曲面/流形结构，哪一步没用到：")
    log("- 没用到闭曲面结构的步骤: 对偶图的边集构造本身——它只用到「每个点对在14个三角形里出现几次、是哪两个」，这是纯计数事实，闭曲面与否不改变这个计数(只要每点对恰出现2次即可，2次是STS(7)给出的，不需要额外验证link)。")
    log("- 用到闭曲面结构(而且是唯一用到的地方)的步骤: 顶点link是否为单个圈——这个性质不影响边集相不相等，只影响这个14-三角形复形是否真的是一个『流形意义下的闭曲面』(而非例如某点周围粘出多个圈的伪流形)。它是一个独立的几何读数，不参与边集相等这条判定链。")

    with open(
        "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/handshake_edge_sets_all_partners_results.txt",
        "w",
        encoding="utf-8",
    ) as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
