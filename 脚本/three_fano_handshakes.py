"""
Extension of `handshake_edge_sets_all_partners.py` from two-way to three-way
("three-piece") handshakes among the 30 Steiner triple systems on 7 points
(all Fano planes, STS(7)).

What it computes:
  1. Reuses `find_all_sts()` (plain backtracking exact-cover enumeration) to
     get all 30 STS(7), each a list of 7 frozenset triples (blocks).
  2. For all C(30,2) = 435 unordered pairs, the number of common blocks
     (|A ∩ B| as sets of blocks, i.e. how many of the 7 triples coincide).
     Reports the distribution of this count over the 435 pairs.
  3. For all C(30,3) = 4060 unordered triples {A,B,C}, the pattern
     (sorted tuple of the three pairwise common-block counts
     |A∩B|, |A∩C|, |B∩C|). Reports counts per distinct sorted pattern.
  4. "Complete three-piece handshake": triples where all three pairwise
     common-block counts are 0. Reports the count.
  5. "Incomplete three-piece handshake": triples where exactly two of the
     three pairwise counts are 0. Reports the count, and for each distinct
     value of the third (nonzero) pairwise count, how many triples have
     that value.
  6. For each incomplete-handshake triple, identifies the "center" system
     (the one common to both zero-pairs) and calls it B, the other two A
     and C, forming a chain A-B-C with common-block count 0 on both A-B and
     B-C edges. For each such chain, checks whether the 14-block union A∪B
     and the 14-block union B∪C are each a closed surface, reusing the
     original script's `check_closed_surface` diagnostic (every point-pair
     lies in exactly 2 of the 14 triangles; every vertex's link is a single
     cycle, not a disjoint union of cycles).

Scope: this script only concerns three STS(7) on the SAME 7-point set
{0,...,6}. It does not touch gluing across different point sets, shared-
point 13-point models, or any other reading of "three pieces". "N-fold"
here always means the number of systems (pieces) in a handshake tuple (2
or 3), never the number of points in a block (which is fixed at 3 for
every STS(7) block, i.e. "n-body" = 3 throughout and is not varied here).

Output: printed table plus `three_fano_handshakes_results.txt`
(UTF-8, third person).
"""

import itertools
from collections import Counter

import networkx as nx


N_POINTS = 7


def find_all_sts(n=N_POINTS):
    """All Steiner triple systems on n points, each as a list of 7 frozenset triples.
    (Verbatim reuse of the enumeration in handshake_edge_sets_all_partners.py.)"""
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


def common_block_count(sts_a, sts_b):
    """Number of blocks (triples) shared between two STS(7), as an integer 0..7."""
    return len(set(sts_a) & set(sts_b))


def check_closed_surface(std_blocks, par_blocks):
    """Returns (pair_multiplicity_ok, link_is_single_cycle_ok, details), for the
    14-triangle gluing formed by two disjoint-block-set STS(7) systems.
    (Verbatim reuse of the diagnostic in handshake_edge_sets_all_partners.py.)"""
    triangles = [("A", i, std_blocks[i]) for i in range(7)] + [("B", j, par_blocks[j]) for j in range(7)]

    pair_to_tris = {}
    for label, idx, tri in triangles:
        for pair in itertools.combinations(sorted(tri), 2):
            pair_to_tris.setdefault(frozenset(pair), []).append((label, idx))
    all_pairs_ok = all(len(v) == 2 for v in pair_to_tris.values())
    all_21_present = len(pair_to_tris) == 21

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


def main():
    lines = []

    def log(s=""):
        print(s)
        lines.append(s)

    all_sts = find_all_sts()
    n = len(all_sts)
    log(f"枚举得到 7 点上 Fano 平面(STS(7))总数: {n} (预期 30)")
    log("")

    # ---- 读数 1: 435 个无序对的公共块数分布 ----
    log("=== 读数1: 30 个 STS(7) 两两之间的公共块数分布 (共 C(30,2)=435 对) ===")
    pair_common = {}
    pair_dist = Counter()
    idx_pairs = list(itertools.combinations(range(n), 2))
    for i, j in idx_pairs:
        c = common_block_count(all_sts[i], all_sts[j])
        pair_common[(i, j)] = c
        pair_dist[c] += 1
    total_pairs = len(idx_pairs)
    log(f"总对数: {total_pairs} (核对 C(30,2)=435: {total_pairs == 435})")
    for c in sorted(pair_dist):
        log(f"  公共块数={c}: {pair_dist[c]} 对")
    log("")

    # ---- 读数 2: 4060 个无序三元组按 (|A∩B|,|A∩C|,|B∩C|) 排序后的模式分类 ----
    log("=== 读数2: 全部无序三元组 {A,B,C} (共 C(30,3)=4060) 按三对公共块数模式(排序后)分类计数 ===")
    idx_triples = list(itertools.combinations(range(n), 3))
    total_triples = len(idx_triples)
    log(f"总三元组数: {total_triples} (核对 C(30,3)=4060: {total_triples == 4060})")

    pattern_count = Counter()
    triple_info = []  # (i,j,k, dAB, dAC, dBC) raw (unsorted, positional) counts
    for i, j, k in idx_triples:
        dij = pair_common[(i, j)]
        dik = pair_common[(i, k)]
        djk = pair_common[(j, k)]
        pattern = tuple(sorted((dij, dik, djk)))
        pattern_count[pattern] += 1
        triple_info.append((i, j, k, dij, dik, djk))

    for pattern in sorted(pattern_count):
        log(f"  模式(排序后) {pattern}: {pattern_count[pattern]} 个三元组")
    log(f"  模式种类数: {len(pattern_count)}")
    log("")

    # ---- 读数 3: 完全三片握手 (三对全为0) ----
    log("=== 读数3: 完全三片握手 (三对公共块数全为0) ===")
    complete = [t for t in triple_info if t[3] == 0 and t[4] == 0 and t[5] == 0]
    log(f"完全三片握手三元组数: {len(complete)}")
    if len(complete) == 0:
        log("读数为0。文献对照：请查 Cayley 1850 关于 7 点上两两不交 Steiner 三元系至多两个的结论是否与此一致（核对留给主线程，此处不展开论证）。")
    else:
        for (i, j, k, dij, dik, djk) in complete:
            log(f"  三元组 (idx {i},{j},{k})")
    log("")

    # ---- 读数 4: 不完全三片握手 (恰两对为0) ----
    log("=== 读数4: 不完全三片握手 (三对中恰有两对公共块数为0) ===")
    incomplete = []
    for (i, j, k, dij, dik, djk) in triple_info:
        zeros = [dij == 0, dik == 0, djk == 0]
        if sum(zeros) == 2:
            incomplete.append((i, j, k, dij, dik, djk, zeros))
    log(f"不完全三片握手三元组数: {len(incomplete)}")

    third_value_dist = Counter()
    for (i, j, k, dij, dik, djk, zeros) in incomplete:
        # the single nonzero pairwise count among the three
        vals = [dij, dik, djk]
        nonzero_vals = [v for v, z in zip(vals, zeros) if not z]
        assert len(nonzero_vals) == 1
        third_value_dist[nonzero_vals[0]] += 1
    log("第三对(非零那对)的公共块数分布:")
    for v in sorted(third_value_dist):
        log(f"  第三对公共块数={v}: {third_value_dist[v]} 个三元组")
    log("")

    # ---- 读数 5: 对不完全握手链 A-B-C (B居中) 检验 A∪B, B∪C 是否闭曲面 ----
    log("=== 读数5: 不完全三片握手链 A-B-C (B为公共于两条0边的中心系统) 的闭曲面校验 ===")
    log("(A-B 与 B-C 两对公共块数为0；A-C 为非零第三对。对 A∪B 与 B∪C 各自的14块拼接分别做闭曲面校验)")

    surface_summary = Counter()
    example_lines = []
    for (i, j, k, dij, dik, djk, zeros) in incomplete:
        # positions: pair (i,j)->dij, (i,k)->dik, (j,k)->djk
        # find center = index common to the two zero pairs
        pos_pairs = [(i, j, dij), (i, k, dik), (j, k, djk)]
        zero_pairs = [(a, b) for (a, b, d) in pos_pairs if d == 0]
        # center = element appearing in both zero pairs
        elems = zero_pairs[0][0], zero_pairs[0][1], zero_pairs[1][0], zero_pairs[1][1]
        center = None
        for e in (zero_pairs[0]):
            if e in zero_pairs[1]:
                center = e
                break
        others = [e for e in (i, j, k) if e != center]
        a_idx, c_idx = others[0], others[1]
        b_idx = center

        A = all_sts[a_idx]
        B = all_sts[b_idx]
        C = all_sts[c_idx]

        ab_pairs_ok, ab_link_ok, _ = check_closed_surface(A, B)
        bc_pairs_ok, bc_link_ok, _ = check_closed_surface(B, C)
        ab_closed = ab_pairs_ok and ab_link_ok
        bc_closed = bc_pairs_ok and bc_link_ok

        key = (ab_closed, bc_closed)
        surface_summary[key] += 1
        if len(example_lines) < 6:
            example_lines.append(
                f"  例: A={a_idx} B(中心)={b_idx} C={c_idx}, A∪B闭曲面={ab_closed}(点对{ab_pairs_ok},link{ab_link_ok}), "
                f"B∪C闭曲面={bc_closed}(点对{bc_pairs_ok},link{bc_link_ok}), 第三对A-C公共块数={pair_common[tuple(sorted((a_idx, c_idx)))]}"
            )

    log(f"链总数(=不完全握手三元组数): {len(incomplete)}")
    log("按 (A∪B 是否闭曲面, B∪C 是否闭曲面) 分类计数:")
    for key in sorted(surface_summary, key=lambda x: (x[0], x[1])):
        log(f"  {key}: {surface_summary[key]} 条链")
    log("样例(最多6条):")
    for l in example_lines:
        log(l)
    log("")

    log("=== 指令缺陷检查 ===")
    log("无。任务范围(同一7点集上的三个STS(7))与工具能力匹配，未发现问题问错/前提有误/范围不合理/工具做不到之处。")

    out_path = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/three_fano_handshakes_results.txt"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
