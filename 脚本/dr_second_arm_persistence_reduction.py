"""
Second independent arm for the rank d_r readings in
`product/math/谱序列·链复形·n体耦合.md`, task A.

What it computes: on the n-torus cube complex Z_2^n / 2Z_2^n over F2
(cells = pairs (v, mask), v in F2^n a vertex position, mask subset of
{0..n-1} a direction set, dim = |mask|, total 4^n cells), with the
weighted filtration s(v,mask) = sum_{i in mask} w_i, this script computes
rank d_r for every r by running the STANDARD PERSISTENT-HOMOLOGY COLUMN
REDUCTION ALGORITHM (matrix reduction over F2, cells sorted by filtration
value) on the global boundary matrix, then reading off r = (filtration of
the death cell) - (filtration of the birth cell) for every persistence
pair produced by the reduction.

This is deliberately NOT the sub-quotient formula rank(d_r) = dim(Z_r/(Z_
{r-1}+B_{r-1})) used by the original implementation
(`three_axis_filtration_totalised_by_1d_addition.py` and friends, which
this script does not read). Persistence-pair reduction and the spectral
sequence sub-quotient bookkeeping are different algorithms computing (per
a known correspondence for filtered chain complexes with this
monotonicity) the same page ranks; agreement between the two is the
target reading, not an assumption.

Scope: only rank d_r counts, summed over all internal homological
degrees (the product document's tables are single r -> count numbers
without a further degree breakdown, so this script matches that
granularity). Boundary is over F2 (mod-2 symmetric difference). Weights
w_i are assumed positive integers (as in every case checked here), which
is what guarantees s strictly decreases along every single boundary term
and hence gives a valid sublevel-set filtration compatible with the
persistence algorithm's requirement that faces sort strictly before
cofaces.

Readings produced:
  1. n=3, 8 fixed weight vectors -> rank d_r table, compared to the
     document's recorded values.
  2. Consecutive weights w=(1,2,...,n) for n=1..5 -> rank d_r table,
     compared to the document's recorded values and to the closed form
     rank d_k = 2^(2n-1-k).
  3. Conservation check for every case: sum_r rank(d_r) should equal
     (4^n - 2^n)/2, and the number of unpaired cells should equal 2^n.

Output: printed table plus `dr_second_arm_persistence_reduction_results.txt`
(also UTF-8, third person, values only).
"""

import itertools
from collections import Counter


def build_cells(n):
    """All (v, mask) cells of the n-torus cube complex; v, mask are ints in [0, 2**n)."""
    cells = []
    for mask in range(1 << n):
        for v in range(1 << n):
            cells.append((v, mask))
    return cells


def sval(cell, w, n):
    v, mask = cell
    return sum(w[i] for i in range(n) if mask & (1 << i))


def popcount(x):
    return bin(x).count("1")


def compute_rank_dr(n, w):
    """Runs the standard F2 persistence column-reduction algorithm and returns
    (Counter mapping r -> rank d_r, total_paired, unpaired_count, total_cells)."""
    cells = build_cells(n)
    N = len(cells)
    idx_of = {c: i for i, c in enumerate(cells)}

    # sort by filtration value ascending; ties broken by original index (stable sort)
    order = sorted(range(N), key=lambda i: sval(cells[i], w, n))
    pos_of_orig = {orig: pos for pos, orig in enumerate(order)}
    cell_at_pos = [cells[orig] for orig in order]

    # build boundary columns expressed in "pos" indices (F2 symmetric difference)
    columns = [set() for _ in range(N)]
    for pos_j in range(N):
        v, mask = cell_at_pos[pos_j]
        bits = [i for i in range(n) if mask & (1 << i)]
        col = set()
        for i in bits:
            m2 = mask & ~(1 << i)
            for f in ((v, m2), (v ^ (1 << i), m2)):
                p = pos_of_orig[idx_of[f]]
                if p in col:
                    col.remove(p)
                else:
                    col.add(p)
        columns[pos_j] = col

    low_to_col = {}
    pairs = []
    for j in range(N):
        col = columns[j]
        while col:
            low = max(col)
            if low in low_to_col:
                col = col ^ columns[low_to_col[low]]
            else:
                break
        columns[j] = col
        if col:
            low = max(col)
            low_to_col[low] = j
            pairs.append((low, j))

    rank_counter = Counter()
    for i, j in pairs:
        si = sval(cell_at_pos[i], w, n)
        sj = sval(cell_at_pos[j], w, n)
        r = sj - si
        assert r > 0, "boundary must strictly decrease filtration value"
        rank_counter[r] += 1

    paired_positions = set()
    for i, j in pairs:
        paired_positions.add(i)
        paired_positions.add(j)
    unpaired = N - len(paired_positions)

    return rank_counter, len(pairs), unpaired, N


def fmt_pages(counter):
    return " · ".join(f"页{r}: {counter[r]}" for r in sorted(counter))


def main():
    lines = []

    def log(s=""):
        print(s)
        lines.append(s)

    log("=== Task A.1: n=3, 8 fixed weight vectors ===")
    doc_n3 = {
        (1, 1, 1): {1: 28},
        (1, 1, 2): {1: 24, 2: 4},
        (1, 2, 2): {1: 16, 2: 12},
        (1, 2, 3): {1: 16, 2: 8, 3: 4},
        (1, 2, 4): {1: 16, 2: 8, 4: 4},
        (1, 3, 5): {1: 16, 3: 8, 5: 4},
        (2, 5, 9): {2: 16, 5: 8, 9: 4},
        (1, 4, 16): {1: 16, 4: 8, 16: 4},
    }
    n = 3
    for w, doc_val in doc_n3.items():
        rc, npairs, unpaired, N = compute_rank_dr(n, list(w))
        match = dict(rc) == doc_val
        log(f"权 {w}: 原值 {fmt_pages(Counter(doc_val))} | 你的值 {fmt_pages(rc)} | 吻合={match}")
        expected_sum = (4 ** n - 2 ** n) // 2
        log(f"    守恒: sum_r={sum(rc.values())} (预期 {expected_sum}), 未配对={unpaired} (预期 {2**n})")

    log("")
    log("=== Task A.2: consecutive weights w=(1..n), n=1..5 ===")
    doc_consec = {
        1: {1: 1},
        2: {1: 4, 2: 2},
        3: {1: 16, 2: 8, 3: 4},
        4: {1: 64, 2: 32, 3: 16, 4: 8},
        5: {1: 256, 2: 128, 3: 64, 4: 32, 5: 16},
    }
    for n in range(1, 6):
        w = list(range(1, n + 1))
        rc, npairs, unpaired, N = compute_rank_dr(n, w)
        doc_val = doc_consec[n]
        match = dict(rc) == doc_val
        closed_form = {k: 2 ** (2 * n - 1 - k) for k in range(1, n + 1)}
        cf_match = dict(rc) == closed_form
        log(f"n={n} w={tuple(w)}: 原值 {fmt_pages(Counter(doc_val))} | 你的值 {fmt_pages(rc)} | 吻合原值={match} | 吻合闭式={cf_match}")
        expected_sum = (4 ** n - 2 ** n) // 2
        log(f"    守恒: sum_r={sum(rc.values())} (预期 {expected_sum}), 未配对={unpaired} (预期 {2**n})")

    with open(
        "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/dr_second_arm_persistence_reduction_results.txt",
        "w",
        encoding="utf-8",
    ) as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
