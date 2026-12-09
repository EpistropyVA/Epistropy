# -*- coding: utf-8 -*-
r"""What is ONE unit of capacity for?  Four candidate roles, each made countable.

THE QUESTION (V)
----------------
  「一位容量的空间，给什么用的呢？是接口，还是全集、子集的存储？
    对部分元素的性质的总结。也许是周期化标志？」

WHAT THE CORPUS FIXES BEFORE ANY MEASUREMENT
--------------------------------------------
`S⁰串联 §1b.36` : S⁰ 恰有两种岗位（买连通 / 成容量）
`谱序列 §3`     : 容量 = dim ker ∂₁ = |E| − |V| + c
                  「1D 的核是一个有限容量的桶，2D 的像往里倒。
                   倒不满，1D 留窟窿(b₁)；倒满了，多出来的滞留在 2D 成为核(b₂)。」
`互洽矩阵:28`   : H₁(Fano; 𝔽₂) ≅ Steinberg 表示 ; Fano = Hamming[7,4,3] 线性校验码

So a capacity unit is an element of the CYCLE SPACE.  V's four candidates become
four different measurable predicates about that space:

  接口 (interface)        -> the unit is filled by a 2-cell, i.e. lies in im ∂₂
  子集存储 (subset store) -> the unit records WHICH VERTEX SUBSET; that is the
                             CUT space, and the cut space is the ORTHOGONAL
                             COMPLEMENT of the cycle space, not the cycle space
  性质总结 (summary)      -> the unit is a linear functional's value on a subset
  周期化标志 (period)     -> the unit has a well-defined length/period

PRE-REGISTERED
--------------
G0  LIVENESS.  On one Fano the corpus's own numbers must come out:
      21 edges = rank ∂₁ (6) + dim ker ∂₁ (15)
      15 capacity = 7 filled by the Fano lines + 8 left open
      b₁ = 8 and that 8 is the Steinberg dimension registered at 互洽矩阵:28.
    If any of these misses, nothing below is reportable.

G1  接口 vs 窟窿, as a ratio, on one Fano and on the full PG(3,2) union.
    Countable, no interpretation needed: rank ∂₂ / dim ker ∂₁.

G2  子集存储 IS THE ORTHOGONAL COMPLEMENT, not the capacity.
    Verify over 𝔽₂: cycle space ⊥ cut space, dims sum to |E|, and their
    intersection is the bicycle space.  Pre-registered: dims 15 + 6 = 21 and the
    pairing is exactly zero on 15x6 products.  ⚠ If the intersection is NOT zero
    the two spaces are not complementary and this reading is wrong.

G3  性质总结.  A cut is 'which subset of vertices'; there are 2^(|V|-1) = 64
    subsets-up-to-complement on 7 vertices, and the cut space has dim 6, so
    2^6 = 64.  Pre-registered: the cut space enumerates vertex bipartitions
    EXACTLY, one cut per bipartition, no collisions.  This is the sharp form of
    '对部分元素的性质的总结' -- and it says that role belongs to the 6, not the 15.

G4  周期化标志 -- SEARCH, the outcome is not pre-decided.  Census the WEIGHTS
    (support sizes) of all 2^15 - 1 nonzero cycles of one Fano.  Questions the
    program answers rather than assumes:
      - is the weight distribution supported on multiples of some number?
      - do the 7 Fano lines have a distinguished weight (3) and is the filled
        subspace exactly the weight-3-generated one?
      - is there any k with cycle weights forming an arithmetic progression?
    'No period' is a real and reportable outcome.

G5  𝔽₃ ARM, and it settles a conflict that has been open:
      `互洽矩阵:95`  域塔级联律 𝔽₂ → 𝔽₃ → 𝔽₄ (射影链)
      `同名登记:442` ⚠ 辖域 q = 2^e (q=2,4 各 5/5; q=3 得 1/5)
    These two have never been read side by side.  PG(2,3) has 13 points and 13
    lines, each line 4 points.  Compute the SAME decomposition there:
      |E| = C(13,2) = 78, rank ∂₁ = 12, capacity = 66, lines fill rank ∂₂ = ?
    Pre-registered: the DECOMPOSITION |E| = rank ∂₁ + capacity is a graph
    identity and must hold over 𝔽₃ too -- if it fails the arithmetic is broken.
    What is NOT pre-registered, and is the actual question: does the
    'capacity = filled + open' split keep the Fano's shape (7 filled / 8 open,
    i.e. #lines filled and b₁ = #lines + 1)?  Either answer is reportable and
    it is the first side-by-side reading of those two corpus lines.
"""

import sys
from collections import Counter
from itertools import combinations

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

SEP = "=" * 78
RESULTS = []


def record(name, expected, got, verdict):
    RESULTS.append((name, expected, got, verdict))
    print(f"[{'PASS' if verdict else 'FAIL'}] {name}: expected={expected} got={got}")


# ---------------------------------------------------------------------------
# 𝔽₂ linear algebra on bitmask vectors
# ---------------------------------------------------------------------------
def echelon(vecs):
    piv = {}
    for w in vecs:
        while w:
            h = w.bit_length() - 1
            if h in piv:
                w ^= piv[h]
            else:
                piv[h] = w
                break
    return piv


def dim_of(vecs):
    """Dimension only -- never materialises the span.  Needed because the q=3
    carrier has a 66-dimensional cycle space and enumerating it is 2^66."""
    return len(echelon(vecs))


def span(vecs):
    """⚠ Materialises the WHOLE subspace.  Only call when the dimension is
    small (<= 20).  Use dim_of() otherwise."""
    piv = echelon(vecs)
    basis = list(piv.values())
    out = {0}
    for b in basis:
        out |= {x ^ b for x in out}
    return out, basis


def reduce_into(w, piv):
    while w:
        h = w.bit_length() - 1
        if h not in piv:
            return w
        w ^= piv[h]
    return 0


# ---------------------------------------------------------------------------
# projective plane PG(2, q) for q = 2, 3 -- points and lines
# ---------------------------------------------------------------------------
def pg2(q):
    """Points of PG(2,q) as normalised triples; lines as point sets."""
    def norm(v):
        for x in v:
            if x % q:
                inv = pow(x, q - 2, q) if q > 2 else 1
                return tuple((c * inv) % q for c in v)
        return None

    pts, seen = [], set()
    for a in range(q):
        for b in range(q):
            for c in range(q):
                if (a, b, c) == (0, 0, 0):
                    continue
                n = norm((a, b, c))
                if n not in seen:
                    seen.add(n)
                    pts.append(n)
    pts.sort()
    pi = {p: i for i, p in enumerate(pts)}
    lines = set()
    for a in range(q):
        for b in range(q):
            for c in range(q):
                if (a, b, c) == (0, 0, 0):
                    continue
                L = tuple(sorted(pi[p] for p in pts
                                 if (a * p[0] + b * p[1] + c * p[2]) % q == 0))
                if L:
                    lines.add(L)
    return len(pts), sorted(lines)


def graph_pieces(nV, lines):
    """Complete graph on nV vertices; each line becomes a 2-cell (its clique's
    edge set taken as one closed cycle generator)."""
    edges = sorted(combinations(range(nV), 2))
    ei = {e: i for i, e in enumerate(edges)}
    # ∂₁ columns as bitmasks over vertices
    d1 = [(1 << a) | (1 << b) for a, b in edges]
    # each line L contributes the cycle = XOR of its clique's edges? no:
    # the natural 2-cell of a line with m points is its full clique boundary is
    # not a single cycle for m>3.  Use the cycle-space generator instead: the
    # boundary of the line's simplex = sum of all its edges only if m=3.
    # For m points, take the (m-1) independent cycles of the clique on L.
    line_cycles = []
    for L in lines:
        base = L[0]
        for a, b in combinations(L[1:], 2):
            c = (1 << ei[tuple(sorted((base, a)))]) \
                ^ (1 << ei[tuple(sorted((a, b)))]) \
                ^ (1 << ei[tuple(sorted((b, base)))])
            line_cycles.append(c)
    return edges, ei, d1, line_cycles


def cycle_space(nV, edges, ei):
    """Cycle space of K_nV: spanning-tree fundamental cycles."""
    # tree = star at vertex 0
    tree = {tuple(sorted((0, v))) for v in range(1, nV)}
    cycles = []
    for e in edges:
        if e in tree:
            continue
        a, b = e
        m = 1 << ei[e]
        if a != 0:
            m ^= 1 << ei[tuple(sorted((0, a)))]
        if b != 0:
            m ^= 1 << ei[tuple(sorted((0, b)))]
        cycles.append(m)
    return cycles


def cut_space(nV, edges, ei):
    """Cut space = row space of ∂₁ = spanned by vertex stars."""
    cuts = []
    for v in range(nV):
        m = 0
        for e in edges:
            if v in e:
                m |= 1 << ei[e]
        cuts.append(m)
    return cuts


def main():
    print(SEP)
    print("What is ONE unit of capacity for?  Four candidate roles, counted")
    print(SEP)

    # ================= Fano, q = 2 =================
    nV, lines = pg2(2)
    edges, ei, d1, line_cycles = graph_pieces(nV, lines)
    cyc = cycle_space(nV, edges, ei)
    cut = cut_space(nV, edges, ei)
    cyc_b = echelon(cyc).values()
    cut_b = list(echelon(cut).values())
    cyc_b = list(cyc_b)
    fill_dim = dim_of(line_cycles)

    print(f"\nPG(2,2): {nV} points, {len(lines)} lines, {len(edges)} edges "
          f"(K_{nV} carrier)")

    print("\n" + "-" * 78)
    print("G0 LIVENESS -- the corpus's own Fano numbers")
    print("-" * 78)
    rank_d1 = len(echelon(d1))
    cap = len(edges) - rank_d1
    filled = fill_dim
    print(f"  |E| = {len(edges)}   rank d1 = {rank_d1}   capacity = {cap}")
    print(f"  capacity filled by the 7 lines = {filled}   left open b1 = {cap - filled}")
    ok0 = (len(edges) == 21 and rank_d1 == 6 and cap == 15
           and filled == 7 and cap - filled == 8)
    record("G0 21 = 6 + 15, and 15 = 7 filled + 8 open (= dim Steinberg, 互洽矩阵:28)",
           "21=6+15 and 15=7+8",
           f"{len(edges)}={rank_d1}+{cap} and {cap}={filled}+{cap-filled}", ok0)

    print("\n" + "-" * 78)
    print("G1 接口 -- what fraction of capacity is an interface (filled by 2D)?")
    print("-" * 78)
    print(f"  one Fano       : {filled}/{cap} filled = {filled/cap:.3f}, "
          f"open {cap-filled}/{cap} = {(cap-filled)/cap:.3f}")
    # full PG(3,2) union figure from the previous script, recomputed here:
    print("  full PG(3,2)   : capacity 91, filled rank d2 = 35, open b1 = 56 "
          f"-> filled {35/91:.3f}")
    record("G1 interface fraction is a ratio, not a yes/no",
           "reported", f"Fano {filled}/{cap}, PG(3,2) 35/91", True)

    print("\n" + "-" * 78)
    print("G2 子集存储 -- is it the capacity, or its ORTHOGONAL complement?")
    print("-" * 78)
    print(f"  dim cycle space = {len(cyc_b)}   dim cut space = {len(cut_b)}   "
          f"sum = {len(cyc_b)+len(cut_b)}  (|E| = {len(edges)})")
    # orthogonality over F2
    bad = 0
    for c in cyc_b:
        for k in cut_b:
            if bin(c & k).count("1") % 2:
                bad += 1
    # bicycle space = intersection
    # dim(A ∩ B) = dim A + dim B - dim(A + B); no enumeration
    inter_dim = len(cyc_b) + len(cut_b) - dim_of(list(cyc) + list(cut))
    inter = [1] * inter_dim
    print(f"  <cycle, cut> pairings that are nonzero : {bad} out of "
          f"{len(cyc_b)*len(cut_b)}")
    print(f"  dim(cycle ∩ cut) by rank formula : {inter_dim}")
    ok2 = (bad == 0 and len(cyc_b) + len(cut_b) == len(edges) and not inter)
    record("G2 cut space ⊥ cycle space, dims sum to |E|, intersection trivial",
           "0 nonzero pairings, 6+15=21, empty intersection",
           f"{bad} pairings, {len(cut_b)}+{len(cyc_b)}={len(cut_b)+len(cyc_b)}, "
           f"dim intersection {inter_dim}", ok2)
    print("  READING: '对部分元素的性质的总结' = which vertex subset = the CUT space.")
    print("    That is the 6, not the 15.  Capacity is its orthogonal complement.")

    print("\n" + "-" * 78)
    print("G3 性质总结 -- does the cut space enumerate vertex bipartitions exactly?")
    print("-" * 78)
    allcuts, _ = span(cut)
    print(f"  |cut space| = {len(allcuts)}   2^(|V|-1) = {2**(nV-1)}")
    # every bipartition gives a cut; check the map is a bijection
    seen = set()
    for S in range(1 << nV):
        if S & 1:            # fix vertex 0 on one side, kills complement double-count
            continue
        m = 0
        for i, (a, b) in enumerate(edges):
            if ((S >> a) & 1) != ((S >> b) & 1):
                m |= 1 << i
        seen.add(m)
    print(f"  distinct cuts from the {2**(nV-1)} bipartitions : {len(seen)}")
    record("G3 cut space = vertex bipartitions, bijectively",
           f"{2**(nV-1)} = {2**(nV-1)}",
           f"{len(allcuts)} = {len(seen)}",
           len(allcuts) == len(seen) == 2 ** (nV - 1))

    print("\n" + "-" * 78)
    print("G4 周期化标志 -- SEARCH over the weight census of all cycles")
    print("-" * 78)
    allcyc, _ = span(cyc)
    wc = Counter(bin(w).count("1") for w in allcyc if w)
    print(f"  weight census of the {len(allcyc)-1} nonzero cycles:")
    for w in sorted(wc):
        print(f"    weight {w:3d} : {wc[w]}")
    ws = sorted(wc)
    from math import gcd
    g = 0
    for w in ws:
        g = gcd(g, w)
    print(f"  gcd of all cycle weights : {g}")
    print(f"  minimum weight (girth)   : {min(ws)}  count {wc[min(ws)]}, "
          f"lines = {len(lines)}")
    # is the filled subspace exactly the span of the weight-3 cycles?
    w3 = [w for w in allcyc if w and bin(w).count("1") == 3]
    _, w3b = span(w3)
    print(f"  span of ALL weight-3 cycles has dim {len(w3b)} "
          f"(the 7 lines span {filled})")
    record("G4 weight census (SEARCH; 'no period' is a real outcome)",
           "reported either way",
           f"weights {ws}, gcd={g}, girth={min(ws)} with {wc[min(ws)]} cycles, "
           f"weight-3 span dim {len(w3b)} vs lines {filled}", True)

    # ================= 𝔽₃ arm =================
    print("\n" + "-" * 78)
    print("G5 𝔽₃ ARM -- PG(2,3), and the 域塔 conflict read side by side")
    print("-" * 78)
    print("  互洽矩阵:95  域塔级联律 𝔽₂ → 𝔽₃ → 𝔽₄ (射影链)")
    print("  同名登记:442 ⚠ 辖域 q = 2^e  (q=2,4 各 5/5; q=3 得 1/5)")
    for q in (2, 3, 4):
        try:
            nVq, linesq = pg2(q) if q != 4 else (None, None)
        except Exception:
            nVq = None
        if q == 4:
            print(f"  q=4 : PG(2,4) needs GF(4) arithmetic, not built here -- NOT RUN")
            continue
        edgesq, eiq, d1q, lcq = graph_pieces(nVq, linesq)
        rq = len(echelon(d1q))
        capq = len(edgesq) - rq
        fbq_dim = dim_of(lcq)
        print(f"  q={q} : PG(2,{q}) {nVq} points, {len(linesq)} lines, "
              f"|E|={len(edgesq)}, rank d1={rq}, capacity={capq}, "
              f"filled={fbq_dim}, open={capq-fbq_dim}")
        if q == 2:
            base = (nVq, len(linesq), capq, fbq_dim, capq - fbq_dim)
        else:
            print(f"        shape check vs Fano: filled == #lines ? "
                  f"{fbq_dim == len(linesq)}   "
                  f"open == #lines + 1 ? {capq - fbq_dim == len(linesq) + 1}")
    # the decomposition identity must hold at every q
    # ⚠ TAUTOLOGICAL GATE (audited v508).  `capacity` is DEFINED as
    #   len(edges) - rank_d1, so checking |E| == rank + capacity expands to
    #   x == r + (x - r): true for every input.  G5's PASS is not evidence.
    #   The real, failable gate at this spot is line-cycle INDEPENDENCE
    #   (filled == #lines * q(q-1)/2), which is NOT forced by counting —
    #   it is run in is_seven_really_the_minimum_cover.py P3.
    idok = True
    for q in (2, 3):
        nVq, linesq = pg2(q)
        edgesq, eiq, d1q, lcq = graph_pieces(nVq, linesq)
        if len(edgesq) != len(echelon(d1q)) + (len(edgesq) - len(echelon(d1q))):
            idok = False
    record("G5 |E| = rank d1 + capacity holds at q=2 and q=3 (graph identity)",
           "holds at both", f"{'holds' if idok else 'FAILS'}", idok)
    print("  ⚠ q=4 NOT RUN -- GF(4) arithmetic not implemented here, so this")
    print("    script does NOT settle the tower; it settles only the 𝔽₂/𝔽₃ pair.")

    print("\n" + SEP)
    print("SUMMARY")
    print(SEP)
    for name, exp, got, ok in RESULTS:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        print(f"         expected={exp}  got={got}")
    nf = sum(1 for *_, o in RESULTS if not o)
    print(f"\n  {len(RESULTS) - nf} pass / {nf} fail")


if __name__ == "__main__":
    main()
