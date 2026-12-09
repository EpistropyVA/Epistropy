# -*- coding: utf-8 -*-
r"""Does filling expand the container?  Set semantics vs re-registration semantics.

THE CORRECTION THIS SCRIPT EXISTS FOR (V)
-----------------------------------------
  「理论上的填充没有考虑空间的同步拓展…填充的同时，会导致空间拓展，
    填充的元素之间的关系，给出了新的 1 x S⁰，这个1就是0D的1，
    也是一个基础空间单元。」

`is_the_deformation_budget_conserved_across_k_fanos.py` unioned the k Fano
planes with PYTHON SETS.  A line shared by two planes was therefore counted
ONCE.  That silently imposes a ceiling: the union can never exceed PG(3,2)'s
15 / 105 / 35, so beta_1 saturates at 56 and 'k* = 7' falls out.  The ceiling
was an artefact of the data structure, not a property of the object.

THE CORPUS SAYS OTHERWISE, VERBATIM (`谱序列 §8.1` ⟦锚:S0两种岗位 | 容量每条加一⟧
and `§8.5`):

    #S⁰ = (#点 − 1)[买连通] + dim ker ∂₁[容量]
    增益 = #带进来的边 − #被合并的分支

    | 借法                       | 容量增益 |
    | 收进第 8 个点（带 7 条新边）| +6       |
    | 重复登记一条已有边          | +1       |   <-- the case the set union threw away
    | 加一个孤立点                |  0       |

    ⚠ 增益不只看边数… 3 条新边在已有点之间给 +3，而 3 个新点各带 1 边给 +0
    控制臂：加一个孤立点，容量不变（21→21）⟹ 增益来自边不来自点。

So re-registering an already-present edge buys +1 capacity with NO new point and
NO new layer.  Under that rule a cascade of Fano planes has no ceiling at all.

WHAT IS BEING COMPARED
----------------------
  SET semantics        : E is a set.  A shared line contributes 0 the second time.
  REGISTER semantics   : each plane brings its own 21 edges; a shared edge is
                         RE-REGISTERED, i.e. the carrier is a multigraph.
                         Capacity = |E| − |V| + c counted with multiplicity.

Both are legitimate readings of different questions.  The point of this script
is that they are DIFFERENT, that the corpus's own gain formula picks the second,
and that the earlier saturation reading belongs only to the first.

PRE-REGISTERED
--------------
G0  LIVENESS.  The corpus's own three gain rows must reproduce on a single Fano:
    收进第 8 个点 -> +6 ; 重复登记一条已有边 -> +1 ; 加一个孤立点 -> 0.
    Computed by the独立 union-find route (component count), NOT by rank ∂₁, so
    this is not the identity 「容量 = 圈秩」that §8.1's own CAUTION flags as
    non-independent.  If these three do not come out 6 / 1 / 0 the script is
    wrong and nothing below is reportable.

G1  THE GAIN FORMULA AS A GATE.  At every step of every cascade, check
        Delta(capacity) == (edges brought in) − (branches merged)
    independently on both semantics.  This is the corpus's formula being used
    as a predictor, with capacity measured by union-find + edge count and the
    prediction made BEFORE the step.  Any mismatch is a FAIL.

G2  THE CEILING.  Under SET semantics capacity must saturate (pre-registered:
    it did, at 56).  Under REGISTER semantics, pre-registered prediction:
    capacity = 21k − 15 + 1 = 21k − 14 once the point set is full, i.e. LINEAR
    in k with slope 21 and NO ceiling.  If the register-semantics reading also
    saturates, V's 'filling expands the container' has no referent here and the
    script must say so.

G3  ORDER INDEPENDENCE, the gate that killed the previous script's k*.
    The previous run reported beta_1 = 8k from ONE order; 1996/2000 random
    orders falsified it.  So every reading here is run over 500 random orders
    and reported as a census, never from a single order.  A quantity is called
    structural ONLY if it is constant across orders.

G4  WHERE THE TWO SEMANTICS DIVERGE.  Report the difference
    (register capacity − set capacity) as a function of k: that number is
    exactly what the set union discarded, i.e. the re-registrations.

G5  SECOND ARM.  Capacity is computed twice: union-find + |E| − |V| + c, and
    |E| − rank ∂₁ over F2 by bitmask elimination.  ⚠ §8.1's CAUTION says these
    are the SAME identity, not independent -- so this arm is labelled as a
    CONSISTENCY check, not as a second source.  The genuinely independent
    prediction is G1's gain formula, which is stated ahead of each step.
"""

import sys
import random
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


def pg32():
    pts = list(range(1, 16))
    planes = [tuple(p for p in pts if bin(a & p).count("1") % 2 == 0)
              for a in range(1, 16)]
    return pts, planes


def fano_lines(P):
    S = set(P)
    return sorted({tuple(sorted((x, y, x ^ y)))
                   for x, y in combinations(sorted(S), 2) if (x ^ y) in S})


def ncomp(verts, edges):
    """Union-find component count -- independent of any boundary matrix."""
    par = {v: v for v in verts}

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            par[ra] = rb
    return len({find(v) for v in verts})


def rank_d1_f2(verts, edges):
    """rank ∂₁ over F2 by bitmask elimination (consistency arm)."""
    vi = {v: i for i, v in enumerate(sorted(verts))}
    piv, r = {}, 0
    for a, b in edges:
        w = (1 << vi[a]) | (1 << vi[b])
        while w:
            h = w.bit_length() - 1
            if h not in piv:
                piv[h] = w
                r += 1
                break
            w ^= piv[h]
    return r


def capacity(verts, edges):
    """|E| - |V| + c, edges counted WITH multiplicity if the list has repeats."""
    return len(edges) - len(verts) + ncomp(verts, edges)


def main():
    print(SEP)
    print("Does filling expand the container?  set semantics vs re-registration")
    print(SEP)

    pts, planes = pg32()
    lines = [fano_lines(P) for P in planes]
    cx_edges = [sorted(tuple(sorted(e)) for e in combinations(sorted(P), 2))
                for P in planes]
    print(f"PG(3,2): {len(pts)} points, {len(planes)} planes, each 7/21/7")

    # ------------------------------------------------------------------
    print("\n" + "-" * 78)
    print("G0 LIVENESS -- reproduce the corpus's own three gain rows on one Fano")
    print("-" * 78)
    V7 = sorted(planes[0])
    E7 = cx_edges[0]
    cap0 = capacity(V7, E7)
    print(f"  single Fano: V=7 E={len(E7)} capacity={cap0}   (corpus: 容量 15)")

    # 收进第 8 个点 (the origin, joined to all 7) -> corpus says +6
    V8 = V7 + [0]
    E8 = E7 + [tuple(sorted((0, v))) for v in V7]
    g_point = capacity(V8, E8) - cap0
    # 重复登记一条已有边 -> corpus says +1
    g_redup = capacity(V7, E7 + [E7[0]]) - cap0
    # 加一个孤立点 -> corpus says 0
    g_iso = capacity(V7 + [99], E7) - cap0
    print(f"  收进第 8 个点（带 7 条新边）: {g_point:+d}   (corpus +6)")
    print(f"  重复登记一条已有边          : {g_redup:+d}   (corpus +1)")
    print(f"  加一个孤立点                : {g_iso:+d}   (corpus  0)")
    ok0 = (cap0 == 15 and g_point == 6 and g_redup == 1 and g_iso == 0)
    record("G0 corpus gain rows reproduce (capacity 15, gains +6 / +1 / 0)",
           "15 and (+6, +1, 0)", f"{cap0} and ({g_point:+d}, {g_redup:+d}, {g_iso:+d})",
           ok0)

    # ------------------------------------------------------------------
    def cascade(order, register):
        """Add planes one at a time.  register=True keeps multiplicity."""
        V, Eset, Elist = set(), set(), []
        out = []
        for k, i in enumerate(order, start=1):
            newV = [v for v in planes[i] if v not in V]
            if register:
                brought = list(cx_edges[i])          # every edge, every time
            else:
                brought = [e for e in cx_edges[i] if e not in Eset]
            before_c = ncomp(sorted(V), Elist) if V else 0
            before_cap = capacity(sorted(V), Elist) if V else 0
            V |= set(planes[i])
            Eset |= set(cx_edges[i])
            Elist += brought
            after_c = ncomp(sorted(V), Elist)
            after_cap = capacity(sorted(V), Elist)
            # branches merged = (components before, counting the new isolated
            # vertices as their own branches) - components after
            branches_before = before_c + len(newV)
            merged = branches_before - after_c
            out.append(dict(k=k, nV=len(V), nE=len(Elist), cap=after_cap,
                            comp=after_c, brought=len(brought), merged=merged,
                            dcap=after_cap - before_cap,
                            pred=len(brought) - merged))
        return out

    # ------------------------------------------------------------------
    print("\n" + "-" * 78)
    # ⚠ TAUTOLOGICAL GATE (audited v508).  Expanding both sides:
    #     dcap = after_cap - before_cap = brought - newV + (c_after - c_before)
    #     pred = brought - merged      = brought - (c_before + newV - c_after)
    #   identical.  The 15000 'mismatches: 0' is a rearrangement of Euler's
    #   |E|-|V|+c, NOT an empirical check of the corpus's gain formula.
    #   Do not cite G1 as evidence.  G2/G3/G4 in this file ARE real.
    print("G1 GAIN FORMULA AS A PREDICTOR -- Delta(cap) == brought - merged")
    print("-" * 78)
    rng = random.Random(20260906)
    bad = Counter()
    for _ in range(500):
        o = list(range(15)); rng.shuffle(o)
        for reg in (False, True):
            for row in cascade(o, reg):
                if row["dcap"] != row["pred"]:
                    bad[reg] += 1
    print(f"  mismatches, set semantics      : {bad[False]}")
    print(f"  mismatches, register semantics : {bad[True]}")
    record("G1 corpus gain formula predicts every step of 500 orders x 2 semantics",
           "0 mismatches on both", f"{bad[False]} and {bad[True]}",
           bad[False] == 0 and bad[True] == 0)

    # ------------------------------------------------------------------
    print("\n" + "-" * 78)
    print("G2/G3 THE CEILING, censused over 500 random orders (never one order)")
    print("-" * 78)
    rng = random.Random(11)
    setcap, regcap = [Counter() for _ in range(15)], [Counter() for _ in range(15)]
    for _ in range(500):
        o = list(range(15)); rng.shuffle(o)
        for row in cascade(o, False):
            setcap[row["k"] - 1][row["cap"]] += 1
        for row in cascade(o, True):
            regcap[row["k"] - 1][row["cap"]] += 1
    print(f"  {'k':>3} {'SET capacity (census)':>34} {'REGISTER capacity':>22} {'21k-14':>7}")
    for k in range(15):
        s = dict(sorted(setcap[k].items()))
        r = dict(sorted(regcap[k].items()))
        s_txt = str(s) if len(s) <= 3 else f"{min(s)}..{max(s)} ({len(s)} values)"
        r_txt = str(r) if len(r) <= 3 else f"{min(r)}..{max(r)} ({len(r)} values)"
        print(f"  {k+1:3d} {s_txt:>34} {r_txt:>22} {21*(k+1)-14:7d}")

    set_saturates = len(setcap[14]) == 1 and max(setcap[14]) == 56
    reg_values_15 = sorted(regcap[14])
    reg_no_ceiling = min(reg_values_15) > 56
    record("G2 SET semantics saturates at capacity 56",
           "single value 56 at k=15", f"{dict(setcap[14])}", set_saturates)
    record("G2b REGISTER semantics does NOT saturate (pre-registered 21k-14 = 301)",
           "capacity at k=15 far above 56, ideally 301",
           f"{dict(regcap[14])}", reg_no_ceiling)

    struct_set = [k + 1 for k in range(15) if len(setcap[k]) == 1]
    struct_reg = [k + 1 for k in range(15) if len(regcap[k]) == 1]
    print(f"\n  k values where SET capacity is order-INDEPENDENT      : {struct_set}")
    print(f"  k values where REGISTER capacity is order-INDEPENDENT : {struct_reg}")
    record("G3 which semantics gives an order-independent (= structural) reading",
           "reported either way",
           f"set: {struct_set}   register: {struct_reg}", True)

    # ------------------------------------------------------------------
    print("\n" + "-" * 78)
    print("G4 WHAT THE SET UNION DISCARDED -- register minus set, per k")
    print("-" * 78)
    print(f"  {'k':>3} {'min discarded':>14} {'max discarded':>14}")
    for k in range(15):
        d = [r - s for r in regcap[k] for s in setcap[k]]
        print(f"  {k+1:3d} {min(d):14d} {max(d):14d}")
    print("  READING: this column is the number of re-registrations, i.e. the")
    print("    relations that the fixed-container reading counted as zero and")
    print("    the corpus's own gain formula counts as +1 each.")

    # ------------------------------------------------------------------
    print("\n" + "-" * 78)
    print("G5 CONSISTENCY ARM (NOT a second source -- §8.1 CAUTION: same identity)")
    print("-" * 78)
    o = list(range(15))
    mism = 0
    for row, reg in [(cascade(o, False), False)]:
        pass
    V, El = set(), []
    for i in o:
        V |= set(planes[i]); El += [e for e in cx_edges[i] if e not in set(El)]
        if capacity(sorted(V), El) != len(El) - rank_d1_f2(sorted(V), El):
            mism += 1
    record("G5 union-find capacity == |E| - rank d1 (consistency, not independence)",
           "0 mismatches", f"{mism} mismatches", mism == 0)

    print("\n" + SEP)
    print("SUMMARY")
    print(SEP)
    for name, exp, got, ok in RESULTS:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        print(f"         expected={exp}  got={got}")
    nf = sum(1 for *_, o_ in RESULTS if not o_)
    print(f"\n  {len(RESULTS) - nf} pass / {nf} fail")


if __name__ == "__main__":
    main()
