# -*- coding: utf-8 -*-
r"""
Does stabiliser type track B4's two columns?

THE CLAIM UNDER TEST (V, this session)
--------------------------------------
"集合稳定子是在复制典范性几何构形？逐点是单集合内部走最优堆积似的计数？"

Read against `边界层析 附录B`, entry B4, verbatim:

    B4 有序传递律 (引擎: 滤链包含级联 vs 逐维替换极值;
                   经典锚 = 最优堆积链逐维不嵌入, A₂⊄A₃)

The proposed mapping:
    setwise stabiliser   -> the configuration is preserved as a shape,
                            labels may move          -> 滤链包含 column
    pointwise stabiliser -> every vertex pinned individually,
                            nothing moves inside     -> 逐维替换极值 column

That is a shape-match between two dichotomies.  A shape-match is not a
criterion.  This script turns it into one.

WHAT IS MEASURED
----------------
For each of the 126 admissible build paths (S13, S14, S15):

  A. |Stab| under Aut_{8,12}(base), setwise.  Orbit size = 6 / |Stab|.
     |Stab| = 6  <=>  orbit size 1  <=>  典范 by `同名登记 §25.4`.

  B. Filtration structure of the three neighbour sets:
       - full chain      S13 ⊇ S14 ⊇ S15  (or the reverse inclusion)
       - depth-1 only    S13 ⊇ S14 and S13 ⊇ S15, but S14, S15 incomparable
       - neither
     The open-items list records the depth-1 reading for the doc's own path verbatim:
       "实测 S₁₃ ⊃ S₁₄、S₁₃ ⊃ S₁₅，而 S₁₄ 与 S₁₅ 不可比（S₁₅ 含 3、7，S₁₄ 不含）"
     measured on ONE path.  Here it is measured on all 126, which settles
     whether incomparability is generic or specific to that path.

  C. The greedy increment d(beta_2) = 1 - |S| + e(S) at each step against the
     constrained maximum, i.e. how far each step is from the 逐维取极值 rule
     that `euler_arm_for_period2_beta2_results.txt` already judged false
     (doc needs +8 / +10 at 10D / 11D; constrained max is +13 at both).

Then A is cross-tabulated against B and C.

WHAT WOULD MAKE THE CLAIM TRUE
------------------------------
The claim predicts an ALIGNMENT: the |Stab| = 6 paths should be the ones whose
neighbour sets form a filtration chain, and the |Stab| = 1 paths should be the
ones behaving extremally / packing-like.  Concretely:

  If the cross-tabulation of |Stab| against filtration type is close to
  diagonal, the mapping has content.  If |Stab| and filtration type are
  independent -- every filtration type appearing at every |Stab| in roughly the
  product proportions -- the mapping is a coincidence of vocabulary, and B4's
  two columns are not what the two stabilisers distinguish.

Independence is the null here and it is a real possibility, so this is not a
gate that can only confirm.

PRE-REGISTERED FALSIFICATION (written before running)
-----------------------------------------------------
  J-1  |Stab| and filtration type are statistically independent
       (every cell populated near its product proportion).
       => the mapping is vocabulary, not structure.  Say so plainly; do not
          rescue it by re-reading either side.

  J-2  The cross-tabulation is exactly diagonal: |Stab|=6 <=> full chain.
       => the mapping has content and B4's two columns are distinguished by
          stabiliser type on this object.

  J-3  Partial alignment (one implication holds, its converse fails).
       => report WHICH implication survives.  A one-way implication is a
          weaker and different statement than the claim, and must not be
          reported as the claim.

  J-4  No path anywhere forms a full chain S13 ⊇ S14 ⊇ S15.
       => the filtration column is empty on this object; the comparison cannot
          be made here at all, and B4's applicability to this cascade is the
          finding, not the mapping.

  J-5  The doc's own path does not reproduce the archived depth-1 reading.
       => this script and the archived reading disagree; nothing below is
          usable until located.

SCOPE
-----
Base, admissibility, and automorphisms all imported verbatim from the scripts
already in this directory.  Nothing re-derived.
"""

import sys
from collections import Counter, defaultdict
from itertools import combinations

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from does_downstream_closure_pin_the_build_choice import (
    admissible, FORBIDDEN, edges_inside, triangles_inside,
)
from bott_period2_exploration import build_8d_base
from is_the_54_an_orbit_count_of_aut_base import automorphisms, apply_path

RESULTS = []
DOC_PATH_15 = (0, 1, 2, 3, 4, 5, 6, 7, 9, 10)      # §30's own v15 choice


def record(name, expected, got, verdict):
    RESULTS.append((name, expected, got, verdict))
    print(f"[{verdict}] {name}: expected={expected} got={got}")


def filtration_type(path):
    s13, s14, s15 = (set(S) for S in path)
    a = s14 <= s13
    b = s15 <= s13
    comparable = (s15 <= s14) or (s14 <= s15)
    if a and b and comparable:
        return "full chain"
    if a and b:
        return "depth-1 only"
    return "neither"


def main():
    print("=" * 78)
    print("Does stabiliser type track B4's two columns?")
    print("=" * 78)

    base = build_8d_base()
    auts, truncated = automorphisms(base)
    if truncated:
        record("automorphism enumeration", "complete", "truncated",
               "FAIL -> void")
        return
    sub = [p for p in auts
           if {p[v] for v in FORBIDDEN if v in p} == set(FORBIDDEN)]
    G = len(sub)
    print(f"|Aut_{{8,12}}(base)| = {G}")

    # ---- enumerate paths, carrying the intermediate complexes -------------
    rows = []
    S13 = admissible(base, 13)
    for s13 in S13:
        c13 = base.copy()
        c13.insert_vertex_with_cone(13, s13)
        max14 = max(1 - len(S) + edges_inside(c13, S)
                    for r in range(1, len(c13.vertices) + 1)
                    for S in combinations(
                        sorted(v for v in c13.vertices if v not in FORBIDDEN), r)
                    if triangles_inside(c13, S) == 0)
        for s14 in admissible(c13, 14):
            c14 = c13.copy()
            c14.insert_vertex_with_cone(14, s14)
            max15 = max(1 - len(S) + edges_inside(c14, S)
                        for r in range(1, len(c14.vertices) + 1)
                        for S in combinations(
                            sorted(v for v in c14.vertices
                                   if v not in FORBIDDEN), r)
                        if triangles_inside(c14, S) == 0)
            d14 = 1 - len(s14) + edges_inside(c13, s14)
            for s15 in admissible(c14, 15):
                d15 = 1 - len(s15) + edges_inside(c14, s15)
                rows.append({
                    "path": (s13, s14, s15),
                    "d14": d14, "max14": max14,
                    "d15": d15, "max15": max15,
                })
    print(f"admissible build paths: {len(rows)}")

    # ---- A: stabilisers ----------------------------------------------------
    for r in rows:
        r["stab"] = sum(1 for p in sub if apply_path(p, r["path"]) == r["path"])
        r["orbit"] = G // r["stab"]
        r["filt"] = filtration_type(r["path"])

    # ---- J-5: reproduce the archived depth-1 reading -----------------------
    doc_rows = [r for r in rows if r["path"][2] == DOC_PATH_15]
    if doc_rows:
        types = {r["filt"] for r in doc_rows}
        record("J-5: the doc's own v15 path reproduces the archived "
               "'depth-1 only' reading",
               "'depth-1 only' present", sorted(types),
               "PASS" if "depth-1 only" in types else
               "FAIL -> J-5: disagreement with the archived reading")
    else:
        record("J-5: the doc's own v15 path is among the admissible paths",
               "present", "absent",
               "FAIL -> J-5: enumeration does not contain the doc's path")

    # ---- B: how generic is incomparability? -------------------------------
    filt_census = Counter(r["filt"] for r in rows)
    print(f"\nfiltration type census: {dict(filt_census)}")
    if filt_census.get("full chain", 0) == 0:
        record("J-4: some path forms a full chain S13 ⊇ S14 ⊇ S15",
               ">= 1", 0,
               "ANOMALY -> J-4: the filtration column is empty on this object; "
               "B4's applicability here is the finding, not the mapping")

    # ---- cross-tabulation --------------------------------------------------
    table = defaultdict(Counter)
    for r in rows:
        table[r["stab"]][r["filt"]] += 1
    filt_keys = sorted(filt_census)
    print("\ncross-tabulation  |Stab| x filtration type")
    print("  |Stab| | " + " | ".join(f"{k:>13}" for k in filt_keys) + " | total")
    for s in sorted(table):
        tot = sum(table[s].values())
        print(f"  {s:>6} | " +
              " | ".join(f"{table[s][k]:>13}" for k in filt_keys) +
              f" | {tot:>5}")

    # expected counts under independence
    n = len(rows)
    print("\nexpected under independence (|Stab| _||_ filtration):")
    for s in sorted(table):
        tot = sum(table[s].values())
        exp = [tot * filt_census[k] / n for k in filt_keys]
        print(f"  {s:>6} | " + " | ".join(f"{e:>13.1f}" for e in exp))

    # ---- J-1 / J-2 / J-3 ---------------------------------------------------
    canonical = [r for r in rows if r["stab"] == G]
    canon_full = sum(1 for r in canonical if r["filt"] == "full chain")
    full_rows = [r for r in rows if r["filt"] == "full chain"]
    full_canon = sum(1 for r in full_rows if r["stab"] == G)

    fwd = (len(canonical) > 0 and canon_full == len(canonical))
    bwd = (len(full_rows) > 0 and full_canon == len(full_rows))

    if fwd and bwd:
        record("J-2: |Stab|=6  <=>  full filtration chain",
               "both directions", "both directions",
               "PASS -> J-2: the mapping has content on this object")
    elif fwd or bwd:
        which = ("典范 => full chain" if fwd else "full chain => 典范")
        record("J-3: only one implication survives",
               "both directions", which,
               f"ANOMALY -> J-3: only '{which}' holds; this is weaker than "
               f"the claim and must not be reported as the claim")
    else:
        maxdev = 0.0
        for s in sorted(table):
            tot = sum(table[s].values())
            for k in filt_keys:
                exp = tot * filt_census[k] / n
                if exp:
                    maxdev = max(maxdev, abs(table[s][k] - exp) / exp)
        record("J-1: |Stab| and filtration type are independent",
               "max relative deviation from independence",
               f"{maxdev:.2f}",
               "ANOMALY -> J-1: no alignment; the mapping is vocabulary, "
               "not structure" if maxdev < 0.35 else
               "ANOMALY -> neither implication holds, but the deviation from "
               "independence is large; the association is real but is not "
               "the claimed equivalence")

    # ---- C: distance from the extremal rule --------------------------------
    print("\ndistance from 逐维取极值 (greedy) at each step:")
    for tag, d, m in (("10D", "d14", "max14"), ("11D", "d15", "max15")):
        gaps = Counter(r[m] - r[d] for r in rows)
        print(f"  {tag}: max-minus-taken census {sorted(gaps.items())}")
    at_max = sum(1 for r in rows
                 if r["d14"] == r["max14"] and r["d15"] == r["max15"])
    record("C: paths that are extremal at BOTH steps "
           "(the doc's stated 'max-beta_2' rule)",
           "0 expected -- the rule was already judged false", at_max,
           "PASS -> consistent with the euler-arm verdict"
           if at_max == 0 else
           "ANOMALY -> some path IS extremal at both steps; revisit the "
           "euler-arm verdict")

    print("\n" + "=" * 78)
    n_pass = sum(1 for *_, v in RESULTS if v.startswith("PASS"))
    n_fail = sum(1 for *_, v in RESULTS if v.startswith("FAIL"))
    n_anom = sum(1 for *_, v in RESULTS if v.startswith("ANOMALY"))
    print(f"PASS: {n_pass} | FAIL: {n_fail} | ANOMALY: {n_anom} | "
          f"TOTAL: {len(RESULTS)}")
    print("=" * 78)
    for name, exp, got, verdict in RESULTS:
        print(f"  {verdict} | {name} | expected={exp} got={got}")


if __name__ == "__main__":
    main()
