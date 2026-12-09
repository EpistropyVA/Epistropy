r"""
Does the downstream closure pin down the build-stage choice?

THE CLAIM UNDER TEST (V, this session)
--------------------------------------
"收敛的条件唯一（16D），上游进入的输出应该也是唯一的。非系统来看有自由度，
 但是考虑上下游，没有自由度了。"

i.e. locally the build stage looks under-determined -- `euler_arm_for_period2_beta2.py`
found 18 admissible subsets reaching the doc's 10D value b2=24, and 7 more reaching
11D b2=34 -- but that freedom may be an artefact of looking at the build stage in
isolation.  Impose the downstream closure readings and it may collapse.

WHAT IS BEING MEASURED
----------------------
Doc `互洽（终）` §30 records three closure experiments, all downstream of the same
"3 build", with these verbatim readings:

    Exp 1   3 build + K-close(全连)            beta = (1,0,0,0),  Tet = 90
    Exp 1b  3 build + K-close(除 v8, v12)      beta = (1,0,16,0)
    Exp 1c  3 build + 只连 v8, v12             beta = (1,1,34,0)

K-close here = attach one new vertex v16 by a cone onto a specified neighbour set:
    全连          -> all existing vertices
    除 v8,v12     -> all existing except v8 and v12
    只连 v8,v12   -> exactly {v8, v12}

Every admissible build path is enumerated, then all three closures are run on it.
A path SURVIVES iff it reproduces all three readings exactly (including Tet=90,
which is the sharpest discriminator -- tetrahedron count is very sensitive to
which triangles sit inside the chosen neighbour sets).

Build admissibility follows the doc's own stated rule, verbatim from §30:
"build 阶段的贪心策略始终避开 v8/v12 连接 -> Tet=0 -> beta_2 只增不减",
plus the doc's own table values b2 = 16 -> 24 -> 34.
So: S avoids v8/v12, induces no triangle (keeps Tet=0), and hits the doc's b2.

SCOPE
-----
Base complex imported from `bott_period2_exploration.build_8d_base` -- the same
object used by every other arm in this directory.  Not re-derived here.

PRE-REGISTERED FALSIFICATION (written before running)
-----------------------------------------------------
  F-1  Exactly one build path survives all three closure readings.
       => V's claim holds.  The build-stage freedom is an artefact of reading the
          stage in isolation; upstream+downstream together determine it.
          The 18 and the 7 are not degrees of freedom, they are unpruned branches.

  F-2  More than one survives.
       => the downstream does NOT pin the build.  Report HOW MANY, because the
          size of the surviving set is the actual measurement, not a footnote.

  F-3  Zero survive.
       => §30's closure readings are not reachable from §30's own build values.
          This would be an internal inconsistency, not a defect of this test --
          report it as such and do NOT relax any reading to manufacture a survivor.

  F-4  The build stage itself has no admissible path at some step (e.g. the 7
       subsets at 11D exist only for some choices of the 10D subset).
       => report the branching profile; the "18 x 7" figure would then be wrong.

Nothing here is fitted: the three closure readings are inputs to a filter, never
to a construction.  No reading is used to derive itself.
"""

import sys
from itertools import combinations

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from bott_period2_exploration import build_8d_base

FORBIDDEN = {8, 12}
DOC_B2 = {13: 16, 14: 24, 15: 34}

# §30 closure experiments: label -> (neighbour-set selector, expected betti, expected Tet or None)
CLOSURES = [
    ("Exp1  K-close(all)",      "all",        (1, 0, 0, 0),  90),
    ("Exp1b K-close(no 8,12)",  "no_8_12",    (1, 0, 16, 0), None),
    ("Exp1c only {8,12}",       "only_8_12",  (1, 1, 34, 0), None),
]

results = []


def record(name, expected, got, verdict):
    results.append((name, expected, got, verdict))
    print(f"[{verdict}] {name}: expected={expected} got={got}")


def edges_inside(sc, S):
    return sum(1 for a, b in combinations(S, 2)
               if frozenset({a, b}) in sc.edge_idx)


def triangles_inside(sc, S):
    return sum(1 for a, b, c in combinations(S, 3)
               if frozenset({a, b, c}) in sc.tri_idx)


def admissible(sc, new_v):
    """Subsets satisfying the doc's stated build rule AND hitting the doc's b2."""
    avail = sorted(v for v in sc.vertices if v not in FORBIDDEN)
    cur_b2 = sc.betti()[2]
    need = DOC_B2[new_v] - cur_b2
    out = []
    for r in range(1, len(avail) + 1):
        for S in combinations(avail, r):
            if triangles_inside(sc, S) != 0:      # doc's Tet=0 column
                continue
            if 1 - len(S) + edges_inside(sc, S) == need:
                out.append(S)
    return out


def close_and_read(sc, mode):
    """Attach v16 by a cone onto the mode's neighbour set; return (betti, Tet)."""
    verts = sorted(sc.vertices)
    if mode == "all":
        S = verts
    elif mode == "no_8_12":
        S = [v for v in verts if v not in FORBIDDEN]
    elif mode == "only_8_12":
        S = [v for v in verts if v in FORBIDDEN]
    else:
        raise ValueError(mode)
    c = sc.copy()
    c.insert_vertex_with_cone(16, S)
    return c.betti(), c.stats()[3]


def main():
    print("=" * 78)
    print("Does downstream closure pin the build choice?")
    print("=" * 78)

    base = build_8d_base()
    print(f"8D base betti = {base.betti()}  stats(V,E,F,T) = {base.stats()}")

    # ── build stage: enumerate the branching tree ────────────────────────────
    S13 = admissible(base, 13)
    print(f"\n9D  (v13, target b2=16): {len(S13)} admissible subset(s)")
    if len(S13) == 1:
        print(f"     forced: {S13[0]}")

    paths = []
    branch_profile = []
    for s13 in S13:
        sc9 = base.copy()
        sc9.insert_vertex_with_cone(13, s13)
        S14 = admissible(sc9, 14)
        branch_profile.append((s13, len(S14)))
        for s14 in S14:
            sc10 = sc9.copy()
            sc10.insert_vertex_with_cone(14, s14)
            S15 = admissible(sc10, 15)
            for s15 in S15:
                sc11 = sc10.copy()
                sc11.insert_vertex_with_cone(15, s15)
                paths.append((s13, s14, s15, sc11))

    n14 = sum(n for _, n in branch_profile)
    print(f"10D (v14, target b2=24): {n14} admissible subset(s) total")
    print(f"11D (v15, target b2=34): complete build paths = {len(paths)}")

    if not paths:
        record("Build stage has any admissible complete path?", ">=1", 0,
               "FAIL -> F-4: doc's own build values unreachable in sequence")
        return

    # ── downstream filter ───────────────────────────────────────────────────
    print("\n" + "-" * 78)
    print("Applying §30's three closure readings as a filter")
    print("-" * 78)

    survivors = []
    per_exp_pass = {label: 0 for label, *_ in CLOSURES}

    for (s13, s14, s15, sc11) in paths:
        ok_all = True
        for label, mode, exp_betti, exp_tet in CLOSURES:
            bb, tet = close_and_read(sc11, mode)
            hit = (tuple(bb) == exp_betti) and (exp_tet is None or tet == exp_tet)
            if hit:
                per_exp_pass[label] += 1
            else:
                ok_all = False
        if ok_all:
            survivors.append((s13, s14, s15))

    print(f"\npaths tested: {len(paths)}")
    for label, *_ in CLOSURES:
        print(f"  {label:26s} satisfied by {per_exp_pass[label]:4d} / {len(paths)} paths")
    print(f"\npaths satisfying ALL THREE: {len(survivors)}")

    if len(survivors) == 1:
        s13, s14, s15 = survivors[0]
        print(f"\n  UNIQUE PATH")
        print(f"    v13 -> {s13}")
        print(f"    v14 -> {s14}")
        print(f"    v15 -> {s15}")
        record("Downstream closure pins the build to a unique path?",
               1, len(survivors), "PASS -> F-1: no freedom once upstream+downstream imposed")
    elif len(survivors) == 0:
        record("Downstream closure reachable from doc's own build values?",
               ">=1", 0, "FAIL -> F-3: §30 closure readings unreachable from §30 build values")
    else:
        for s13, s14, s15 in survivors[:10]:
            print(f"    v13->{s13}  v14->{s14}  v15->{s15}")
        if len(survivors) > 10:
            print(f"    ... and {len(survivors)-10} more")
        record("Downstream closure pins the build to a unique path?",
               1, len(survivors), "ANOMALY -> F-2: freedom survives the downstream filter")

    # ── summary ─────────────────────────────────────────────────────────────
    print("\n" + "=" * 78)
    n_pass = sum(1 for *_, v in results if v.startswith("PASS"))
    n_fail = sum(1 for *_, v in results if v.startswith("FAIL"))
    n_anom = sum(1 for *_, v in results if v.startswith("ANOMALY"))
    print(f"PASS: {n_pass} | FAIL: {n_fail} | ANOMALY: {n_anom} | TOTAL: {len(results)}")
    print("=" * 78)
    for name, exp, got, verdict in results:
        print(f"  {verdict} | {name} | expected={exp} got={got}")


if __name__ == "__main__":
    main()
