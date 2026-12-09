# -*- coding: utf-8 -*-
r"""
Are the 126 surviving build paths 126 different complexes, or one complex
counted 126 times?

WHY THIS EXISTS
---------------
`does_downstream_closure_pin_the_build_choice_results.txt` reports:

    9D  (v13, target b2=16): 1 admissible subset
    10D (v14, target b2=24): 18 admissible subsets
    11D (v15, target b2=34): complete build paths = 126

    Exp1  K-close(all)       satisfied by 126 / 126 paths
    Exp1b K-close(no 8,12)   satisfied by 126 / 126 paths
    Exp1c only {8,12}        satisfied by 126 / 126 paths
    -> [ANOMALY F-2] freedom survives the downstream filter (expected 1, got 126)

That verdict is stated against V's claim "考虑上下游，没有自由度了".  But 126 is a
count of NEIGHBOUR SUBSETS, not a count of COMPLEXES.  The base complex has
symmetries; a subset and its image under a symmetry produce the same complex with
different labels.  Until the count is taken in the right unit, "126 degrees of
freedom" and "1 complex reachable 126 ways" are indistinguishable readings, and
they say opposite things about V's claim.

WHAT IS MEASURED
----------------
The number of ISOMORPHISM CLASSES among the 126 resulting 11D complexes (V=16).

Isomorphism is decided on the FACE POSET, not on the 1-skeleton.  Two simplicial
complexes are isomorphic iff their Hasse diagrams (nodes = simplices of every
dimension, edges = codimension-1 incidence, nodes labelled by dimension) are
isomorphic as labelled graphs.  Graph isomorphism of the 1-skeleton alone would
be WRONG here: these complexes are not flag complexes, so the same 1-skeleton can
carry different triangle sets.

Cheap invariants (f-vector, Betti, degree sequence, multiset of vertex-link
f-vectors) are computed first and used only to SPLIT the set.  Splitting is
always sound; two objects with different invariants are certainly non-isomorphic.
Merging is never done on invariants -- only an explicit isomorphism merges.

SCOPE
-----
Base complex and admissibility rule imported verbatim from
`does_downstream_closure_pin_the_build_choice` (which imports `build_8d_base`
from `bott_period2_exploration`).  Nothing is re-derived here; measuring a
differently-built base is exactly the failure this line of audits is chasing.

PRE-REGISTERED FALSIFICATION (written before running)
-----------------------------------------------------
  F-1  Exactly 1 isomorphism class.
       => the 126 are one complex relabelled.  V's claim holds once the count is
          taken in the right unit, and the earlier ANOMALY verdict was a
          unit error, not a defect in the framework.

  F-2  More than 1 class, and the classes have DIFFERENT downstream closure
       readings.
       => the closure filter was applied too coarsely; re-running it per class
          would prune.  Report which reading separates them.

  F-3  More than 1 class, all with IDENTICAL downstream closure readings.
       => genuinely distinct complexes that nothing downstream can tell apart.
          V's claim fails in the strong form, but the freedom is unobservable
          from the closure side.  Report the class sizes -- the size profile is
          the measurement, not a footnote.

  F-4  The re-enumeration does not reproduce 1 / 18 / 126.
       => this script and the previous one disagree about the same object;
          every reading here is void until that is located.

  F-5  networkx is unavailable, or an isomorphism check is inconclusive.
       => report the invariant-based LOWER BOUND on the class count and mark the
          exact count OPEN.  Do not present a lower bound as the answer.

Note on the missing tool: `pynauty` (canonical labelling) has no Windows wheel,
so there is no canonical form available; isomorphism is decided pairwise.  With
126 objects and invariant pre-splitting this is cheap, but it does NOT produce a
canonical certificate.
"""

import sys
from collections import Counter, defaultdict
from itertools import combinations

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from does_downstream_closure_pin_the_build_choice import (
    admissible,
    close_and_read,
    CLOSURES,
)
from bott_period2_exploration import build_8d_base

RESULTS = []


def record(name, expected, got, verdict):
    RESULTS.append((name, expected, got, verdict))
    print(f"[{verdict}] {name}: expected={expected} got={got}")


# ---------------------------------------------------------------------------
# face poset -> labelled Hasse graph
# ---------------------------------------------------------------------------
def faces_by_dim(sc):
    return [
        [frozenset({v}) for v in sc.vertices],
        [frozenset(f) for f in sc.edge_idx.keys()],
        [frozenset(f) for f in sc.tri_idx.keys()],
        [frozenset(f) for f in sc.tet_idx.keys()],
    ]


def hasse_graph(sc):
    import networkx as nx
    layers = faces_by_dim(sc)
    G = nx.Graph()
    for d, layer in enumerate(layers):
        for f in layer:
            G.add_node(f, dim=d)
    for d in range(1, 4):
        lower = set(layers[d - 1])
        for f in layers[d]:
            for v in f:
                sub = f - {v}
                if sub in lower:
                    G.add_edge(f, sub)
    return G


def link_fvector(sc, v):
    """f-vector of the link of vertex v: (#nbrs, #edges in link, #tris in link)."""
    nbrs = {next(iter(e - {v})) for e in
            (frozenset(k) for k in sc.edge_idx.keys()) if v in e}
    n_e = sum(1 for a, b in combinations(sorted(nbrs), 2)
              if frozenset({v, a, b}) in sc.tri_idx)
    n_t = sum(1 for a, b, c in combinations(sorted(nbrs), 3)
              if frozenset({v, a, b, c}) in sc.tet_idx)
    return (len(nbrs), n_e, n_t)


def invariant(sc):
    stats = tuple(sc.stats())
    betti = tuple(sc.betti())
    deg = Counter()
    for k in sc.edge_idx.keys():
        for v in k:
            deg[v] += 1
    degseq = tuple(sorted(deg.values()))
    links = tuple(sorted(link_fvector(sc, v) for v in sc.vertices))
    return (stats, betti, degseq, links)


def iso(sc1, sc2):
    """True simplicial isomorphism via labelled Hasse-diagram isomorphism."""
    import networkx as nx
    from networkx.algorithms.isomorphism import categorical_node_match
    G1, G2 = hasse_graph(sc1), hasse_graph(sc2)
    nm = categorical_node_match("dim", -1)
    return nx.is_isomorphic(G1, G2, node_match=nm)


# ---------------------------------------------------------------------------
def main():
    print("=" * 78)
    print("Are the 126 build paths 126 complexes, or 1 complex counted 126 times?")
    print("=" * 78)

    try:
        import networkx  # noqa: F401
        have_nx = True
    except ImportError:
        have_nx = False
        print("\n!! networkx unavailable -- exact class count cannot be decided.")
        print("   Reporting the invariant lower bound only; F-5 fires.\n")

    base = build_8d_base()
    print(f"8D base: betti={base.betti()} stats={base.stats()}")

    # ---- re-enumerate, F-4 ------------------------------------------------
    S13 = admissible(base, 13)
    paths = []
    for s13 in S13:
        c13 = base.copy()
        c13.insert_vertex_with_cone(13, s13)
        for s14 in admissible(c13, 14):
            c14 = c13.copy()
            c14.insert_vertex_with_cone(14, s14)
            for s15 in admissible(c14, 15):
                paths.append((s13, s14, s15))

    n13 = len(S13)
    c13 = base.copy()
    c13.insert_vertex_with_cone(13, S13[0])
    n14 = len(admissible(c13, 14))
    print(f"\nre-enumerated: 9D={n13} subset(s), 10D={n14} subset(s), "
          f"complete paths={len(paths)}")
    ok4 = (n13, n14, len(paths)) == (1, 18, 126)
    record("F-4: re-enumeration reproduces 1 / 18 / 126",
           (1, 18, 126), (n13, n14, len(paths)),
           "PASS" if ok4 else "FAIL -> the two scripts disagree; readings void")

    # ---- build the 126 complexes -----------------------------------------
    complexes = []
    for s13, s14, s15 in paths:
        c = base.copy()
        c.insert_vertex_with_cone(13, s13)
        c.insert_vertex_with_cone(14, s14)
        c.insert_vertex_with_cone(15, s15)
        complexes.append(c)

    # ---- invariant split (sound to split, never to merge) -----------------
    buckets = defaultdict(list)
    for i, c in enumerate(complexes):
        buckets[invariant(c)].append(i)
    print(f"\ninvariant buckets: {len(buckets)}  "
          f"(lower bound on isomorphism classes)")
    for inv, members in sorted(buckets.items(), key=lambda kv: -len(kv[1])):
        stats, betti, _, _ = inv
        print(f"  size {len(members):>3} | stats={stats} betti={betti}")

    if not have_nx:
        record("F-5: exact isomorphism class count",
               "an integer", f">= {len(buckets)}",
               "ANOMALY -> F-5: networkx unavailable, exact count OPEN")
    else:
        # ---- pairwise isomorphism inside each bucket ----------------------
        classes = []          # list of (representative index, [members])
        for inv, members in buckets.items():
            reps = []
            for i in members:
                placed = False
                for r_idx, group in reps:
                    if iso(complexes[i], complexes[r_idx]):
                        group.append(i)
                        placed = True
                        break
                if not placed:
                    reps.append((i, [i]))
            classes.extend(reps)

        n_classes = len(classes)
        sizes = sorted((len(g) for _, g in classes), reverse=True)
        print(f"\nisomorphism classes: {n_classes}")
        print(f"class size profile: {sizes}")

        if n_classes == 1:
            record("F-1: the 126 paths are one complex relabelled",
                   1, n_classes,
                   "PASS -> F-1: no freedom; the earlier 126 was a unit error")
        else:
            # ---- do the classes differ downstream? (F-2 vs F-3) -----------
            readings = []
            for r_idx, _ in classes:
                rd = tuple(close_and_read(complexes[r_idx], mode)
                           for _, mode, _, _ in CLOSURES)
                readings.append(rd)
            distinct = len(set(readings))
            if distinct > 1:
                record("F-2: closure readings separate the classes",
                       f"{n_classes} distinct readings", distinct,
                       "ANOMALY -> F-2: the closure filter was applied too "
                       "coarsely; per-class it prunes")
            else:
                record("F-3: distinct complexes, identical downstream readings",
                       1, n_classes,
                       f"ANOMALY -> F-3: {n_classes} genuinely distinct "
                       f"complexes, sizes {sizes}, indistinguishable downstream")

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
