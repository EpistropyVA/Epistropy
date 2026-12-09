# -*- coding: utf-8 -*-
r"""
Is the 54 an orbit count of Aut(8D base)?

WHY THIS EXISTS
---------------
`are_the_126_build_paths_distinct_complexes_results.txt` reports 126 admissible
build paths falling into 54 isomorphism classes, with size profile

    [6, 6, 6, 6] + [3] * 26 + [1] * 24        (4*6 + 26*3 + 24*1 = 126)

Every size divides 6.  That is the signature of a group of order 6 acting, but a
signature is not a mechanism.  "54 degrees of freedom" and "the orbits of a
6-element symmetry group" are the same number carrying different content, and
only the second one can go into the canon.

WHAT IS MEASURED
----------------
1. Aut(base): the full simplicial automorphism group of the 8D base complex,
   as vertex permutations preserving the face poset in every dimension.

2. Aut_{8,12}(base): the subgroup preserving the forbidden set {8, 12} SETWISE.
   This is the subgroup that acts on admissible build paths, because the
   admissibility rule is stated entirely in terms of data this subgroup
   preserves: the complex, the forbidden set, the triangle-free condition, and
   the b_2 targets.  An automorphism moving 8 or 12 outside {8,12} carries an
   admissible subset to a subset the rule does not admit, so it does not act.

3. The orbits of Aut_{8,12} on the 126 paths.

THE ARGUMENT THIS SETS UP (stated before running, so the reading cannot be
fitted afterwards)
------------------------------------------------------------------------------
Orbits always REFINE isomorphism classes: two paths in one orbit differ by a
relabelling, hence give isomorphic complexes.  So

    #orbits >= #isomorphism classes = 54,   always.

Therefore:
  - #orbits == 54  =>  orbits and classes coincide.  The 54 is an orbit count,
    the "freedom" is exactly the symmetry of the base, and the mechanism is the
    group.  This is the only outcome that licenses putting a mechanism in the
    canon.
  - #orbits >  54  =>  some isomorphism classes merge paths that no base
    symmetry relates.  The extra coincidences are NOT explained by Aut(base) and
    need their own source.  Report how many classes are over-merged; that number
    is the actual finding.

Note the asymmetry: #orbits < 54 is impossible.  If the script prints it, the
script is wrong, not the mathematics -- see G-0.

SCOPE
-----
Base complex imported verbatim from `bott_period2_exploration.build_8d_base`;
admissibility imported from `does_downstream_closure_pin_the_build_choice`.
Nothing re-derived.

Automorphisms are enumerated from the labelled Hasse diagram (nodes = simplices
of all dimensions, labelled by dimension; edges = codimension-1 incidence).  An
automorphism of that labelled graph restricts to a permutation of the vertices,
and this restriction is injective on automorphisms, so the vertex permutations
obtained are the full simplicial automorphism group.  `pynauty` is unavailable on
this machine (no Windows wheel), so there is no canonical form; the group is
enumerated, not certified.

PRE-REGISTERED FALSIFICATION (written before running)
-----------------------------------------------------
  G-0  #orbits < 54.
       => impossible if both scripts are correct; orbits refine classes.
          Fires only on a defect.  Every other reading here is void if it fires.

  G-1  #orbits == 54 and the orbit size profile equals the class size profile.
       => the 54 is an orbit count.  Mechanism found.

  G-2  #orbits > 54.
       => Aut(base) does not account for all the coincidences.  Report the gap.

  G-3  |Aut_{8,12}| != 6.
       => the "all sizes divide 6" signature has a different source than a
          6-element group, and the reasoning that motivated this script was
          wrong.  Report the actual order and its structure.

  G-4  Some g in Aut_{8,12} maps an admissible path to an inadmissible one.
       => the claimed action does not exist and the orbit decomposition is
          meaningless.  This is checked explicitly, not assumed.

  G-5  Automorphism enumeration hits the cap.
       => the group is larger than expected; report the cap and mark the count
          OPEN rather than reporting a truncated group as the group.
"""

import sys
from collections import Counter
from itertools import combinations

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from does_downstream_closure_pin_the_build_choice import admissible, FORBIDDEN
from bott_period2_exploration import build_8d_base

AUT_CAP = 200000
RESULTS = []


def record(name, expected, got, verdict):
    RESULTS.append((name, expected, got, verdict))
    print(f"[{verdict}] {name}: expected={expected} got={got}")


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


def automorphisms(sc, cap=AUT_CAP):
    """Vertex permutations realising simplicial automorphisms of sc."""
    import networkx as nx
    from networkx.algorithms.isomorphism import GraphMatcher, categorical_node_match
    G = hasse_graph(sc)
    nm = categorical_node_match("dim", -1)
    gm = GraphMatcher(G, G, node_match=nm)
    perms = []
    truncated = False
    for mapping in gm.isomorphisms_iter():
        p = {}
        for src, dst in mapping.items():
            if len(src) == 1:
                p[next(iter(src))] = next(iter(dst))
        perms.append(tuple(sorted(p.items())))
        if len(perms) >= cap:
            truncated = True
            break
    uniq = sorted(set(perms))
    return [dict(p) for p in uniq], truncated


def cycle_type(p):
    seen, types = set(), []
    for v in sorted(p):
        if v in seen:
            continue
        n, u = 0, v
        while u not in seen:
            seen.add(u)
            u = p[u]
            n += 1
        types.append(n)
    return tuple(sorted(types, reverse=True))


def order_of(p):
    from math import lcm
    o = 1
    for c in cycle_type(p):
        o = lcm(o, c)
    return o


def apply_path(p, path):
    return tuple(tuple(sorted(p[v] for v in S)) for S in path)


def main():
    print("=" * 78)
    print("Is the 54 an orbit count of Aut(8D base)?")
    print("=" * 78)

    try:
        import networkx  # noqa: F401
    except ImportError:
        record("G-5: networkx available", True, False,
               "FAIL -> cannot enumerate automorphisms; count OPEN")
        return

    base = build_8d_base()
    print(f"8D base: betti={base.betti()} stats={base.stats()}")

    # ---- 1. Aut(base) -----------------------------------------------------
    auts, truncated = automorphisms(base)
    if truncated:
        record("G-5: automorphism enumeration completed under the cap",
               f"< {AUT_CAP}", f">= {AUT_CAP}",
               "ANOMALY -> G-5: hit the cap; |Aut| OPEN, readings below void")
        return
    print(f"\n|Aut(base)| = {len(auts)}")
    print("  cycle types: " +
          str(Counter(cycle_type(p) for p in auts).most_common()))

    # ---- 2. subgroup preserving {8,12} setwise ----------------------------
    sub = [p for p in auts
           if {p[v] for v in FORBIDDEN if v in p} == set(FORBIDDEN)]
    print(f"|Aut_{{8,12}}(base)| = {len(sub)}")
    ords = Counter(order_of(p) for p in sub)
    print(f"  element orders: {sorted(ords.items())}")
    if len(sub) == 6:
        struct = "S_3 (two elements of order 3, three of order 2)" \
            if ords.get(2, 0) == 3 else "Z/6 (one element of order 6)"
        print(f"  order 6 => {struct}")
    record("G-3: |Aut_{8,12}(base)| == 6 (the size profile's implied group)",
           6, len(sub), "PASS" if len(sub) == 6 else
           "ANOMALY -> G-3: the 'sizes divide 6' signature has another source")

    # ---- 3. enumerate the 126 paths --------------------------------------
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
    print(f"\nadmissible build paths: {len(paths)}")

    pathset = set(paths)

    # ---- G-4: the action is well defined ---------------------------------
    bad = 0
    for p in sub:
        for path in paths:
            if apply_path(p, path) not in pathset:
                bad += 1
    record("G-4: every g in Aut_{8,12} maps admissible paths to admissible "
           "paths", 0, bad,
           "PASS" if bad == 0 else
           "FAIL -> G-4: the claimed action does not exist; orbits meaningless")
    if bad:
        return

    # ---- 4. orbits --------------------------------------------------------
    unseen = set(pathset)
    orbits = []
    while unseen:
        seed = next(iter(unseen))
        orb = {apply_path(p, seed) for p in sub}
        orbits.append(orb)
        unseen -= orb
    sizes = sorted((len(o) for o in orbits), reverse=True)
    print(f"\norbits of Aut_{{8,12}} on the 126 paths: {len(orbits)}")
    print(f"orbit size profile: {sizes}")

    CLASSES = 54
    CLASS_PROFILE = [6, 6, 6, 6] + [3] * 26 + [1] * 24

    if len(orbits) < CLASSES:
        record("G-0: #orbits >= #isomorphism classes (orbits refine classes)",
               f">= {CLASSES}", len(orbits),
               "FAIL -> G-0: impossible; a defect in one of the two scripts")
    elif len(orbits) == CLASSES:
        prof_ok = sizes == CLASS_PROFILE
        record("G-1: #orbits == 54 and the size profiles match",
               (CLASSES, CLASS_PROFILE[:4] + ["..."]),
               (len(orbits), sizes[:4] + ["..."]),
               "PASS -> G-1: the 54 IS an orbit count; the freedom is the "
               "symmetry of the base" if prof_ok else
               "ANOMALY -> counts match but the size profiles do not")
    else:
        record("G-2: Aut(base) accounts for all the coincidences",
               CLASSES, len(orbits),
               f"ANOMALY -> G-2: {len(orbits) - CLASSES} class(es) merge paths "
               f"no base symmetry relates; that merging needs its own source")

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
