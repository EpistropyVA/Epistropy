r"""
Euler-characteristic second arm for the Period-2 beta_2 chain (9D/10D/11D).

WHAT THIS COMPUTES
------------------
Doc `有趣的拓扑和几何的互洽（终）` §30 (formerly numbered §21; section renumbered
by the v367 skeleton reshuffle) records a Period-2 build table:

    dim | V  | b1 | b2 | b3 | Tet | strategy
    9D  | 14 | 0  | 16 | 0  | 0   | max-beta_2
    10D | 15 | 0  | 24 | 0  | 0   | max-beta_2
    11D | 16 | 0  | 34 | 0  | 0   | max-beta_2

and states the build rule verbatim:
    "build 阶段的贪心策略始终避开 v8/v12 连接 -> Tet=0 -> beta_2 只增不减"

The existing homology-side script `bott_period2_exploration.py` enumerates over
ALL subsets (it does NOT avoid v8/v12) and reports 9D=16, 10D=29.  The framework's
own audit `综合系统审计/cross_reference_report.md` already registers this verbatim:
    "The script does NOT implement the document's stated construction."

So the doc's stated construction has never been run.  This script runs it, by a
DIFFERENT ALGORITHM from homology rank.

SCOPE / UNITS
-------------
Base complex: `build_8d_base()` imported from `bott_period2_exploration` -- the
SAME object, not re-derived here.  Measuring a differently-built base is exactly
the failure this audit is chasing.

For a cone insertion of a new vertex v onto neighbour set S (the module's own
`insert_vertex_with_cone`, read verbatim):
    dV = 1,  dE = |S|,  dF = e(S),  dT = t(S)
where e(S) = edges already induced inside S, t(S) = triangles already induced
inside S.

Euler:      chi = V - E + F - T = b0 - b1 + b2 - b3
Doc holds b0=1, b1=0, b3=0 throughout, so  b2 = chi - 1  and

    d(beta_2) = 1 - |S| + e(S) - t(S)                          [EULER ARM]

The doc's own `Tet=0` column forces t(S)=0, i.e. S must induce a triangle-free
subgraph.  Under that constraint the "max-beta_2" rule is exactly

    maximise  e(S) - |S|   over triangle-free induced S subset of V \ {8,12}

This is pure counting.  It shares NO code path with the F2 boundary-rank routine.

READINGS
--------
Base b2 = 3, so the doc requires increments  9D:+13   10D:+8   11D:+10.

PRE-REGISTERED FALSIFICATION (what counts as this script failing, written before
running it -- if none of these can fail, this is an empty gate):

  FALSIFY-A  Euler identity does not reproduce the base complex's own Betti
             numbers.  => the arm itself is broken; every reading below is void.

  FALSIFY-B  At some step the constrained maximum of d(beta_2) is LESS than the
             increment the doc needs.  => the doc's number is unreachable under
             the doc's own stated strategy.

  FALSIFY-C  For the greedy chain, the Euler-predicted beta_2 disagrees with the
             directly computed F2 Betti number.  => b1 or b3 is not 0, so the
             doc's table assumption fails and BOTH arms' beta_2 readings are
             mis-labelled.

  FALSIFY-D  The constrained maximum EQUALS the doc value at every step.
             => nothing was wrong; the earlier "no script produces 24/34" reading
             was a search-space artefact, not a defect.

At least one of A-D is expected to fire.  Report FAIL/ANOMALY plainly; do not
soften a mismatch into a note.  (A prior audit script recorded three mismatches
as `NOTED-DIFF` and still printed `FAIL: 0` -- that shape is what this
pre-registration exists to prevent.)
"""

import sys
from itertools import combinations

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from bott_period2_exploration import build_8d_base

FORBIDDEN = {8, 12}
BASE_B2 = 3
DOC_B2 = {13: 16, 14: 24, 15: 34}   # new vertex id -> doc beta_2 after inserting it
DOC_LABEL = {13: "9D", 14: "10D", 15: "11D"}

results = []          # (name, expected, got, verdict)


def record(name, expected, got, verdict):
    results.append((name, expected, got, verdict))
    print(f"[{verdict}] {name}: expected={expected} got={got}")


def edges_inside(sc, S):
    return sum(1 for a, b in combinations(S, 2)
               if frozenset({a, b}) in sc.edge_idx)


def triangles_inside(sc, S):
    return sum(1 for a, b, c in combinations(S, 3)
               if frozenset({a, b, c}) in sc.tri_idx)


def euler_chi(sc):
    V, E, F, T = sc.stats()
    return V - E + F - T


def main():
    print("=" * 70)
    print("Euler second arm -- Period 2 beta_2 chain under the DOC's constraint")
    print("=" * 70)

    base = build_8d_base()
    V0, E0, F0, T0 = base.stats()
    b = base.betti()
    print(f"\n8D base: V={V0} E={E0} F={F0} T={T0}")
    print(f"8D base Betti: b0={b[0]} b1={b[1]} b2={b[2]}")

    # ---- GATE A : is the arm itself sound on the base? ----------------------
    chi = euler_chi(base)
    b3 = b[3] if len(b) > 3 else 0
    chi_from_betti = b[0] - b[1] + b[2] - b3
    record("GATE-A Euler identity on 8D base (chi == b0-b1+b2-b3)",
           chi_from_betti, chi,
           "PASS" if chi == chi_from_betti else "FAIL -> arm broken, readings void")

    if chi != chi_from_betti:
        print("\nFALSIFY-A fired. Stopping: the arm cannot be trusted.")
        return

    # ---- GATE B : constrained maximisation, step by step --------------------
    print("\n" + "-" * 70)
    print("Constrained search: S subset of V\\{8,12}, triangle-free (Tet=0)")
    print("Maximise d(beta_2) = 1 - |S| + e(S)   [t(S)=0 enforced]")
    print("-" * 70)

    sc = base
    running_b2 = BASE_B2

    for new_v in (13, 14, 15):
        avail = sorted(v for v in sc.vertices if v not in FORBIDDEN)
        need = DOC_B2[new_v] - running_b2
        label = DOC_LABEL[new_v]

        best_delta = None
        best_S = None
        n_triangle_free = 0
        achievable = []       # S that hit exactly the doc-required delta

        for r in range(1, len(avail) + 1):
            for S in combinations(avail, r):
                if triangles_inside(sc, S) != 0:
                    continue
                n_triangle_free += 1
                d = 1 - len(S) + edges_inside(sc, S)
                if best_delta is None or d > best_delta:
                    best_delta, best_S = d, S
                if d == need:
                    achievable.append(S)

        print(f"\n{label} (insert v{new_v}) | available={len(avail)} "
              f"triangle-free subsets={n_triangle_free}")
        print(f"  doc needs d(beta_2) = {DOC_B2[new_v]} - {running_b2} = {need}")
        print(f"  constrained max d(beta_2) = {best_delta}  via S={best_S}")
        print(f"  subsets hitting exactly {need}: {len(achievable)}")

        if best_delta < need:
            record(f"GATE-B {label}: doc increment reachable?",
                   f">={need}", best_delta,
                   "FAIL -> FALSIFY-B: doc value UNREACHABLE under doc's own rule")
        elif best_delta == need:
            record(f"GATE-B {label}: doc increment == constrained max?",
                   need, best_delta, "PASS")
        else:
            record(f"GATE-B {label}: doc increment == constrained max?",
                   need, best_delta,
                   "ANOMALY -> reachable but NOT maximal; doc's rule is not max-beta_2")

        # greedy step, exactly as the doc describes ("max-beta_2")
        sc = sc.copy()
        sc.insert_vertex_with_cone(new_v, best_S)
        running_b2 += best_delta

        # ---- GATE C : cross-check Euler prediction vs real F2 homology ------
        bb = sc.betti()
        V2, E2, F2_, T2 = sc.stats()
        bb3 = bb[3] if len(bb) > 3 else 0
        print(f"  after insert: V={V2} E={E2} F={F2_} T={T2}"
              f" | real Betti b0={bb[0]} b1={bb[1]} b2={bb[2]} b3={bb3}")
        record(f"GATE-C {label}: Euler-predicted b2 == computed b2",
               running_b2, bb[2],
               "PASS" if running_b2 == bb[2]
               else "FAIL -> FALSIFY-C: b1/b3 not 0, doc table assumption fails")
        if bb[1] != 0:
            record(f"GATE-C {label}: doc claims b1=0", 0, bb[1],
                   "FAIL -> doc's b1 column wrong at this step")

    # ---- summary ------------------------------------------------------------
    print("\n" + "=" * 70)
    n_pass = sum(1 for *_, v in results if v.startswith("PASS"))
    n_fail = sum(1 for *_, v in results if v.startswith("FAIL"))
    n_anom = sum(1 for *_, v in results if v.startswith("ANOMALY"))
    print(f"PASS: {n_pass} | FAIL: {n_fail} | ANOMALY: {n_anom} | TOTAL: {len(results)}")
    print("=" * 70)
    for name, exp, got, verdict in results:
        print(f"  {verdict:12s} | {name} | expected={exp} got={got}")
    if n_fail == 0 and n_anom == 0:
        print("\nFALSIFY-D fired: doc values reproduce exactly under the doc's rule.")

    doc_chain()


def doc_chain():
    """
    Second pass -- walk the DOC's OWN chain 3 -> 16 -> 24 -> 34.

    Why this pass exists: the greedy pass above chains on its own running value,
    so by 11D it is asking "reach 34 from 29?" while the doc's table asks
    "reach 34 from 24?".  Those are different bases.  Testing the doc's chain
    requires forcing each step onto the doc's value before continuing.

    Question this pass answers, and nothing else:
      at each step, is the doc's required increment REACHABLE at all under the
      doc's own constraint (avoid v8/v12, Tet=0)?
      -- reachable but not maximal  => the doc's numbers exist but its stated
         rule ("max-beta_2") is not the rule that produced them.
      -- unreachable                => the doc's numbers cannot come from this
         construction at all, under any selection rule.
    """
    print("\n" + "=" * 70)
    print("DOC-CHAIN pass: force each step onto the doc's value, then continue")
    print("=" * 70)

    sc = build_8d_base()
    running = BASE_B2
    ok = True

    for new_v in (13, 14, 15):
        avail = sorted(v for v in sc.vertices if v not in FORBIDDEN)
        need = DOC_B2[new_v] - running
        label = DOC_LABEL[new_v]

        hits = []
        best = None
        for r in range(1, len(avail) + 1):
            for S in combinations(avail, r):
                if triangles_inside(sc, S) != 0:
                    continue
                d = 1 - len(S) + edges_inside(sc, S)
                if best is None or d > best:
                    best = d
                if d == need:
                    hits.append(S)

        print(f"\n{label}: doc needs d(beta_2)={need} from running b2={running}")
        print(f"  constrained max here = {best} | subsets achieving exactly {need}: {len(hits)}")

        if not hits:
            record(f"DOC-CHAIN {label}: doc increment reachable from doc's own base?",
                   need, f"max={best}, hits=0",
                   "FAIL -> FALSIFY-B: unreachable under any selection rule")
            ok = False
            break

        S = hits[0]
        sc = sc.copy()
        sc.insert_vertex_with_cone(new_v, S)
        running = DOC_B2[new_v]
        bb = sc.betti()
        print(f"  took S={S} -> real Betti b0={bb[0]} b1={bb[1]} b2={bb[2]} b3={bb[3]}")
        record(f"DOC-CHAIN {label}: forced b2 == doc value (F2 recompute)",
               DOC_B2[new_v], bb[2],
               "PASS" if bb[2] == DOC_B2[new_v] else "FAIL -> Euler/F2 disagree")
        if bb[1] != 0:
            record(f"DOC-CHAIN {label}: doc claims b1=0", 0, bb[1],
                   "FAIL -> doc's b1 column wrong on the doc's own chain")
        if best > need:
            record(f"DOC-CHAIN {label}: is doc's value the max-beta_2 choice?",
                   f"max={need}", f"max={best}",
                   "ANOMALY -> doc's number is reachable but its stated rule is not max-beta_2")

    if ok:
        print("\nDOC-CHAIN: every step of 3->16->24->34 is reachable under the "
              "doc's constraint. What fails is the STATED RULE, not the numbers.")


if __name__ == "__main__":
    main()
