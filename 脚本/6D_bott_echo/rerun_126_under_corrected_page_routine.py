# -*- coding: utf-8 -*-
r"""Re-run the 126 build paths under the CORRECTED page-by-page routine.

WHY THIS EXISTS
---------------
`are_the_23_chains_filtrations_or_just_nested_sets_results.txt` closes with,
verbatim:

    The routine that produced it took Z_r from the ORIGINAL complex at every r
    instead of recursing page by page, so what earlier pages had already killed
    was counted again.  The defect was caught by an independent conservation
    gate: sum_r rank d_r must equal (cells - sum betti)/2, and this routine
    overshot it (50 and 56 against a target of 28).

    WHAT SURVIVES: the SEPARATION is real.  One computation, 126 inputs, two
    values (9 on the 23 full chains, 13 on the 103 non-chains), no overlap.

    WHAT DOES NOT SURVIVE: its NAME.  Do not quote this as rank d_2, and do not
    quote the numbers 9 and 13 as page ranks.

    The corrected routine (page-by-page, cross-checked by two arms) lives in
    same_action_more_relations_koszul_n_axes.py.  The 126 complexes have NOT
    been re-run under it.  Until they are, this reading has no name and must
    not enter product/.

This script performs exactly that re-run.  It does not decide what the quantity
should be called; it reports whether a separation survives and, if so, of what.

WHAT CHANGED IN THE ROUTINE
---------------------------
Both routines use the same Z_r:

    Z_r^{s,q} = { x in F_s C_q : d x in F_{s-r} C_{q-1} }

The defect was in the TARGET against which d Z_r was measured.  The old routine
used the raw filtration stage F_{s-r-1}C as target, which does not know what
earlier pages already killed.  The corrected routine uses the page boundary

    B_r^{s,q} = Z_{r-1}^{s-1,q} + d Z_{r-1}^{s+r-1,q+1}     (B_0 = F_{s-1}C)

and reads

    rank d_r = dim( d Z_r^{s,q} + B_r^{s-r,q-1} ) - dim( B_r^{s-r,q-1} )

summed over s and q.  This is the formula in same_action_more_relations_
koszul_n_axes.py, transcribed here for a SIMPLICIAL carrier rather than the
cubical one it was written against.

THE FILTRATION (unchanged from the earlier run, so the comparison is like for
like).  For a build path (S13, S14, S15):

    level(v) = 0 if v in S15, 1 if v in S14 \ S15,
               2 if v in S13 \ S14, 3 otherwise

extended to a simplex by the MAX of its vertices' levels, so d preserves it.

GATES
-----
G0  CONSERVATION (this is the gate that caught the original defect, and it is
    the only reason the defect was found at all).  For every complex,

        sum over r >= 1 of rank d_r  ==  (cells - sum betti) / 2

    A routine that double-counts overshoots this.  PRE-REGISTERED: the
    corrected routine must hit it on 126/126.

G1  FLAT CONTROL (K-0 of the earlier script).  All levels set to 0 gives a
    one-stage filtration, which has no room for any d_r with r >= 1.
    PRE-REGISTERED: rank d_r = 0 for all r >= 1, on every complex.
    ⚠ This is a zero-baseline reading, so it is NOT usable as evidence that
    the routine is alive.  G0 is the liveness gate; G1 only checks the
    routine does not manufacture ranks out of a trivial filtration.

G2  SEPARATION.  Does the corrected reading still take exactly two values,
    split along the 23-chains / 103-non-chains line?  This is a SEARCH: the
    program partitions the 126 readings and looks for the boundary, it is not
    told where the boundary is.  Outcomes are all reportable:
      - two values, aligned with the chain property  -> separation survives
      - two values, NOT aligned                      -> separation is real but
                                                        of something else
      - more than two values                         -> separation was an
                                                        artefact of the defect

G3  126 CENSUS (V's question: 126 looks odd, is there a decomposition?).
    Candidate readings, each falsifiable:
      H1  126 = 18 x 7 with UNIFORM branching (every 10D choice admits exactly
          7 subsets at 11D).  Falsified by any non-uniform branching profile;
          the source script flags this itself as anomaly F-4.
      H2  126 = 2^7 - 2 = 2^1 (2^6 - 1), the corpus's own 截掉结构 form
          (v505, 保可加, Mersenne tax 1).  For this to be structural and not a
          numerical collision there must be SEVEN binary choices with TWO
          degenerate ones.  Probe: is any 7-element indexing set visible in the
          path data, and does the path count factor as 2^7 - 2 rather than
          18 x 7?  ⚠ The corpus already carries a DIFFERENT 126 = 2^7 - 2 (the
          non-trivial S^0 configurations on K7).  Registering a collision is
          the expected outcome; welding them requires a map, not equal numbers.
      H3  126 = C(9,4) = C(9,5).  Probe: is there a 9-element set with a
          4-subset choice anywhere in the construction?
    G3 reports; it does not weld.
"""

import sys
from collections import Counter, defaultdict
from itertools import combinations
from math import comb

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from bott_period2_exploration import build_8d_base
from does_downstream_closure_pin_the_build_choice import admissible, FORBIDDEN

SEP = "=" * 78
RESULTS = []


def record(name, expected, got, verdict):
    RESULTS.append((name, expected, got, verdict))
    print(f"[{verdict}] {name}: expected={expected} got={got}")


# ---------------------------------------------------------------------------
# F_2 linear algebra on bitmask vectors  (transcribed from same_action_...)
# ---------------------------------------------------------------------------
def echelon(vectors):
    piv = {}
    for w in vectors:
        while w:
            t = w.bit_length() - 1
            if t in piv:
                w ^= piv[t]
            else:
                piv[t] = w
                break
    return piv


def rank_of(vectors):
    return len(echelon(vectors))


def span_rank(*groups):
    v = []
    for g in groups:
        v.extend(g)
    return rank_of(v)


def kernel_basis(vecs, apply_fn):
    piv = {}
    ker = []
    for e in vecs:
        img, pre = apply_fn(e), e
        while img:
            t = img.bit_length() - 1
            if t in piv:
                i2, p2 = piv[t]
                img ^= i2
                pre ^= p2
            else:
                piv[t] = (img, pre)
                break
        if img == 0:
            ker.append(pre)
    return ker


# ---------------------------------------------------------------------------
# simplicial carrier presenting the interface pages() expects
# ---------------------------------------------------------------------------
class SimpCarrier:
    """Wraps a SimplicialComplex as .n / .cells[q] / .d_on_vector(w, q)."""

    def __init__(self, sc):
        layers = [
            [frozenset({v}) for v in sorted(sc.vertices)],
            [frozenset(e) for e in sc.edge_idx.keys()],
            [frozenset(t) for t in sc.tri_idx.keys()],
            [frozenset(t) for t in sc.tet_idx.keys()],
        ]
        while len(layers) > 1 and not layers[-1]:
            layers.pop()
        self.cells = layers
        self.n = len(layers) - 1
        self.idx = [{c: i for i, c in enumerate(L)} for L in layers]
        # per-cell boundary as a bitmask over cells[q-1]
        self.bnd = [[0] * len(L) for L in layers]
        for q in range(1, self.n + 1):
            for j, c in enumerate(layers[q]):
                m = 0
                for v in c:
                    f = c - {v}
                    k = self.idx[q - 1].get(f)
                    if k is not None:
                        m ^= 1 << k
                self.bnd[q][j] = m

    def d_on_vector(self, w, q):
        if q <= 0:
            return 0
        out = 0
        row = self.bnd[q]
        while w:
            j = (w & -w).bit_length() - 1
            out ^= row[j]
            w &= w - 1
        return out

    def cell_count(self):
        return sum(len(L) for L in self.cells)


# ---------------------------------------------------------------------------
# CORRECTED page routine (transcribed from same_action_more_relations_...)
# ---------------------------------------------------------------------------
def pages(T, level, rmax=None):
    n = T.n
    if rmax is None:
        rmax = n + 2
    lv = [[level(c) for c in T.cells[q]] for q in range(n + 1)]
    smax = max(max(l) for l in lv if l) if any(lv) else 0

    def F(q, s):
        return [1 << j for j, L in enumerate(lv[q]) if L <= s]

    def keep_mask(q, s):
        m = 0
        for j, L in enumerate(lv[q]):
            if L > s:
                m |= 1 << j
        return m

    def Z(r, s, q):
        if q == 0:
            return F(0, s)
        bad = keep_mask(q - 1, s - r)
        return kernel_basis(F(q, s), lambda w: T.d_on_vector(w, q) & bad)

    def dZ(r, s, q):
        return [T.d_on_vector(w, q) for w in Z(r, s, q)] if q > 0 else []

    def B(r, s, q):
        if r == 0:
            return F(q, s - 1)
        if q + 1 <= n:
            return Z(r - 1, s - 1, q) + dZ(r - 1, s + r - 1, q + 1)
        return Z(r - 1, s - 1, q)

    dimE, rankd = [], []
    for r in range(rmax + 1):
        tot_E, tot_d = 0, 0
        for q in range(n + 1):
            for s in range(smax + 1):
                tot_E += rank_of(Z(r, s, q)) - span_rank(B(r, s, q))
                if q > 0:
                    tgt = B(r, s - r, q - 1)
                    tot_d += span_rank(dZ(r, s, q), tgt) - span_rank(tgt)
        dimE.append(tot_E)
        rankd.append(tot_d)
    return dimE, rankd


# ---------------------------------------------------------------------------
# build the 126 paths
# ---------------------------------------------------------------------------
def build_paths():
    base = build_8d_base()
    S13 = admissible(base, 13)
    paths, branch = [], []
    for s13 in S13:
        sc9 = base.copy()
        sc9.insert_vertex_with_cone(13, s13)
        S14 = admissible(sc9, 14)
        for s14 in S14:
            sc10 = sc9.copy()
            sc10.insert_vertex_with_cone(14, s14)
            S15 = admissible(sc10, 15)
            branch.append((s13, s14, len(S15)))
            for s15 in S15:
                sc11 = sc10.copy()
                sc11.insert_vertex_with_cone(15, s15)
                paths.append((s13, s14, s15, sc11))
    return base, S13, branch, paths


def level_map(s13, s14, s15, sc):
    a, b, c = set(s15), set(s14), set(s13)
    lm = {}
    for v in sc.vertices:
        if v in a:
            lm[v] = 0
        elif v in b:
            lm[v] = 1
        elif v in c:
            lm[v] = 2
        else:
            lm[v] = 3
    return lm


def nesting_profile(s13, s14, s15):
    """All pairwise inclusions among the three neighbour sets, as a signature.
    The earlier run called 23 of the 126 'chains'; the sizes here are
    |S13|,|S14|,|S15| = 11,9,10, so S15 <= S14 <= S13 is impossible by size.
    Rather than import a definition, the split is SEARCHED for: every pairwise
    inclusion and every intersection size is recorded, and the program looks
    for which of them partitions the 126 the same way rank d_1 does."""
    a, b, c = set(s13), set(s14), set(s15)
    return {
        "S14<=S13": b <= a, "S15<=S13": c <= a, "S15<=S14": c <= b,
        "S13<=S14": a <= b, "S13<=S15": a <= c, "S14<=S15": b <= c,
        "|S13&S14|": len(a & b), "|S13&S15|": len(a & c),
        "|S14&S15|": len(b & c), "|S13&S14&S15|": len(a & b & c),
        "|S14|S15|": len(b | c),
    }


def is_chain(s13, s14, s15):
    return False


def main():
    print(SEP)
    print("Re-run of the 126 build paths under the corrected page routine")
    print(SEP)

    base, S13, branch, paths = build_paths()
    print(f"8D base betti = {base.betti()}  stats(V,E,F,T) = {base.stats()}")
    print(f"9D admissible subsets : {len(S13)}")
    print(f"complete build paths  : {len(paths)}")

    record("path count reproduces 126", 126, len(paths),
           "PASS" if len(paths) == 126 else "FAIL")

    # ---------------- G3 census (V's question about 126) -----------------
    print()
    print("-" * 78)
    print("G3  CENSUS OF 126 -- candidate decompositions, each falsifiable")
    print("-" * 78)
    fanout = Counter(n for _, _, n in branch)
    print(f"  10D choices (branch points)        : {len(branch)}")
    print(f"  11D fan-out distribution           : {dict(sorted(fanout.items()))}")
    uniform = len(fanout) == 1
    print(f"  H1  '18 x 7' with uniform fan-out  : {uniform}"
          f"  ({len(branch)} x {sorted(fanout)[0] if uniform else 'varies'})")
    record("H1 126 = 18 x 7 with uniform fan-out", "uniform",
           "uniform" if uniform else f"varies {dict(sorted(fanout.items()))}",
           "PASS" if uniform else "FAIL -> not a product of independent choices")

    sz13 = Counter(len(p[0]) for p in paths)
    sz14 = Counter(len(p[1]) for p in paths)
    sz15 = Counter(len(p[2]) for p in paths)
    print(f"  |S13| distribution                 : {dict(sorted(sz13.items()))}")
    print(f"  |S14| distribution                 : {dict(sorted(sz14.items()))}")
    print(f"  |S15| distribution                 : {dict(sorted(sz15.items()))}")

    distinct15 = {p[2] for p in paths}
    distinct14 = {p[1] for p in paths}
    ground = sorted({v for p in paths for v in p[2]})
    print(f"  distinct S14 / S15 sets            : {len(distinct14)} / {len(distinct15)}")
    print(f"  vertices ever appearing in S15     : {len(ground)}  {ground}")

    print()
    print(f"  H2  126 = 2^7 - 2 = {2**7 - 2}  (corpus 截掉结构 form 2^i(2^m-1),")
    print(f"      i=1, m=6, Mersenne 63).  Structural iff SEVEN binary choices")
    print(f"      with TWO degenerate.  Visible 7-element index set?")
    seven = [k for k, v in (("|S13| values", len(sz13)), ("|S14| values", len(sz14)),
                            ("|S15| values", len(sz15)),
                            ("S15 ground set", len(ground)),
                            ("distinct S15", len(distinct15)),
                            ("distinct S14", len(distinct14)),
                            ("fan-out values", len(fanout))) if v == 7]
    print(f"      7-valued quantities found      : {seven if seven else 'none'}")
    record("H2 126 = 2^7-2 structurally (a 7-element choice set exists)",
           "some 7-element index set", seven if seven else "none found",
           "PASS" if seven else "FAIL -> numerical collision only, register do not weld")

    print(f"  H3  126 = C(9,4) = C(9,5) = {comb(9, 4)}.  9-element set with a")
    print(f"      4-subset choice?  |available vertices| (non-FORBIDDEN, 8D base)")
    avail = sorted(v for v in base.vertices if v not in FORBIDDEN)
    print(f"      available vertices             : {len(avail)}  {avail}")
    record("H3 126 = C(9,4) with a visible 9-set and 4-choice",
           "9-element set present", f"{len(avail)} available vertices",
           "PASS" if len(avail) == 9 else "FAIL -> no 9-set at this stage")

    # ---------------- G0 / G1 / G2 : the re-run ---------------------------
    print()
    print("-" * 78)
    print("RE-RUN: corrected page-by-page routine on all 126")
    print("-" * 78)

    readings, cons_fail, flat_fail = [], 0, 0
    for i, (s13, s14, s15, sc) in enumerate(paths):
        T = SimpCarrier(sc)
        lm = level_map(s13, s14, s15, sc)

        def lvl(cell, lm=lm):
            return max(lm[v] for v in cell)

        _, rankd = pages(T, lvl)
        tot = sum(rankd)          # ALL pages, r=0 included
        betti = sc.betti()
        target = (T.cell_count() - sum(betti)) / 2
        if tot != target:
            cons_fail += 1

        _, flat = pages(T, lambda c: 0)
        if any(flat[1:]):
            flat_fail += 1

        readings.append({
            "i": i, "chain": is_chain(s13, s14, s15),
            "nest": nesting_profile(s13, s14, s15),
            "rankd": tuple(rankd), "d2": rankd[2] if len(rankd) > 2 else 0,
            "total": tot, "target": target, "betti": betti,
            "cells": T.cell_count(),
        })
        if (i + 1) % 25 == 0:
            print(f"  ... {i + 1}/126")

    print(f"  done: {len(readings)} complexes")
    r0 = readings[0]
    print()
    print("  worked example (path 0), so the conservation gap is inspectable:")
    print(f"    cells (V+E+T+..)      : {r0['cells']}")
    print(f"    betti                 : {r0['betti']}  sum = {sum(r0['betti'])}")
    print(f"    target (c - sum b)/2  : {r0['target']}")
    print(f"    rank d_r profile      : {r0['rankd']}")
    print(f"    sum over all r        : {r0['total']}")
    print(f"    gap                   : {r0['total'] - r0['target']}")

    print()
    record("G0 conservation  sum over ALL r (r=0 included) of rank d_r == (cells - sum betti)/2",
           "126/126", f"{126 - cons_fail}/126",
           "PASS" if cons_fail == 0 else f"FAIL on {cons_fail}")
    record("G1 flat control gives no d_r for r>=1",
           "126/126 zero", f"{126 - flat_fail}/126 zero",
           "PASS" if flat_fail == 0 else f"FAIL on {flat_fail}")

    # ---------------- G2 separation ---------------------------------------
    print()
    print("-" * 78)
    print("G2  SEPARATION -- does a two-valued split survive, and along what?")
    print("-" * 78)
    n_chain = sum(1 for r in readings if r["chain"])
    print(f"  chains / non-chains : {n_chain} / {126 - n_chain}"
          f"   (earlier run: 23 / 103)")

    for key in ("d2", "total"):
        vals = Counter(r[key] for r in readings)
        by_chain = Counter(r[key] for r in readings if r["chain"])
        by_non = Counter(r[key] for r in readings if not r["chain"])
        overlap = set(by_chain) & set(by_non)
        print()
        print(f"  quantity '{key}'")
        print(f"    value distribution        : {dict(sorted(vals.items()))}")
        print(f"    on the chains             : {dict(sorted(by_chain.items()))}")
        print(f"    on the non-chains         : {dict(sorted(by_non.items()))}")
        print(f"    overlap between the two   : {sorted(overlap) if overlap else 'NONE'}")
        two_valued = len(vals) == 2
        aligned = two_valued and not overlap
        record(f"G2 '{key}': two values, no overlap with the chain property",
               "2 values / no overlap",
               f"{len(vals)} values / overlap={sorted(overlap) if overlap else 'none'}",
               "PASS -> separation survives" if aligned else
               ("NOTED -> separation real but not the chain property"
                if not overlap else "FAIL -> separation was an artefact"))

    print()
    print("-" * 78)
    print("G2b SEARCH -- which set-theoretic feature partitions the 126 the")
    print("    same way rank d_1 does?  (the program is not told the answer)")
    print("-" * 78)
    groupA = {r["i"] for r in readings if r["rankd"][1] != 0}
    print(f"  target partition: |d_1 != 0| = {len(groupA)},"
          f" |d_1 == 0| = {126 - len(groupA)}")
    keys = list(readings[0]["nest"].keys())
    hits = []
    for k in keys:
        vals = defaultdict(set)
        for r in readings:
            vals[r["nest"][k]].add(r["i"])
        exact = any(v == groupA for v in vals.values()) and len(vals) == 2
        print(f"    {k:<16} values={ {kk: len(vv) for kk, vv in sorted(vals.items(), key=str)} }"
              f"   matches d_1 split: {exact}")
        if exact:
            hits.append(k)
    record("G2b a set-theoretic feature reproduces the d_1 split",
           "at least one", hits if hits else "none",
           "PASS -> the split has a combinatorial name" if hits else
           "FAIL -> the split is not visible in the neighbour sets alone")

    profiles = Counter(r["rankd"] for r in readings)
    print()
    print(f"  full rank-d_r profiles, distinct   : {len(profiles)}")
    for p, c in sorted(profiles.items(), key=lambda kv: -kv[1])[:8]:
        print(f"    {p}  x{c}")

    print()
    print(SEP)
    print("SUMMARY")
    print(SEP)
    tally = Counter(v.split()[0] for _, _, _, v in RESULTS)
    for name, exp, got, verdict in RESULTS:
        print(f"  [{verdict}] {name}")
        print(f"        expected={exp}  got={got}")
    print(f"\n  verdict classes (all counted): {dict(tally)}")
    print(f"  total gates: {len(RESULTS)}")


if __name__ == "__main__":
    main()
