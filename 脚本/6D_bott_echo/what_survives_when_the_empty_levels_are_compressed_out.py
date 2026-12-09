# -*- coding: utf-8 -*-
r"""Empty levels: are they foundations, or are they transparent?  And what is the 58/45 line?

THE QUESTIONS (V)
-----------------
  「58 和 45 的分界。」
  「空页为何会存在呢？还是说空页变为了地基？空页去其他页的路径是怎样的？
    这些路径是否是等长或是其他关系的？」

WHAT A PAGE INDEX IS, IN THIS ENCODING
--------------------------------------
d_r maps E_r^{s,q} -> E_r^{s-r,q-1}: the index r is the DISTANCE the differential
travels down the filtration.  If stage s is unoccupied then F_s = F_{s-1}, the
associated graded piece is zero, and no differential can start or land there.
A differential that would have landed on an empty stage does not stop -- it
carries on to the next occupied stage, and its index r grows by the width of
the gap.  So the candidate answer to V's question is:

    an empty level is not a foundation, it is TRANSPARENT, and the page index
    counts how many stages were crossed, occupied or not.

That is a prediction with a sharp test.  Re-label each complex's filtration by
the RANK of its level among the OCCUPIED levels only -- i.e. squeeze the gaps
out -- and recompute.  If gaps are the whole of the difference between two
profiles, the compressed profiles coincide.  Whatever still differs after
compression is not a gap effect.

`is_the_empty_level_empty_and_is_beta3_a_cap_artefact_results.txt` established
the raw picture, three level schemes on the same 126 complexes:

    L-max   empty [1] on 23, empty [2] on 103        2 profiles
    L-sym   empty [2] on 23, empty [3] on 103        3 profiles : 58 / 45 / 23
    L-14    no empty on 23,  empty [2] on 103        2 profiles

So under every scheme tried, EVERY complex has a gap; the classes differ in
WHERE the gap is.  The two-value split is therefore a candidate gap artefact.
The 58 / 45 line inside the 103 is not obviously one, because those two L-sym
profiles differ by a unit moving between pages 3 and 4 at the SAME s.

PRE-REGISTERED
--------------
P1  Under L-max, gap compression collapses the 126 to ONE profile.
    Hand-computed before writing this: the 103's r2s3q2 and the 23's r1s3q2
    both become 'one occupied stage down', and the 103's r0s1q1 and the 23's
    r0s2q1 both become 'occupied index 1'.  If compression does NOT collapse
    them, the transparent-level reading is wrong and this script must say so.

P2  Under L-sym, compression does NOT merge 58 with 45, because those two
    differ at equal s with different targets.  If it does merge them, the
    58/45 line is also a gap artefact and there is no third class.

P3  PATH-LENGTH INVARIANT.  sum over the profile of (rank x compressed
    distance) is the same number for all 126 under L-max.  Hand-computed:
    103 gives 3x1 + 10x2 = 23, and 23 gives 3x1 + 10x2 = 23.  Equal.
    ⚠ The RAW path lengths are NOT equal (36 against 33), so this invariant, if
    it holds, is a statement about occupied distance, not about r.

P4  The 58/45 split has a set-theoretic name.  SEARCH over features of the
    build path; the program is not told which feature to look at, and 'no
    feature reproduces it' is a reportable outcome.

P5  CONTROL, must hold or the compression is not doing what it claims:
    after compression NO level is empty, on any complex, under any scheme.
"""

import sys
from collections import Counter, defaultdict
from itertools import combinations

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from does_stabiliser_type_track_b4s_two_columns import filtration_type
from rerun_126_under_corrected_page_routine import (
    SimpCarrier, build_paths, rank_of, span_rank, kernel_basis,
)

SEP = "=" * 78
RESULTS = []


def record(name, expected, got, verdict):
    RESULTS.append((name, expected, got, verdict))
    print(f"[{verdict}] {name}: expected={expected} got={got}")


def bigraded_d(T, levels_by_cell, rmax=None):
    """levels_by_cell[q][j] = filtration level of cell j in dimension q."""
    n = T.n
    lv = levels_by_cell
    smax = max(max(l) for l in lv if l) if any(lv) else 0
    if rmax is None:
        rmax = smax + 2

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

    out = {}
    for r in range(rmax + 1):
        for q in range(1, n + 1):
            for s in range(smax + 1):
                tgt = B(r, s - r, q - 1)
                d = span_rank(dZ(r, s, q), tgt) - span_rank(tgt)
                if d:
                    out[(r, s, q)] = d
    return out


SCHEMES = {
    "L-max": lambda a, b, c, v: (0 if v in c else 1 if v in b else 2 if v in a else 3),
    "L-sym": lambda a, b, c, v: (0 if (v in b and v in c) else 1 if v in c
                                 else 2 if v in b else 3 if v in a else 4),
    "L-14": lambda a, b, c, v: (0 if v in b else 1 if v in c else 2 if v in a else 3),
}


def cell_levels(T, vlevel):
    return [[max(vlevel[v] for v in cell) for cell in T.cells[q]]
            for q in range(T.n + 1)]


def compress(lv):
    occ = sorted({L for layer in lv for L in layer})
    remap = {L: i for i, L in enumerate(occ)}
    return [[remap[L] for L in layer] for layer in lv], occ


def path_length(prof, lv):
    """sum of rank x (distance measured in OCCUPIED stages)."""
    occ = sorted({L for layer in lv for L in layer})
    pos = {L: i for i, L in enumerate(occ)}
    tot = 0
    for (r, s, q), val in prof.items():
        if r == 0:
            continue
        tgt = s - r
        i_s = pos.get(s)
        i_t = pos.get(tgt, -1) if tgt >= 0 else -1
        if i_s is None:
            continue
        tot += val * (i_s - i_t if i_t >= 0 else i_s + 1)
    return tot


def features(s13, s14, s15, sc):
    a, b, c = set(s13), set(s14), set(s15)
    def e_in(S):
        return sum(1 for x, y in combinations(sorted(S), 2)
                   if frozenset({x, y}) in sc.edge_idx)
    def t_in(S):
        return sum(1 for x, y, z in combinations(sorted(S), 3)
                   if frozenset({x, y, z}) in sc.tri_idx)
    return {
        "|S14\\S15|": len(b - c), "|S15\\S14|": len(c - b),
        "|S13\\(S14|S15)|": len(a - (b | c)), "|S14&S15|": len(b & c),
        "e(S14)": e_in(b), "e(S15)": e_in(c), "e(S14&S15)": e_in(b & c),
        "e(S14|S15)": e_in(b | c), "t(S14)": t_in(b), "t(S15)": t_in(c),
        "t(S14&S15)": t_in(b & c), "min(S15\\S14)": min(c - b) if c - b else -1,
        "min(S14\\S15)": min(b - c) if b - c else -1,
        "12in S15": 12 in c, "8in S15": 8 in c,
        "12in S14": 12 in b, "8in S14": 8 in b,
    }


def main():
    print(SEP)
    print("What survives when the empty levels are compressed out?")
    print(SEP)

    _, _, _, paths = build_paths()
    print(f"build paths: {len(paths)}")

    rows = []
    for i, (s13, s14, s15, sc) in enumerate(paths):
        T = SimpCarrier(sc)
        verts = sorted(sc.vertices)
        chain = filtration_type((tuple(sorted(s13)), tuple(sorted(s14)),
                                 tuple(sorted(s15)))) == "full chain"
        rec = {"i": i, "chain": chain,
               "feat": features(s13, s14, s15, sc)}
        for name, fn in SCHEMES.items():
            a, b, c = set(s13), set(s14), set(s15)
            vl = {v: fn(a, b, c, v) for v in verts}
            lv = cell_levels(T, vl)
            raw = bigraded_d(T, lv)
            clv, occ = compress(lv)
            comp = bigraded_d(T, clv)
            rec[name] = {
                "raw": tuple(sorted(raw.items())),
                "comp": tuple(sorted(comp.items())),
                "occupied": tuple(occ),
                "empty_after": sorted(set(range(max(max(l) for l in clv) + 1))
                                      - {L for lay in clv for L in lay}),
                "plen": path_length(raw, lv),
            }
        rows.append(rec)
        if (i + 1) % 42 == 0:
            print(f"  ... {i + 1}/126")

    # ------------------------------------------------------------------ P5
    print()
    print("-" * 78)
    print("P5 CONTROL -- after compression, is any level still empty?")
    print("-" * 78)
    bad = {n: sum(1 for r in rows if r[n]["empty_after"]) for n in SCHEMES}
    print(f"  complexes with an empty level after compression: {bad}")
    record("P5 compression leaves no empty level",
           "0 for every scheme", bad,
           "PASS" if all(v == 0 for v in bad.values()) else "FAIL")

    # ------------------------------------------------------- P1 / P2 / P3
    print()
    print("-" * 78)
    print("P1 / P2 -- does compression collapse the profiles?")
    print("-" * 78)
    print(f"  {'scheme':<8} {'raw profiles':>13} {'compressed':>12}"
          f" {'raw plen values':>28}")
    for n in SCHEMES:
        raws = Counter(r[n]["raw"] for r in rows)
        comps = Counter(r[n]["comp"] for r in rows)
        plens = Counter(r[n]["plen"] for r in rows)
        print(f"  {n:<8} {len(raws):>13} {len(comps):>12}"
              f" {str(dict(sorted(plens.items()))):>28}")

    lmax_comp = Counter(r["L-max"]["comp"] for r in rows)
    record("P1 L-max: compression collapses 126 to ONE profile",
           1, len(lmax_comp),
           "PASS -> the 23/103 split was entirely a gap effect"
           if len(lmax_comp) == 1 else
           "FAIL -> something other than the gap separates them")

    lsym_comp = Counter(r["L-sym"]["comp"] for r in rows)
    record("P2 L-sym: compression does NOT merge 58 with 45",
           ">1 profile", len(lsym_comp),
           "PASS -> the 58/45 line survives compression, it is not a gap effect"
           if len(lsym_comp) > 1 else
           "NOTED -> 58/45 also collapses; every split here is a gap effect")

    print()
    print("-" * 78)
    print("P3 -- path length measured in OCCUPIED stages")
    print("-" * 78)
    for n in SCHEMES:
        pl = Counter(r[n]["plen"] for r in rows)
        by_chain = Counter(r[n]["plen"] for r in rows if r["chain"])
        by_non = Counter(r[n]["plen"] for r in rows if not r["chain"])
        print(f"  {n:<8} all={dict(sorted(pl.items()))}"
              f"  chains={dict(sorted(by_chain.items()))}"
              f"  non={dict(sorted(by_non.items()))}")
    plmax = Counter(r["L-max"]["plen"] for r in rows)
    record("P3 occupied-stage path length is invariant across all 126 (L-max)",
           "1 value", dict(plmax),
           "PASS -> the paths ARE equal length once gaps are squeezed out"
           if len(plmax) == 1 else "FAIL -> not equal length")

    # ------------------------------------------------------------------ P4
    print()
    print("-" * 78)
    print("P4 SEARCH -- what names the 58 / 45 line?")
    print("-" * 78)
    groups = defaultdict(list)
    for r in rows:
        groups[r["L-sym"]["raw"]].append(r)
    sized = sorted(groups.values(), key=len, reverse=True)
    print(f"  L-sym raw classes, sizes: {[len(g) for g in sized]}")
    target = None
    for g in sized:
        if len(g) in (58, 45):
            if target is None or len(g) == 58:
                target = g
    if target is None:
        print("  no 58- or 45-sized class present; P4 not applicable")
        record("P4 the 58/45 line has a set-theoretic name",
               "a feature reproducing it", "class sizes changed",
               "NOTED -> rerun produced different class sizes")
    else:
        tset = {r["i"] for r in target}
        pool = [r for r in rows if not r["chain"]]
        print(f"  target class size {len(tset)}, searching among"
              f" {len(pool)} non-chains")
        hits = []
        for k in rows[0]["feat"]:
            vals = defaultdict(set)
            for r in pool:
                vals[r["feat"][k]].add(r["i"])
            match = any(v == tset for v in vals.values()) and len(vals) == 2
            print(f"    {k:<20} {str({kk: len(vv) for kk, vv in sorted(vals.items(), key=str)}):<26}"
                  f" reproduces: {match}")
            if match:
                hits.append(k)
        record("P4 the 58/45 line has a set-theoretic name",
               "at least one feature", hits if hits else "none of the tried features",
               "PASS" if hits else
               "FAIL -> the line is not visible in the features tried; it is a"
               " homological distinction, not a combinatorial one")

    print()
    print(SEP)
    print("SUMMARY")
    print(SEP)
    tally = Counter(v.split()[0] for _, _, _, v in RESULTS)
    for name, exp, got, verdict in RESULTS:
        print(f"  [{verdict}] {name}")
        print(f"        expected={exp}  got={got}")
    print(f"\n  verdict classes (all counted): {dict(tally)}")


if __name__ == "__main__":
    main()
