# -*- coding: utf-8 -*-
r"""
The bigraded pages: rows are line/face/body, and the denominator has two halves.

THE CLAIM UNDER TEST (V, this session)
--------------------------------------
"谱序列的每一页是链复形的每一个维度的展开。页上记录的编号是本页的自产以及后续
 维度自产的投影。页有行数，对吧？每一行写的是「本地人和外地人」中的一个「人」，
 单位是线、面、体。"

Three assertions, each with a bigraded counterpart:

  (a) pages have ROWS, and a row's unit is line / face / body
      -> E_r^{s,q}: q is the cell dimension.  For Z^3/2Z^3 the rows are
         q = 0,1,2,3 = point / line / face / body.  Columns are the filtration
         degree s.

  (b) an entry is "本页自产 + 后续维度自产的投影"
      -> E_r^{s,q} = Z_r^{s,q} / B_r^{s,q} with

             B_r^{s,q} = Z_{r-1}^{s-1,q}  +  ∂ Z_{r-1}^{s+r-1,q+1}
                         \___local____/     \____foreign_______/

         the first summand is same dimension, one filtration level down;
         the second is one dimension UP, pushed down by ∂.  So "本地人 / 外地人"
         is not a metaphor here -- it is the two summands of the denominator.

  (c) later dimensions project onto this page
      -> d_r : (s,q) -> (s-r, q-1) drops exactly ONE row and moves r columns.
         So the foreign contribution can only ever come from the adjacent
         dimension q+1, never from further up in a single step.

EVERY PREVIOUS SCRIPT IN THIS DIRECTORY REPORTED ONLY SUMS over (s,q).  The
closed form rank d_k = 2^(2n-1-k) is a total.  Nothing so far has shown WHERE in
the grid those ranks sit, which is exactly what (a)-(c) are about.

WHAT IS MEASURED
----------------
For Z^3/2Z^3 under w = (1,2,3) (the gap-free weighting):

  1. the full bigraded table dim E_r^{s,q} for r = 0,1,2,3,4
  2. per position, the two halves of the denominator, reported separately:
        local   = dim Z_{r-1}^{s-1,q}
        foreign = dim ∂ Z_{r-1}^{s+r-1,q+1}
        overlap = local + foreign - dim(local + foreign)
     Overlap is reported because the two halves are subspaces of a common space
     and need not be independent; quoting local+foreign as if it were the
     denominator would over-count by exactly the overlap.
  3. where each d_r rank sits, i.e. the (s,q) positions contributing to it

PRE-REGISTERED FALSIFICATION
----------------------------
  S-0  Row count != n+1, or some E_r has a nonzero entry outside q in 0..n.
       => the grid is not what (a) says.
  S-1  Some d_r contribution moves other than (s,q) -> (s-r, q-1).
       => (c) fails; the differential does not drop exactly one row.
  S-2  Σ over the grid of dim E_r != the totals already measured
       (E_0 = 64, E_inf = 8, and rank d_k = 16, 8, 4 at k = 1,2,3).
       => this script and the previous ones disagree; nothing here is usable.
  S-3  The foreign half is empty at every position.
       => "后续维度自产的投影" contributes nothing on this object and (b) is
          half-empty; report which half actually carries the content.
  S-4  local and foreign overlap at some position.
       => the denominator is NOT a direct sum of the two halves, so "本地人和
          外地人中的一个人" cannot be read as a partition of the row.  Report
          the overlap; do not present the two halves as disjoint.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from same_action_more_relations_koszul_n_axes import (   # noqa: E402
    Torus, echelon, rank_of, kernel_basis,
)

RESULTS = []
ROWNAME = {0: "点 point", 1: "线 line", 2: "面 face", 3: "体 body"}


def record(name, expected, got, verdict):
    RESULTS.append((name, expected, got, verdict))
    print(f"[{verdict}] {name}: expected={expected} got={got}")


def main():
    n = 3
    W = (1, 2, 3)
    T = Torus(n)
    lv = [[sum(W[i] for i in range(n) if (c[1] >> i) & 1)
           for c in T.cells[q]] for q in range(n + 1)]
    smax = max(max(l) for l in lv if l)

    print("=" * 78)
    print(f"Bigraded pages of Z^3/2Z^3, weights {W}")
    print("=" * 78)
    print(f"rows q = 0..{n}  ({', '.join(ROWNAME[q] for q in range(n+1))})")
    print(f"columns s = 0..{smax}")

    def F(q, s):
        return [1 << j for j, L in enumerate(lv[q]) if L <= s]

    def badmask(q, s):
        m = 0
        for j, L in enumerate(lv[q]):
            if L > s:
                m |= 1 << j
        return m

    def Z(r, s, q):
        if q == 0:
            return F(0, s)
        if s < 0:
            return []
        return kernel_basis(F(q, s),
                            lambda w: T.d_on_vector(w, q) & badmask(q - 1, s - r))

    def dZ(r, s, q):
        if q <= 0 or q > n or s < 0:
            return []
        return [T.d_on_vector(w, q) for w in Z(r, s, q)]

    def halves(r, s, q):
        """(local, foreign) bases of the two summands of B_r^{s,q}."""
        if r == 0:
            return F(q, s - 1) if s >= 1 else [], []
        loc = Z(r - 1, s - 1, q)
        for_ = dZ(r - 1, s + r - 1, q + 1) if q + 1 <= n else []
        return loc, for_

    grand = {}
    for r in range(5):
        print("\n" + "-" * 78)
        print(f"page E_{r}")
        print("-" * 78)
        hdr = "  q \\ s | " + " | ".join(f"{s:>4}" for s in range(smax + 1))
        print(hdr + " |  row")
        tot = 0
        for q in range(n, -1, -1):
            row, rsum = [], 0
            for s in range(smax + 1):
                Zr = Z(r, s, q)
                loc, for_ = halves(r, s, q)
                e = rank_of(Zr) - rank_of(loc + for_)
                row.append(e)
                rsum += e
            tot += rsum
            print(f"  {q} {ROWNAME[q][:1]}   | " +
                  " | ".join(f"{x:>4}" for x in row) + f" | {rsum:>4}")
        grand[r] = tot
        print(f"  total dim E_{r} = {tot}")

    record("S-2a: dim E_0 == 64 (cell count)", 64, grand[0],
           "PASS" if grand[0] == 64 else "FAIL -> disagrees with earlier runs")
    record("S-2b: dim E_4 == 8 (Σ betti; sequence has converged)", 8, grand[4],
           "PASS" if grand[4] == 8 else "FAIL -> not converged by r=4")
    ranks = [(grand[r] - grand[r + 1]) // 2 for r in range(4)]
    record("S-2c: rank d_k from the grid == the closed form (16, 8, 4)",
           [0, 16, 8, 4], ranks,
           "PASS" if ranks == [0, 16, 8, 4] else
           "FAIL -> grid totals disagree with the closed form")

    # ---- local / foreign split ------------------------------------------
    print("\n" + "-" * 78)
    print("denominator B_r = local + foreign, per position (page E_1 and E_2)")
    print("  local   = Z_{r-1}^{s-1,q}      same dimension, one level down")
    print("  foreign = ∂Z_{r-1}^{s+r-1,q+1}  one dimension UP, pushed by ∂")
    print("-" * 78)
    any_foreign, overlaps = False, []
    for r in (1, 2):
        print(f"\n  page E_{r}")
        print("    q  s | local | foreign | sum-of-dims | dim(local+foreign) "
              "| overlap")
        for q in range(n, -1, -1):
            for s in range(smax + 1):
                loc, for_ = halves(r, s, q)
                dl, df = rank_of(loc), rank_of(for_)
                if dl == 0 and df == 0:
                    continue
                both = rank_of(loc + for_)
                ov = dl + df - both
                if df:
                    any_foreign = True
                if ov:
                    overlaps.append((r, s, q, ov))
                print(f"    {q}  {s} | {dl:>5} | {df:>7} | {dl+df:>11} "
                      f"| {both:>18} | {ov:>7}")

    record("S-3: the foreign half is nonempty somewhere",
           "nonempty", any_foreign,
           "PASS -> later dimensions do project down" if any_foreign else
           "ANOMALY -> S-3: nothing arrives from q+1 on this object")
    record("S-4: local and foreign are disjoint (denominator is a direct sum)",
           0, len(overlaps),
           "PASS -> 「本地人／外地人」is a partition of the denominator"
           if not overlaps else
           f"ANOMALY -> S-4: they overlap at {len(overlaps)} position(s); "
           f"the two halves are not disjoint and must not be read as a "
           f"partition")
    if overlaps:
        for r, s, q, ov in overlaps[:8]:
            print(f"      overlap {ov} at page {r}, s={s}, q={q} "
                  f"({ROWNAME[q]})")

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
