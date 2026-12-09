# -*- coding: utf-8 -*-
r"""
Consecutive weights fill every page: the closed form for the n-axis filtration.

THE CLAIM UNDER TEST (V, this session)
--------------------------------------
"除法轴和乘法轴在 1D 的投影应该是重合的，而除法轴的长度增长快于乘法轴，把除法
 压倒乘法里，只要压得的够多，应该可以连续且完备，当然这是理论上，需要轴长度
 为 ∞。"

with the accompanying sketch: 1D = x axis; 2D = x,y plus the bisector (乘法迹轴);
3D = x,y,z plus the body diagonal (除法迹轴, drawn in red, longer).

The geometric half is elementary and is stated here only to fix units: for the
projection onto one axis to equal 1, the n-dimensional diagonal must have length
sqrt(n), and its angle to each axis is arccos(1/sqrt(n)) -- 45° at n=2,
54.7356° at n=3 (the magic angle the corpus already carries at `S⁰串联:1266`),
tending to 90° as n grows.  Equal projection, growing length: that is the
"投影重合，除法轴长得快" half, and it needs no script.

The half that needs measuring is "压得够多 ⟹ 连续且完备".  In the page language
established by `three_axis_filtration_totalised_by_1d_addition_results.txt`:

    the ORDER TYPE of the weights fixes WHAT the ranks are;
    the WEIGHT VALUES fix WHICH PAGE each rank lands on;
    ties merge ranks by addition.

Measured there at n = 3, every strict order type gave the same rank sequence
(16, 8, 4), placed at pages (w_1, w_2, w_3).  So:

    "连续" (no empty page between occupied ones)  <=>  the weights are
    consecutive integers, i.e. w = (1, 2, ..., n) -- the tightest packing of n
    distinct weights.  Any gap in w is an empty page.

PRE-REGISTERED CLOSED FORM (written before running, from n=2 and n=3 only)
--------------------------------------------------------------------------
n = 2 measured (4, 2); n = 3 measured (16, 8, 4); conservation (4^n - 2^n)/2.
Those two rows determine

    rank d_k = 2^(2n-1-k)   for k = 1..n,   under w = (1, 2, ..., n)

    check:  sum_{k=1}^{n} 2^(2n-1-k) = 2^(n-1) (2^n - 1) = (4^n - 2^n)/2   ✓

    so the prediction at n = 4 is (64, 32, 16, 8), summing to 120,
    and at n = 5 it is (256, 128, 64, 32, 16), summing to 496.

n = 4 and n = 5 have NOT been computed at the time of writing.  This is a
prediction, not a fit.

PRE-REGISTERED FALSIFICATION
----------------------------
  Q-0  Any run fails the two-arm check or the conservation total.
       => routine broken; that row is not reportable.

  Q-1  The n = 4 profile under w = (1,2,3,4) is not (64, 32, 16, 8).
       => the closed form is wrong.  Report the measured sequence; do NOT
          re-fit a new formula in the same breath and present it as predicted.

  Q-2  Consecutive weights leave an empty page, or some non-consecutive weight
       vector fills every page.
       => "连续 <=> 权连续" is false.  Report the counterexample.

  Q-3  The rank sequence under w = (1,2,...,n) differs from the sequence under
       some other strict weight vector at the same n.
       => the order-type invariance found at n = 3 does not persist; the whole
          reading is n = 3 only and must be scoped that way.

  Q-4  n = 1 does not degenerate to a single page.
       => the induction has no base.

Note on "完备": nothing here measures completeness of a limit.  The n -> ∞
statement in the claim is not tested and is not testable by this script; what is
tested is the finite-n packing.  Saying otherwise would be reporting a
prediction as a measurement.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from same_action_more_relations_koszul_n_axes import Torus, pages   # noqa: E402

RESULTS = []


def record(name, expected, got, verdict):
    RESULTS.append((name, expected, got, verdict))
    print(f"[{verdict}] {name}: expected={expected} got={got}")


def profile(T, w):
    n = T.n
    lvl = lambda c: sum(w[i] for i in range(n) if (c[1] >> i) & 1)  # noqa: E731
    dimE, rankd = pages(T, lvl, rmax=sum(w) + 2)
    arms_ok = all(dimE[r + 1] == dimE[r] - 2 * rankd[r]
                  for r in range(len(rankd) - 1))
    p = list(rankd)
    while p and p[-1] == 0:
        p.pop()
    return p, sum(rankd), arms_ok


def main():
    print("=" * 78)
    print("Consecutive weights fill every page -- closed form for n axes")
    print("=" * 78)
    print("PREDICTED (from n=2,3 only): rank d_k = 2^(2n-1-k), k = 1..n")
    print("  n=4 -> (64, 32, 16, 8) sum 120     n=5 -> (256,128,64,32,16) "
          "sum 496\n")

    for n in (1, 2, 3, 4, 5):
        T = Torus(n)
        target = (4 ** n - 2 ** n) // 2
        w = tuple(range(1, n + 1))
        p, tot, arms = profile(T, w)
        occupied = {k: v for k, v in enumerate(p) if v}
        pred = tuple(2 ** (2 * n - 1 - k) for k in range(1, n + 1))
        got = tuple(p[k] for k in range(1, n + 1)) if len(p) > n else \
            tuple(p[1:] + [0] * (n - len(p) + 1))

        print(f"n={n}  w={w}  ->  {occupied}   sum {tot} "
              f"(target {target})")

        if not arms or tot != target:
            record(f"Q-0 (n={n}): arms agree and Σ = {target}",
                   (True, target), (arms, tot),
                   "FAIL -> Q-0: routine broken; row not reportable")
            continue

        record(f"Q-1 (n={n}): rank d_k == 2^(2n-1-k) under w=(1..n)",
               pred, got,
               "PASS -> closed form holds" if got == pred else
               "FAIL -> Q-1: closed form wrong at this n")

        gaps = [k for k in range(1, max(occupied) + 1)
                if k not in occupied] if occupied else []
        record(f"Q-2a (n={n}): consecutive weights leave no empty page",
               [], gaps, "PASS" if not gaps else
               "ANOMALY -> Q-2: consecutive weights still gap")

        if n >= 2:
            # a strict but non-consecutive weight vector, same order type
            w2 = tuple(1 + 2 * i for i in range(n))       # 1,3,5,...
            p2, tot2, arms2 = profile(T, w2)
            occ2 = {k: v for k, v in enumerate(p2) if v}
            gaps2 = [k for k in range(1, max(occ2) + 1) if k not in occ2] \
                if occ2 else []
            record(f"Q-2b (n={n}): non-consecutive weights {w2} DO gap",
                   "at least one gap", gaps2,
                   "PASS" if gaps2 else
                   "ANOMALY -> Q-2: a non-consecutive vector fills every page")
            seq1 = [v for _, v in sorted(occupied.items())]
            seq2 = [v for _, v in sorted(occ2.items())]
            record(f"Q-3 (n={n}): same order type => same rank sequence",
                   seq1, seq2,
                   "PASS -> only the order type carries content"
                   if seq1 == seq2 else
                   "FAIL -> Q-3: order-type invariance does not hold at this n")
        else:
            record("Q-4 (n=1): degenerates to a single page",
                   1, len(occupied),
                   "PASS" if len(occupied) <= 1 else
                   "FAIL -> Q-4: no base for the induction")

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
