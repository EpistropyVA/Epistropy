# -*- coding: utf-8 -*-
r"""
The three-axis filtration, totalised by 1D addition.

THE CLAIM UNDER TEST (V, this session)
--------------------------------------
"现在应该不是双滤过，而是 1D 到 3D 的 3 轴滤过吧？乘法和除法都要转成 1D 可读的
 形式，使用 1D 的加法。滤过上只有序，没有完备和滤过轴之间的联系，三轴正交，
 关系不在轴间，而在观察的 0D 原点上。"

Three separate assertions, each measurable:

  (A) the object is a THREE-axis filtration, not a double one
  (B) it must be totalised into a single 1D index, by ADDITION
  (C) a filtration carries ONLY ORDER -- no cross-axis relation

RETRIEVED FIRST (R1)
--------------------
  `S⁰串联:2315` verbatim: "本节造的是 LHS 单滤过，§1b.26 要的 rot90 × σ 双滤过
    未建" -- so the double filtration is a DIFFERENT object, and the open-items list
    carries the matching warning "与「双滤过谱序列未建」是两个对象，别并账".
    (A) is therefore consistent with the framework's own bookkeeping.
  `S⁰串联:2030` verbatim: a WEIGHT filtration already exists in the corpus
    (script `weight_filtration_flatness.py`, Fano side, "逐层条件容量：B_j 侧
    处处 0；Fano 侧 w=3,4 各 1 bit、余处 0").  The construct is not new here;
    what is new is applying it to the three cubical axes.

SET-UP
------
On Z^3/2Z^3 a cell is (v, mask).  Its natural multidegree is
    m(cell) = (m_1, m_2, m_3),  m_i = 1 if axis i in mask else 0
so the three axes give a Z^3-filtration.  A Z^3-filtration does not by itself
have a spectral sequence; it must be totalised to a single index.  Totalising by
addition with weights w:

    level_w(cell) = w_1 m_1 + w_2 m_2 + w_3 m_3

  - w = (1,1,1) gives level = |mask|, i.e. exactly the dimension filtration
    already measured, which collapsed at page 2 (d_1 = everything, d_{r>=2} = 0).
    That is the degenerate case of (B): pure addition with equal weights loses
    which axis contributed.
  - weights with distinct values keep the axis identities readable in the sum.
    That is "转成 1D 可读的形式" done so that the sum can still be decoded.

WHAT (C) PREDICTS, AND HOW IT CAN FAIL
--------------------------------------
If a filtration carries only ORDER, then two weight vectors with the same order
type must give the SAME page profile, whatever their numeric values.  So

    (1,2,3), (1,2,4), (1,3,5), (2,5,9)   -- all strictly increasing, distinct
    must all give one profile.

That is a strong prediction with an easy way to die: any disagreement inside
that group falsifies (C) on this object.  Conversely, weight vectors of
DIFFERENT order type ((1,1,2) has a tie, (1,1,1) is all ties) are allowed to
differ, and if they do NOT differ then the filtration is not even seeing the
order, which is a different failure and is reported separately.

CONSERVATION (kept as the gate that caught the earlier defect)
--------------------------------------------------------------
    sum_r rank d_r = (4^3 - 2^3)/2 = 28   for every filtration.
Page routine cross-checked by two arms: dim E_r from the subquotient formula,
rank d_r from the induced map, required to satisfy
    dim E_{r+1} = dim E_r - 2 rank d_r.

PRE-REGISTERED FALSIFICATION (written before running)
-----------------------------------------------------
  P-0  Any filtration fails the arm cross-check or the 28 conservation.
       => routine broken; that profile is not reportable.

  P-1  Weight vectors of the same order type give different profiles.
       => (C) is false on this object: the filtration sees more than order.
          Report which pair differs and by how much.

  P-2  Weight vectors of different order type give the same profile.
       => the filtration does not see the order either; then neither (B) nor
          (C) has content here and the totalisation buys nothing.

  P-3  No weighting produces rank d_r != 0 for any r >= 2.
       => a totalised three-axis filtration cannot reach back more than one
          page.  The picture "第三页 3D 的体关系会有第一页、第二页的记录"
          then cannot be carried by ANY 1D-additive totalisation, and the
          cross-axis relations are confirmed to live outside the filtration --
          which is exactly what (C) says, arrived at from the other side.

  P-4  Some weighting DOES produce rank d_2 != 0.
       => the three-axis filtration reaches back two pages; report the
          weighting and the profile.  (C) then needs re-reading, because the
          depth would be coming from the axis structure after all.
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
TARGET = (4 ** 3 - 2 ** 3) // 2      # 28


def record(name, expected, got, verdict):
    RESULTS.append((name, expected, got, verdict))
    print(f"[{verdict}] {name}: expected={expected} got={got}")


def order_type(w):
    """The order type of a weight vector: ranks with ties preserved."""
    s = sorted(set(w))
    return tuple(s.index(x) for x in w)


WEIGHTS = [
    (1, 1, 1),          # all ties  -> the dimension filtration
    (1, 1, 2),          # one tie
    (1, 2, 2),          # one tie, other side
    (1, 2, 3),          # strict
    (1, 2, 4),          # strict
    (1, 3, 5),          # strict
    (2, 5, 9),          # strict, spread wide
    (1, 4, 16),         # strict, binary-decodable
]


def main():
    print("=" * 78)
    print("Three-axis filtration on Z^3/2Z^3, totalised by weighted addition")
    print("=" * 78)

    T = Torus(3)
    print(f"cells {[len(L) for L in T.cells]}  betti {T.betti()}  "
          f"conservation target {TARGET}")

    profs, ok = {}, True
    print("\n     weights | order type | rank d_0..d_4            | sum")
    for w in WEIGHTS:
        lvl = (lambda c, w=w:
               sum(w[i] for i in range(3) if (c[1] >> i) & 1))
        # pages must run past the top filtration level, which is sum(w);
        # a shorter rmax truncates and shows up as a conservation shortfall.
        dimE, rankd = pages(T, lvl, rmax=sum(w) + 2)
        bad = [r for r in range(len(rankd) - 1)
               if dimE[r + 1] != dimE[r] - 2 * rankd[r]]
        if bad:
            ok = False
            record(f"P-0 ({w}): dim E_(r+1) = dim E_r - 2 rank d_r",
                   "all r", f"fails at r={bad}",
                   "FAIL -> P-0: routine broken; profile not reportable")
        if sum(rankd) != TARGET:
            ok = False
            record(f"P-0 ({w}): Σ_r rank d_r == {TARGET}", TARGET, sum(rankd),
                   "FAIL -> P-0: conservation violated")
        # trailing zeros carry no information; trim so that profiles of
        # different rmax are comparable at all.
        prof = list(rankd)
        while prof and prof[-1] == 0:
            prof.pop()
        profs[w] = tuple(prof)
        nz = {r: v for r, v in enumerate(prof) if v}
        print(f"  {str(w):>10} | {str(order_type(w)):>10} | "
              f"{str(nz):<34} | {sum(rankd):>3}")

    if not ok:
        print("\nrouting stopped: a gate failed above.")
        return

    record(f"P-0: every weighting passes both arms and Σ = {TARGET}",
           TARGET, TARGET, "PASS")

    # ---- P-1 / P-2 : does only the order matter? --------------------------
    groups = {}
    for w, p in profs.items():
        groups.setdefault(order_type(w), set()).add(p)

    same_order_split = {ot: ps for ot, ps in groups.items() if len(ps) > 1}
    if same_order_split:
        record("P-1: same order type => same profile",
               "1 profile per order type",
               {ot: len(ps) for ot, ps in same_order_split.items()},
               "ANOMALY -> P-1: the filtration sees more than order; "
               "(C) fails on this object")
    else:
        record("P-1: same order type => same profile",
               "1 profile per order type",
               {ot: len(ps) for ot, ps in groups.items()},
               "PASS -> 滤过上只有序：数值不入账，只有序型入账")

    distinct_across = {next(iter(ps)) for ps in groups.values()
                       if len(ps) == 1}
    if len(groups) > 1 and len(distinct_across) == 1:
        record("P-2: different order types give different profiles",
               "> 1 profile", 1,
               "ANOMALY -> P-2: the filtration does not see the order either; "
               "totalisation buys nothing")
    else:
        record("P-2: different order types give different profiles",
               "> 1 profile", len(set(profs.values())),
               "PASS")

    # ---- P-3 / P-4 : can any totalisation reach back two pages? -----------
    deep = {w: p for w, p in profs.items() if any(x for x in p[2:])}
    if not deep:
        record("P-3/P-4: some weighting reaches rank d_r != 0 for r >= 2",
               "at least one", 0,
               "ANOMALY -> P-3: no 1D-additive totalisation of the three axes "
               "reaches back two pages; the cross-axis relations live outside "
               "the filtration")
    else:
        record("P-3/P-4: some weighting reaches rank d_r != 0 for r >= 2",
               "at least one", list(deep.keys()),
               "PASS -> P-4: the three-axis filtration does reach back two "
               "pages; report the weighting")

    print("\ndistinct profiles by order type:")
    for ot in sorted(groups):
        ws = [w for w in WEIGHTS if order_type(w) == ot]
        print(f"  order {ot}: weights {ws} -> {sorted(groups[ot])}")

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
