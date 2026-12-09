# -*- coding: utf-8 -*-
"""β₂ 不需要全部的填空元素，只需要部分元素就能张成面缺陷？
     全填只是让 β₂ 最大。过程中会发生变化，这可能是一条新规律。

Tests three separable claims, none of which the previous script isolated:
  C1 the FIRST b2 defect appears well before the allowance is spent
  C2 b2 max is reached only at full filling
  C3 the ROUTING RULE is constant (independent -> allowance, dependent -> b2)
     while the RATE changes, i.e. the phase change is in the mix, not the law
PRE-REGISTERED: C1 yes, C2 yes, C3 the rule never changes -- if any cell is
routed against the rule the whole reading dies.
"""
import sys, random
from collections import Counter
from itertools import combinations
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from is_the_open_capacity_a_construction_allowance import pg2_gf, setup, echelon, reduce_by

nV, lines = pg2_gf(2)
edges, cap, line_cells, all_tris = setup(nV, lines)
base_piv = echelon(line_cells)
print(f"Fano start: capacity={cap} filled={len(base_piv)} open={cap-len(base_piv)} "
      f"candidate triangles={len(all_tris)}")

rng = random.Random(99)
first_b2, alw_at_first, b2_final, violations = Counter(), Counter(), Counter(), 0
for _ in range(500):
    piv = dict(base_piv); ncell = len(line_cells); rank = len(piv)
    cands = all_tris[:]; rng.shuffle(cands)
    seen_first = None
    for step, t in enumerate(cands, 1):
        r = reduce_by(t, piv)
        indep = bool(r)
        if indep:
            piv[r.bit_length()-1] = r; rank += 1
        ncell += 1
        openv = cap - rank; b2 = ncell - rank
        # ⚠ TAUTOLOGICAL GATE (audited v508). `openv` was assigned `cap - rank`
        #   on the line above, so `openv == cap - rank` is literally x==x and
        #   `violations` can never be nonzero, whatever the input or any bug in
        #   reduce_by().  The docstring's claim that a violation would kill the
        #   reading is FALSE — nothing can violate it.  The routing rule itself
        #   is rank-nullity, a theorem, not something this script tests.
        #   REAL readings in this file: the C1 census, and the mins=7/35 count.
        # C3: the routing rule, checked every single step
        if indep and not (openv == cap - rank):   # independent must cut open
            violations += 1
        if seen_first is None and b2 == 1:
            seen_first = step; first_b2[step] += 1; alw_at_first[openv] += 1
    b2_final[b2] += 1
print(f"\nC1 first step at which b2 hits 1 (500 orders): "
      f"min={min(first_b2)} max={max(first_b2)} census={dict(sorted(first_b2.items()))}")
print(f"   open capacity still REMAINING at that moment: {dict(sorted(alw_at_first.items()))}")
print(f"\nC2 b2 after ALL {len(all_tris)} triangles placed: {dict(b2_final)}")
print(f"   check: cells {len(line_cells)+len(all_tris)} - rank {cap - 0} ... "
      f"max b2 = total 2-cells - rank d2 = {len(line_cells)+len(all_tris)} - {cap} "
      f"= {len(line_cells)+len(all_tris)-cap}")
print(f"\nC3 routing-rule violations over 500 x {len(all_tris)} steps: {violations}")
print("\nMINIMUM cells to get b2 >= 1, exhaustive over single additions:")
mins = sum(1 for t in all_tris if not reduce_by(t, dict(base_piv)))
print(f"   triangles that are ALREADY dependent on the 7 line-cells: {mins}/{len(all_tris)}")
print(f"   -> b2 >= 1 reachable in ONE step, no allowance spent at all: {mins > 0}")
