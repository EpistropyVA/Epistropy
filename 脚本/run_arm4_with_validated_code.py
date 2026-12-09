# -*- coding: utf-8 -*-
"""
run_arm4_with_validated_code.py

Assembly only -- no new linear algebra.

Arm 4 of the (v_1, v_2) table is run with the SAME analyse() that was
validated earlier today on three arms (RP^2 x RP^2, S^2 x S^2, RP^2 x S^2),
where it reproduced the orientation holonomy, the Bockstein and the
cup-square census three ways with every cross-check passing.

A faster bitmask rewrite was started and abandoned: "the validated code is
too slow at 1200 top simplices" was an estimate, never measured. This script
measures it instead.

Object: (S^2 x S^2) / diagonal antipodal with S^2 = icosahedron. Measured in
quotient_resolution_axis.py: 72 vertices, 1200 top simplices, chi = 2, all
3000 codim-1 faces at multiplicity 2.

PRE-REGISTERED: v_1 = 0 (the diagonal antipodal map has degree +1), chi = 2,
Poincare duality holds. v_2 is NOT pre-registered.
"""

import sys
import time

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

sys.path.insert(0, ".")

from wu_classes_four_arms import analyse, flatten, simplicial_product
from quotient_resolution_axis import icosahedron, antipodal_map, quotient

if __name__ == "__main__":
    t0 = time.time()
    iv, ifac = icosahedron()
    ia = antipodal_map(iv)
    prod = simplicial_product(ifac, ifac)
    qt, degen = quotient(prod, lambda uv: (ia[uv[0]], ia[uv[1]]))
    top = flatten(qt)
    print("build: %d top simplices, %d degenerate, %.1f s"
          % (len(top), degen, time.time() - t0))

    t1 = time.time()
    res = analyse("ARM 4   (S^2 x S^2) / diagonal antipodal, icosahedral",
                  top, "<< v_2 not pre-registered >>")
    print("")
    print("analyse() wall time : %.1f s" % (time.time() - t1))
    print("result: v_1 = %d   v_2 = %d" % (int(res["v1"]), int(res["v2"])))
    print("checks: PD=%s closed=%s (i)=%s (ii)=%s lin=%s nondeg=%s"
          % (res["pd"], res["closed"], res["i"], res["ii"],
             res["lin"], res["nondeg"]))
    if (int(res["v1"]), int(res["v2"])) == (0, 1):
        print("=> corner (0,1) FILLED: orientable and non-spin.")
    elif (int(res["v1"]), int(res["v2"])) == (0, 0):
        print("=> orientable and SPIN. Corner (0,1) stays open.")
    else:
        print("=> unexpected signature; read the table above.")
