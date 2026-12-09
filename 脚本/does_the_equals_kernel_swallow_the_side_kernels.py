"""Is '=' a kernel that swallows the kernels of its two sides?

Each side is packed by a linear map over F2: f: F2^n -> F2^m, g: F2^p -> F2^m.
The equation is P = {(x, y) : f(x) = g(y)} = ker(f - g).

Claim  E1: |P| = |ker f| * |ker g| * |im f ∩ im g|
       E2: ker f ⊕ ker g ⊆ P  (side-kernel moves never change whether '=' holds)
Falsification arms (must FAIL somewhere):
       X1: |P| = |ker f| * |ker g|          (drop the shared-image term)
       X2: |P| = |im f ∩ im g|              (drop the side-kernel term)

Arm A: hand bitmask, exhaustive over all (f, g) with 1 <= m, n, p <= 3.
Arm B: galois, random m, n, p in 4..8; im f ∩ im g computed directly from bases,
       not from the rank formula.
"""
import itertools
import random

import numpy as np


def images_table(cols, n):
    """f(x) for every x in F2^n, columns as m-bit ints."""
    out = []
    for x in range(1 << n):
        v = 0
        for i in range(n):
            if x >> i & 1:
                v ^= cols[i]
        out.append(v)
    return out


def arm_a():
    total = e1 = e2 = x1_fail = x2_fail = 0
    for m, n, p in itertools.product(range(1, 4), repeat=3):
        fs = [images_table(c, n) for c in itertools.product(range(1 << m), repeat=n)]
        gs = fs if p == n else [images_table(c, p) for c in itertools.product(range(1 << m), repeat=p)]
        for ft in fs:
            kf = ft.count(0)
            imf = set(ft)
            for gt in gs:
                kg = gt.count(0)
                inter = len(imf & set(gt))
                # |P| by brute pair count
                P = sum(1 for a in ft for b in gt if a == b)
                total += 1
                e1 += P == kf * kg * inter
                x1_fail += P != kf * kg
                x2_fail += P != inter
                # E2: (k, 0) and (0, k) in P, and adding them preserves membership
                ok = all(ft[x] == 0 for x in range(len(ft)) if ft[x] == 0)  # trivial part
                kerf = [x for x in range(len(ft)) if ft[x] == 0]
                kerg = [y for y in range(len(gt)) if gt[y] == 0]
                sols = [(x, y) for x in range(len(ft)) for y in range(len(gt)) if ft[x] == gt[y]]
                x0, y0 = sols[0]
                ok = ok and all(ft[x0 ^ k1] == gt[y0 ^ k2] for k1 in kerf for k2 in kerg)
                e2 += ok
    return total, e1, e2, x1_fail, x2_fail


def arm_b(trials=400, seed=0):
    import galois
    GF = galois.GF(2)
    rng = random.Random(seed)
    e1 = x1_fail = x2_fail = 0
    for _ in range(trials):
        m, n, p = rng.randint(4, 8), rng.randint(4, 8), rng.randint(4, 8)
        # bias toward low rank so kernels and intersections both vary
        rf, rg = rng.randint(0, min(m, n)), rng.randint(0, min(m, p))
        F = GF(np.random.default_rng(rng.randrange(1 << 30)).integers(0, 2, (m, rf))) @ \
            GF(np.random.default_rng(rng.randrange(1 << 30)).integers(0, 2, (rf, n))) if rf else GF.Zeros((m, n))
        G = GF(np.random.default_rng(rng.randrange(1 << 30)).integers(0, 2, (m, rg))) @ \
            GF(np.random.default_rng(rng.randrange(1 << 30)).integers(0, 2, (rg, p))) if rg else GF.Zeros((m, p))
        dimP = np.concatenate([F, G], axis=1).null_space().shape[0]
        dkf = F.null_space().shape[0]
        dkg = G.null_space().shape[0]
        # direct intersection: basis vectors of im F and im G, solve Bf a = Bg b
        Bf = F.column_space().T if np.linalg.matrix_rank(F) else GF.Zeros((m, 0))
        Bg = G.column_space().T if np.linalg.matrix_rank(G) else GF.Zeros((m, 0))
        if Bf.shape[1] and Bg.shape[1]:
            N = np.concatenate([Bf, Bg], axis=1).null_space()  # rows (a, b)
            vecs = Bf @ N[:, :Bf.shape[1]].T if N.shape[0] else GF.Zeros((m, 0))
            dint = np.linalg.matrix_rank(vecs) if vecs.shape[1] else 0
        else:
            dint = 0
        e1 += dimP == dkf + dkg + dint
        x1_fail += dimP != dkf + dkg
        x2_fail += dimP != dint
    return trials, e1, x1_fail, x2_fail


if __name__ == "__main__":
    t, e1, e2, x1, x2 = arm_a()
    print(f"Arm A (bitmask, exhaustive m,n,p<=3): cases {t}")
    print(f"  E1 |P|=|ker f||ker g||im∩|   {e1}/{t}")
    print(f"  E2 side-kernel moves keep '='  {e2}/{t}")
    print(f"  X1 drop im∩ term   FAIL {x1}/{t}")
    print(f"  X2 drop kernels    FAIL {x2}/{t}")
    t, e1, x1, x2 = arm_b()
    print(f"Arm B (galois, random m,n,p in 4..8): cases {t}")
    print(f"  E1 dim P = dim ker f + dim ker g + dim im∩   {e1}/{t}")
    print(f"  X1 drop im∩ term   FAIL {x1}/{t}")
    print(f"  X2 drop kernels    FAIL {x2}/{t}")
    assert e1 == t and x1 > 0 and x2 > 0
