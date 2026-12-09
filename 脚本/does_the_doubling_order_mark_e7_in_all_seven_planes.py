"""Does the Cayley–Dickson doubling order (one upstream ordered basis) mark e7 in all seven planes through P0?

Setting (S⁰串联 七平面标记至多四): PG(3,2) = nonzero vectors of F2^4, bits e1=1, e2=2, e4=4, e8=8.
pi_inf = span(e1,e2,e4) (the old F2^3), P0 = e8 (the generator the last doubling adds; affine, not on pi_inf).
The seven planes through P0: W = span(e8, a, b), {a, b, a+b} a line of pi_inf.
Numbering of W: reduced echelon basis (b1, b2, b3) of W w.r.t. a pivot order, labels b1->1, b2->2, b3->4,
  so the "even line" = span(b2, b3) and e7(W) = b1+b2+b3.
Conventions:
  A  doubling order as written: newest generator = highest bit  (pivot priority e8 > e4 > e2 > e1, b3 = top)
  B  reversed: newest generator = lowest bit, i.e. P0 plays "the first point"
Pre-registered: A  -> even line == W ∩ pi_inf in 0/7 planes ; B -> 7/7.
Then read: label of P0 in each W, and whether the seven e7(W) are distinct (criterion ②, "Clifford's seven").
FAIL cells: A not 0/7, B not 7/7.
"""
from itertools import combinations

def span(vs):
    S = {0}
    for v in vs:
        S |= {s ^ v for s in S}
    return S

def rref(W, order):
    """basis of subspace W (set of ints incl 0); order = bit pivots from 'first point' to 'last'"""
    basis, rest = [], set(W) - {0}
    vecs = list(rest)
    rows = []
    for bit in order:
        cand = [v for v in vecs if v & bit and all(not (v & p) for p, _ in rows)]
        if not cand:
            continue
        v = min(cand, key=lambda x: bin(x).count("1"))
        rows.append((bit, v))
        vecs = [w ^ v if w & bit else w for w in vecs]
    # full reduction
    out = []
    for i, (bit, v) in enumerate(rows):
        for j, (bj, vj) in enumerate(rows):
            if j != i and v & bj:
                v ^= vj
        out.append(v)
    assert len(out) == 3 and span(out) == set(W)
    return out

pi_inf = span([1, 2, 4])
P0 = 8
lines = {frozenset(span([a, b]) - {0}) for a, b in combinations(range(1, 8), 2)}
planes = [span([P0, *sorted(L)[:2]]) for L in lines]
assert len(planes) == 7

def run(order, label):
    ok, rows = 0, []
    for W in planes:
        b1, b2, b3 = rref(W, order)
        lab = {b1: 1, b2: 2, b3: 4, b1 ^ b2: 3, b1 ^ b3: 5, b2 ^ b3: 6, b1 ^ b2 ^ b3: 7}
        even = {b2, b3, b2 ^ b3}
        geo = (W & pi_inf) - {0}
        ok += even == geo
        rows.append((lab[P0], b1 ^ b2 ^ b3))
    e7s = [r[1] for r in rows]
    print(f"{label}: even line = W∩pi_inf in {ok}/7 ; P0 labels {sorted(r[0] for r in rows)} ; "
          f"e7 points {sorted(e7s)} distinct={len(set(e7s))}")
    return ok, rows

okA, rowsA = run([1, 2, 4, 8], "A newest=highest")
# B: P0 = e8 must be the first pivot (lowest bit role) -> pivot priority e8 first, then e1, e2, e4
def run_B():
    order = [8, 1, 2, 4]
    return run(order, "B newest=lowest")
okB, rowsB = run_B()

affine_nonP0 = {8 ^ v for v in range(1, 8)}
gates = [
    ("A: 0/7 planes compatible", okA == 0),
    ("B: 7/7 planes compatible", okB == 7),
]
eB = [r[1] for r in rowsB]
print("B: e7 set == the 7 affine points other than P0 :", set(eB) == affine_nonP0)
print("B: P0 label in every plane:", {r[0] for r in rowsB})
for g, okk in gates:
    print(("PASS " if okk else "FAIL ") + g)
print(f"TOTAL {sum(o for _, o in gates)}/{len(gates)}")
